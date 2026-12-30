"""Decode sgRNA spacer prefixes read in situ (item 920, alpha).

CROP-seq style optical screens (Feldman et al. 2019; PERISCOPE, Ramezani et
al. 2025) sequence the guide's own spacer, not a separate barcode. The library
table (``Barcodes.csv``, column ``sgRNA``) is the whitelist, and only the first
N bases are read: CellProfiler's ``CallBarcodes`` used 10 cycles for A549 and
12 for HeLa although 12 were imaged. Spacers of different guides can share a
short prefix, so the whitelist is the set of UNIQUE prefixes, and prefixes
shared by guides of different genes are reported and never called.

What this module adds on top of spaCR's base calling:

* the library model (:func:`spacer_prefix_library`): prefixes after a cycle
  mask, collisions, the whitelist's minimum pairwise distance;
* matching (:func:`match_prefix_reads`): exact, then Hamming or Levenshtein
  distance up to a limit, an equally close pair is ambiguous;
* a shuffled-whitelist control (:func:`shuffled_library`);
* per-cell calls with a quality class (:func:`prefix_cell_calls`), by
  spaCR's read-count rules or by the pooled Cell Painting recipe's "simple"
  rules PERISCOPE used (:func:`recipe_simple_quality`);
* per-cycle or pooled crosstalk compensation (:func:`compensate_prefix`);
* the site decode (:func:`decode_prefix_site`) and the run phase
  (:func:`run_prefix_decode`) over the cropped-site layout of item 919.

A masked cycle is a base that was not read. It is removed from both the
library prefix and the read, so the key of a 10-cycle prefix with cycle 6
masked has nine letters.
"""
from __future__ import annotations

import contextlib
import itertools
import json
import math
import os
import pickle
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from .ops_settings import OPS_DEFAULTS, ops_setting
from .ops_sbs import (NO_DECOY_RULE, _DecoyRule, _barcodes_left_out, _decoys_per_guide,
                      _matched_decoys)

import numpy as np
import pandas as pd
from .project_layout import reports_dir as _reports_dir

#: Read statuses, in report order.
READ_STATUSES = ("exact", "corrected", "ambiguous", "collision", "out_of_library")

#: The per-cell quality classes and what each means. Written to the run folder.
QUALITY_CLASSES = {
    "perfect": "at least ops_quality_min_reads exact reads of one barcode and no "
               "read of any other barcode",
    "great": "not perfect; the top barcode has more reads than any other "
             "(exact reads with a minority competitor, a single exact read, "
             "or corrected reads only)",
    "ambiguous": "matched reads, but two barcodes tie for the most reads",
    "none": "no read matched a callable barcode",
}

#: The per-cell quality methods (``ops_prefix_quality_method``). The third,
#: ``'weighted_majority'`` (item 988, alpha), calls a cell's top barcode by
#: its share of the summed read weights (:data:`WEIGHTED_CLASSES`).
QUALITY_METHODS = ("spacr", "recipe_simple", "weighted_majority")

#: The classes of the ``'weighted_majority'`` method (item 988). A read's
#: weight is its quality term times its distance term
#: (``ops_prefix_distance_weight``); a minority barcode that is the top
#: barcode of a touching cell has its weight multiplied by
#: ``ops_read_neighbour_discount``.
WEIGHTED_CLASSES = {
    "perfect": "one barcode in the cell, holding the whole read weight",
    "great": "several barcodes; the top barcode holds at least "
             "ops_prefix_weighted_min_share of the read weight and more than "
             "any other barcode",
    "ambiguous": "matched reads, but no barcode holds the share, or two "
                 "barcodes tie for the most weight",
    "none": "no read matched a callable barcode",
}

#: The read-weight modes of ``ops_prefix_distance_weight`` and
#: ``ops_read_distance_weight`` (item 988), the first being the default:
#: ``'off'`` keeps the quality term only, ``'decay'`` multiplies it by the
#: distance term, and ``'distance_only'`` uses the distance term alone.
READ_WEIGHT_MODES = ("off", "decay", "distance_only")

#: The tuning-grid keys of the weighted majority (item 988), in grid order
#: after the read threshold, read-quality floor and mismatch axes. A decay
#: length of 0 turns the distance term off, a discount of 1 turns the
#: neighbour discount off, and a quality term of 0 weights every read 1.
WEIGHT_GRID_KEYS = ("ops_prefix_distance_decay_px", "ops_read_neighbour_discount",
                    "ops_prefix_weighted_quality")

#: The classes of the ``'recipe_simple'`` method, the "simple" cell quality
#: of the Broad pooled Cell Painting profiling recipe that PERISCOPE used.
#: A read's score is one minus its distance over the key length, as
#: CellProfiler's ``CallBarcodes`` scores a match.
RECIPE_SIMPLE_CLASSES = {
    "perfect": "one barcode in the cell and every read of it an exact match "
               "(mean score 1)",
    "great": "one barcode in the cell and at least one corrected read "
             "(mean score below 1)",
    "imperfect": "several barcodes; one barcode has both the highest mean score "
                 "and the most reads",
    "bad": "several barcodes and no single barcode has both the highest mean "
           "score and the most reads",
    "none": "no read matched a callable barcode",
}

#: Where the ``'recipe_simple'`` rules were ported from.
RECIPE_SIMPLE_SOURCE = {
    "repository": "https://github.com/broadinstitute/pooled-cell-painting-profiling-recipe",
    "function": "simple_categorize (cell_quality_utils.py) and category_counts (spot_utils.py)",
    "commit": "49e62a30c6a624ae68fdb8fec0b9702345ffa01a",
    "same_rules_as": "1d5e071 (2020-08-20, scripts/cell_quality_utils.py)",
    "pycytominer": "pycytominer 1.7.1 has no cell-quality method",
}

_RECIPE_SIMPLE_INDEX = {1: "perfect", 2: "great", 3: "imperfect", 4: "bad"}

_METRICS = ("hamming", "levenshtein")
_COLLISIONS = ("exclude", "gene_level")
_CROSSTALK = ("none", "per_cycle", "global")


@dataclass
class PrefixLibrary:
    """A spacer-prefix whitelist.

    :param positions: the 1-based cycles the key is read from, in order.
    :param keys: every distinct prefix key, sorted.
    :param guides: ``key -> sorted guide spacers`` sharing it.
    :param genes: ``key -> sorted genes`` of those guides.
    :param callable_keys: ``key -> (guide, gene, level)`` for the keys that
        may be called; ``level`` is ``'guide'``, or ``'gene'`` for a key
        shared only by guides of one gene under ``'gene_level'``.
    :param collisions: one row per key shared by two or more guides.
    :param extended: ``key -> set of one-base-longer prefixes`` (the next
        unmasked spacer base appended), for Levenshtein matching.
    :param summary: counts and the whitelist's minimum distance.
    """

    positions: Tuple[int, ...]
    keys: List[str]
    guides: Dict[str, List[str]]
    genes: Dict[str, List[str]]
    callable_keys: Dict[str, Tuple[str, str, str]]
    collisions: pd.DataFrame
    extended: Dict[str, set] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)


def prefix_positions(prefix_length: int, cycle_mask: Sequence[int] = (),
                     n_cycles: Optional[int] = None) -> Tuple[int, ...]:
    """The 1-based cycles a prefix key is read from.

    :param prefix_length: the prefix covers cycles 1 to this.
    :param cycle_mask: cycles not read; removed from the key.
    :param n_cycles: cycles imaged; the prefix may not run past them.
    :returns: the kept cycles, in order.
    :raises ValueError: for a prefix longer than the cycles imaged, a mask
        outside the prefix range, or a mask that leaves nothing.
    """
    length = int(prefix_length)
    if length < 1:
        raise ValueError(f"ops_prefix_length must be at least 1; got {length}")
    if n_cycles is not None and length > int(n_cycles):
        raise ValueError(f"ops_prefix_length {length} is longer than the "
                         f"{int(n_cycles)} cycles imaged (ops_sbs_cycles)")
    mask = sorted({int(c) for c in (cycle_mask or ())})
    bad = [c for c in mask if c < 1 or (n_cycles is not None and c > int(n_cycles))]
    if bad:
        raise ValueError(f"ops_cycle_mask names cycles outside 1..{n_cycles}: {bad}")
    kept = tuple(c for c in range(1, length + 1) if c not in mask)
    if not kept:
        raise ValueError("ops_cycle_mask removes every cycle of the prefix")
    return kept


def _spacer_bases(spacer: str, cycle_mask: set) -> str:
    """The spacer's bases in cycle order with the masked cycles removed."""
    return "".join(base for cycle, base in enumerate(spacer, start=1)
                   if cycle not in cycle_mask)


def _deletion_index(keys: Sequence[str]) -> Dict[Tuple[int, str], set]:
    """``(position, key without that position) -> keys``, for distance-one lookups."""
    index: Dict[Tuple[int, str], set] = {}
    for key in keys:
        for position in range(len(key)):
            index.setdefault((position, key[:position] + key[position + 1:]),
                             set()).add(key)
    return index


def whitelist_min_distance(keys: Sequence[str]) -> Dict[str, Any]:
    """The smallest Hamming distance between two keys, and how many pairs are at one.

    :param keys: distinct keys of one length.
    :returns: ``min_distance`` (1, 2, or 3 meaning three or more),
        ``min_distance_capped`` (True when 3 stands for three or more) and
        ``pairs_at_distance_1``.
    """
    keys = sorted(set(keys))
    if len(keys) < 2:
        return {"min_distance": None, "min_distance_capped": False,
                "pairs_at_distance_1": 0}
    pairs = 0
    for members in _deletion_index(keys).values():
        n = len(members)
        pairs += n * (n - 1) // 2
    if pairs:
        return {"min_distance": 1, "min_distance_capped": False,
                "pairs_at_distance_1": int(pairs)}
    seen: Dict[Tuple[int, int, str], str] = {}
    for key in keys:
        for i in range(len(key)):
            for j in range(i + 1, len(key)):
                bucket = (i, j, key[:i] + key[i + 1:j] + key[j + 1:])
                other = seen.setdefault(bucket, key)
                if other != key:
                    return {"min_distance": 2, "min_distance_capped": False,
                            "pairs_at_distance_1": 0}
    return {"min_distance": 3, "min_distance_capped": True, "pairs_at_distance_1": 0}


def spacer_prefix_library(library: Any, *, sequence_col: str = "sgRNA",
                          gene_col: str = "gene_symbol", prefix_length: int = 10,
                          n_cycles: Optional[int] = 12,
                          cycle_mask: Sequence[int] = (),
                          collision: str = "exclude") -> PrefixLibrary:
    """Build the spacer-prefix whitelist of a CROP-seq library.

    Each guide's key is its spacer's bases at :func:`prefix_positions`.
    Identical spacers on several rows count as one guide. A key shared by
    guides of different genes is ambiguous and never called. A key shared by
    several guides of one gene is not called either under ``'exclude'``; under
    ``'gene_level'`` it is called as that gene, with the guides joined by
    ``|``.

    :param library: a table, or the path of one (CSV, TSV, Parquet), holding
        ``sequence_col`` and ``gene_col``.
    :param sequence_col: the spacer column.
    :param gene_col: the gene column.
    :param prefix_length: the prefix covers cycles 1 to this.
    :param n_cycles: cycles imaged.
    :param cycle_mask: 1-based cycles not read.
    :param collision: ``'exclude'`` or ``'gene_level'``.
    :returns: the :class:`PrefixLibrary`.
    :raises ValueError: for a missing column, an unknown ``collision`` or a
        spacer shorter than the prefix.
    """
    if collision not in _COLLISIONS:
        raise ValueError(f"ops_prefix_collision must be one of {list(_COLLISIONS)}; "
                         f"got {collision!r}")
    if isinstance(library, (str, os.PathLike)):
        from .tabular import read_table

        library = read_table(str(library), canonicalise=False, report=None)
    table = pd.DataFrame(library)
    absent = [c for c in (sequence_col, gene_col) if c not in table.columns]
    if absent:
        raise ValueError(f"the library has no column {absent}; columns are "
                         f"{list(table.columns)[:20]}")
    positions = prefix_positions(prefix_length, cycle_mask, n_cycles)
    mask = set(int(c) for c in (cycle_mask or ()))
    spacers = table[sequence_col].astype(str).str.strip().str.upper()
    genes = table[gene_col].astype(str)
    short = spacers[spacers.str.len() < max(positions)]
    if len(short):
        raise ValueError(f"{len(short)} spacers are shorter than the "
                         f"{max(positions)}-cycle prefix, for example {short.iloc[0]!r}")
    guides: Dict[str, set] = {}
    gene_of: Dict[str, set] = {}
    extended: Dict[str, set] = {}
    by_guide = dict(zip(spacers, genes))
    for spacer, gene in sorted(by_guide.items()):
        bases = "".join(spacer[c - 1] for c in positions)
        guides.setdefault(bases, set()).add(spacer)
        gene_of.setdefault(bases, set()).add(gene)
        tail = _spacer_bases(spacer, mask)
        if len(tail) > len(bases):
            extended.setdefault(bases, set()).add(tail[:len(bases) + 1])
    keys = sorted(guides)
    callable_keys: Dict[str, Tuple[str, str, str]] = {}
    rows = []
    for key in keys:
        members, names = sorted(guides[key]), sorted(gene_of[key])
        if len(members) == 1:
            callable_keys[key] = (members[0], names[0], "guide")
            continue
        kind = "same_gene" if len(names) == 1 else "different_genes"
        kept = kind == "same_gene" and collision == "gene_level"
        if kept:
            callable_keys[key] = ("|".join(members), names[0], "gene")
        rows.append({"prefix": key, "n_guides": len(members), "n_genes": len(names),
                     "kind": kind, "called": kept, "guides": "|".join(members),
                     "genes": "|".join(names)})
    collisions = pd.DataFrame(rows, columns=["prefix", "n_guides", "n_genes", "kind",
                                             "called", "guides", "genes"])
    distance = whitelist_min_distance(list(callable_keys))
    summary = {
        "positions": list(positions), "prefix_length": int(prefix_length),
        "cycle_mask": sorted(mask), "key_length": len(positions),
        "library_rows": int(len(table)), "guides": int(len(by_guide)),
        "keys": len(keys), "callable_keys": len(callable_keys),
        "guide_level_keys": sum(1 for v in callable_keys.values() if v[2] == "guide"),
        "gene_level_keys": sum(1 for v in callable_keys.values() if v[2] == "gene"),
        "collision_keys": int(len(collisions)),
        "collision_keys_different_genes": int((collisions["kind"] == "different_genes").sum()),
        "collision_keys_same_gene": int((collisions["kind"] == "same_gene").sum()),
        "guides_in_collisions": int(collisions["n_guides"].sum()) if len(collisions) else 0,
        "collision": collision, **distance}
    return PrefixLibrary(positions=positions, keys=keys,
                         guides={k: sorted(v) for k, v in guides.items()},
                         genes={k: sorted(v) for k, v in gene_of.items()},
                         callable_keys=callable_keys, collisions=collisions,
                         extended=extended, summary=summary)


def shuffled_library(library: PrefixLibrary, seed: int = 0) -> PrefixLibrary:
    """The random-barcode control: every key's letters shuffled.

    Each key (and its one-base extension) is permuted with one generator, so
    the control has the same number of keys, the same length and the same
    base composition as the whitelist; a shuffled key that lands on a real
    key stays in the control.

    :param library: the real whitelist.
    :param seed: the generator seed (``ops_control_seed``).
    :returns: a :class:`PrefixLibrary` whose keys all call ``'control'``.
    """
    rng = np.random.default_rng(int(seed))
    length = len(library.positions)
    keys: set = set()
    extended: Dict[str, set] = {}
    for key in library.keys:
        longer = sorted(library.extended.get(key, ()))
        source = longer[0] if longer else key
        letters = np.array(list(source))
        shuffled = "".join(letters[rng.permutation(len(letters))])
        new = shuffled[:length]
        keys.add(new)
        if len(shuffled) > length:
            extended.setdefault(new, set()).add(shuffled)
    keys_sorted = sorted(keys)
    return PrefixLibrary(positions=library.positions, keys=keys_sorted,
                         guides={k: [k] for k in keys_sorted},
                         genes={k: ["control"] for k in keys_sorted},
                         callable_keys={k: (k, "control", "guide") for k in keys_sorted},
                         collisions=library.collisions.iloc[0:0], extended=extended,
                         summary={"keys": len(keys_sorted), "seed": int(seed)})


#: The gene a decoy prefix calls (item 942). A cell whose top barcode is a
#: decoy is counted as a decoy call and never written as a genotype.
DECOY_GENE = "DECOY"


def prefix_decoy_library(library: PrefixLibrary, k: int = 4,
                         seed: int = 1) -> PrefixLibrary:
    """The whitelist with decoy prefixes added, for a decoy FDR (item 942).

    The decoys are :func:`spacr.ops_sbs.decoy_library` of every key of the
    whitelist, collision keys included, so each decoy lies at least two
    edits from every prefix. They join the whitelist as callable keys of
    gene :data:`DECOY_GENE` (level ``'decoy'``), so a read is matched against
    guides and decoys together and a read as close to a decoy as to a guide
    is ambiguous. Decoys have no one-base extension, so a Levenshtein indel
    never lands on one.

    :param library: from :func:`spacer_prefix_library`.
    :param k: decoys per prefix (``ops_prefix_decoy_k``).
    :param seed: the decoys' seed (``ops_prefix_decoy_seed``).
    :returns: a :class:`PrefixLibrary` holding the keys and the decoys; its
        summary adds ``decoys``, ``decoy_k`` and ``decoy_seed``.
    """
    return _ruled_prefix_decoy_library(library, k, seed)


def _ruled_prefix_decoy_library(library: PrefixLibrary, k: int = 4, seed: int = 1,
                         rule: Optional[_DecoyRule] = None) -> PrefixLibrary:
    """The whitelist with decoy prefixes added, for a decoy FDR (item 942).

    The decoys are :func:`spacr.ops_sbs.decoy_library` of every key of the
    whitelist, collision keys included, so each decoy lies at least two
    edits from every prefix. They join the whitelist as callable keys of
    gene :data:`DECOY_GENE` (level ``'decoy'``), so a read is matched against
    guides and decoys together and a read as close to a decoy as to a guide
    is ambiguous. Decoys have no one-base extension, so a Levenshtein indel
    never lands on one.

    :param library: from :func:`spacer_prefix_library`.
    :param k: decoys per prefix (``ops_prefix_decoy_k``).
    :param seed: the decoys' seed (``ops_prefix_decoy_seed``).
    :param rule: the :class:`spacr.ops_sbs._DecoyRule` of the run (item 1267);
        None leaves no decoy out.
    :returns: a :class:`PrefixLibrary` holding the keys and the decoys; its
        summary adds ``decoys``, ``decoy_k`` and ``decoy_seed`` and, with a
        rule, ``decoys_left_out``, ``decoy_multiplicity``, the k of the
        false-call rate, and ``guides_under_rule``, how many keys of the
        whitelist the same rule would leave out (item 1297).
    """
    decoys, left_out, multiplicity = _matched_decoys(
        library.keys, int(k), int(seed), rule or NO_DECOY_RULE, library.positions)
    out = _with_prefix_decoys(library, decoys)
    out.summary = {**library.summary, "decoys": len(decoys),
                   "decoy_k": int(k), "decoy_seed": int(seed)}
    if rule is not None and rule != NO_DECOY_RULE:
        out.summary.update(decoys_left_out=len(left_out), decoy_multiplicity=multiplicity,
                           guides_under_rule=len(_barcodes_left_out(library.keys, rule, library.positions)))
    return out


def _with_prefix_decoys(library: PrefixLibrary, decoys) -> PrefixLibrary:
    """Add named control sequences to the existing prefix whitelist representation.

    :param library: the real prefix whitelist, including collision metadata.
    :param decoys: control sequences assigned the existing decoy gene and level.
    :returns: a whitelist for the unchanged prefix matcher and voters.
    """
    keys = sorted(set(library.keys) | set(decoys))
    callable_keys = dict(library.callable_keys)
    guides = dict(library.guides)
    genes = dict(library.genes)
    for key in decoys:
        callable_keys[key] = (key, DECOY_GENE, "decoy")
        guides[key] = [key]
        genes[key] = [DECOY_GENE]
    return PrefixLibrary(positions=library.positions, keys=keys, guides=guides,
                         genes=genes, callable_keys=callable_keys,
                         collisions=library.collisions, extended=library.extended,
                         summary=library.summary)

#: The gene a near-miss decoy prefix calls (item 949). A cell whose top
#: barcode is a near-miss decoy is a decoy call, counted apart from the
#: far decoys of :data:`DECOY_GENE` and never written as a genotype.
NEARMISS_GENE = "DECOY_NEARMISS"


def prefix_nearmiss_decoys(library: PrefixLibrary, k: int = 4,
                           seed: int = 1) -> PrefixLibrary:
    """The whitelist with near-miss decoys added, one edit from a prefix (item 949).

    The far decoys of :func:`prefix_decoy_library` lie two or more edits
    from every prefix, so they never catch a read error that lands one edit
    from a guide. A near-miss decoy is one such neighbour: for each library
    prefix (decoys excluded), in key order, one generator
    (``numpy.random.default_rng(seed)``) draws a cycle and a different base;
    the result is kept when it is one edit from that prefix and from no other
    key (prefix, far decoy or near-miss decoy already kept), until ``k`` are
    kept or ``8 * k`` draws are spent. Near-miss decoys join the whitelist
    as callable keys of gene :data:`NEARMISS_GENE` (level ``'nearmiss'``),
    so a read that matches one, exactly or as its single closest key, is a
    near-miss decoy call. Exact-only matching loses no real read to them;
    with one mismatch a read one edit from both a prefix and a near-miss
    decoy is ambiguous. They have no one-base extension.

    :param library: from :func:`spacer_prefix_library` or
        :func:`prefix_decoy_library`.
    :param k: near-miss decoys per prefix (``ops_prefix_nearmiss_decoy_k``).
    :param seed: the generator's seed (``ops_prefix_decoy_seed``).
    :returns: a :class:`PrefixLibrary` holding the keys and the near-miss
        decoys; its summary adds ``nearmiss_decoys``, ``nearmiss_k`` and
        ``nearmiss_seed``.
    :raises ValueError: for ``k`` below 1.
    """
    return _ruled_prefix_nearmiss_decoys(library, k, seed)


def _ruled_prefix_nearmiss_decoys(library: PrefixLibrary, k: int = 4, seed: int = 1,
                           rule: Optional[_DecoyRule] = None) -> PrefixLibrary:
    """The whitelist with near-miss decoys added, one edit from a prefix (item 949).

    The far decoys of :func:`prefix_decoy_library` lie two or more edits
    from every prefix, so they never catch a read error that lands one edit
    from a guide. A near-miss decoy is one such neighbour: for each library
    prefix (decoys excluded), in key order, one generator
    (``numpy.random.default_rng(seed)``) draws a cycle and a different base;
    the result is kept when it is one edit from that prefix and from no other
    key (prefix, far decoy or near-miss decoy already kept), until ``k`` are
    kept or ``8 * k`` draws are spent. Near-miss decoys join the whitelist
    as callable keys of gene :data:`NEARMISS_GENE` (level ``'nearmiss'``),
    so a read that matches one, exactly or as its single closest key, is a
    near-miss decoy call. Exact-only matching loses no real read to them;
    with one mismatch a read one edit from both a prefix and a near-miss
    decoy is ambiguous. They have no one-base extension.

    :param library: from :func:`spacer_prefix_library` or
        :func:`prefix_decoy_library`.
    :param k: near-miss decoys per prefix (``ops_prefix_nearmiss_decoy_k``).
    :param seed: the generator's seed (``ops_prefix_decoy_seed``).
    :param rule: the :class:`spacr.ops_sbs._DecoyRule` of the run (item 1267);
        None leaves no decoy out.
    :returns: a :class:`PrefixLibrary` holding the keys and the near-miss
        decoys; its summary adds ``nearmiss_decoys``, ``nearmiss_k`` and
        ``nearmiss_seed`` and, with a rule, ``nearmiss_multiplicity``.
    :raises ValueError: for ``k`` below 1.
    """
    if int(k) < 1:
        raise ValueError("ops_prefix_nearmiss_decoy_k must be 1 or more to add near-miss decoys")
    sources = [key for key in library.keys
               if library.callable_keys.get(key, ("", "", ""))[2] != "decoy"]
    letters = sorted({base for key in library.keys for base in key}) or list("ACGT")
    neighbour: Dict[Tuple[int, str], Optional[str]] = {}

    def occupy(key: str) -> None:
        """Index a kept key by each of its one-deletion variants."""
        for position in range(len(key)):
            slot = (position, key[:position] + key[position + 1:])
            neighbour[slot] = key if slot not in neighbour else None

    for key in library.keys:
        occupy(key)
    taken = set(library.keys)
    rng = np.random.default_rng(int(seed))
    nearmiss: List[str] = []
    for key in sources:
        kept = 0
        for _ in range(8 * int(k)):
            if kept >= int(k):
                break
            position = int(rng.integers(len(key)))
            options = [base for base in letters if base != key[position]]
            candidate = key[:position] + options[int(rng.integers(len(options)))] + \
                key[position + 1:]
            if candidate in taken:
                continue
            near = {neighbour.get((p, candidate[:p] + candidate[p + 1:]), "")
                    for p in range(len(candidate))} - {""}
            if near != {key}:
                continue
            taken.add(candidate)
            occupy(candidate)
            nearmiss.append(candidate)
            kept += 1
    chosen = rule or NO_DECOY_RULE
    built = len(nearmiss)
    left_out = set(_barcodes_left_out(nearmiss, chosen, library.positions))
    nearmiss = [key for key in nearmiss if key not in left_out]
    taken -= left_out
    callable_keys = dict(library.callable_keys)
    guides = dict(library.guides)
    genes = dict(library.genes)
    for key in nearmiss:
        callable_keys[key] = (key, NEARMISS_GENE, "nearmiss")
        guides[key] = [key]
        genes[key] = [NEARMISS_GENE]
    return PrefixLibrary(positions=library.positions, keys=sorted(taken), guides=guides,
                         genes=genes, callable_keys=callable_keys,
                         collisions=library.collisions, extended=library.extended,
                         summary={**library.summary, "nearmiss_decoys": len(nearmiss),
                                  "nearmiss_k": int(k), "nearmiss_seed": int(seed),
                                  **({"nearmiss_multiplicity": _decoys_per_guide(
                                      int(k), built, len(nearmiss), len(sources),
                                      chosen.multiplicity)} if chosen != NO_DECOY_RULE else {})})


def _with_decoys(library: PrefixLibrary, chosen: Mapping[str, Any]) -> PrefixLibrary:
    """The whitelist a run matches reads against: its decoys and near-miss decoys added.

    The one place a prefix run, its replay, the parameter grid and the FDR
    sweep draw their decoys (item 1267).

    :param library: from :func:`spacer_prefix_library`.
    :param chosen: from :func:`prefix_settings`; ``ops_prefix_nearmiss_decoy_k``
        may be absent.
    :returns: the whitelist, unchanged with ``ops_prefix_decoy_k`` 0.
    """
    if chosen["ops_prefix_decoy_k"] < 1:
        return library
    rule, seed = _chosen_decoy_rule(chosen), chosen["ops_prefix_decoy_seed"]
    out = _ruled_prefix_decoy_library(library, chosen["ops_prefix_decoy_k"], seed, rule)
    if chosen.get("ops_prefix_nearmiss_decoy_k", 0) > 0:
        out = _ruled_prefix_nearmiss_decoys(
            out, chosen["ops_prefix_nearmiss_decoy_k"], seed, rule)
    return out


def _chosen_decoy_rule(chosen: Mapping[str, Any]) -> _DecoyRule:
    """The decoy rule in :func:`prefix_settings`; the empty rule when the run has none."""
    return chosen.get("ops_decoy_rule") or NO_DECOY_RULE


def _counted_k(matching: PrefixLibrary, chosen: Mapping[str, Any], nearmiss: bool = False):
    """The decoys per prefix a false-call rate divides by (items 1267 and 1268).

    :param matching: from :func:`_with_decoys`.
    :param chosen: from :func:`prefix_settings`.
    :param nearmiss: the near-miss decoys instead of the far ones.
    :returns: the multiplicity in the summary, or the number asked for when
        the run has no decoy rule.
    """
    if nearmiss:
        return matching.summary.get("nearmiss_multiplicity",
                                    chosen.get("ops_prefix_nearmiss_decoy_k", 0))
    return matching.summary.get("decoy_multiplicity", chosen["ops_prefix_decoy_k"])


def _levenshtein_indexes(library: PrefixLibrary):
    """The deletion and insertion lookups for one-indel matches.

    A read that skipped base ``i`` equals the key's one-base extension with
    ``i`` deleted; a read with an extra base at ``i`` equals the key's first
    ``K - 1`` bases once that base is deleted.
    """
    dropped: Dict[str, set] = {}
    for key, longer in library.extended.items():
        for text in longer:
            for i in range(len(text) - 1):
                variant = text[:i] + text[i + 1:]
                if variant != key:
                    dropped.setdefault(variant, set()).add(key)
    shorter: Dict[str, set] = {}
    for key in library.keys:
        shorter.setdefault(key[:-1], set()).add(key)
    return dropped, shorter


class PrefixMatcher:
    """A spacer-prefix whitelist as a read matcher (item 1108).

    A thin wrapper of the one matcher, :class:`spacr.ops_sbs.LibraryMatcher`:
    it cuts a called read to the key's cycles, asks the matcher (whose
    entries are every key, decoys included, and whose callable entries are
    the keys that name one guide or gene), and, under the Levenshtein metric
    only, adds the one-indel lookups to the Hamming neighbours. The
    matcher keeps one answer per distinct key and limit.

    :param library: the whitelist, from :func:`spacer_prefix_library`.
    :param metric: ``'hamming'`` or ``'levenshtein'``.
    """

    def __init__(self, library: PrefixLibrary, metric: str = "hamming"):
        """Index the whitelist.

        :param library: the whitelist.
        :param metric: ``'hamming'`` or ``'levenshtein'``.
        """
        from .ops_sbs import LibraryMatcher

        self.library = library
        self.metric = metric
        self.index0 = [p - 1 for p in library.positions]
        self.matcher = LibraryMatcher(library.keys, callable_entries=library.callable_keys)
        self._indels: Optional[Tuple[Dict[str, set], Dict[str, set]]] = None

    def key_of(self, read: str) -> str:
        """A called read cut to the key's cycles; a cycle past its end is ``N``.

        :param read: the called read, one letter per cycle from cycle 1.
        :returns: the key.
        """
        return "".join(read[i] if i < len(read) else "N" for i in self.index0)

    def match_detail(self, key: str, max_distance: int) -> Tuple[Optional[str], int, str]:
        """Match one key.

        :param key: a read cut to the key's cycles (:meth:`key_of`).
        :param max_distance: the largest distance corrected.
        :returns: ``(whitelist key or None, distance or -1, status)`` as
            :meth:`spacr.ops_sbs.LibraryMatcher.match_detail` returns it.
        """
        if (self.metric == "levenshtein" and max_distance >= 1
                and key not in self.matcher.known and "N" not in key):
            if self._indels is None:
                self._indels = _levenshtein_indexes(self.library)
            dropped, shorter = self._indels
            best, near = self.matcher.closest(key)
            found = set(near) if best == 1 else set()
            found |= dropped.get(key, set())
            for position in range(len(key)):
                found |= shorter.get(key[:position] + key[position + 1:], set())
            if not found:
                return None, -1, "out_of_library"
            if len(found) > 1:
                return None, 1, "ambiguous"
            return self.matcher._entry_status(next(iter(found)), 1)
        return self.matcher.match_detail(key, max_distance)


#: The matchers of the last whitelists matched, so a run that matches many
#: sites against one whitelist builds each once.
_MATCHER_CACHE: List[Tuple[Any, ...]] = []

#: How many whitelists' matchers :data:`_MATCHER_CACHE` keeps: the library,
#: the control, item 949's shuffled whitelists and the two never-barcode
#: whitelists fit at once; with fewer, every site built all of them again.
_MATCHER_CACHE_SIZE = 12


def prefix_matcher(library: PrefixLibrary, metric: str = "hamming") -> PrefixMatcher:
    """The matcher of one whitelist, built once while it is in use.

    :param library: the whitelist.
    :param metric: ``'hamming'`` or ``'levenshtein'``.
    :returns: its :class:`PrefixMatcher`.
    """
    for held, held_metric, matcher in _MATCHER_CACHE:
        if held is library and held_metric == metric:
            return matcher
    matcher = PrefixMatcher(library, metric)
    _MATCHER_CACHE.insert(0, (library, metric, matcher))
    del _MATCHER_CACHE[_MATCHER_CACHE_SIZE:]
    return matcher


def match_prefix_reads(reads: Sequence[str], library: PrefixLibrary, *,
                       metric: str = "hamming", max_distance: int = 1,
                       keyed: bool = False) -> pd.DataFrame:
    """Match called reads to a prefix whitelist.

    A read is first cut to the key's cycles (:attr:`PrefixLibrary.positions`;
    reads given as keys with ``keyed=True`` are taken as they are). An exact
    match is ``exact``. Otherwise the keys within ``max_distance`` are found:
    one closest key is ``corrected``, two or more equally close keys are
    ``ambiguous``, none is ``out_of_library``. Under ``'hamming'`` a
    distance is the number of differing cycles; under ``'levenshtein'`` a
    single skipped or extra base also counts as one, matched against the
    spacer's next base. An ``N`` (a cycle that was not measured) matches any
    base and costs nothing; reads with one are matched by Hamming distance.
    A unique match to a key that cannot be called (a prefix collision) is
    ``collision``.

    :param reads: the called reads, one letter per cycle from cycle 1.
    :param library: from :func:`spacer_prefix_library`.
    :param metric: ``'hamming'`` or ``'levenshtein'``.
    :param max_distance: the largest distance corrected; 0 is exact only.
        Levenshtein takes 0 or 1.
    :param keyed: ``reads`` are already keys.
    :returns: one row per read: ``read``, ``key`` (the read's key),
        ``prefix`` (the matched whitelist key, or None), ``distance`` (-1
        when unmatched), ``status`` (:data:`READ_STATUSES`), ``guide``,
        ``gene`` and ``level``.
    :raises ValueError: for an unknown metric, a negative distance, or
        Levenshtein beyond one.
    """
    if metric not in _METRICS:
        raise ValueError(f"ops_prefix_metric must be one of {list(_METRICS)}; got {metric!r}")
    max_distance = int(max_distance)
    if max_distance < 0:
        raise ValueError("ops_prefix_max_distance must be 0 or more")
    if metric == "levenshtein" and max_distance > 1:
        raise ValueError("Levenshtein matching corrects at most one edit")
    matcher = prefix_matcher(library, metric)
    rows = []
    for read in reads:
        read = str(read)
        key = read if keyed else matcher.key_of(read)
        prefix, distance, status = matcher.match_detail(key, max_distance)
        call = library.callable_keys.get(prefix) if status in ("exact", "corrected") else None
        rows.append({"read": read, "key": key, "prefix": prefix,
                     "distance": int(distance), "status": status,
                     "guide": call[0] if call else None,
                     "gene": call[1] if call else None,
                     "level": call[2] if call else None})
    return pd.DataFrame(rows, columns=["read", "key", "prefix", "distance", "status",
                                       "guide", "gene", "level"])


#: The barcode rankings ``ops_call_sort`` names (item 961, alpha).
_CALL_SORTS = ("count", "quality", "peak")


def classify_cell(counts: Mapping[str, Tuple[int, int]], min_reads: int = 2) -> str:
    """One cell's quality class from its matched reads.

    :param counts: ``barcode -> (exact reads, corrected reads)`` of the
        reads that matched a callable barcode.
    :param min_reads: exact reads a ``perfect`` cell needs.
    :returns: a key of :data:`QUALITY_CLASSES`.
    """
    totals = sorted(((e + c, e, c, b) for b, (e, c) in counts.items() if e + c > 0),
                    reverse=True)
    if not totals:
        return "none"
    if len(totals) > 1 and totals[0][0] == totals[1][0]:
        return "ambiguous"
    top_exact = totals[0][1]
    if len(totals) == 1 and top_exact >= int(min_reads):
        return "perfect"
    return "great"


def recipe_simple_quality(spots: pd.DataFrame, *, cell_cols: Sequence[str] = ("cell",),
                          barcode_col: str = "prefix", gene_col: str = "gene",
                          score_col: str = "score") -> pd.DataFrame:
    """Each cell's class under the pooled Cell Painting recipe's "simple" rules.

    A port of ``simple_categorize`` from the Broad pooled Cell Painting
    profiling recipe (:data:`RECIPE_SIMPLE_SOURCE`), which assigned
    PERISCOPE's per-cell ``Perfect`` and ``Great`` classes. The spots of a
    cell are grouped by gene and barcode, each group's mean score and
    spot count are taken, and then: one barcode with a mean score of
    exactly 1 is ``perfect`` and below 1 is ``great``; with several
    barcodes, one barcode holding both the single highest mean score and
    the single highest count is ``imperfect``, anything else is ``bad``.
    Spots with a missing gene or barcode are left out, as the recipe's
    group-by leaves them out.

    :param spots: one row per spot inside a cell, with ``cell_cols``,
        ``barcode_col``, ``gene_col`` and ``score_col`` (1 for an exact
        match).
    :param cell_cols: the columns naming a cell.
    :param barcode_col: the matched barcode.
    :param gene_col: the matched barcode's gene.
    :param score_col: the match score.
    :returns: one row per cell with a scored spot: ``cell_cols``,
        ``barcodes`` (distinct barcodes), ``barcode``, ``gene``,
        ``score_mean`` and ``score_count`` of the recipe's top barcode (the
        first with the highest mean score, in gene and barcode order),
        ``quality_index`` (1 to 4) and ``quality`` (a key of
        :data:`RECIPE_SIMPLE_CLASSES`).
    """
    cell_cols = list(cell_cols)
    columns = cell_cols + ["barcodes", "barcode", "gene", "score_mean", "score_count",
                           "quality_index", "quality"]
    groups = cell_cols + [gene_col, barcode_col]
    frame = spots.dropna(subset=groups)
    if frame.empty:
        return pd.DataFrame(columns=columns)
    table = (frame.groupby(groups, sort=True)[score_col].agg(["mean", "count"])
             .reset_index())
    per_cell = table.groupby(cell_cols, sort=False)
    max_score = per_cell["mean"].transform("max")
    max_count = per_cell["count"].transform("max")
    table = table.assign(at_score=table["mean"] == max_score,
                         at_count=table["count"] == max_count)
    per_cell = table.groupby(cell_cols, sort=False)
    top = table[table["at_score"]].groupby(cell_cols, sort=False).head(1)
    summary = pd.DataFrame({
        "barcodes": per_cell.size(),
        "n_at_score": per_cell["at_score"].sum(),
        "n_at_count": per_cell["at_count"].sum()})
    top = top.set_index(cell_cols)
    summary = summary.join(top[[gene_col, barcode_col, "mean", "count", "at_count"]])
    single = summary["barcodes"] == 1
    unique = (summary["n_at_score"] == 1) & (summary["n_at_count"] == 1)
    index = np.where(single, np.where(summary["mean"] == 1, 1, 2),
                     np.where(unique & summary["at_count"].astype(bool), 3, 4))
    out = summary.reset_index()
    out = pd.DataFrame({
        **{name: out[name] for name in cell_cols},
        "barcodes": out["barcodes"].astype(int),
        "barcode": out[barcode_col], "gene": out[gene_col],
        "score_mean": out["mean"].astype(float), "score_count": out["count"].astype(int),
        "quality_index": index.astype(int),
        "quality": [_RECIPE_SIMPLE_INDEX[int(i)] for i in index]})
    return out.sort_values(cell_cols, kind="stable").reset_index(drop=True)[columns]


def _touching_cells(labels: np.ndarray) -> np.ndarray:
    """The pairs of cells whose labels touch, in both orders (item 988).

    Two cells touch when a pixel of one is the 4-connected neighbour of a
    pixel of the other.

    :param labels: a ``(Y, X)`` cell label image, 0 for background.
    :returns: ``(P, 2)`` int64 ``(cell, neighbour)`` rows, each pair in both
        orders, sorted and without repeats.
    """
    lab = np.asarray(labels)
    a = np.concatenate([lab[1:, :].ravel(), lab[:, 1:].ravel()])
    b = np.concatenate([lab[:-1, :].ravel(), lab[:, :-1].ravel()])
    keep = (a != b) & (a > 0) & (b > 0)
    if not keep.any():
        return np.zeros((0, 2), np.int64)
    pairs = np.unique(np.stack([a[keep], b[keep]], 1).astype(np.int64), axis=0)
    return np.unique(np.concatenate([pairs, pairs[:, ::-1]]), axis=0)


def _read_nucleus_gaps(y: np.ndarray, x: np.ndarray, cell: np.ndarray,
                       cells: np.ndarray, nuclei: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Each read's distance to the nucleus of its own cell, in pixels (item 988).

    The distance is 0 inside the nucleus and the distance to the nearest
    nucleus pixel outside it. When the nearest nucleus belongs to another
    cell, or the cell has none, the read gets a fallback distance instead:
    its distance to the cell's centroid minus the site's median nucleus
    radius (the radius of a disc of the median nucleus area), at least 0.

    :param y: the reads' rows.
    :param x: the reads' columns.
    :param cell: each read's cell label, 0 outside every cell.
    :param cells: the site's cell labels.
    :param nuclei: the site's nucleus labels; a nucleus carries the label of
        its cell.
    :returns: ``(gap, fallback)``: float distances, NaN for reads outside
        every cell, and True where the fallback was used.
    :raises ValueError: when the two label images differ in shape.
    """
    from scipy import ndimage

    cells = np.asarray(cells)
    nuclei = np.asarray(nuclei)
    if cells.shape != nuclei.shape:
        raise ValueError(f"the nucleus labels are {nuclei.shape}, the cell labels "
                         f"{cells.shape}")
    y = np.asarray(y, np.int64)
    x = np.asarray(x, np.int64)
    cell = np.asarray(cell, np.int64)
    gap = np.full(len(cell), np.nan)
    fallback = np.zeros(len(cell), bool)
    inside = cell > 0
    if not inside.any():
        return gap, fallback
    n = int(cells.max())
    area = np.bincount(cells.ravel(), minlength=n + 1).astype(float)
    rows, cols = np.indices(cells.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        cy = ndimage.sum_labels(rows, cells, np.arange(n + 1)) / area
        cx = ndimage.sum_labels(cols, cells, np.arange(n + 1)) / area
    del rows, cols
    nuclear_area = np.bincount(nuclei.ravel())[1:]
    radius = (float(np.median(np.sqrt(nuclear_area[nuclear_area > 0] / np.pi)))
              if (nuclear_area > 0).any() else 0.0)
    distance, (iy, ix) = ndimage.distance_transform_edt(nuclei == 0, return_indices=True)
    yy, xx, cc = y[inside], x[inside], cell[inside]
    own = nuclei[iy[yy, xx], ix[yy, xx]] == cc
    centre = np.maximum(np.hypot(yy - cy[cc], xx - cx[cc]) - radius, 0)
    gap[inside] = np.where(own, distance[yy, xx], centre)
    fallback[inside] = ~own
    return gap, fallback


def _weight_terms(mode: str, quality: bool, decay_px: float) -> Tuple[bool, float]:
    """The quality term and the decay length one weight setting uses (item 988).

    :param mode: ``ops_prefix_distance_weight``, a name in
        :data:`READ_WEIGHT_MODES`.
    :param quality: ``ops_prefix_weighted_quality``.
    :param decay_px: the decay length; 0 turns the distance term off, so a
        caller passes 0 while ``mode`` is ``'off'`` and the grid does not
        try a length.
    :returns: ``(quality term on, decay length)``; ``'distance_only'``
        turns the quality term off.
    """
    return bool(quality) and mode != "distance_only", float(decay_px) if decay_px > 0 else 0.0


def _read_weights(quality: np.ndarray, gap: Optional[np.ndarray], *, quality_term: bool,
                  decay_px: float, interior_px: float = 0.0,
                  min_weight: float = 0.05) -> np.ndarray:
    """Each read's weight in the weighted majority (item 988).

    The weight is a quality term times a distance term. The quality term is
    ``min(1, quality) + 0.05``, the weight of the OPS barcode decode's
    quality vote, or 1. The distance term is 1 up to ``interior_px`` from
    the nucleus and then ``exp(-(g - interior_px) / decay_px)``, at least
    ``min_weight``, or 1 without a decay length.

    :param quality: the reads' qualities.
    :param gap: the reads' nucleus distances (:func:`_read_nucleus_gaps`);
        only read with a decay length.
    :param quality_term: use the quality term.
    :param decay_px: the decay length in pixels; 0 is no distance term.
    :param interior_px: the distance with full weight.
    :param min_weight: the smallest distance term.
    :returns: one float weight per read.
    """
    quality = np.asarray(quality, float)
    q = (np.minimum(1.0, np.maximum(quality, 0.0)) + 0.05 if quality_term
         else np.ones(len(quality)))
    if decay_px > 0 and gap is not None:
        g = np.maximum(np.asarray(gap, float) - float(interior_px), 0.0)
        return q * np.maximum(np.exp(-g / float(decay_px)), float(min_weight))
    return q


def _barcode_groups(cell: np.ndarray, barcode: np.ndarray,
                    neighbours: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """The (cell, barcode) groups of matched reads, and the neighbour-bleed flags (item 988).

    Bleed flags use :func:`spacr.ops_sbs.neighbour_bleed_flags`.

    :param cell: one integer cell code per read.
    :param barcode: one barcode per read.
    :param neighbours: ``(P, 2)`` ``(cell, neighbour)`` codes of touching
        cells, or None for no neighbour flags.
    :returns: ``group`` (each read's group), ``cell`` and ``barcode`` (codes)
        and ``n`` (reads) per group, sorted by cell, ``starts`` and ``sizes``
        of each cell's groups, ``barcodes`` (the barcode of each code), and
        ``bleed``: True for a group whose barcode has strictly fewer reads
        than the cell's top barcode and is a top barcode, by reads with
        ties kept, of a touching cell.
    """
    names, code = np.unique(np.asarray(barcode).astype(str), return_inverse=True)
    width = max(len(names), 1)
    pair = np.asarray(cell, np.int64) * width + code.astype(np.int64)
    keys, group = np.unique(pair, return_inverse=True)
    g_cell, g_barcode = keys // width, keys % width
    n = np.bincount(group, minlength=len(keys))
    starts = np.flatnonzero(np.r_[True, g_cell[1:] != g_cell[:-1]]) if len(keys) \
        else np.zeros(0, np.int64)
    sizes = np.diff(np.r_[starts, len(keys)])
    from .ops_sbs import neighbour_bleed_flags

    bleed = neighbour_bleed_flags(g_cell, g_barcode, n, neighbours)
    return {"group": group, "cell": g_cell, "barcode": g_barcode, "n": n,
            "starts": starts, "sizes": sizes, "barcodes": names, "bleed": bleed}


def _weighted_decision(weights: np.ndarray, groups: Mapping[str, np.ndarray],
                       share: float) -> Tuple[np.ndarray, np.ndarray]:
    """Which cells the weighted majority calls, and each cell's top group (item 988).

    :param weights: the summed weight of each group of :func:`_barcode_groups`.
    :param groups: from :func:`_barcode_groups`.
    :param share: ``ops_prefix_weighted_min_share``.
    :returns: ``(called, top)`` per cell, in the groups' cell order: a cell
        is called when one group holds the most weight alone, the weight is
        above 0, and the group holds at least ``share`` of it; ``top`` is
        the index of the first group with the most weight.
    """
    starts, sizes = groups["starts"], groups["sizes"]
    if not len(starts):
        return np.zeros(0, bool), np.zeros(0, np.int64)
    top = np.maximum.reduceat(weights, starts)
    total = np.add.reduceat(weights, starts)
    is_top = weights == np.repeat(top, sizes)
    ties = np.add.reduceat(is_top.astype(np.int64), starts)
    with np.errstate(invalid="ignore", divide="ignore"):
        called = (ties == 1) & (total > 0) & (top / total >= float(share))
    position = np.where(is_top, np.arange(len(weights)), len(weights))
    return called, np.minimum.reduceat(position, starts)


def _discounted(weights: np.ndarray, groups: Mapping[str, np.ndarray],
                discount: float) -> np.ndarray:
    """The group weights after the neighbour-bleed discount (item 988).

    :param weights: the summed weight of each group.
    :param groups: from :func:`_barcode_groups`.
    :param discount: ``ops_read_neighbour_discount``; 1 changes nothing.
    :returns: the weights, a flagged group's multiplied by ``discount``.
    """
    if float(discount) == 1.0:
        return weights
    return np.where(groups["bleed"], weights * float(discount), weights)


def _weighted_counts(reads: pd.DataFrame, *, neighbours: Optional[np.ndarray],
                     mode: str, decay: Sequence[float], discount: Sequence[float],
                     quality: Sequence[float], share: float, interior_px: float,
                     min_weight: float, opportunity_profiles=None):
    """Real and decoy cells the weighted majority calls at every weight setting (item 988).

    Each setting is one array vote of the shared core (:func:`_vote_counts`,
    item 1127) over the same grouped reads.

    :param reads: one site's rows with ``cell``, ``status``, ``prefix``,
        ``gene``, ``quality`` and, for a decay length above 0, ``nuc_gap_px``.
    :param neighbours: the site's touching cells (:func:`_touching_cells`).
    :param mode: ``ops_prefix_distance_weight``.
    :param decay: the decay lengths; 0 is no distance term.
    :param discount: the neighbour discounts.
    :param quality: the quality-term switches, 1 on and 0 off.
    :param share: ``ops_prefix_weighted_min_share``.
    :param interior_px: ``ops_prefix_distance_interior_px``.
    :param min_weight: ``ops_prefix_distance_min_weight``.
    :param opportunity_profiles: optional shared guide profiles for opportunity totals.
    :returns: ``(decay, discount, quality, 2)`` int64 real and decoy calls,
        or a dict of counts and opportunity grids when profiles are supplied.
    """
    from .ops_sbs import group_matched_reads

    out = np.zeros((len(decay), len(discount), len(quality), 2), np.int64)
    opportunities = {f'opp{d}_{name}': np.zeros(out.shape[:-1], np.int64)
                     for name in (opportunity_profiles or {}) if name != 'guides'
                     for d in (1, 2, 3)}
    matched = reads[(reads["cell"] > 0) & reads["status"].isin(("exact", "corrected"))]
    if matched.empty:
        return {'counts': out, 'opportunities': opportunities} if opportunity_profiles else out
    use_bleed = any(float(b) != 1.0 for b in discount)
    touching: Optional[Dict[int, set]] = None
    if use_bleed and neighbours is not None and len(neighbours):
        touching = {}
        for cell, other in np.asarray(neighbours, np.int64).reshape(-1, 2).tolist():
            touching.setdefault(cell, set()).add(other)
    cells = matched["cell"].to_numpy(np.int64)
    distance = _read_column(matched, "distance", int, False)
    grouped = group_matched_reads(cells, matched["prefix"].to_numpy(), distance)
    gap = matched["nuc_gap_px"].to_numpy(float) if "nuc_gap_px" in matched.columns else None
    for a, length in enumerate(decay):
        for c, q_on in enumerate(quality):
            term, used = _weight_terms(mode, bool(q_on), float(length))
            for b, value in enumerate(discount):
                rule = _vote_rule("weighted_majority", distance_weight=mode,
                                  decay_px=used if used > 0 else 0.0, interior_px=interior_px,
                                  min_weight=min_weight, weighted_quality=term,
                                  neighbour_discount=float(value), weighted_min_share=share)
                if gap is None and rule["vote"]["distance_weight"] != "off":
                    rule["vote"]["distance_weight"] = "off"
                values = _vote_counts(matched, rule, opportunity_profiles=opportunity_profiles,
                                      groups=grouped, gaps=gap, neighbours=touching)
                counts = values['counts'] if opportunity_profiles else values
                out[a, b, c] = counts[:2]
                if opportunity_profiles:
                    for key, number in values['opportunities'].items():
                        opportunities[key][a, b, c] = number
    return {'counts': out, 'opportunities': opportunities} if opportunity_profiles else out


def _guide_multiplicity(reads: pd.DataFrame, neighbours: Optional[np.ndarray],
                        min_reads: int, keys: Sequence[str]) -> Tuple[Dict[str, int], pd.DataFrame]:
    """One site's guide multiplicity counts and its multi-guide cells (item 988).

    Only library guides count as guides; decoy barcodes are counted apart.
    The counts follow two rules: every matched read, and only guides with at
    least ``min_reads`` reads. A cell with two or more guides and one clear
    top guide by reads is a bleed candidate. Its runner-up guide is
    neighbour bleed when it is a top guide of a touching cell.

    :param reads: the site's rows with ``keys``, ``status``, ``prefix``,
        ``guide``, ``gene``, ``level`` and ``quality``.
    :param neighbours: the site's touching cells (:func:`_touching_cells`),
        or None.
    :param min_reads: ``ops_multi_guide_min_reads``.
    :param keys: the columns naming a cell, ``cell`` last.
    :returns: ``(counts, multi)``. ``counts`` holds ``all_<k>`` and
        ``min_<k>`` cells with k guides (k = 1, 2, 3 and ``ge4``),
        ``all_decoy`` and ``min_decoy`` cells with a decoy barcode,
        ``bleed_tested`` and ``bleed_neighbour``. ``multi`` has one row per
        cell with two or more guides of ``min_reads`` reads, none of them
        neighbour bleed: ``keys``, ``n_guides``, ``guides``, ``genes``,
        ``reads`` and ``median_quality``, the last four joined by ``|`` in
        read order.
    """
    keys = list(keys)
    counts: Dict[str, int] = {f"{rule}_{k}": 0 for rule in ("all", "min")
                              for k in ("1", "2", "3", "ge4", "decoy")}
    counts.update({"bleed_tested": 0, "bleed_neighbour": 0})
    columns = keys + ["n_guides", "guides", "genes", "reads", "median_quality"]
    matched = reads[(reads["cell"] > 0) & reads["status"].isin(("exact", "corrected"))]
    if matched.empty:
        return counts, pd.DataFrame(columns=columns)
    is_decoy = matched["gene"].isin((DECOY_GENE, NEARMISS_GENE)).to_numpy(bool)
    for rule, floor in (("all", 1), ("min", int(min_reads))):
        per = matched.groupby(["cell", "prefix"], sort=True).size()
        per = per[per >= floor]
        dec = set(matched.loc[is_decoy, "prefix"])
        flags = np.array([p in dec for p in per.index.get_level_values(1)], bool)
        guides = pd.Series(~flags, index=per.index).groupby(level=0).sum()
        decoys = pd.Series(flags, index=per.index).groupby(level=0).any()
        for k, name in ((1, "1"), (2, "2"), (3, "3")):
            counts[f"{rule}_{name}"] = int((guides == k).sum())
        counts[f"{rule}_ge4"] = int((guides >= 4).sum())
        counts[f"{rule}_decoy"] = int(decoys.sum())
    library = matched[~is_decoy]
    if library.empty:
        return counts, pd.DataFrame(columns=columns)
    groups = _barcode_groups(library["cell"].to_numpy(np.int64), library["prefix"].to_numpy(),
                             neighbours)
    n, starts, sizes = groups["n"], groups["starts"], groups["sizes"]
    order = np.lexsort((-n, groups["cell"]))
    ranked_n = n[order]
    ranks = np.arange(len(n)) - np.repeat(starts, sizes)
    second_rows = np.flatnonzero(ranks == 1)
    if len(second_rows):
        lead = ranked_n[second_rows - 1]
        clear = lead > ranked_n[second_rows]
        runner = order[second_rows[clear]]
        counts["bleed_tested"] = int(clear.sum())
        counts["bleed_neighbour"] = int(groups["bleed"][runner].sum())
    strong = n >= int(min_reads)
    per_cell = np.add.reduceat(strong.astype(np.int64), starts)
    any_bleed = np.logical_or.reduceat(groups["bleed"] & strong, starts)
    multi_cells = groups["cell"][starts][(per_cell >= 2) & ~any_bleed]
    if not len(multi_cells):
        return counts, pd.DataFrame(columns=columns)
    rows = []
    chosen = library[library["cell"].isin(multi_cells)]
    for cell_key, group in chosen.groupby(keys, sort=True):
        tally = group.groupby("prefix", sort=False).agg(
            guide=("guide", "first"), gene=("gene", "first"), n=("prefix", "size"),
            q=("quality", "median"))
        tally = tally[tally["n"] >= int(min_reads)]
        named = cell_key if isinstance(cell_key, tuple) else (cell_key,)
        rows.append({**dict(zip(keys, named)), "n_guides": int(len(tally)),
                     "guides": "|".join(map(str, tally["guide"])),
                     "genes": "|".join(map(str, tally["gene"])),
                     "reads": "|".join(str(int(v)) for v in tally["n"]),
                     "median_quality": "|".join(f"{float(v):.4f}" for v in tally["q"])})
    return counts, pd.DataFrame(rows, columns=columns)


#: The cell-table columns the weighted majority adds (item 988).
_WEIGHTED_COLUMNS = ("weight_top", "weight_total", "d_weight_top", "g_median_top",
                     "bleed_discounted")


def _neighbour_codes(cells: pd.DataFrame, keys: Sequence[str],
                     neighbours: Optional[pd.DataFrame]) -> Optional[np.ndarray]:
    """The touching cells as pairs of cell codes (item 988).

    :param cells: one row per cell code, with ``keys`` and ``code``.
    :param keys: the columns naming a cell, ``cell`` among them.
    :param neighbours: rows with ``keys`` and ``neighbour``, or None.
    :returns: ``(P, 2)`` code pairs; a cell without a code has no matched
        read and is left out. None without ``neighbours``.
    """
    if neighbours is None:
        return None
    keys = list(keys)
    left = neighbours.merge(cells, on=keys, how="inner")
    other = cells.rename(columns={"cell": "neighbour", "code": "neighbour_code"})
    both = left.merge(other, on=[k if k != "cell" else "neighbour" for k in keys],
                      how="inner")
    return np.stack([both["code"].to_numpy(np.int64),
                     both["neighbour_code"].to_numpy(np.int64)], 1)


def _read_column(reads: pd.DataFrame, name: str, kind, as_list: bool = True):
    """One column of a read table for the shared vote; zeros when the table has none.

    :param reads: the matched reads.
    :param name: the column.
    :param kind: ``int`` or ``float``.
    :param as_list: a list, else an array.
    :returns: the values.
    """
    values = (reads[name].to_numpy(kind) if name in reads.columns
              else np.zeros(len(reads), kind))
    return values.tolist() if as_list else values


def _vote_rule(method: str, *, minority_min_reads: int = 0, sort: Optional[str] = None,
               distance_weight: str = "off", decay_px: float = 8.0, interior_px: float = 0.0,
               min_weight: float = 0.05, weighted_quality: bool = True,
               neighbour_discount: float = 1.0, weighted_min_share: float = 0.6,
               bleed_in_recipe: bool = False) -> Dict[str, Any]:
    """The vote part of the rule a spacer-prefix decode runs under (item 1108).

    The one mapping of a quality method and its options onto
    :func:`spacr.ops_decode.vote_field`'s rule, shared by :func:`prefix_rule`
    (a run) and :func:`prefix_cell_calls` (a read table). ``recipe_simple``
    calls a cell only when one barcode remains, which is a top share of 1;
    ``spacr`` calls a unique top, share 0; ``weighted_majority`` calls the
    top of the summed weights when it holds ``weighted_min_share`` of them.

    :param method: ``ops_prefix_quality_method``.
    :param minority_min_reads: ``ops_prefix_minority_min_reads``.
    :param sort: ``ops_call_sort``: None, ``'count'``, ``'quality'`` or ``'peak'``.
    :param distance_weight: ``ops_prefix_distance_weight``.
    :param decay_px: ``ops_prefix_distance_decay_px``.
    :param interior_px: ``ops_prefix_distance_interior_px``.
    :param min_weight: ``ops_prefix_distance_min_weight``.
    :param weighted_quality: ``ops_prefix_weighted_quality``.
    :param neighbour_discount: ``ops_read_neighbour_discount``.
    :param weighted_min_share: ``ops_prefix_weighted_min_share``.
    :param bleed_in_recipe: ``ops_prefix_bleed_in_recipe``.
    :returns: ``min_fraction``, ``single_read_quality``, ``quality_weighted``,
        ``weight_floor``, ``min_top_share``, ``rank_by`` and ``vote``.
    """
    weighted = method == "weighted_majority"
    mode = distance_weight if weighted else "off"
    quality_term = bool(weighted and weighted_quality and mode != "distance_only")
    if mode != "off" and not float(decay_px) > 0:
        mode = "off"
    recipe_bleed = bool(bleed_in_recipe and method == "recipe_simple"
                        and float(neighbour_discount) < 1.0)
    return {
        "min_fraction": 0.0, "single_read_quality": 0.0, "weight_floor": 0.05,
        "quality_weighted": quality_term,
        "min_top_share": (float(weighted_min_share) if weighted
                          else 1.0 if method == "recipe_simple" else 0.0),
        "rank_by": {None: "votes", "count": "votes", "quality": "quality",
                    "peak": "strength"}[sort],
        "vote": {"minority_min_reads": 0 if weighted else int(minority_min_reads or 0),
                 "distance_weight": mode, "decay_px": float(decay_px),
                 "interior_px": float(interior_px), "min_weight": float(min_weight),
                 "neighbour_discount": (float(neighbour_discount)
                                        if weighted or recipe_bleed else 1.0),
                 "drop_neighbour_bleed": recipe_bleed}}


def prefix_cell_calls(reads: pd.DataFrame, *, min_reads: int = 2,
                      keys: Sequence[str] = ("plate", "well", "site", "cell"),
                      method: str = "spacr", minority_min_reads: int = 0,
                      distance_weight: str = "off", decay_px: float = 8.0,
                      interior_px: float = 0.0, min_weight: float = 0.05,
                      weighted_quality: bool = True, neighbour_discount: float = 1.0,
                      weighted_min_share: float = 0.6,
                      neighbours: Optional[pd.DataFrame] = None,
                      bleed_in_recipe: bool = False) -> pd.DataFrame:
    """Each cell's barcode, its read counts and its quality class.

    :param reads: one row per read with ``keys``, ``status``, ``key``,
        ``distance``, ``prefix``, ``guide``, ``gene`` and ``level``
        (:func:`match_prefix_reads` joined to the read positions); rows
        whose ``cell`` is 0 are not in a cell.
    :param min_reads: exact reads a ``perfect`` cell needs
        (``ops_quality_min_reads``) under ``'spacr'``.
    :param keys: the columns naming a cell.
    :param method: ``ops_prefix_quality_method``: ``'spacr'``
        (:func:`classify_cell`, classes :data:`QUALITY_CLASSES`) or
        ``'recipe_simple'`` (:func:`recipe_simple_quality` on the exact and
        corrected reads, each scored one minus its distance over the key
        length; classes :data:`RECIPE_SIMPLE_CLASSES`).
    :param minority_min_reads: ``ops_prefix_minority_min_reads`` (item 967,
        alpha). From 2 up, a barcode with fewer reads than this is left out
        of the cell's call when another barcode in the cell has strictly
        more reads; tied barcodes still block the call. This rescues cells
        that a single stray read of a second barcode makes ``bad`` under
        ``'recipe_simple'``; under ``'spacr'`` it changes no call and can
        only turn ``great`` into ``perfect``. 0 (the default) and 1 change
        nothing.
    :param distance_weight: ``ops_prefix_distance_weight`` (item 988,
        alpha), read only by ``'weighted_majority'``: ``'off'``,
        ``'decay'`` or ``'distance_only'`` (:data:`READ_WEIGHT_MODES`).
        The distance term needs a ``nuc_gap_px`` column, each read's
        distance in pixels to the nucleus of its cell.
    :param decay_px: the decay length in pixels
        (``ops_prefix_distance_decay_px``).
    :param interior_px: the distance with full weight
        (``ops_prefix_distance_interior_px``).
    :param min_weight: the smallest distance term
        (``ops_prefix_distance_min_weight``).
    :param weighted_quality: ``ops_prefix_weighted_quality``. True weights
        each read by ``min(1, quality) + 0.05``, and False weights it 1.
    :param neighbour_discount: ``ops_read_neighbour_discount``. A barcode
        with strictly fewer reads than the cell's top barcode has its weight
        multiplied by this when it is a top barcode of a touching cell. 1
        is off.
    :param weighted_min_share: ``ops_prefix_weighted_min_share``. The share
        of the cell's read weight the top barcode needs.
    :param neighbours: the touching cells, needed for a discount below 1.
        The table has the ``keys`` columns, naming a cell, and
        ``neighbour``, the label of a cell it touches in the same site.
    :param bleed_in_recipe: opt-in item-1013 recipe filter. Under
        ``recipe_simple`` and ``neighbour_discount`` below 1, leave out
        every read of a flagged minority barcode through the existing
        minority-read filter. False retains the previous calls.
    :returns: one row per cell with any read: ``keys``, ``reads``,
        ``matched`` (exact or corrected), ``exact``, ``corrected``,
        ``ambiguous``, ``collision``, ``out_of_library``, ``barcodes``
        (distinct callable barcodes), ``prefix``, ``guide``, ``gene`` and
        ``level`` of the top barcode (empty unless ``perfect`` or ``great``),
        ``top_reads``, ``top_exact``, ``top_share`` (of matched reads),
        ``second_reads``, ``has_exact_read`` and ``quality``. With
        ``minority_min_reads`` 2 or more, ``barcodes``, ``second_reads`` and
        the class count only the reads the rule keeps, and two columns are
        added: ``minority_ignored`` (reads left out) and
        ``minority_rescued`` (True when the cell is called only because of
        the rule). Under ``'weighted_majority'`` (:data:`WEIGHTED_CLASSES`)
        the top barcode is the one with the most weight, and five columns
        are added. ``weight_top`` and ``weight_total`` are the summed read
        weights of the top barcode and of the cell. ``d_weight_top`` is the
        summed distance term of the top barcode's reads, and
        ``g_median_top`` their median nucleus distance (NaN without one).
        ``bleed_discounted`` counts the barcodes the neighbour discount
        weighed down.
    :raises ValueError: for an unknown method or read-weight mode, for the
        minority-read rule combined with ``'weighted_majority'``, or for a
        discount below 1 without ``neighbours``.
    """
    return _prefix_cell_calls(reads, min_reads=min_reads, keys=keys, method=method,
                              minority_min_reads=minority_min_reads,
                              distance_weight=distance_weight, decay_px=decay_px,
                              interior_px=interior_px, min_weight=min_weight,
                              weighted_quality=weighted_quality,
                              neighbour_discount=neighbour_discount,
                              weighted_min_share=weighted_min_share, neighbours=neighbours,
                              bleed_in_recipe=bleed_in_recipe)


def _prefix_cell_calls(reads: pd.DataFrame, *, min_reads: int = 2,
                       keys: Sequence[str] = ("plate", "well", "site", "cell"),
                       method: str = "spacr", sort: Optional[str] = None,
                       minority_min_reads: int = 0, distance_weight: str = "off",
                       decay_px: float = 8.0, interior_px: float = 0.0,
                       min_weight: float = 0.05, weighted_quality: bool = True,
                       neighbour_discount: float = 1.0, weighted_min_share: float = 0.6,
                       neighbours: Optional[pd.DataFrame] = None,
                       bleed_in_recipe: bool = False) -> pd.DataFrame:
    """:func:`prefix_cell_calls` with item 961's ``ops_call_sort``.

    :param reads: as for :func:`prefix_cell_calls`.
    :param min_reads: as for :func:`prefix_cell_calls`.
    :param keys: as for :func:`prefix_cell_calls`.
    :param method: as for :func:`prefix_cell_calls`.
    :param sort: None keeps :func:`prefix_cell_calls`' rule. ``'count'``,
        ``'quality'`` or ``'peak'`` rank a cell's barcodes by reads, by mean
        read quality or by the brightest read's spot strength (the reads need
        a ``peak`` column), with ``'spacr'`` only: one barcode with
        ``min_reads`` exact reads is ``perfect``, a tie on the key is
        ``ambiguous``, any other unique top is ``great``.
    :param minority_min_reads: as for :func:`prefix_cell_calls` (item 967);
        a sort ranks the reads the rule keeps.
    :param distance_weight: as for :func:`prefix_cell_calls` (item 988).
    :param decay_px: as for :func:`prefix_cell_calls` (item 988).
    :param interior_px: as for :func:`prefix_cell_calls` (item 988).
    :param min_weight: as for :func:`prefix_cell_calls` (item 988).
    :param weighted_quality: as for :func:`prefix_cell_calls` (item 988).
    :param neighbour_discount: as for :func:`prefix_cell_calls` (item 988).
    :param weighted_min_share: as for :func:`prefix_cell_calls` (item 988).
    :param neighbours: as for :func:`prefix_cell_calls` (item 988).
    :param bleed_in_recipe: as for :func:`prefix_cell_calls` (item 1013).
    :returns: :func:`prefix_cell_calls`' table.
    :raises ValueError: for an unknown method or sort, a sort with
        ``'recipe_simple'`` or ``'weighted_majority'``, ``'peak'`` without a
        ``peak`` column, or as :func:`prefix_cell_calls` raises.
    """
    if method not in QUALITY_METHODS:
        raise ValueError(f"ops_prefix_quality_method must be one of {list(QUALITY_METHODS)}; "
                         f"got {method!r}")
    if sort is not None:
        if sort not in _CALL_SORTS:
            raise ValueError(f"ops_call_sort must be one of {list(_CALL_SORTS)}; got {sort!r}")
        if method != "spacr":
            raise ValueError("ops_call_sort ranks barcodes under ops_prefix_quality_method "
                             "'spacr'; 'recipe_simple' keeps the recipe's own ranking")
        if sort == "peak" and "peak" not in reads.columns:
            raise ValueError("ops_call_sort 'peak' needs each read's spot strength (a "
                             "'peak' column)")
    recipe_bleed = bool(bleed_in_recipe and method == "recipe_simple"
                        and float(neighbour_discount) < 1.0)
    minority = int(minority_min_reads or 0) > 1 or recipe_bleed
    weighted = method == "weighted_majority"
    if weighted and minority:
        from .qt.i18n import tr

        raise ValueError(tr("ops_prefix_minority_min_reads and ops_prefix_quality_method "
                            "'weighted_majority' are alternatives; set "
                            "ops_prefix_minority_min_reads to 0 (its default is 3) "
                            "or choose another quality method"))
    if distance_weight not in READ_WEIGHT_MODES:
        raise ValueError(f"ops_prefix_distance_weight must be one of {list(READ_WEIGHT_MODES)}; "
                         f"got {distance_weight!r}")
    columns = list(keys) + ["reads", "matched", "exact", "corrected", "ambiguous",
                            "collision", "out_of_library", "barcodes", "prefix", "guide",
                            "gene", "level", "top_reads", "top_exact", "top_share",
                            "second_reads", "has_exact_read", "quality"]
    if minority:
        columns += ["minority_ignored", "minority_rescued"]
    if weighted:
        columns += list(_WEIGHTED_COLUMNS)
    frame = reads[reads["cell"] > 0] if "cell" in reads.columns else reads.iloc[0:0]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    keys = list(keys)
    rule = _vote_rule(method, minority_min_reads=minority_min_reads, sort=sort,
                      distance_weight=distance_weight, decay_px=decay_px,
                      interior_px=interior_px, min_weight=min_weight,
                      weighted_quality=weighted_quality, neighbour_discount=neighbour_discount,
                      weighted_min_share=weighted_min_share, bleed_in_recipe=bleed_in_recipe)
    length = float(decay_px) if distance_weight != "off" else 0.0
    if weighted and length > 0 and "nuc_gap_px" not in frame.columns:
        raise ValueError("ops_prefix_distance_weight needs each read's nucleus distance "
                         "(nuc_gap_px); set ops_prefix_nuclei_masks")
    discount = float(neighbour_discount)
    if weighted and discount != 1.0 and neighbours is None:
        raise ValueError("ops_read_neighbour_discount below 1 needs the touching cells")
    if recipe_bleed and neighbours is None:
        raise ValueError("ops_prefix_bleed_in_recipe needs touching-cell information")
    codes = frame.groupby(keys, sort=True).ngroup().to_numpy(np.int64)
    is_matched = frame["status"].isin(("exact", "corrected")).to_numpy(bool)
    matched = frame[is_matched]
    mcode = codes[is_matched]
    nearby = None
    if (weighted and discount != 1.0) or recipe_bleed:
        table = frame[keys].assign(code=codes).drop_duplicates("code").sort_values("code")
        pairs = _neighbour_codes(table, keys, neighbours)
        nearby = {}
        for one, other in pairs.tolist():
            nearby.setdefault(one, set()).add(other)
    gaps = (matched["nuc_gap_px"].to_numpy(float)
            if weighted and "nuc_gap_px" in matched.columns else None)
    from .ops_decode import vote_field

    called_hits, _short, tally = vote_field(
        mcode.tolist(), matched["prefix"].tolist(), _read_column(matched, "distance", int),
        _read_column(matched, "quality", float, as_list=False), rule, gaps=gaps,
        strength=(matched["peak"].to_numpy() if sort == "peak" else None),
        neighbours=nearby, evidence={})
    first_row = (matched.assign(_code=mcode).drop_duplicates(["_code", "prefix"])
                 .set_index(["_code", "prefix"])[["guide", "gene", "level"]])
    recipe: Dict[tuple, str] = {}
    recipe_all: Dict[tuple, str] = {}
    if method == "recipe_simple":
        scored = matched.assign(score=1.0 - matched["distance"].astype(float)
                                / matched["key"].str.len().astype(float))
        left = [(owner, name) for owner, names in tally["dropped"].items() for name in names]
        gone = (pd.MultiIndex.from_arrays([mcode, scored["prefix"].to_numpy()]).isin(left)
                if left else np.zeros(len(scored), bool))
        sets = [(recipe, scored[~gone] if minority else scored)]
        if minority:
            sets.append((recipe_all, scored))
        for target, rows in sets:
            classes = recipe_simple_quality(rows, cell_cols=list(keys), barcode_col="prefix",
                                            gene_col="gene", score_col="score")
            target.update(zip(map(tuple, classes[list(keys)].to_numpy().tolist()),
                              classes["quality"]))
    all_counts: Dict[int, Dict[str, List[int]]] = {}
    if minority and method == "spacr":
        for owner, names in tally["dropped"].items():
            all_counts[owner] = {g: [tally["exact"][owner].get(g, 0),
                                     tally["corrected"][owner].get(g, 0)]
                                 for g in list(tally["votes"][owner]) + sorted(names)}
    out = []
    for index, (cell_key, group) in enumerate(frame.groupby(keys, sort=True)):
        status = group["status"].value_counts()
        named = tuple(cell_key) if isinstance(cell_key, tuple) else (cell_key,)
        votes = tally["votes"].get(index)
        counts = ({g: [int(tally["exact"][index].get(g, 0)), int(tally["corrected"][index].get(g, 0))]
                   for g in votes} if votes else {})
        n_matched = int(tally["matched"].get(index, 0))
        called = index in called_hits
        decision = None
        if weighted and votes:
            heaviest = max(votes.values())
            decision = min(g for g, v in votes.items() if v == heaviest)
        if method == "recipe_simple":
            quality = recipe.get(named, "none")
            before = recipe_all.get(named, "none") if minority else quality
        elif weighted:
            quality = ("none" if not votes else
                       ("perfect" if len(counts) == 1 else "great") if called else "ambiguous")
            before = quality
        else:
            quality = classify_cell({k: tuple(v) for k, v in counts.items()}, min_reads)
            if sort is not None:
                single = len(counts) == 1 and next(iter(counts.values()))[0] >= int(min_reads)
                quality = ("none" if not counts else "ambiguous" if not called
                           else "perfect" if single else "great")
            before = (classify_cell({k: tuple(v) for k, v in all_counts.get(index, counts).items()},
                                    min_reads) if minority else quality)
        if called != (quality in ("perfect", "great")):
            raise RuntimeError(f"item 1108: the shared vote and the class '{quality}' disagree "
                               f"on cell {named}: called={called}")
        if sort in ("quality", "peak") and votes:
            ranked = [(g, counts[g]) for g in tally["ranked"][index]]
        else:
            ranked = sorted(counts.items(), key=lambda kv: (-(kv[1][0] + kv[1][1]), kv[0]))
            if decision is not None:
                ranked = ([(decision, counts[decision])]
                          + [kv for kv in ranked if kv[0] != decision])
        top = ranked[0] if ranked else None
        call = (first_row.loc[(index, top[0])]
                if top is not None and quality in ("perfect", "great") else None)
        top_reads = int(sum(top[1])) if top else 0
        extra = ({"minority_ignored": int(n_matched - sum(sum(v) for v in counts.values())),
                  "minority_rescued": bool(quality in ("perfect", "great")
                                           and before not in ("perfect", "great"))}
                 if minority else {})
        if weighted:
            extra = _weighted_row(tally, index, votes, decision)
        out.append({
            **dict(zip(keys, cell_key if isinstance(cell_key, tuple) else (cell_key,))),
            "reads": int(len(group)), "matched": n_matched,
            **{name: int(status.get(name, 0)) for name in READ_STATUSES},
            "barcodes": len(counts),
            "prefix": top[0] if call is not None else None,
            "guide": call["guide"] if call is not None else None,
            "gene": call["gene"] if call is not None else None,
            "level": call["level"] if call is not None else None,
            "top_reads": top_reads, "top_exact": int(top[1][0]) if top else 0,
            "top_share": float(top_reads / n_matched) if n_matched else 0.0,
            "second_reads": int(sum(ranked[1][1])) if len(ranked) > 1 else 0,
            "has_exact_read": bool(status.get("exact", 0) > 0),
            "quality": quality, **extra})
    return pd.DataFrame(out, columns=columns)


def _weighted_row(tally: Mapping[str, Any], index: int, votes: Optional[Mapping[str, float]],
                  top: Optional[str]) -> Dict[str, Any]:
    """The weighted-majority columns of one cell, from the shared vote's tallies (item 988).

    :param tally: the tallies of :func:`spacr.ops_decode.vote_field`.
    :param index: the cell's object id in the vote.
    :param votes: the cell's summed read weight per barcode, or None.
    :param top: the barcode with the most weight, the first by name among equals.
    :returns: the columns of :data:`_WEIGHTED_COLUMNS`; NaN, and 0 for
        ``bleed_discounted``, for a cell without a matched read.
    """
    if not votes:
        return {name: (0 if name == "bleed_discounted" else float("nan"))
                for name in _WEIGHTED_COLUMNS}
    total = 0.0
    for name in sorted(votes):
        total += votes[name]
    reads = tally["exact"][index].get(top, 0) + tally["corrected"][index].get(top, 0)
    distance = tally["distance_votes"].get(index, {}).get(top)
    gaps = tally["gaps"].get(index, {}).get(top)
    return {"weight_top": float(votes[top]), "weight_total": float(total),
            "d_weight_top": float(distance if distance is not None else reads),
            "g_median_top": float(pd.Series(gaps, dtype=float).median()) if gaps else float("nan"),
            "bleed_discounted": int(len(tally["flagged"].get(index, ())))}


def compensate_prefix(values: np.ndarray, mode: str = "none") -> np.ndarray:
    """Undo dye crosstalk per cycle, pooled over cycles, or not at all.

    The unmixing is brieflow's median transform (:mod:`spacr.ops_sbs`): each
    channel's axis is the median of the spots it wins, after each channel is
    divided by its median; ``'per_cycle'`` fits one 4 x 4 matrix per cycle,
    ``'global'`` one over every cycle's spots.

    :param values: ``(reads, cycles, channels)`` intensities; a cycle with
        a NaN is left as it is.
    :param mode: ``'none'``, ``'per_cycle'`` or ``'global'``.
    :returns: float32 values, same shape.
    :raises ValueError: for an unknown mode.
    """
    from .ops_sbs import _argmax_median_unmix

    if mode not in _CROSSTALK:
        raise ValueError(f"ops_prefix_crosstalk must be one of {list(_CROSSTALK)}; got {mode!r}")
    data = np.asarray(values, dtype=np.float32).copy()
    if mode == "none" or data.size == 0:
        return data
    n_channels = data.shape[-1]
    if mode == "global":
        flat = data.reshape(-1, n_channels)
        rows = np.isfinite(flat).all(axis=1)
        if rows.sum() >= n_channels:
            flat[rows] = _argmax_median_unmix(flat[rows])
        return flat.reshape(data.shape)
    for cycle in range(data.shape[1]):
        plane = data[:, cycle, :]
        rows = np.isfinite(plane).all(axis=1)
        if rows.sum() >= n_channels:
            plane[rows] = _argmax_median_unmix(plane[rows])
        data[:, cycle, :] = plane
    return data


def detect_spots(stack: np.ndarray, *, threshold: float, margin: int = 5,
                 sigma: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Find reads in a ``(cycles, Y, X, bases)`` stack as the tile decode does.

    Each plane is Laplacian-of-Gaussian filtered (sigma 1, negative part
    clipped); the read score is the per-channel standard deviation across
    cycles averaged over channels (:func:`spacr.ops_sbs.estimate_read_locations`,
    one channel at a time to bound memory); local maxima at least 2 px apart
    whose score rises more than ``threshold`` above its 5 x 5 minimum are
    kept, ``margin`` px from the border.

    :param stack: ``(cycles, Y, X, bases)`` intensities.
    :param threshold: the score rise a read needs (``ops_read_threshold``).
    :param margin: border, in pixels, where reads are not taken.
    :param sigma: the LoG width.
    :returns: ``(peaks, values)``: ``(N, 2)`` int64 ``(y, x)``, strongest
        first, and ``(N, cycles, bases)`` float32 filtered intensities (the
        3 x 3 maximum at each peak).
    """
    peaks, _strength, values = _spot_candidates(stack, floor=threshold, margin=margin,
                                                sigma=sigma)
    return peaks, values


def _spot_image_kernel(image, smooth, second, out):
    """-LoG of a plane, clipped at 0, in one pass over its rows (item 1224).

    The sums of :func:`scipy.ndimage.gaussian_laplace`: the same symmetric
    kernels added in the same order in float64, float32 between the two axes,
    borders mirrored. Compile with :func:`spacr.measure._compiled`.

    :param image: ``(Y, X)`` float32.
    :param smooth: the Gaussian's weights from its centre outwards, float64.
    :param second: the weights of its second derivative, likewise.
    :param out: ``(Y, X)`` float32, filled in.
    """
    height, width = image.shape
    reach = smooth.size - 1
    bent = np.empty(width, np.float64)
    flat = np.empty(width, np.float64)
    bent_line = np.empty(width + 2 * reach, np.float64)
    flat_line = np.empty(width + 2 * reach, np.float64)
    bent_mid, flat_mid = bent_line[reach:reach + width], flat_line[reach:reach + width]
    for y in range(height):
        row = image[y]
        for x in range(width):
            bent[x] = np.float64(row[x]) * second[0]
            flat[x] = np.float64(row[x]) * smooth[0]
        for j in range(reach, 0, -1):
            up = (y - j) % (2 * height)
            down = (y + j) % (2 * height)
            above = image[up if up < height else 2 * height - 1 - up]
            below = image[down if down < height else 2 * height - 1 - down]
            bend, weight = second[j], smooth[j]
            for x in range(width):
                pair = np.float64(above[x]) + np.float64(below[x])
                bent[x] += pair * bend
                flat[x] += pair * weight
        for x in range(width):
            bent_mid[x] = np.float32(bent[x])
            flat_mid[x] = np.float32(flat[x])
        for j in range(1, reach + 1):
            left = (-j) % (2 * width)
            right = (width - 1 + j) % (2 * width)
            left = left if left < width else 2 * width - 1 - left
            right = right if right < width else 2 * width - 1 - right
            bent_line[reach - j] = bent_line[reach + left]
            flat_line[reach - j] = flat_line[reach + left]
            bent_line[reach + width - 1 + j] = bent_line[reach + right]
            flat_line[reach + width - 1 + j] = flat_line[reach + right]
        for x in range(width):
            bent[x] = bent_mid[x] * smooth[0]
            flat[x] = flat_mid[x] * second[0]
        for j in range(reach, 0, -1):
            weight, bend = smooth[j], second[j]
            bent_left, bent_right = bent_line[reach - j:], bent_line[reach + j:]
            flat_left, flat_right = flat_line[reach - j:], flat_line[reach + j:]
            for x in range(width):
                bent[x] += (bent_left[x] + bent_right[x]) * weight
                flat[x] += (flat_left[x] + flat_right[x]) * bend
        line = out[y]
        for x in range(width):
            value = -(np.float32(bent[x]) + np.float32(flat[x]))
            line[x] = value if value > 0 else np.float32(0)


def _spot_planes(stack: np.ndarray, sigma: float) -> np.ndarray:
    """Every plane's reads without its background: -LoG(``sigma``), clipped at 0.

    :param stack: ``(cycles, Y, X, bases)`` intensities.
    :param sigma: the LoG width.
    :returns: ``(cycles, bases, Y, X)`` float32. Without numba the planes go
        through :func:`scipy.ndimage.gaussian_laplace`, which gives the same
        values and takes several times as long.
    """
    from scipy import ndimage

    from .measure import _compiled

    n_cycles, height, width, n_bases = stack.shape
    out = np.empty((n_cycles, n_bases, height, width), np.float32)
    kernel = _compiled(_spot_image_kernel)
    reach = int(4.0 * float(sigma) + 0.5)
    impulse = np.zeros(4 * reach + 1)
    impulse[2 * reach] = 1.0
    smooth, second = (ndimage.gaussian_filter1d(impulse, sigma, order=order)[2 * reach:3 * reach + 1]
                      .copy() for order in (0, 2))
    for c in range(n_cycles):
        for k in range(n_bases):
            plane = stack[c, :, :, k].astype(np.float32)
            if kernel is _spot_image_kernel:
                out[c, k] = np.clip(-ndimage.gaussian_laplace(plane, sigma), 0, None)
            else:
                kernel(plane, smooth, second, out[c, k])
    return out


#: The rows of a field filtered at once by :func:`_spot_candidates` (item 1224).
_SPOT_BAND_ROWS = 256


def _spot_candidates(stack: np.ndarray, *, floor: float, margin: int = 5,
                     sigma: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The spots :func:`detect_spots` keeps at a threshold of ``floor``, with their strength.

    The field is filtered, scored and read :data:`_SPOT_BAND_ROWS` rows at a
    time, each band with the rows beyond it that its filters reach, so every
    value is the one the whole field gives. A site of 12 cycles and 5500 x 5500
    pixels then needs 0.3 GB for its filtered planes, not 5.8 GB (item 1224).

    :param stack: ``(cycles, Y, X, bases)`` intensities.
    :param floor: the lowest read threshold; spots at or below it are dropped.
    :param margin: border, in pixels, where reads are not taken.
    :param sigma: the LoG width.
    :returns: ``(peaks, strength, values)``, strongest first; any read
        threshold at or above ``floor`` keeps the spots whose strength is
        above it, exactly as :func:`detect_spots` at that threshold.
    """
    from scipy import ndimage

    from .ops_sbs import (_SPOT_PEAK_DISTANCE, _border_box, _in_box, _local_maxima, _read_reach,
                          estimate_read_locations, extract_bases)

    n_cycles, height, width, n_bases = stack.shape
    window = _SPOT_PEAK_DISTANCE
    reach = _read_reach(sigma)
    region = _border_box(margin, height, width)
    found = []
    for top in range(0, height, _SPOT_BAND_ROWS):
        bottom = min(top + _SPOT_BAND_ROWS, height)
        first, last = max(0, top - reach), min(height, bottom + reach)
        filtered = _spot_planes(stack[:, first:last], sigma)
        inner = slice(max(0, top - window) - first, min(height, bottom + window) - first)
        score = np.zeros((inner.stop - inner.start, width), np.float32)
        for k in range(n_bases):
            score += estimate_read_locations(filtered[:, k:k + 1, inner])
        score /= np.float32(n_bases)
        ys, xs, heights = _local_maxima(score, window, gpu=False)
        own = (ys + inner.start + first >= top) & (ys + inner.start + first < bottom)
        ys, xs, heights = ys[own], xs[own], heights[own]
        strength = (score - ndimage.minimum_filter(score, size=2 * window + 1))[ys, xs]
        peaks = np.column_stack([ys + inner.start + first, xs]).astype(np.int64)
        keep = (strength > float(floor)) & _in_box(peaks[:, 0], peaks[:, 1], region)
        found.append((heights, keep, peaks[keep], strength[keep], extract_bases(
            filtered, np.column_stack([ys + inner.start, xs])[keep], window=1)))
    if not found:
        return (np.empty((0, 2), np.int64), np.zeros(0, np.float32),
                np.zeros((0, n_cycles, n_bases), np.float32))
    heights, keep, peaks, strength, values = (np.concatenate(part) for part in zip(*found))
    order = np.argsort(heights)[::-1]
    order = (np.cumsum(keep) - 1)[order[keep[order]]]
    return peaks[order], strength[order], values[order]


def decode_prefix_site(stack: np.ndarray, library: PrefixLibrary, *,
                       bases: Sequence[str] = ("G", "T", "A", "C"),
                       labels: Optional[np.ndarray] = None,
                       threshold: float = 315.0, crosstalk: str = "none",
                       metric: str = "hamming", max_distance: int = 1,
                       control: Optional[PrefixLibrary] = None) -> pd.DataFrame:
    """Read, call and match one site's sequencing spots.

    :param stack: ``(cycles, Y, X, bases)`` from cycle 1, as
        :func:`spacr.cpg_cropped.load_cpg_site` returns it.
    :param library: the whitelist.
    :param bases: the base letter of each plane, in order.
    :param labels: a ``(Y, X)`` cell label image; each read takes the label
        under it (0 outside every cell). None leaves ``cell`` at 0.
    :param threshold: the read score rise (:func:`detect_spots`).
    :param crosstalk: :func:`compensate_prefix` mode.
    :param metric: :func:`match_prefix_reads` metric.
    :param max_distance: :func:`match_prefix_reads` limit.
    :param control: a shuffled whitelist (:func:`shuffled_library`); adds
        ``control_status``.
    :returns: one row per read: ``y``, ``x``, ``cell``, ``quality`` (the
        smallest per-cycle margin), then :func:`match_prefix_reads`'s
        columns, and ``control_status`` when a control is given.
    :raises ValueError: when ``labels`` is not the stack's grid.
    """
    return _decode_site(stack, library, bases=bases, labels=labels, threshold=threshold,
                        crosstalk=crosstalk, metric=metric, max_distance=max_distance,
                        control=control)


def _prefix_called(values: np.ndarray, *, bases: Sequence[str], crosstalk: str,
                   read_mode: str = "log"):
    """Call one site's reads as the spacer-prefix decode calls them.

    :param values: ``(N, cycles, bases)`` read intensities.
    :param bases: the base letter of each plane.
    :param crosstalk: :func:`compensate_prefix` mode, used in ``log`` mode.
    :param read_mode: ``log`` (unmixed as asked, then the brightest base
        after the per-cycle median normalisation) or ``raw`` (item 952: the
        brightest base as read, no unmixing or normalisation).
    :returns: ``(data, calls, margin, quality)``: the intensities called
        from, one string per read, the ``(N, cycles)`` margins and each
        read's worst cycle margin. This is what
        :func:`spacr.ops_decode._call` returns for a rule with
        ``prefix_calls`` (item 1108).
    """
    from .ops_sbs import _raw_called_bases, called_bases

    if read_mode == "raw":
        data, calls, margin = _raw_called_bases(values, bases)
    else:
        values = compensate_prefix(values, crosstalk)
        data, calls, margin = called_bases(values, bases=tuple(bases), compensate=False,
                                           normalise=True, gpu=False)
    if len(calls):
        worst = np.where(np.isnan(margin), np.inf, margin).min(axis=1)
        quality = np.where(np.isfinite(worst), worst, 0.0).astype(np.float32)
    else:
        quality = np.zeros(0, np.float32)
    return data, calls, margin, quality


def _prefix_calls(values: np.ndarray, *, bases: Sequence[str], crosstalk: str,
                  read_mode: str = "log", margins: bool = False):
    """Call one site's reads as the spacer-prefix decode calls them.

    :param values: ``(N, cycles, bases)`` read intensities.
    :param bases: the base letter of each plane.
    :param crosstalk: :func:`compensate_prefix` mode, used in ``log`` mode.
    :param read_mode: ``log`` or ``raw`` (:func:`_prefix_called`).
    :param margins: also return the per-cycle margins (item 961's
        per-segment quality).
    :returns: ``(calls, quality)``: one string per read and its worst
        cycle's margin; with ``margins`` also the ``(N, cycles)`` margins.
    """
    _data, calls, margin, quality = _prefix_called(values, bases=bases, crosstalk=crosstalk,
                                                   read_mode=read_mode)
    if margins:
        return calls, quality, np.asarray(margin, np.float32).reshape(len(calls), -1)
    return calls, quality


def _raw_candidates(stack: np.ndarray, candidates):
    """Spot candidates with their raw reads in place of the -LoG reads (item 952).

    :param stack: ``(cycles, Y, X, bases)`` intensities.
    :param candidates: ``(peaks, strength, values, ...)``, as
        :func:`_spot_candidates` returns them, with anything after the
        values kept.
    :returns: the same tuple with ``values`` from
        :func:`spacr.ops_sbs._read_values` in ``raw`` mode at the same peaks.
    """
    from .ops_sbs import _read_values

    peaks = candidates[0]
    raw = _read_values(np.moveaxis(np.asarray(stack), -1, 1), None, peaks, "raw")
    return (candidates[0], candidates[1], raw) + tuple(candidates[3:])


def prefix_field_evidence(peaks: np.ndarray, strength: np.ndarray, values: np.ndarray,
                          labels: Optional[np.ndarray], *, cycles: Sequence[int],
                          positions: Sequence[int], values_raw: Optional[np.ndarray] = None,
                          weight_gap: Optional[np.ndarray] = None,
                          bases: Optional[Sequence[str]] = None) -> Dict[str, np.ndarray]:
    """One site's spots as field evidence, in the decode field-cache layout (item 1108).

    The spacer-prefix counterpart of :func:`spacr.ops_decode.field_evidence`
    under ``ops_read_assignment`` 'cell_mask': a spot lies in the phenotype
    cell (moved onto the sequencing frame) under it, with gap -1 inside and
    no runner-up, or in none (gap 1e30), and every labelled cell is owned.
    Both the live decode and a replay from the stored cache read their reads
    from it (:func:`spacr.ops_decode.field_reads`).

    :param peaks: ``(N, 2)`` spot positions ``(y, x)``.
    :param strength: ``(N,)`` each spot's strength.
    :param values: ``(N, cycles, bases)`` the filtered read intensities.
    :param labels: the cell label image of the sequencing frame, or None.
    :param cycles: the cycle number of each plane of ``values``.
    :param positions: the cycles the whitelist key reads (``key_positions``).
    :param values_raw: the raw read intensities, when the read mode is raw.
    :param weight_gap: each spot's nucleus distance, for the weighted majority.
    :param bases: the base letter of each plane, kept so a replay calls the same letters.
    :returns: ``peaks``, ``strength``, ``values``, ``gap``, ``id0``, ``id1``,
        ``owned0``, ``owned_ids``, ``owned_areas``, ``cycles``,
        ``read_assignment`` 'cell_mask', ``key_positions`` and, when given,
        ``values_raw``, ``weight_gap`` and ``cell_labels``.
    """
    from .point_ownership import OUTSIDE_EVERY_CELL, cell_ids

    peaks = np.asarray(peaks).reshape(-1, 2)
    if labels is not None and len(peaks):
        gap, ids = cell_ids(peaks, np.asarray(labels))
    else:
        gap = np.full((len(peaks), 2), np.inf)
        gap[:, 0] = OUTSIDE_EVERY_CELL
        ids = np.full((len(peaks), 2), -1, np.int64)
    if labels is not None:
        counts = np.bincount(np.asarray(labels, np.int64).ravel())
        owned = np.flatnonzero(counts[1:] > 0) + 1 if len(counts) > 1 else np.zeros(0, np.int64)
        areas = counts[owned].astype(float) if len(owned) else np.zeros(0)
    else:
        owned, areas = np.zeros(0, np.int64), np.zeros(0)
    out: Dict[str, np.ndarray] = {
        "peaks": peaks, "strength": np.asarray(strength), "values": np.asarray(values),
        "gap": gap.astype(np.float32), "id0": ids[:, 0], "id1": ids[:, 1],
        "owned0": ids[:, 0] >= 0, "owned_ids": owned.astype(np.int64), "owned_areas": areas,
        "cycles": np.asarray(list(cycles)), "read_assignment": np.asarray("cell_mask"),
        "key_positions": np.asarray(list(positions), np.int64)}
    if values_raw is not None:
        out["values_raw"] = np.asarray(values_raw)
    if weight_gap is not None:
        out["weight_gap"] = np.asarray(weight_gap)
    if bases is not None:
        out["bases"] = np.asarray(list(bases))
    if labels is not None:
        from .image_store import _compact_labels

        out["cell_labels"] = _compact_labels(np.asarray(labels))
    return out


def prefix_reads_table(evidence: Mapping[str, np.ndarray], rule: Mapping[str, Any],
                       library: PrefixLibrary, *, metric: str = "hamming",
                       control: Optional[PrefixLibrary] = None,
                       peak: bool = False) -> pd.DataFrame:
    """The reads of one site: :func:`spacr.ops_decode.field_reads`, matched to the whitelist (item 1108).

    :param evidence: from :func:`prefix_field_evidence`, or a stored field cache.
    :param rule: from :func:`prefix_rule` (or the minimal rule of
        :func:`_decode_site`): the read threshold, the quality floor and the
        base calling.
    :param library: the whitelist, decoys included.
    :param metric: :func:`match_prefix_reads` metric.
    :param control: a shuffled whitelist; adds ``control_status``.
    :param peak: add a ``peak`` column, each read's spot strength.
    :returns: one row per read, the columns :func:`decode_prefix_site` returns.
    """
    from .ops_decode import field_reads

    reads = field_reads(evidence, rule, [], None, threshold=rule["threshold"],
                        footprint=rule["footprint"], max_distance=rule["max_distance"],
                        min_fraction=0.0, single_read_quality=0.0, crosstalk="none")
    chosen = np.flatnonzero(reads["selected"])
    peaks = np.asarray(evidence["peaks"]).reshape(-1, 2)[chosen]
    first = np.asarray(reads["first"])
    frame = pd.DataFrame({"y": peaks[:, 0].astype(np.int64) if len(peaks)
                          else np.zeros(0, np.int64),
                          "x": peaks[:, 1].astype(np.int64) if len(peaks)
                          else np.zeros(0, np.int64),
                          "cell": np.where(first > 0, first, 0).astype(np.int64),
                          "quality": reads["quality"]})
    if peak:
        frame["peak"] = np.asarray(evidence["strength"], np.float32)[chosen]
    calls = list(reads["codes"])
    matched = match_prefix_reads(calls, library, metric=metric, max_distance=rule["max_distance"])
    frame = pd.concat([frame, matched], axis=1)
    if control is not None:
        frame["control_status"] = match_prefix_reads(
            calls, control, metric=metric, max_distance=rule["max_distance"])["status"].to_numpy()
    return frame


def _site_rule(*, bases: Sequence[str], crosstalk: str, read_mode: str, threshold: float,
               max_distance: int, quality_floor: float = 0.0) -> Dict[str, Any]:
    """The minimal rule :func:`_decode_site` reads a site's spots under.

    :param bases: the base letter of each plane.
    :param crosstalk: :func:`compensate_prefix` mode.
    :param read_mode: ``log`` or ``raw``.
    :param threshold: the read threshold.
    :param max_distance: the mismatch limit.
    :param quality_floor: reads below this quality leave the site.
    :returns: the rule.
    """
    return {"read_assignment": "cell_mask", "tie": 1.0, "territory": False, "runner_up": False,
            "pixels": False, "footprint": 0.0, "threshold": float(threshold),
            "max_distance": int(max_distance), "read_quality_floor": float(quality_floor),
            "prefix_calls": {"bases": tuple(bases), "crosstalk": crosstalk,
                             "read_mode": read_mode},
            "values_key": "values_raw" if read_mode == "raw" else "values"}


def _decode_site(stack: np.ndarray, library: PrefixLibrary, *, bases: Sequence[str],
                 labels: Optional[np.ndarray], threshold: float, crosstalk: str,
                 metric: str, max_distance: int, control: Optional[PrefixLibrary],
                 read_mode: str = "log", peak: bool = False, quality_floor: float = 0.0,
                 cache: Optional[Mapping[str, Any]] = None,
                 spots: Optional[Dict[str, np.ndarray]] = None) -> pd.DataFrame:
    """:func:`decode_prefix_site` with the read mode of item 952 and the shared field stage.

    The site's spots become field evidence (:func:`prefix_field_evidence`);
    its reads are what :func:`spacr.ops_decode.field_reads` takes from it and
    :func:`prefix_reads_table` matches (item 1108).

    :param stack: as for :func:`decode_prefix_site`.
    :param library: the whitelist.
    :param bases: the base letter of each plane.
    :param labels: the cell labels, or None.
    :param threshold: the read score rise.
    :param crosstalk: :func:`compensate_prefix` mode.
    :param metric: :func:`match_prefix_reads` metric.
    :param max_distance: :func:`match_prefix_reads` limit.
    :param control: a shuffled whitelist, or None.
    :param read_mode: ``log`` or ``raw`` (:func:`_prefix_calls`).
    :param peak: add a ``peak`` column, each read's spot strength (item
        961's peak-prioritised calling).
    :param quality_floor: reads below this quality are left out
        (``ops_prefix_min_read_quality``).
    :param cache: ``folder`` (the well's ``decode_cache``), ``site`` and
        ``floor`` (the weakest spot strength stored): the evidence is written
        to the field cache with :func:`spacr.ops_field_cache.save_field_arrays`
        and spots down to ``floor`` are kept.
    :param spots: a mapping that receives the ``values`` of the spots above
        ``threshold``, for the cycle check (item 1268).
    :returns: :func:`decode_prefix_site`'s rows.
    :raises ValueError: when ``labels`` is not the stack's grid.
    """
    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape != stack.shape[1:3]:
            raise ValueError(f"the cell labels are {labels.shape}, the sequencing "
                             f"stack {stack.shape[1:3]}")
    floor = threshold if cache is None else min(float(threshold), float(cache["floor"]))
    peaks, strength, values = _spot_candidates(stack, floor=floor)
    if spots is not None:
        spots["values"] = values[strength > float(threshold)]
    raw = _raw_candidates(stack, (peaks, strength, values))[2] if read_mode == "raw" else None
    evidence = prefix_field_evidence(peaks, strength, values, labels,
                                     cycles=range(1, stack.shape[0] + 1),
                                     positions=library.positions, values_raw=raw, bases=bases)
    if cache is not None:
        from .ops_field_cache import save_field_arrays

        save_field_arrays(str(cache["folder"]), int(cache["site"]), evidence)
    rule = _site_rule(bases=bases, crosstalk=crosstalk, read_mode=read_mode,
                      threshold=threshold, max_distance=max_distance,
                      quality_floor=quality_floor)
    return prefix_reads_table(evidence, rule, library, metric=metric, control=control, peak=peak)


def _prefix_library_of(chosen: Mapping[str, Any]):
    """The whitelist a prefix run matches against, its control and its decoys (item 1108).

    :param chosen: from :func:`prefix_settings`.
    :returns: ``(library, matching, control)``: the whitelist, the whitelist
        with its far decoys, and the shuffled control or None.
    """
    library = spacer_prefix_library(
        chosen["ops_library"], sequence_col=chosen["ops_library_sequence_col"],
        gene_col=chosen["ops_library_gene_col"], prefix_length=chosen["ops_prefix_length"],
        n_cycles=chosen["ops_sbs_cycles"], cycle_mask=chosen["ops_cycle_mask"],
        collision=chosen["ops_prefix_collision"])
    matching = _with_decoys(library, {**chosen, "ops_prefix_nearmiss_decoy_k": 0})
    control = (shuffled_library(library, chosen["ops_control_seed"])
               if chosen["ops_random_barcode_control"] else None)
    return library, matching, control


def decode_cached_prefix_well(cache_folder: str, settings: Mapping[str, Any], *,
                              sites: Optional[Sequence[int]] = None, workers: int = 1,
                              overrides: Optional[Mapping[str, Any]] = None,
                              plate: str = "", well_id: str = "W1") -> Dict[str, Any]:
    """Decode a spacer-prefix well again from its stored field caches, without images (item 1108).

    The prefix counterpart of :func:`spacr.ops_decode.decode_cached_well`: each
    site's evidence is read from ``<dst_root>/<well>/decode_cache``
    (``ops_store_field_cache``), its reads are what
    :func:`spacr.ops_decode.field_reads` takes from it under
    :func:`prefix_rule`, and the cells are called by the vote of the run
    (:func:`_site_row`). At the run's settings it reproduces the run's reads and
    cells; ``overrides`` changes settings (the quality floor, the top share
    through the method, the read threshold at or above the cache floor) as a
    revote does.

    :param cache_folder: the well's ``decode_cache`` folder.
    :param settings: the settings of the run.
    :param sites: only these sites; None replays every cache.
    :param workers: reserved; sites are replayed one at a time.
    :param overrides: settings replacing the run's.
    :param plate: the plate, written to the tables.
    :param well_id: the normalised well id, written to the tables.
    :returns: ``rule``, ``reads`` and ``cells`` (every site's tables, with
        ``plate``, ``well`` and ``site`` first), ``rows`` (one site-summary row
        per site) and ``sites``.
    :raises ValueError: for the weighted majority, the recipe bleed filter or
        the multi-guide table, which need nucleus distances or touching cells
        the cache does not hold, and for an ``auto`` read mode without an
        override.
    """
    from .ops_decode import _cache_paths
    from .ops_field_cache import load_field_cache

    resolved = {**dict(settings), **dict(overrides or {})}
    chosen = prefix_settings(resolved)
    method = chosen["ops_prefix_quality_method"]
    if (method == "weighted_majority" or chosen["ops_keep_multi_guide_cells"]
            or (chosen["ops_prefix_bleed_in_recipe"] and chosen["ops_read_neighbour_discount"] < 1.0
                and method == "recipe_simple")):
        raise ValueError("decode_cached_prefix_well replays the recipe_simple and spacr methods; "
                         "the weighted majority, the recipe bleed filter and the multi-guide "
                         "table need nucleus distances or touching cells the cache does not hold")
    mode = _prefix_read_mode(resolved, chosen)
    if mode == "auto":
        raise ValueError("decode_cached_prefix_well needs ops_read_mode 'log' or 'raw'")
    _, matching, control = _prefix_library_of(chosen)
    class_names = RECIPE_SIMPLE_CLASSES if method == "recipe_simple" else QUALITY_CLASSES
    rule = None
    reads_all, cells_all, rows, done = [], [], [], []
    for path in _cache_paths(cache_folder, sites):
        site = int(os.path.basename(path)[4:8])
        with load_field_cache(path) as stored:
            evidence = {key: stored[key] for key in stored.files}
        bases = tuple(str(b) for b in evidence["bases"]) if "bases" in evidence else (
            "G", "T", "A", "C")
        rule = prefix_rule(resolved, bases=bases, read_mode=mode)
        reads = prefix_reads_table(evidence, rule, matching, metric=chosen["ops_prefix_metric"],
                                   control=control, peak=False)
        reads.insert(0, "site", site)
        reads.insert(0, "well", well_id)
        reads.insert(0, "plate", plate)
        row, cells = _site_row(
            reads, plate=plate, well_id=well_id, site=site, chosen=chosen, method=method,
            class_names=class_names, labelled="cell_labels" in evidence,
            n_labelled=int(len(evidence["owned_ids"])) if "cell_labels" in evidence else None,
            decoy_k=_counted_k(matching, chosen),
            nearmiss_k=_counted_k(matching, chosen, nearmiss=True),
            scale=chosen["ops_fdr_scale"], shuffled=None)
        reads_all.append(reads)
        cells_all.append(cells)
        rows.append(row)
        done.append(site)
    return {"rule": rule,
            "reads": pd.concat(reads_all, ignore_index=True) if reads_all else pd.DataFrame(),
            "cells": pd.concat(cells_all, ignore_index=True) if cells_all else pd.DataFrame(),
            "rows": pd.DataFrame(rows), "sites": done}


#: The grid ``ops_prefix_threshold_tuning='per_well_decoy'`` tries when
#: ``ops_prefix_tuning_grid`` is empty (item 942): read thresholds around the
#: item-920 value 80, read-quality floors spanning the deciles of the
#: PERISCOPE P1 reads, and 1-mismatch correction or exact matches only. Each
#: axis runs from the loosest to the strictest value.
PREFIX_TUNING_GRID: Dict[str, Tuple[float, ...]] = {
    "ops_read_threshold": (40.0, 60.0, 80.0, 100.0, 130.0, 160.0),
    "ops_prefix_min_read_quality": (0.0, 0.05, 0.1, 0.15, 0.25),
    "ops_prefix_max_distance": (1.0, 0.0),
}

#: The grid ``'per_well_decoy'`` tries under ``ops_prefix_quality_method``
#: ``'weighted_majority'`` when ``ops_prefix_tuning_grid`` is empty (item
#: 988, alpha). It adds read thresholds 20 and 30 below the item-942 grid
#: and tunes the decay length, the neighbour discount and the quality term
#: (:data:`WEIGHT_GRID_KEYS`) with the other axes. Each weight axis ends on
#: its off value (decay length 0, discount 1, quality term on), so a tie
#: keeps the weight off.
PREFIX_TUNING_GRID_WEIGHTED: Dict[str, Tuple[float, ...]] = {
    "ops_read_threshold": (20.0, 30.0) + PREFIX_TUNING_GRID["ops_read_threshold"],
    "ops_prefix_min_read_quality": PREFIX_TUNING_GRID["ops_prefix_min_read_quality"],
    "ops_prefix_max_distance": PREFIX_TUNING_GRID["ops_prefix_max_distance"],
    "ops_prefix_distance_decay_px": (4.0, 8.0, 16.0, 32.0, 0.0),
    "ops_read_neighbour_discount": (0.0, 0.25, 0.5, 1.0),
    "ops_prefix_weighted_quality": (0.0, 1.0),
}

#: The read-quality floor a small well's tuning keeps (item 982 small-well
#: guard): with fewer sites than ``ops_prefix_tuning_min_sites`` the per-well
#: tuning does not choose the floor, because on one or two tuning sites it
#: picked the strictest floor (0.25) where 0.1 genotyped 64.3 % instead of
#: 39.7 % of Funk plate A cells at the same decoy FDR (item 960 proof).
SMALL_WELL_FLOOR = 0.1

#: The spacer-prefix threshold modes, the first being the default.
PREFIX_TUNING_MODES = ("none", "per_well_decoy")


def _tuning_axes(chosen: Mapping[str, Any]) -> List[Tuple[str, List[float]]]:
    """The tuning grid's axes, loosest value first.

    :param chosen: from :func:`prefix_settings`.
    :returns: ``(setting, values)`` for the read threshold, the read-quality
        floor and the mismatches, and under ``'weighted_majority'`` then the
        weight axes (:func:`_weight_axes`); a key the grid leaves out keeps
        its entered value.
    :raises ValueError: for a grid that is not a mapping of those keys to
        lists of numbers of 0 or more.
    """
    grid = chosen["ops_prefix_tuning_grid"]
    if isinstance(grid, str) and grid.strip():
        try:
            grid = json.loads(grid)
        except ValueError:
            raise ValueError("ops_prefix_tuning_grid must be a mapping such as "
                             '{"ops_read_threshold": [60, 80]}; got '
                             f"{grid!r}") from None
    weighted = chosen.get("ops_prefix_quality_method") == "weighted_majority"
    allowed = PREFIX_TUNING_GRID_WEIGHTED if weighted else PREFIX_TUNING_GRID
    if grid is None or grid == "" or grid == {}:
        grid = allowed
    if not isinstance(grid, Mapping) or set(grid) - set(allowed):
        raise ValueError(f"ops_prefix_tuning_grid takes the keys "
                         f"{sorted(allowed)}; got {grid!r}")
    axes = []
    for key in PREFIX_TUNING_GRID:
        values = grid.get(key, [chosen[key]])
        try:
            values = sorted({float(v) for v in values})
        except (TypeError, ValueError):
            raise ValueError(f"ops_prefix_tuning_grid {key} must be a list of "
                             f"numbers; got {values!r}") from None
        if not values or values[0] < 0:
            raise ValueError(f"ops_prefix_tuning_grid {key} needs values of 0 "
                             f"or more; got {values!r}")
        if key == "ops_prefix_max_distance":
            values = values[::-1]
        axes.append((key, values))
    if weighted:
        axes += _weight_axes(chosen, grid)
    return axes


def _weight_axes(chosen: Mapping[str, Any], grid: Mapping[str, Any]
                 ) -> List[Tuple[str, List[float]]]:
    """The weighted majority's tuning axes (item 988), each ending on its off value.

    :param chosen: from :func:`prefix_settings`.
    :param grid: the tuning grid in use.
    :returns: ``(key, values)`` for the keys of :data:`WEIGHT_GRID_KEYS`. A
        key the grid leaves out keeps its entered value: the decay length
        when ``ops_prefix_distance_weight`` is on, else 0. A tuned decay
        length or discount always holds its off value too, so the tuner
        can keep the weight off.
    :raises ValueError: for a value out of range.
    """
    entered = {"ops_prefix_distance_decay_px": (chosen["ops_prefix_distance_decay_px"]
                                                if chosen["ops_prefix_distance_weight"] != "off"
                                                else 0.0),
               "ops_read_neighbour_discount": chosen["ops_read_neighbour_discount"],
               "ops_prefix_weighted_quality": float(bool(chosen["ops_prefix_weighted_quality"]))}
    off = {"ops_prefix_distance_decay_px": 0.0, "ops_read_neighbour_discount": 1.0,
           "ops_prefix_weighted_quality": 1.0}
    axes = []
    for key in WEIGHT_GRID_KEYS:
        if key in grid:
            try:
                values = {float(v) for v in grid[key]}
            except (TypeError, ValueError):
                raise ValueError(f"ops_prefix_tuning_grid {key} must be a list of "
                                 f"numbers; got {grid[key]!r}") from None
            if key != "ops_prefix_weighted_quality":
                values.add(off[key])
        else:
            values = {float(entered[key])}
        if min(values) < 0 or (key != "ops_prefix_distance_decay_px" and max(values) > 1):
            raise ValueError(f"ops_prefix_tuning_grid {key} is out of range; got "
                             f"{sorted(values)}")
        ordered = sorted(values - {off[key]}) + ([off[key]] if off[key] in values else [])
        axes.append((key, ordered))
    return axes


def _matched_rows(calls: Sequence[str], library: PrefixLibrary, memo: Dict[str, tuple], *,
                  metric: str, max_distance: int) -> pd.DataFrame:
    """:func:`match_prefix_reads` of the calls, each distinct read matched once per run.

    :param calls: the called reads.
    :param library: the whitelist (with decoys).
    :param memo: ``read -> row`` of the reads matched so far, filled in.
    :param metric: the match metric.
    :param max_distance: the largest distance corrected.
    :returns: the same rows :func:`match_prefix_reads` returns.
    """
    new = sorted({str(c) for c in calls} - set(memo))
    if new:
        matched = match_prefix_reads(new, library, metric=metric, max_distance=max_distance)
        for row in matched.itertuples(index=False):
            memo[row.read] = tuple(row)
    columns = ["read", "key", "prefix", "distance", "status", "guide", "gene", "level"]
    return pd.DataFrame([memo[str(c)] for c in calls], columns=columns)


def _site_tuning_reads(candidates, library: PrefixLibrary, memo: Dict[str, tuple], *,
                       bases: Sequence[str], threshold: float, crosstalk: str, metric: str,
                       max_distance: int, read_mode: str = "log",
                       extra: Optional[Mapping[str, np.ndarray]] = None,
                       peak: bool = False) -> pd.DataFrame:
    """One site's reads at one read threshold, from its spot candidates.

    The reads above the threshold are compensated, called and matched as
    :func:`decode_prefix_site` does at that threshold.

    :param candidates: ``(peaks, strength, values, cell)``: a site's
        :func:`_spot_candidates` and the cell label under each spot.
    :param library: the whitelist (with decoys).
    :param memo: the run's match memo (:func:`_matched_rows`).
    :param bases: the base letter of each plane.
    :param threshold: the read threshold.
    :param crosstalk: :func:`compensate_prefix` mode.
    :param metric: the match metric.
    :param max_distance: the largest distance matched (the grid's loosest).
    :param read_mode: ``log`` or ``raw`` (:func:`_prefix_calls`); the
        candidates' values must be that mode's reads.
    :param extra: columns with one value per candidate (item 988: the
        nucleus distance), kept for the reads above the threshold; None adds
        none.
    :param peak: add a ``peak`` column, each read's spot strength (item 961).
    :returns: :func:`decode_prefix_site`'s rows, without the control.
    """
    peaks, strength, values, cell = candidates
    keep = strength > float(threshold)
    peaks, cell = peaks[keep], cell[keep]
    kept_strength = np.asarray(strength)[keep]
    calls, quality = _prefix_calls(values[keep], bases=bases, crosstalk=crosstalk,
                                   read_mode=read_mode)
    frame = pd.DataFrame({"y": peaks[:, 0] if len(peaks) else np.zeros(0, np.int64),
                          "x": peaks[:, 1] if len(peaks) else np.zeros(0, np.int64),
                          "cell": cell, "quality": quality})
    for name, column in (extra or {}).items():
        frame[name] = np.asarray(column)[keep]
    if peak:
        frame["peak"] = kept_strength.astype(np.float32)
    matched = _matched_rows(list(calls), library, memo, metric=metric,
                            max_distance=max_distance)
    return pd.concat([frame, matched], axis=1)


def _at_setting(reads: pd.DataFrame, min_quality: float, max_distance: int) -> pd.DataFrame:
    """A site's reads under one read-quality floor and mismatch limit.

    :param reads: rows matched at the grid's loosest mismatch limit.
    :param min_quality: reads below this quality are dropped (0 keeps all).
    :param max_distance: a read matched further than this becomes
        ``out_of_library``, as matching at this limit would leave it.
    :returns: the rows kept, statuses restated.
    """
    if min_quality > 0:
        reads = reads[reads["quality"] >= min_quality]
    far = (reads["distance"] > int(max_distance)) | (reads["distance"] < 0)
    if far.any():
        reads = reads.copy()
        reads.loc[far, ["prefix", "guide", "gene", "level"]] = None
        reads.loc[far, "status"] = "out_of_library"
        reads.loc[far, "distance"] = -1
    return reads


def _called_counts(reads: pd.DataFrame, method: str, nearmiss: bool = False,
                   minority_min_reads: int = 0, *, opportunity_profiles=None):
    """Real and decoy cells called from one site's reads, as :func:`prefix_cell_calls` calls them.

    :param reads: rows with ``cell``, ``status``, ``prefix`` and ``gene``.
    :param method: ``'spacr'`` (a unique top barcode) or ``'recipe_simple'``
        (one barcode only); the perfect and great classes of each.
    :param nearmiss: also return the near-miss decoy calls (item 949).
    :param minority_min_reads: ``ops_prefix_minority_min_reads`` (item 967):
        the minority barcodes the shared vote leaves out (:func:`spacr.ops_sbs.vote_matched_reads`) do not count.
    :param opportunity_profiles: optional shared profiles reduced from these same winners.
    :returns: with profiles a dict of counts and opportunity totals; otherwise
        ``(real, decoy)`` called cells, or ``(real, decoy, nearmiss)``;
        a near-miss decoy call is never a real call.
    """
    matched = reads[(reads["cell"] > 0) & reads["status"].isin(("exact", "corrected"))]
    return _vote_counts(matched, _vote_rule(method, minority_min_reads=minority_min_reads),
                        nearmiss=nearmiss, opportunity_profiles=opportunity_profiles)


def _vote_counts(matched: pd.DataFrame, rule: Mapping[str, Any], *, nearmiss: bool = False,
                 opportunity_profiles=None, calls: Optional[dict] = None,
                 groups: Optional[dict] = None, gaps: Optional[np.ndarray] = None,
                 neighbours: Optional[Mapping[int, Any]] = None):
    """Real, decoy and near-miss cells the shared vote calls from a site's matched reads.

    The vote is the array form of the one core vote (item 1127).

    :param matched: the exact and corrected reads inside cells.
    :param rule: a rule with the vote options (:func:`_vote_rule`).
    :param nearmiss: also count the near-miss decoy calls.
    :param opportunity_profiles: optional shared profiles reduced from the winners.
    :param calls: a dict the called cells are written to (cell -> barcode).
    :param groups: the matched reads grouped once
        (:func:`spacr.ops_sbs.group_matched_reads`), to vote them under many rules.
    :param gaps: each read's nucleus distance, for a distance weight.
    :param neighbours: cell -> touching cells, for the neighbour discount.
    :returns: as :func:`_called_counts`.
    """
    if matched.empty:
        counts = (0, 0, 0) if nearmiss else (0, 0)
        return {'counts': counts, 'opportunities': _prefix_opportunities([], [], opportunity_profiles)} \
            if opportunity_profiles else counts
    from .ops_decode import vote_field_guides

    called, prefixes = vote_field_guides(
        matched["cell"].to_numpy(np.int64), matched["prefix"].to_numpy(),
        _read_column(matched, "distance", int, False), _read_column(matched, "quality", float, False),
        rule, gaps=gaps, neighbours=neighbours, groups=groups)
    gene = dict(zip(matched["prefix"], matched["gene"]))
    if calls is not None:
        calls.update(zip(called.tolist(), prefixes.tolist()))
    labels = {name: gene.get(name) for name in set(prefixes.tolist())}
    decoy = np.array([labels[p] == DECOY_GENE for p in prefixes.tolist()], bool)
    near = np.array([labels[p] == NEARMISS_GENE for p in prefixes.tolist()], bool)
    selected = ~decoy & ~near
    real = int(selected.sum())
    if opportunity_profiles:
        counts = (real, int(decoy.sum()))
        if nearmiss:
            counts += (int(near.sum()),)
        return {'counts': counts,
                'opportunities': _prefix_opportunities(prefixes, selected, opportunity_profiles)}
    if nearmiss:
        return real, int(decoy.sum()), int(near.sum())
    return real, int(decoy.sum())


def _prefix_point_counts(evidence: Mapping[str, np.ndarray], rule: Mapping[str, Any],
                         matching: PrefixLibrary, *, metric: str = "hamming",
                         calls: Optional[dict] = None) -> Tuple[int, int, int]:
    """One stored site voted again under a rule: its real and decoy cells and its cells (item 1108).

    :param evidence: a stored field cache or :func:`prefix_field_evidence`.
    :param rule: from :func:`prefix_rule`, possibly with a changed quality
        floor or top share.
    :param matching: the whitelist with its decoys.
    :param metric: the match metric.
    :param calls: a dict the called cells are written to.
    :returns: ``(real, decoy, cells)`` where ``cells`` are the cells the site owns.
    """
    reads = prefix_reads_table(evidence, rule, matching, metric=metric)
    matched = reads[(reads["cell"] > 0) & reads["status"].isin(("exact", "corrected"))]
    real, decoy = _vote_counts(matched, rule, calls=calls)
    return real, decoy, int(len(evidence["owned_ids"]))


def _flag_decoy_cells(cells: pd.DataFrame, nearmiss: bool = False) -> pd.DataFrame:
    """Mark the cells called as a decoy; they keep their prefix but no genotype.

    :param cells: from :func:`prefix_cell_calls`.
    :param nearmiss: the run has near-miss decoys (item 949): a near-miss
        call is a decoy too, and a ``decoy_class`` column says ``'far'`` or
        ``'nearmiss'``.
    :returns: the cells with a ``decoy`` column; a decoy call's ``guide``,
        ``gene`` and ``level`` are emptied.
    """
    cells = cells.copy()
    decoy = (cells["gene"] == DECOY_GENE).to_numpy(bool) if len(cells) else np.zeros(0, bool)
    near = ((cells["gene"] == NEARMISS_GENE).to_numpy(bool) if nearmiss and len(cells)
            else np.zeros(len(cells), bool))
    cells["decoy"] = decoy | near
    if nearmiss:
        cells["decoy_class"] = pd.Series(
            np.where(decoy, "far", np.where(near, "nearmiss", None)),
            index=cells.index, dtype=object)
    decoy = decoy | near
    if decoy.any():
        for column in ("guide", "gene", "level"):
            if column in cells:
                cells[column] = cells[column].astype(object)
        cells.loc[decoy, ["guide", "gene", "level"]] = None
    return cells


def _labelled_cells(labels: Optional[np.ndarray], cells: pd.DataFrame) -> int:
    """The site's cells, the genotyped share's denominator.

    :param labels: the cell labels, or None.
    :param cells: the site's cell calls.
    :returns: the distinct labels above 0, or without labels the cells with
        a read.
    """
    if labels is None:
        return int(len(cells))
    values = np.unique(np.asarray(labels))
    return int((values > 0).sum())


def read_fractions(reads: pd.DataFrame) -> Dict[str, Any]:
    """The share of reads in each status, and the control's match rate.

    :param reads: rows of :func:`decode_prefix_site`.
    :returns: ``reads``, a count and ``frac_<status>`` per status,
        ``frac_matched`` (exact or corrected), and with a control
        ``control_matched`` and ``control_frac_matched``.
    """
    n = int(len(reads))
    out: Dict[str, Any] = {"reads": n}
    counts = reads["status"].value_counts() if n else {}
    for name in READ_STATUSES:
        value = int(counts.get(name, 0)) if n else 0
        out[name] = value
        out[f"frac_{name}"] = value / n if n else 0.0
    out["frac_matched"] = (out["exact"] + out["corrected"]) / n if n else 0.0
    if "control_status" in reads.columns:
        hit = int(reads["control_status"].isin(("exact", "corrected")).sum())
        out["control_matched"] = hit
        out["control_frac_matched"] = hit / n if n else 0.0
    return out


def _prefix_fdr_resolution(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """The one FDR scale of the prefix decode (item 1129, :func:`spacr.ops_decode.fdr_scale_resolution`).

    :param settings: the OPS settings.
    :returns: the scale and how it was derived, for decoy k ``ops_prefix_decoy_k``.
    """
    from .ops_decode import fdr_scale_resolution

    return fdr_scale_resolution(settings, "prefix", ops_setting(settings, "ops_prefix_decoy_k"))


def prefix_settings(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """The item-920 settings, checked and with defaults filled in.

    :param settings: the OPS settings: ``ops_library``,
        ``ops_library_sequence_col``, ``ops_library_gene_col``,
        ``ops_prefix_length``, ``ops_sbs_cycles``, ``ops_cycle_mask``,
        ``ops_prefix_collision``, ``ops_prefix_metric``,
        ``ops_prefix_max_distance``, ``ops_prefix_crosstalk``,
        ``ops_quality_min_reads``, ``ops_prefix_quality_method``,
        ``ops_random_barcode_control``, ``ops_control_seed``,
        ``ops_prefix_masks``, ``ops_read_threshold`` and the item-942 decoy
        and tuning settings (``ops_prefix_decoy_k``,
        ``ops_prefix_decoy_seed``, ``ops_fdr_scale``,
        ``ops_prefix_min_read_quality``, ``ops_prefix_threshold_tuning``,
        ``ops_prefix_fdr_target_pct``, ``ops_prefix_tuning_grid``) and the
        item-949 ``ops_prefix_nearmiss_decoy_k`` and
        ``ops_prefix_fdr_calibration``, the item-967
        ``ops_prefix_minority_min_reads``, the opt-in item-1013
        ``ops_prefix_bleed_in_recipe`` (default False), the item-982 small-well guard
        ``ops_prefix_tuning_min_sites``, and the item-988 weighted-majority
        settings: ``ops_prefix_distance_weight``,
        ``ops_prefix_distance_decay_px``, ``ops_prefix_distance_interior_px``,
        ``ops_prefix_distance_min_weight``, ``ops_prefix_weighted_quality``,
        ``ops_prefix_weighted_min_share``, ``ops_read_neighbour_discount``,
        ``ops_prefix_nuclei_masks``, ``ops_keep_multi_guide_cells`` and
        ``ops_multi_guide_min_reads``, and shared controls
        ``ops_never_barcode_k``, ``ops_never_barcode_seed`` and
        ``ops_never_barcode_sets``, and ``ops_never_error_model`` when it is
        not the default. Never calibration without decoys keeps
        the entered scale and reports the fallback.
    :returns: the normalised values under the same keys.
    :raises ValueError: without a library, for an unknown choice, for
        tuning or a shuffle calibration without decoys, for a negative
        decoy count, minority-read floor or small-well site count, or for a
        weight setting that is out of range or an explicit nondefault
        weight without a compatible method. The default discount can be
        unavailable on a valid path; the run records that outcome.
    """
    from .settings import decoy_seed

    from .ops_decode import (FDR_CALIBRATIONS, _decoy_rule, _never_error_model,
                             _never_settings)

    library = settings.get("ops_library")
    if not library:
        raise ValueError("ops_library_mode 'spacer_prefix' needs ops_library, the "
                         "library table (for example Barcodes.csv)")
    mask = settings.get("ops_cycle_mask") or []
    if isinstance(mask, str):
        mask = [int(p) for p in mask.replace(";", ",").split(",") if p.strip()]
    out = {
        "ops_library": str(library),
        "ops_library_sequence_col": str(ops_setting(settings, "ops_library_sequence_col")),
        "ops_library_gene_col": str(ops_setting(settings, "ops_library_gene_col")),
        "ops_prefix_length": int(ops_setting(settings, "ops_prefix_length")),
        "ops_sbs_cycles": int(ops_setting(settings, "ops_sbs_cycles")),
        "ops_cycle_mask": sorted({int(c) for c in mask}),
        "ops_prefix_collision": str(ops_setting(settings, "ops_prefix_collision")),
        "ops_prefix_metric": str(ops_setting(settings, "ops_prefix_metric")),
        "ops_prefix_max_distance": int(ops_setting(settings, "ops_prefix_max_distance")),
        "ops_prefix_crosstalk": str(ops_setting(settings, "ops_prefix_crosstalk")),
        "ops_quality_min_reads": int(ops_setting(settings, "ops_quality_min_reads")),
        "ops_prefix_quality_method": str(ops_setting(settings, "ops_prefix_quality_method")),
        "ops_random_barcode_control": bool(ops_setting(settings, "ops_random_barcode_control")),
        "ops_control_seed": int(ops_setting(settings, "ops_control_seed") or 0),
        "ops_prefix_masks": ops_setting(settings, "ops_prefix_masks") or None,
        "ops_prefix_masks_frame": str(ops_setting(settings, "ops_prefix_masks_frame")
                                      ).strip().lower(),
        "cpg_align_source": str(ops_setting(settings, "cpg_align_source")).strip().lower(),
        "cpg_align_table": ops_setting(settings, "cpg_align_table") or None,
        "ops_read_threshold": float(ops_setting(settings, "ops_read_threshold")),
        "ops_prefix_decoy_k": int(ops_setting(settings, "ops_prefix_decoy_k")),
        "ops_prefix_decoy_seed": decoy_seed(settings, prefix=True),
        "ops_fdr_scale": _prefix_fdr_resolution(settings)["scale"],
        "ops_fdr_scale_derivation": _prefix_fdr_resolution(settings),
        "ops_prefix_min_read_quality": float(ops_setting(settings, "ops_prefix_min_read_quality")
                                             or 0.0),
        "ops_prefix_threshold_tuning": str(settings.get("ops_prefix_threshold_tuning")
                                           or PREFIX_TUNING_MODES[0]),
        "ops_prefix_fdr_target_pct": float(ops_setting(settings, "ops_prefix_fdr_target_pct")),
        "ops_prefix_tuning_grid": ops_setting(settings, "ops_prefix_tuning_grid") or None,
        "ops_prefix_nearmiss_decoy_k": int(ops_setting(settings, "ops_prefix_nearmiss_decoy_k")
                                           or 0),
        "ops_prefix_fdr_calibration": str(settings.get("ops_prefix_fdr_calibration")
                                          or FDR_CALIBRATIONS[0]).strip().lower(),
        "ops_prefix_minority_min_reads": int(ops_setting(settings, "ops_prefix_minority_min_reads")),
        "ops_prefix_distance_weight": str(ops_setting(settings, "ops_prefix_distance_weight")
                                          ).strip().lower(),
        "ops_prefix_distance_decay_px": _setting_float(settings, "ops_prefix_distance_decay_px",
                                                       8.0),
        "ops_prefix_distance_interior_px": _setting_float(
            settings, "ops_prefix_distance_interior_px", 0.0),
        "ops_prefix_distance_min_weight": _setting_float(
            settings, "ops_prefix_distance_min_weight", 0.05),
        "ops_prefix_weighted_quality": _setting_flag(settings, "ops_prefix_weighted_quality",
                                                     True),
        "ops_prefix_weighted_min_share": _setting_float(
            settings, "ops_prefix_weighted_min_share", 0.6),
        "ops_read_neighbour_discount": _setting_float(settings, "ops_read_neighbour_discount",
                                                      OPS_DEFAULTS["ops_read_neighbour_discount"]),
        "ops_prefix_bleed_in_recipe": _setting_flag(
            settings, "ops_prefix_bleed_in_recipe", OPS_DEFAULTS["ops_prefix_bleed_in_recipe"]),
        "ops_prefix_nuclei_masks": ops_setting(settings, "ops_prefix_nuclei_masks") or None,
        "ops_keep_multi_guide_cells": _setting_flag(settings, "ops_keep_multi_guide_cells",
                                                    False),
        "ops_multi_guide_min_reads": int(ops_setting(settings, "ops_multi_guide_min_reads") or 2),
        "ops_prefix_tuning_min_sites": int(ops_setting(settings, "ops_prefix_tuning_min_sites")
                                           or 0),
    }

    out.update(_never_settings({
        'ops_never_barcode_k': settings.get('ops_never_barcode_k', OPS_DEFAULTS['ops_never_barcode_k']),
        'ops_never_barcode_seed': settings.get('ops_never_barcode_seed', OPS_DEFAULTS['ops_never_barcode_seed']),
        'ops_never_barcode_sets': settings.get('ops_never_barcode_sets', OPS_DEFAULTS['ops_never_barcode_sets'])}))
    if _never_error_model(settings) != OPS_DEFAULTS['ops_never_error_model']:
        out['ops_never_error_model'] = _never_error_model(settings)
    left_out = _decoy_rule(settings)
    if out["ops_prefix_decoy_k"] > 0 and left_out != NO_DECOY_RULE:
        out["ops_decoy_rule"] = left_out
    if out["ops_prefix_threshold_tuning"] not in PREFIX_TUNING_MODES:
        raise ValueError(f"ops_prefix_threshold_tuning must be one of "
                         f"{list(PREFIX_TUNING_MODES)}")
    if out["ops_prefix_decoy_k"] < 0:
        raise ValueError("ops_prefix_decoy_k must be 0 or more")
    if out["ops_prefix_threshold_tuning"] != "none" and out["ops_prefix_decoy_k"] < 1:
        raise ValueError("ops_prefix_threshold_tuning 'per_well_decoy' chooses "
                         "thresholds from decoy calls; set ops_prefix_decoy_k to 1 "
                         "or more (4 recommended)")
    if out["ops_prefix_nearmiss_decoy_k"] < 0:
        raise ValueError("ops_prefix_nearmiss_decoy_k must be 0 or more")
    if out["ops_prefix_tuning_min_sites"] < 0:
        raise ValueError("ops_prefix_tuning_min_sites must be 0 or more (0 = off)")
    if out["ops_prefix_minority_min_reads"] < 0:
        raise ValueError("ops_prefix_minority_min_reads must be 0 or more (0 = off)")
    if out["ops_prefix_fdr_calibration"] not in FDR_CALIBRATIONS:
        raise ValueError(f"ops_prefix_fdr_calibration must be one of {list(FDR_CALIBRATIONS)}")
    if out["ops_prefix_fdr_calibration"] == "shuffle" and out["ops_prefix_decoy_k"] < 1:
        raise ValueError("ops_prefix_fdr_calibration 'shuffle' scales the decoy FDR; set "
                         "ops_prefix_decoy_k to 1 or more (4 recommended)")
    if not out["ops_prefix_fdr_target_pct"] > 0:
        raise ValueError("ops_prefix_fdr_target_pct must be above 0")
    if out["ops_prefix_masks_frame"] not in MASK_FRAMES:
        raise ValueError(f"ops_prefix_masks_frame must be one of {list(MASK_FRAMES)}")
    from .cpg_cropped import ALIGN_SOURCES

    if out["cpg_align_source"] not in ALIGN_SOURCES:
        raise ValueError(f"cpg_align_source must be one of {list(ALIGN_SOURCES)}")
    if out["ops_prefix_crosstalk"] not in _CROSSTALK:
        raise ValueError(f"ops_prefix_crosstalk must be one of {list(_CROSSTALK)}")
    if out["ops_prefix_metric"] not in _METRICS:
        raise ValueError(f"ops_prefix_metric must be one of {list(_METRICS)}")
    if out["ops_prefix_quality_method"] not in QUALITY_METHODS:
        raise ValueError(f"ops_prefix_quality_method must be one of {list(QUALITY_METHODS)}")
    _check_weight_settings(out)
    return out


#: Why the ring owner does not act on a spacer-prefix run (item 1108): its
#: objects are the phenotype cell masks moved onto the SBS frame, and the ring
#: owner admits reads around SBS nuclei that have SBS cells.
RING_SKIPPED = ("objects are phenotype cell masks; the ring owner acts on SBS nuclei "
                "with SBS cells")


def prefix_rule(settings: Mapping[str, Any], *, bases: Sequence[str] = ("G", "T", "A", "C"),
                read_mode: Optional[str] = None) -> Dict[str, Any]:
    """The rule the shared field stage and vote run a spacer-prefix decode under (item 1108).

    The prefix decode's settings (:func:`prefix_settings`) mapped onto the
    keys of :func:`spacr.ops_decode.decode_rule`, so
    :func:`spacr.ops_decode.field_reads` and :func:`spacr.ops_decode.vote_field`
    take both decodes: reads are given to the phenotype cell they lie in
    (``read_assignment`` 'cell_mask', no footprint or tie), the quality floor
    is ``ops_prefix_min_read_quality``, the top share is ``ops_prefix_weighted_min_share``
    under the weighted majority, 1 under ``recipe_simple`` (one barcode only)
    and 0 under ``spacr`` (a unique top), and the vote options are in
    ``vote``. The ring owner, the pixel fallback, the runner-up rule and the
    library calibration are off, the ring with its reason in ``ring_skipped``.

    :param settings: the run's settings, any missing key at its default.
    :param bases: the base letter of each plane.
    :param read_mode: ``'log'`` or ``'raw'``; None takes
        :func:`_prefix_read_mode`, which must not be ``'auto'``.
    :returns: the rule.
    :raises ValueError: for ``'auto'`` without a mode.
    """
    chosen = prefix_settings(settings)
    mode = read_mode or _prefix_read_mode(settings, chosen)
    if mode == "auto":
        raise ValueError("prefix_rule needs ops_read_mode 'log' or 'raw'; 'auto' chooses it "
                         "per well from the tuning")
    method = chosen["ops_prefix_quality_method"]
    vote = _vote_rule(
        method, minority_min_reads=chosen["ops_prefix_minority_min_reads"],
        distance_weight=chosen["ops_prefix_distance_weight"],
        decay_px=chosen["ops_prefix_distance_decay_px"],
        interior_px=chosen["ops_prefix_distance_interior_px"],
        min_weight=chosen["ops_prefix_distance_min_weight"],
        weighted_quality=chosen["ops_prefix_weighted_quality"],
        neighbour_discount=chosen["ops_read_neighbour_discount"],
        weighted_min_share=chosen["ops_prefix_weighted_min_share"],
        bleed_in_recipe=chosen["ops_prefix_bleed_in_recipe"])
    return {
        "read_assignment": "cell_mask", "tie": 1.0, "territory": False, "runner_up": False,
        "runner_up_margin": 0.0, "impute": True, "calibration": False, "pixels": False,
        "pixel_read_gate": False, "ring_skipped": RING_SKIPPED,
        "threshold": float(chosen["ops_read_threshold"]), "footprint": 0.0,
        "max_distance": int(chosen["ops_prefix_max_distance"]),
        "read_quality_floor": float(chosen["ops_prefix_min_read_quality"]),
        "decoy_k": int(chosen["ops_prefix_decoy_k"]),
        "decoy_seed": int(chosen["ops_prefix_decoy_seed"]),
        "fdr_scale": float(chosen["ops_fdr_scale"]),
        "fdr_scale_derivation": chosen["ops_fdr_scale_derivation"],
        "store_cache": bool(ops_setting(settings, "ops_store_field_cache")),
        "cache_floor": float(ops_setting(settings, "ops_read_cache_floor")),
        "prefix_calls": {"bases": tuple(bases), "crosstalk": chosen["ops_prefix_crosstalk"],
                         "read_mode": mode},
        "values_key": "values_raw" if mode == "raw" else "values",
        "method": method, "min_reads": int(chosen["ops_quality_min_reads"]), **vote,
    }


def _setting_float(settings: Mapping[str, Any], key: str, default: float) -> float:
    """One float setting, its default when empty (item 988).

    :param settings: the settings.
    :param key: the key.
    :param default: the value of an empty or missing key.
    :returns: the value.
    """
    return float(ops_setting(settings, key) if key in OPS_DEFAULTS else default)


def _setting_flag(settings: Mapping[str, Any], key: str, default: bool) -> bool:
    """One boolean setting, its default when empty (item 988).

    :param settings: the settings.
    :param key: the key.
    :param default: the value of an empty or missing key.
    :returns: the value; the strings ``false``, ``0``, ``no`` and ``off`` are
        False.
    """
    value = settings.get(key)
    if value is None or value == "":
        value = OPS_DEFAULTS[key] if key in OPS_DEFAULTS else default
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "0", "no", "off")
    return bool(value)


def _check_weight_settings(out: Mapping[str, Any]) -> None:
    """Check the item-988 settings of :func:`prefix_settings`.

    :param out: the normalised settings.
    :raises ValueError: for an unknown read-weight mode, a value out of
        range, an explicit nondefault weight setting without a compatible method, or the
        weighted majority combined with the minority-read rule.
    """

    weighted = out["ops_prefix_quality_method"] == "weighted_majority"
    recipe_bleed = (out["ops_prefix_quality_method"] == "recipe_simple"
                    and out["ops_prefix_bleed_in_recipe"])
    if out["ops_prefix_distance_weight"] not in READ_WEIGHT_MODES:
        raise ValueError(f"ops_prefix_distance_weight must be one of {list(READ_WEIGHT_MODES)}")
    if not out["ops_prefix_distance_decay_px"] > 0:
        raise ValueError("ops_prefix_distance_decay_px must be above 0")
    if out["ops_prefix_distance_interior_px"] < 0:
        raise ValueError("ops_prefix_distance_interior_px must be 0 or more")
    if not 0 <= out["ops_prefix_distance_min_weight"] <= 1:
        raise ValueError("ops_prefix_distance_min_weight must lie in [0, 1]")
    if not 0 < out["ops_prefix_weighted_min_share"] <= 1:
        raise ValueError("ops_prefix_weighted_min_share must lie in (0, 1]")
    if not 0 <= out["ops_read_neighbour_discount"] <= 1:
        raise ValueError("ops_read_neighbour_discount must lie in [0, 1] (1 = off)")
    if out["ops_multi_guide_min_reads"] < 1:
        raise ValueError("ops_multi_guide_min_reads must be 1 or more")
    if not weighted and (out["ops_prefix_distance_weight"] != "off"
                         or (out["ops_read_neighbour_discount"] not in
                             (1.0, OPS_DEFAULTS["ops_read_neighbour_discount"])
                             and not recipe_bleed)):
        raise ValueError("ops_prefix_distance_weight and ops_read_neighbour_discount act in "
                         "the weighted majority; set ops_prefix_quality_method "
                         "'weighted_majority'")
    if weighted and out["ops_prefix_minority_min_reads"] > 1:
        from .qt.i18n import tr

        raise ValueError(tr("ops_prefix_minority_min_reads and ops_prefix_quality_method "
                            "'weighted_majority' are alternatives; set "
                            "ops_prefix_minority_min_reads to 0 (its default is 3) "
                            "or choose another quality method"))


#: The frame of the cell labels a prefix decode reads (item 919 frame fix).
#: ``'sbs'``: the labels are already in the sequencing frame (PERISCOPE's
#: deposited masks, or labels drawn on the sequencing planes). ``'painting'``:
#: the labels were segmented on the painting crops (CorrDNA), which PERISCOPE
#: publishes in their own frame, so each site's labels are moved onto the
#: sequencing frame by :func:`spacr.cpg_cropped.painting_to_sbs_shift` before
#: reads are assigned, and the shift is written to
#: ``label_frame_<plate>_<well_id>.csv``.
MASK_FRAMES = ("sbs", "painting")

#: The item-919 frame keys of :func:`prefix_settings`, left out of
#: ``quality_classes.json`` while ``ops_prefix_masks_frame`` is ``'sbs'``, so
#: such a run writes what it wrote before.
_ITEM_919_FRAME_KEYS = ("ops_prefix_masks_frame", "cpg_align_source", "cpg_align_table")


def check_masks_frame(chosen: Mapping[str, Any]) -> None:
    """Refuse painting-frame labels that are about to be read as sequencing-frame ones.

    A label folder written by spaCR's large-site segmentation
    (:mod:`spacr.ops_large_sites`) has a ``settings.json`` with
    ``seg_sites_src`` next to its ``labels/`` folder: those labels were drawn on
    the painting crops. Reading them with ``ops_prefix_masks_frame 'sbs'``
    would assign every read to the cell that sits PERISCOPE's 04Align shift
    away, so the run stops.

    :param chosen: from :func:`prefix_settings`.
    :raises ValueError: for spaCR painting-crop labels under ``'sbs'``.
    """
    template = chosen.get("ops_prefix_masks")
    if not template or chosen.get("ops_prefix_masks_frame") != "sbs":
        return
    folder = os.path.dirname(os.path.dirname(str(template)))
    if "{" in folder:
        return
    record = os.path.join(folder, "settings.json")
    if not os.path.isfile(record):
        return
    try:
        with open(record, encoding="utf-8") as handle:
            written = json.load(handle)
    except (OSError, ValueError):
        return
    if isinstance(written, dict) and written.get("seg_sites_src"):
        raise ValueError(
            f"ops_prefix_masks {template!r} are spaCR segmentation labels of the painting "
            f"crops ({record} has seg_sites_src). PERISCOPE's painting crops are not in "
            "the sequencing frame; set ops_prefix_masks_frame to 'painting' so each "
            "site's labels are moved by its 04Align shift before reads are assigned")


def frame_labels(labels: Optional[np.ndarray], chosen: Mapping[str, Any], *,
                 index: pd.DataFrame, plate: str, well: str, site: int, cpg_root: str,
                 record: Dict[int, Dict[str, Any]]) -> Optional[np.ndarray]:
    """One site's cell labels in the sequencing frame (item 919 frame fix).

    :param labels: from :func:`site_labels`, or None.
    :param chosen: from :func:`prefix_settings`.
    :param index: the cropped-site index (for ``cpg_align_source 'register'``).
    :param plate: the plate.
    :param well: the well folder name.
    :param site: the site.
    :param cpg_root: the reader's root.
    :param record: filled with the site's shift; reused when the site comes
        again (tuning, then calling).
    :returns: ``labels`` unchanged under ``'sbs'``; else moved by the site's
        painting-to-sequencing shift (:func:`spacr.cpg_cropped.shift_image`).
    :raises ValueError: when the site has no shift record (never a silent 0).
    """
    if labels is None or chosen["ops_prefix_masks_frame"] == "sbs":
        return labels
    from .cpg_cropped import painting_to_sbs_shift, shift_image

    if site not in record:
        record[site] = painting_to_sbs_shift(
            index, plate, well, site, cpg_root=cpg_root, source=chosen["cpg_align_source"],
            template=chosen["cpg_align_table"])
    found = record[site]
    return shift_image(labels, found["dy"], found["dx"])


#: ``ops_prefix_masks`` starts with this to read the masks of a run folder through
#: :mod:`spacr.ops_field_store` (either layout) instead of a file path (item 1077).
STORE_TEMPLATE = "store:"


def _store_labels(template: str, name: str, *, plate: str, well_id: str, site: int,
                  what: str, setting: str) -> np.ndarray:
    """One label image of a run folder's phenotype masks, whichever layout holds them.

    :param template: ``store:<dst_root>``.
    :param name: the label name, ``'cells'`` or ``'nuclei'``.
    :raises ValueError: the site has no committed masks.
    """
    from .ops_field_store import mask_paths, read_ph_masks

    destination = str(template)[len(STORE_TEMPLATE):]
    paths = mask_paths(destination, plate, well_id, {})
    if int(site) not in paths:
        raise ValueError(f"no {what} at {destination} well {well_id} site {site} ({setting})")
    found = read_ph_masks(paths[int(site)], names=(name,))
    if name not in found:
        raise ValueError(f"no {what} at {paths[int(site)]} ({setting})")
    return found[name]


def site_labels(template: Optional[str], *, plate: str, well: str, well_id: str,
                site: int, merged: Optional[str] = None) -> Optional[np.ndarray]:
    """The cell label image of one site, or None.

    :param template: ``ops_prefix_masks``: a path with ``{plate}``,
        ``{well}`` (``Well1``), ``{well_id}`` (``W1``), ``{well_number}`` and
        ``{site}`` fields, to a TIFF, ``.npy`` or ``.npz`` (``cells``) label
        image. None falls back to ``merged``.
    :param plate: the plate.
    :param well: the well folder name.
    :param well_id: the normalised well id.
    :param site: the site.
    :param merged: a ``merged/`` site file; its ``cells`` array is used when
        it has one.
    :returns: the labels, or None when neither source has them.
    :raises ValueError: when the template names a file that does not exist.
    """
    if template and str(template).startswith(STORE_TEMPLATE):
        return _store_labels(template, "cells", plate=plate, well_id=well_id, site=site,
                             what="cell labels", setting="ops_prefix_masks")
    if template:
        path = str(template).format(plate=plate, well=well, well_id=well_id,
                                    well_number=well_id[1:], site=int(site))
        if not os.path.isfile(path):
            raise ValueError(f"no cell labels at {path} (ops_prefix_masks)")
        if path.endswith(".npz"):
            with np.load(path) as saved:
                return saved["cells"]
        if path.endswith(".npy"):
            return np.load(path)
        import tifffile

        return tifffile.imread(path)
    if merged and os.path.isfile(merged):
        with np.load(merged) as saved:
            if "cells" in saved.files:
                return saved["cells"]
    return None


def _site_nuclei(template: Optional[str], *, plate: str, well: str, well_id: str, site: int,
                 merged: Optional[str] = None) -> Optional[np.ndarray]:
    """The nucleus label image of one site, or None (item 988).

    :param template: ``ops_prefix_nuclei_masks``, a path template with the
        fields of ``ops_prefix_masks`` (:func:`site_labels`), to a TIFF,
        ``.npy`` or ``.npz`` (``nuclei``) label image. None falls back to
        ``merged``.
    :param plate: the plate.
    :param well: the well folder name.
    :param well_id: the normalised well id.
    :param site: the site.
    :param merged: a ``merged/`` site file; its ``nuclei`` array is used
        when it has one.
    :returns: the labels, or None when neither source has them.
    :raises ValueError: when the template names a file that does not exist.
    """
    if template and str(template).startswith(STORE_TEMPLATE):
        return _store_labels(template, "nuclei", plate=plate, well_id=well_id, site=site,
                             what="nucleus labels", setting="ops_prefix_nuclei_masks")
    if template:
        path = str(template).format(plate=plate, well=well, well_id=well_id,
                                    well_number=well_id[1:], site=int(site))
        if not os.path.isfile(path):
            raise ValueError(f"no nucleus labels at {path} (ops_prefix_nuclei_masks)")
        if path.endswith(".npz"):
            with np.load(path) as saved:
                return saved["nuclei"]
        if path.endswith(".npy"):
            return np.load(path)
        import tifffile

        return tifffile.imread(path)
    if merged and os.path.isfile(merged):
        with np.load(merged) as saved:
            if "nuclei" in saved.files:
                return saved["nuclei"]
    return None


def _weight_plan(chosen: Mapping[str, Any], axes: Sequence[Tuple[str, Sequence[float]]]
                 ) -> Dict[str, Any]:
    """What a run's weighted majority and multi-guide table need per site (item 988).

    :param chosen: from :func:`prefix_settings`.
    :param axes: the tuning axes, or empty without tuning.
    :returns: ``weighted``, ``axes`` (the weight axes, one value each
        without tuning), ``gaps`` (the nucleus distance is needed),
        ``neighbours`` (the touching cells are needed) and ``multi`` (the
        multi-guide table is written), and ``recipe_bleed`` (the alpha
        recipe filter needs touching cells but no nucleus distances).
    """
    weighted = chosen["ops_prefix_quality_method"] == "weighted_majority"
    recipe_bleed = bool(chosen.get("ops_prefix_bleed_in_recipe", False)
                        and chosen["ops_prefix_quality_method"] == "recipe_simple"
                        and chosen["ops_read_neighbour_discount"] < 1.0)
    named = {key: list(values) for key, values in axes if key in WEIGHT_GRID_KEYS}
    if weighted and not named:
        named = dict(_weight_axes(chosen, {}))
    multi = bool(chosen["ops_keep_multi_guide_cells"])
    return {"weighted": weighted, "recipe_bleed": recipe_bleed, "axes": named, "multi": multi,
            "gaps": weighted and any(v > 0 for v in named.get(WEIGHT_GRID_KEYS[0], [])),
            "neighbours": multi or recipe_bleed or (weighted and any(
                v != 1.0 for v in named.get(WEIGHT_GRID_KEYS[1], [])))}


def _setting_counts(frame: pd.DataFrame, method: str, minority_k: int,
                    plan: Mapping[str, Any], chosen: Mapping[str, Any],
                    neighbours: Optional[np.ndarray], *, opportunity_profiles=None, sort=None):
    """Real and decoy calls of one site at one read setting, every weight setting included.

    :param frame: the site's reads at one read threshold, quality floor and
        mismatch limit.
    :param method: ``ops_prefix_quality_method``.
    :param minority_k: ``ops_prefix_minority_min_reads``.
    :param plan: from :func:`_weight_plan`.
    :param chosen: from :func:`prefix_settings`.
    :param neighbours: the site's touching cells, or None.
    :param opportunity_profiles: optional shared guide profiles; counts and
        opportunities then share exactly the same selected winners.
    :param sort: optional existing cell-call sort; sorted calls use
        ``_prefix_cell_calls`` directly, including its tie decisions.
        The opt-in recipe bleed filter uses that same owner for real and control calls.
    :returns: :func:`_called_counts`'s ``(real, decoy)``, or under the
        weighted majority (item 988) :func:`_weighted_counts`'s array over
        the weight axes.
    """
    if sort is not None or plan.get("recipe_bleed", False):
        cells = _prefix_cell_calls(frame, keys=['cell'], min_reads=chosen['ops_quality_min_reads'],
                                    method=method, sort=sort, minority_min_reads=minority_k,
                                    bleed_in_recipe=bool(plan.get('recipe_bleed', False)),
                                    neighbour_discount=chosen['ops_read_neighbour_discount']
                                    if plan.get('recipe_bleed', False) else 1.0,
                                    neighbours=pd.DataFrame({'cell': neighbours[:, 0],
                                                             'neighbour': neighbours[:, 1]})
                                    if plan.get('recipe_bleed', False) and neighbours is not None else None)
        hit = cells['quality'].isin(('perfect', 'great'))
        real = hit & ~cells['gene'].isin((DECOY_GENE, NEARMISS_GENE))
        counts = (int(real.sum()), int((hit & cells['gene'].eq(DECOY_GENE)).sum()))
        return {'counts': counts,
                'opportunities': _prefix_opportunities(cells['prefix'], real, opportunity_profiles)} \
            if opportunity_profiles else counts
    if not plan["weighted"]:
        return _called_counts(frame, method, minority_min_reads=minority_k,
                              opportunity_profiles=opportunity_profiles)
    named = plan["axes"]
    return _weighted_counts(
        frame, neighbours=neighbours, mode=chosen["ops_prefix_distance_weight"],
        decay=named[WEIGHT_GRID_KEYS[0]], discount=named[WEIGHT_GRID_KEYS[1]],
        quality=named[WEIGHT_GRID_KEYS[2]], share=chosen["ops_prefix_weighted_min_share"],
        interior_px=chosen["ops_prefix_distance_interior_px"],
        min_weight=chosen["ops_prefix_distance_min_weight"],
        opportunity_profiles=opportunity_profiles)


def _weight_arguments(chosen: Mapping[str, Any], best: Optional[Mapping[str, Any]]
                      ) -> Dict[str, Any]:
    """The weighted-majority arguments of :func:`prefix_cell_calls` (item 988).

    :param chosen: from :func:`prefix_settings`.
    :param best: the tuner's chosen setting, or None to use the entered one.
    :returns: the keyword arguments; the tuner's decay length of 0 turns the
        distance term off. Recipe bleed is passed only when explicitly enabled.
    """
    mode = chosen["ops_prefix_distance_weight"]
    decay = chosen["ops_prefix_distance_decay_px"]
    quality = chosen["ops_prefix_weighted_quality"]
    discount = chosen["ops_read_neighbour_discount"]
    if best is not None and WEIGHT_GRID_KEYS[0] in best:
        length = float(best[WEIGHT_GRID_KEYS[0]])
        quality, _ = _weight_terms(mode, bool(best[WEIGHT_GRID_KEYS[2]]), length)
        mode = "decay" if length > 0 else "off"
        decay = length if length > 0 else decay
        discount = float(best[WEIGHT_GRID_KEYS[1]])
    out = {"distance_weight": mode, "decay_px": decay,
            "interior_px": chosen["ops_prefix_distance_interior_px"],
            "min_weight": chosen["ops_prefix_distance_min_weight"],
            "weighted_quality": quality, "neighbour_discount": discount,
            "weighted_min_share": chosen["ops_prefix_weighted_min_share"]}
    if (chosen.get("ops_prefix_bleed_in_recipe", False)
            and chosen["ops_prefix_quality_method"] == "recipe_simple"):
        out["bleed_in_recipe"] = True
    return out


def _neighbour_table(pairs: Optional[np.ndarray], plate: str, well_id: str,
                     site: int) -> Optional[pd.DataFrame]:
    """A site's touching cells in the layout :func:`prefix_cell_calls` takes (item 988).

    :param pairs: from :func:`_touching_cells`, or None.
    :param plate: the plate.
    :param well_id: the well.
    :param site: the site.
    :returns: rows with ``plate``, ``well``, ``site``, ``cell`` and
        ``neighbour``, or None.
    """
    if pairs is None:
        return None
    return pd.DataFrame({"plate": plate, "well": well_id, "site": int(site),
                         "cell": pairs[:, 0], "neighbour": pairs[:, 1]})


def _multiplicity_table(counts: Mapping[str, int], cells: int, min_reads: int) -> pd.DataFrame:
    """A well's guide multiplicity QC table (item 988).

    :param counts: the summed :func:`_guide_multiplicity` counts of its
        sites.
    :param cells: the cells in the sites' labels.
    :param min_reads: ``ops_multi_guide_min_reads``.
    :returns: two rows, one per counting rule: ``counting``, ``cells`` and
        the % of cells with 0, 1, 2, 3 and 4 or more guides and with a
        decoy barcode; then ``bleed_tested`` (cells with two or more
        guides and one clear top guide), ``bleed_neighbour`` (of those, the
        cells whose runner-up guide is a touching cell's top guide) and
        ``bleed_pct``.
    """
    rows = []
    tested, hit = int(counts.get("bleed_tested", 0)), int(counts.get("bleed_neighbour", 0))
    for rule, label in (("all", "all matched reads"),
                        ("min", f"guides with at least {int(min_reads)} reads")):
        with_guide = sum(int(counts.get(f"{rule}_{k}", 0)) for k in ("1", "2", "3", "ge4"))
        pct = {f"pct_{k}": 100.0 * int(counts.get(f"{rule}_{k}", 0)) / max(cells, 1)
               for k in ("1", "2", "3", "ge4")}
        rows.append({"counting": label, "cells": int(cells),
                     "pct_0": 100.0 * (int(cells) - with_guide) / max(cells, 1), **pct,
                     "pct_with_decoy": 100.0 * int(counts.get(f"{rule}_decoy", 0)) / max(cells, 1),
                     "bleed_tested": tested, "bleed_neighbour": hit,
                     "bleed_pct": 100.0 * hit / tested if tested else float("nan")})
    return pd.DataFrame(rows)


def _site_geometry(plan: Mapping[str, Any], chosen: Mapping[str, Any],
                   labels: Optional[np.ndarray], y: np.ndarray, x: np.ndarray,
                   cell: np.ndarray, *, plate: str, well: str, well_id: str, site: int,
                   destination: str,
                   frame: Optional[Mapping[str, Any]] = None) -> Tuple[Optional[np.ndarray],
                                              Optional[Dict[str, np.ndarray]]]:
    """A site's touching cells and its reads' nucleus distances, when the run needs them (item 988).

    :param plan: from :func:`_weight_plan`.
    :param chosen: from :func:`prefix_settings`.
    :param labels: the site's cell labels, or None.
    :param y: the reads' rows.
    :param x: the reads' columns.
    :param cell: the reads' cells.
    :param plate: the plate.
    :param well: the well folder name.
    :param well_id: the well.
    :param site: the site.
    :param destination: ``dst_root``, for the ``merged/`` fallback.
    :param frame: the site's shift record; the labels and nuclei are both in
        the painting frame (item 1229), so nothing is moved.
    :returns: ``(pairs, extra)``: :func:`_touching_cells` or None, and
        ``nuc_gap_px`` and ``nuc_gap_fallback`` per read or None.
    :raises ValueError: when the distance or the touching cells are needed
        and the site has no cell or nucleus labels; recipe bleed needs
        touching-cell labels but no nucleus distances.
    """
    from .cpg_cropped import merged_path

    pairs = extra = None
    if not (plan["neighbours"] or plan["gaps"]):
        return pairs, extra
    if labels is None:
        raise ValueError("read weighting, recipe bleed and the multi-guide table need "
                         "cell labels (ops_prefix_masks)")
    if plan["neighbours"]:
        pairs = _touching_cells(labels)
    if plan["gaps"]:
        nuclei = _site_nuclei(chosen["ops_prefix_nuclei_masks"], plate=plate, well=well,
                              well_id=well_id, site=site,
                              merged=merged_path(destination, plate, well_id, site))
        if nuclei is None:
            raise ValueError("ops_prefix_distance_weight needs nucleus labels; set "
                             "ops_prefix_nuclei_masks")
        gap, fallback = _read_nucleus_gaps(y, x, cell, labels, nuclei)
        extra = {"nuc_gap_px": gap, "nuc_gap_fallback": fallback}
    return pairs, extra


def _write_multiplicity(folder: str, plate: str, well_id: str, counts: Mapping[str, int],
                        cells: int, tables: Sequence[pd.DataFrame],
                        min_reads: int) -> Dict[str, Any]:
    """Write a well's guide multiplicity table and its multi-guide cells (item 988).

    :param folder: the run's ``ops_prefix`` folder.
    :param plate: the plate.
    :param well_id: the well.
    :param counts: the summed :func:`_guide_multiplicity` counts.
    :param cells: the cells in the well's labels.
    :param tables: the sites' multi-guide cell tables.
    :param min_reads: ``ops_multi_guide_min_reads``.
    :returns: the two paths and ``multi_guide_cells``, the number of
        multi-guide cells.
    """
    from .tabular import write_table

    qc = os.path.join(folder, f"guide_multiplicity_{plate}_{well_id}.csv")
    listed = os.path.join(folder, f"multi_guide_cells_{plate}_{well_id}.csv")
    write_table(_multiplicity_table(counts, cells, min_reads), qc, canonicalise=False)
    kept = [table for table in tables if len(table)]
    multi = pd.concat(kept, ignore_index=True) if kept else (
        tables[0] if tables else pd.DataFrame())
    write_table(multi, listed, canonicalise=False)
    return {"multiplicity": qc, "cells": listed, "multi_guide_cells": int(len(multi))}


#: The RAM of one site worker, as a multiple of the site's sequencing stack (item
#: 1224). A site of 12 cycles of four 5500 x 5500 planes is 2.9 GB; a process
#: that decoded such sites against 80,862 guides peaked at 5.7 GB.
_SITE_WORKER_RAM = 2.1

#: The run a worker process of :func:`_site_pool` decodes the sites of.
_SITE_RUN: Dict[str, Any] = {}


def _init_site_worker(payload: bytes) -> None:
    """Keep the run's whitelists and settings in a worker process.

    :param payload: the pickled run, as :func:`_load_site` takes it.
    """
    _SITE_RUN.clear()
    _SITE_RUN.update(pickle.loads(payload))


def _site_step(task: Tuple[Callable, Mapping[str, Any]]) -> Dict[str, Any]:
    """One step of one site in a worker process.

    :param task: ``(step, task)``: :func:`_tune_site` or :func:`_call_site` and its task.
    :returns: what the step returns.
    """
    step, values = task
    return step(_SITE_RUN, values)


def _site_workers(run: Mapping[str, Any], sites: int, settings: Mapping[str, Any]) -> int:
    """How many sites decode at once (item 1224).

    :param run: as :func:`_load_site` takes it.
    :param sites: the sites of the largest well.
    :param settings: read for ``n_workers`` and ``ram_guard``.
    :returns: ``n_workers``, at most one per site, and fewer when the free RAM
        or the RAM limit of the job does not hold
        :data:`_SITE_WORKER_RAM` times a site's sequencing stack for each.
    """
    from ._mask_batches import _cgroup_headroom_bytes
    from .resource_log import _array_file_nbytes, _guard_workers, _ram_guard_enabled

    workers = max(1, min(int(ops_setting(settings, "n_workers")), sites))
    if workers == 1:
        return 1
    planes = run["index"]
    planes = planes[planes["modality"] != "phenotype"]
    stack = (run["cycles"] * len(run["pinned"]["cpg_sbs_bases"])
             * _array_file_nbytes(planes["path"].iloc[0]) if len(planes) else 0)
    workers = max(1, int(_guard_workers("ops_prefix", workers, stack, settings=settings,
                                        multiplier=_SITE_WORKER_RAM)))
    room = _cgroup_headroom_bytes() if stack and _ram_guard_enabled(settings) else None
    if room is not None:
        workers = max(1, min(workers, int(room // (stack * _SITE_WORKER_RAM))))
    return workers


@contextlib.contextmanager
def _site_pool(run: Dict[str, Any], sites: int, settings: Mapping[str, Any]):
    """Open the processes that decode the sites of a run, none for one worker (item 1224).

    :param run: as :func:`_load_site` takes it; ``pool`` and ``workers`` are set in it for the
        length of the block.
    :param sites: the sites of the largest well.
    :param settings: read by :func:`_site_workers`.
    """
    workers = _site_workers(run, sites, settings)
    if workers == 1:
        yield
        return
    import multiprocessing

    from .resource_log import _parallel_process_executor

    pool = _parallel_process_executor(workers, mp_context=multiprocessing.get_context("spawn"),
                                      initializer=_init_site_worker, initargs=(pickle.dumps(run),))
    run.update(pool=pool, workers=workers)
    try:
        yield
    finally:
        del run["pool"], run["workers"]
        pool.shutdown(wait=True, cancel_futures=True)


def _each_site(run: Mapping[str, Any], step: Callable, tasks: Iterable[Mapping[str, Any]]):
    """A step of every site, in site order whatever the number of processes.

    :param run: as :func:`_load_site` takes it, with ``pool`` and ``workers`` inside
        :func:`_site_pool` of several workers.
    :param step: :func:`_tune_site` or :func:`_call_site`.
    :param tasks: one task per site.
    :returns: an iterator of what the step returns.
    """
    if run.get("pool") is None:
        return (step(run, task) for task in tasks)
    from .ops_engine import _ph_ordered

    return _ph_ordered(run["pool"], _site_step, ((step, task) for task in tasks),
                       2 * run["workers"])


def _load_site(run: Mapping[str, Any], task: Mapping[str, Any]):
    """One site's sequencing stack and its cell labels in the sequencing frame.

    :param run: what every site of a run shares: the index and its pinned reader settings,
        the checked settings, the whitelists and the match memos.
    :param task: ``plate``, ``well``, ``well_id`` and ``site``.
    :returns: ``(stack, labels, frame)``; ``frame`` is the site's shift record or None.

    Painting-frame labels (item 1229) stay where they are: the sequencing
    stack is moved under the painting field instead, read from every crop
    the shifted field overlaps (:func:`spacr.cpg_cropped.load_sbs_window`),
    so the cells that leave the field's own crop are read in the
    neighbouring one. Each cell is a label of one painting field, so it is
    called once. Labels no crop covers are left out; ``frame`` counts them
    (``cells_uncovered``).
    """
    from .cpg_cropped import load_cpg_site, load_sbs_window, merged_path
    from .ops_insitu import _compartment_labels

    chosen, pinned, destination = run["chosen"], run["pinned"], run["destination"]
    plate, well, well_id, site = (task[key] for key in ("plate", "well", "well_id", "site"))
    labels = site_labels(chosen["ops_prefix_masks"], plate=plate, well=well, well_id=well_id,
                         site=site, merged=merged_path(destination, plate, well_id, site))
    if run["insitu"]["compartment"] != "cell":
        labels = _compartment_labels(labels, run["insitu"], plate=plate, well=well,
                                     well_id=well_id, site=site, destination=destination)
    if labels is None or chosen["ops_prefix_masks_frame"] == "sbs":
        stack = load_cpg_site(run["index"], plate, well, site, sbs_cycles=run["cycles"],
                              sbs_bases=pinned["cpg_sbs_bases"], sbs_dapi=None,
                              parts=("sbs",))["sbs"]
        return stack, labels, None
    from .cpg_cropped import crop_grid, crop_overlaps

    found = _site_shift(run, plate, well, well_id, site)
    labels = np.asarray(labels)
    grid = crop_grid(run["neighbours"], plate, well)
    shifts = {int(site): (int(found["dy"]), int(found["dx"]))}
    for entry in crop_overlaps(grid, site, found["dy"], found["dx"], *labels.shape):
        other = _site_shift(run, plate, well, well_id, entry["site"], neighbour=True)
        if other is not None:
            shifts[entry["site"]] = (int(other["dy"]), int(other["dx"]))
    window = load_sbs_window(run["neighbours"], plate, well, site, found["dy"], found["dx"],
                             labels.shape, sbs_cycles=run["cycles"],
                             sbs_bases=pinned["cpg_sbs_bases"], grid=grid, shifts=shifts)
    every = _labelled_cells(labels, pd.DataFrame())
    labels = np.where(window["covered"], labels, 0).astype(labels.dtype, copy=False)
    kept = _labelled_cells(labels, pd.DataFrame())
    frame = {**found, "sbs_crops": ";".join(str(s) for s in window["crops"]),
             "cells": int(every), "cells_uncovered": int(every - kept)}
    return window["sbs"], labels, frame


def _site_shift(run: Dict[str, Any], plate: str, well: str, well_id: str,
                site: int, neighbour: bool = False) -> Optional[Dict[str, Any]]:
    """A site's painting-to-sequencing shift: the one the placement checked, else checked here (item 1229).

    :param run: as :func:`_load_site` takes it; ``shifts`` holds the records
        :mod:`spacr.cpg_full` checked, by well and site. Shifts checked here
        are kept in it for the other sites of the process.
    :param neighbour: the shift places a neighbouring crop under another
        field: a site without a usable shift gives None (that crop is then
        placed by the field's own shift) instead of raising.
    :returns: the record of :func:`spacr.cpg_cropped.painting_to_sbs_shift`.
    """
    from .cpg_cropped import painting_to_sbs_shift

    known = (run.get("shifts") or {}).get(well_id)
    if known:
        found = known.get(int(site))
        if found is None and not neighbour:
            raise ValueError(f"{plate} {well_id} site {site} has no checked painting shift")
        return None if found is None else dict(found)
    memo = run.setdefault("shift_memo", {})
    key = (well_id, int(site))
    if key not in memo or (memo[key] is None and not neighbour):
        chosen = run["chosen"]
        try:
            memo[key] = painting_to_sbs_shift(run["neighbours"], plate, well, site,
                                              cpg_root=run["pinned"]["cpg_root"],
                                              source=chosen["cpg_align_source"],
                                              template=chosen["cpg_align_table"])
        except ValueError:
            if not neighbour:
                raise
            memo[key] = None
    return None if memo[key] is None else dict(memo[key])


def _shuffle_memos(run: Dict[str, Any]) -> List[Dict[str, tuple]]:
    """The match memo of each shuffled whitelist, kept by the process that fills it."""
    return run.setdefault("shuffle_memo", [{} for _ in run["shuffles"]])


def _tune_site(run: Dict[str, Any], task: Mapping[str, Any]) -> Dict[str, Any]:
    """Find one site's spots once and count its cells at every setting of the tuning grid.

    :param run: as for :func:`_load_site`.
    :param task: as for :func:`_load_site`, with the well's ``grid_axes`` and the ``shape`` of its
        grid.
    :returns: ``counts`` (``shape + (2,)``), ``shuffled`` (``shape``), ``never`` (a dict of
        ``shape`` grids), ``candidates`` (the number of spots), and what :func:`_call_site` needs
        to call the site at the chosen setting: ``held`` (per read mode), ``pairs``, ``extra``,
        ``frame``, ``cells_n`` and ``labelled``.
    """
    chosen, plan, method = run["chosen"], run["plan"], run["method"]
    axes, grid_axes, shape = run["axes"], task["grid_axes"], task["shape"]
    metric, minority_k = chosen["ops_prefix_metric"], chosen["ops_prefix_minority_min_reads"]
    modes = ["raw", "log"] if run["read_mode"] == "auto" else [run["read_mode"]]
    memo = run.setdefault("memo", {})
    stack, labels, frame = _load_site(run, task)
    if labels is not None and np.asarray(labels).shape != stack.shape[1:3]:
        raise ValueError(f"the cell labels are {np.asarray(labels).shape}, "
                         f"the sequencing stack {stack.shape[1:3]}")
    peaks, strength, values = _spot_candidates(stack, floor=min(axes[0][1]))
    cell = (np.asarray(labels)[peaks[:, 0], peaks[:, 1]].astype(np.int64)
            if labels is not None and len(peaks) else np.zeros(len(peaks), np.int64))
    pairs, extra = _site_geometry(
        plan, chosen, labels, peaks[:, 0], peaks[:, 1], cell, plate=task["plate"],
        well=task["well"], well_id=task["well_id"], site=task["site"],
        destination=run["destination"], frame=frame)
    held = {"log": (peaks, strength, values, cell)}
    if "raw" in modes:
        held["raw"] = _raw_candidates(stack, held["log"])
    del stack
    counts = np.zeros(shape + (2,), np.int64)
    shuffled_grid = np.zeros(shape)
    never_grid: Dict[str, np.ndarray] = {}
    loosest = int(max(axes[2][1]))
    for m, mode in enumerate(modes):
        at = (m,) if run["read_mode"] == "auto" else ()
        for a, threshold in enumerate(axes[0][1]):
            reads = _site_tuning_reads(
                held[mode], run["matching"], memo, bases=run["pinned"]["cpg_sbs_bases"],
                threshold=threshold, crosstalk=chosen["ops_prefix_crosstalk"], metric=metric,
                max_distance=loosest, read_mode=mode, extra=extra)
            for b, quality in enumerate(grid_axes[1][1]):
                for c, distance in enumerate(axes[2][1]):
                    if run["never_context"] is not None:
                        result = _prefix_never_counts(
                            reads, run["never_context"], quality=quality, distance=int(distance),
                            metric=metric, method=method, minority_k=minority_k, plan=plan,
                            chosen=chosen, neighbours=pairs, sort=run["insitu"]["call_sort"])
                        counts[at + (a, b, c)] = result["counts"]
                        for key, value in result["never"].items():
                            never_grid.setdefault(key, np.zeros(shape, np.int64))[at + (a, b, c)] = value
                    else:
                        counts[at + (a, b, c)] = _setting_counts(
                            _at_setting(reads, quality, int(distance)), method, minority_k, plan,
                            chosen, pairs)
            for shuffled_lib, shuffle_memo in zip(run["shuffles"], _shuffle_memos(run)):
                control = _shuffle_frame(reads, shuffled_lib, shuffle_memo, metric=metric,
                                         max_distance=loosest)
                for b, quality in enumerate(grid_axes[1][1]):
                    for c, distance in enumerate(axes[2][1]):
                        shuffled_grid[at + (a, b, c)] += np.asarray(_setting_counts(
                            _at_setting(control, quality, int(distance)), method, minority_k,
                            plan, chosen, pairs))[..., 0]
    if labels is None:
        first = (len(modes) - 1,) if run["read_mode"] == "auto" else ()
        cells_n = int(counts[first + (0,) * len(axes)].sum())
    else:
        cells_n = _labelled_cells(labels, pd.DataFrame())
    return {"counts": counts, "shuffled": shuffled_grid, "never": never_grid,
            "candidates": len(peaks), "held": held, "pairs": pairs, "extra": extra,
            "frame": frame, "cells_n": cells_n, "labelled": labels is not None}


def _chosen_reads(run: Dict[str, Any], task: Mapping[str, Any]) -> pd.DataFrame:
    """A tuned site's reads at the setting its well chose.

    :param run: as for :func:`_load_site`.
    :param task: as for :func:`_call_site`.
    :returns: the reads, with ``control_status`` when the run has a control.
    """
    chosen, best, tuned = run["chosen"], task["best"], task["tuned"]
    distance = int(best["ops_prefix_max_distance"])
    reads = _site_tuning_reads(
        tuned["held"]["raw" if task["well_mode"] == "raw" else "log"], run["matching"],
        run.setdefault("memo", {}), bases=run["pinned"]["cpg_sbs_bases"],
        threshold=best["ops_read_threshold"], crosstalk=chosen["ops_prefix_crosstalk"],
        metric=chosen["ops_prefix_metric"], max_distance=int(max(run["axes"][2][1])),
        read_mode=task["well_mode"], extra=tuned["extra"],
        peak=run["insitu"]["call_sort"] == "peak")
    reads = _at_setting(reads, best["ops_prefix_min_read_quality"], distance).reset_index(drop=True)
    if run["control"] is not None:
        reads["control_status"] = match_prefix_reads(
            reads["read"].tolist(), run["control"], metric=chosen["ops_prefix_metric"],
            max_distance=distance)["status"].to_numpy()
    return reads


def _call_site(run: Dict[str, Any], task: Mapping[str, Any]) -> Dict[str, Any]:
    """Decode one site and call its cells.

    :param run: as for :func:`_load_site`.
    :param task: as for :func:`_load_site`, with the decoy ``scale``, the site's ``shuffled``
        calls, and for a tuned well ``tuned`` (from :func:`_tune_site`), ``best`` (the chosen
        setting) and ``well_mode``; ``tuned`` None decodes the site at the entered thresholds
        and stores its field cache.
    :returns: ``reads``, ``cells``, ``row`` (its ``site_summary.csv`` row), ``frame``,
        ``cells_n``, ``multiplicity`` (:func:`_guide_multiplicity`, or None) and
        ``cycle_information`` (:func:`spacr.ops_decode._cycle_information`).
    """
    chosen, plan, method, insitu = run["chosen"], run["plan"], run["method"], run["insitu"]
    plate, well, well_id, site = (task[key] for key in ("plate", "well", "well_id", "site"))
    metric, limit = chosen["ops_prefix_metric"], chosen["ops_prefix_max_distance"]
    minority_k = chosen["ops_prefix_minority_min_reads"]
    tuned, shuffled, never_row = task["tuned"], task["shuffled"], None
    spots: Dict[str, np.ndarray] = {}
    if tuned is not None:
        reads = _chosen_reads(run, task)
        held = tuned["held"].get("log") or tuned["held"]["raw"]
        spots["values"] = held[2][held[1] > float(task["best"]["ops_read_threshold"])]
        pairs, frame, labelled = tuned["pairs"], None, tuned["labelled"]
        cells_n = n_labelled = tuned["cells_n"]
    else:
        stack, labels, frame = _load_site(run, task)
        reads = _decode_site(
            stack, run["matching"], bases=run["pinned"]["cpg_sbs_bases"], labels=labels,
            threshold=chosen["ops_read_threshold"], crosstalk=chosen["ops_prefix_crosstalk"],
            metric=metric, max_distance=limit, control=run["control"],
            read_mode=run["read_mode"], peak=insitu["call_sort"] == "peak",
            quality_floor=chosen["ops_prefix_min_read_quality"], spots=spots,
            cache=(None if run["cache_floor"] is None else
                   {"folder": os.path.join(run["destination"], well_id, "decode_cache"),
                    "site": site, "floor": run["cache_floor"]}))
        del stack
        labelled = labels is not None
        n_labelled = None if run["legacy"] else _labelled_cells(labels, pd.DataFrame())
        cells_n = _labelled_cells(labels, pd.DataFrame()) if plan["multi"] else None
        pairs, extra = _site_geometry(
            plan, chosen, labels, reads["y"].to_numpy(), reads["x"].to_numpy(),
            reads["cell"].to_numpy(), plate=plate, well=well, well_id=well_id, site=site,
            destination=run["destination"], frame=frame)
        for name, column in (extra or {}).items():
            reads[name] = column
        if run["shuffles"]:
            shuffled = float(np.mean([np.asarray(_setting_counts(
                _shuffle_frame(reads, shuffled_lib, shuffle_memo, metric=metric,
                               max_distance=limit),
                method, minority_k, plan, chosen, pairs)).reshape(-1, 2)[0, 0]
                for shuffled_lib, shuffle_memo in zip(run["shuffles"], _shuffle_memos(run))]))
        if run["never_context"] is not None:
            never_row = _prefix_never_counts(
                reads, run["never_context"], quality=0.0, distance=limit, metric=metric,
                method=method, minority_k=minority_k, plan=plan, chosen=chosen,
                neighbours=pairs, sort=insitu["call_sort"])["never"]
    reads.insert(0, "site", int(site))
    reads.insert(0, "well", well_id)
    reads.insert(0, "plate", plate)
    weighting = ({**_weight_arguments(chosen, task.get("best")),
                  "neighbours": _neighbour_table(pairs, plate, well_id, site)}
                 if plan["weighted"] or plan["recipe_bleed"] else {})
    row, cells = _site_row(
        reads, plate=plate, well_id=well_id, site=site, chosen=chosen, method=method,
        class_names=run["class_names"], labelled=labelled, n_labelled=n_labelled,
        decoy_k=_counted_k(run["matching"], chosen),
        nearmiss_k=_counted_k(run["matching"], chosen, nearmiss=True),
        scale=task["scale"], shuffled=shuffled if run["report_shuffles"] else None,
        weighting=weighting, sort=insitu["call_sort"])
    if never_row is not None:
        row.update({key: float(np.asarray(value).reshape(-1)[0])
                    for key, value in never_row.items()})
    multiplicity = (_guide_multiplicity(reads, pairs, chosen["ops_multi_guide_min_reads"],
                                        ["plate", "well", "site", "cell"])
                    if plan["multi"] else None)
    from .ops_decode import _cycle_information

    return {"reads": reads, "cells": cells, "row": row, "frame": frame, "cells_n": cells_n,
            "multiplicity": multiplicity,
            "cycle_information": _cycle_information(reads["read"].tolist(), spots.get("values"),
                                                   run["spacers"])}


def run_prefix_decode(settings: Mapping[str, Any],
                      report: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """The ``prefix_decode`` phase: decode every indexed site against spacer prefixes.

    Reads the cropped-site layout (item 919, ``ops_layout='cpg_cropped'``),
    builds the whitelist, decodes each complete site's sequencing stack
    (cycles 1 to the prefix's last cycle), takes each read's cell from
    ``ops_prefix_masks`` (or the site's ``merged/`` labels), calls cells and
    writes, under ``<dst_root>/results/ops_prefix/``:

    * ``library_prefix_collisions.csv`` and ``library_summary.json``;
    * ``quality_classes.json`` (the quality method, its class definitions
      and the settings);
    * ``reads_<plate>_<well_id>.parquet`` (one row per read) and
      ``cells_<plate>_<well_id>.csv`` (:func:`prefix_cell_calls`);
    * ``site_summary.csv`` (per site: :func:`read_fractions`, cells with
      reads, cells with an exact read, cells per class);
    * ``cells_per_guide.csv`` and ``cells_per_gene.csv`` (perfect and great
      cells);
    * with decoys (``ops_prefix_decoy_k`` above 0, item 942): a ``decoy``
      column in the cell tables (a decoy call keeps its prefix but no
      genotype), ``cells_in_labels``, ``cells_real``, ``cells_decoy`` and
      ``fdr_pct`` in ``site_summary.csv``, and ``fdr_<plate>_<well_id>.json``
      (:func:`spacr.ops_decode.fdr_report`);
    * with ``ops_prefix_threshold_tuning`` 'per_well_decoy': per well
      ``threshold_tuning_<plate>_<well_id>.csv`` and ``.png`` (every grid
      setting's tuning numbers and the genotyped-vs-FDR curve,
      :func:`spacr.ops_decode.write_tuning_curve`) and ``.json`` (the choice,
      :func:`spacr.ops_decode.tune_thresholds`); each site's spots are found
      once, down to the lowest read threshold, and the chosen setting's reads
      and cells are written;
    * with near-miss decoys (``ops_prefix_nearmiss_decoy_k`` above 0, item
      949, :func:`prefix_nearmiss_decoys`): a ``decoy_class`` column
      (``'far'`` or ``'nearmiss'``) in the cell tables,
      ``cells_decoy_nearmiss`` and ``fdr_nearmiss_pct`` (near-miss calls per
      100 real calls over ``ops_prefix_nearmiss_decoy_k``, scale 1) in
      ``site_summary.csv``, and the near-miss count, FDR and its interval in
      ``fdr_<plate>_<well_id>.json``; ``cells_decoy`` and ``fdr_pct`` keep
      counting the far decoys only;
    * with ``ops_prefix_fdr_calibration`` 'shuffle' (item 949): every read is
      also matched against :data:`spacr.ops_decode.SHUFFLE_SEEDS` shuffled
      whitelists (:func:`shuffled_library`, seeds ``ops_control_seed`` and
      up), and each well's FDR scale is raised from that control
      (:func:`spacr.ops_decode.calibrate_fdr_scale`; without tuning at the
      entered setting); ``fdr_pct`` uses the calibrated scale, and
      ``site_summary.csv`` gains ``shuffle_called`` (mean over the shuffled
      whitelists), ``shuffle_call_rate_pct`` and ``fdr_scale``; the FDR
      report gains the entered scale, the calibration, the FDR's interval
      and the shuffle call rate with its interval
      (:func:`spacr.ops_decode.shuffle_call_rate`). With both item-949
      settings off the outputs are those of item 942;
    * with ``ops_prefix_minority_min_reads`` 2 or more (item 967, alpha): the
      cell calls and the tuning leave out minority stray reads
      (:func:`prefix_cell_calls`), the cell table gains
      ``minority_ignored`` and ``minority_rescued``, ``site_summary.csv``
      gains ``cells_minority_rescued`` (genotyped cells called only because
      of the rule), and one line per well reports the rescued cells. 0, the
      default, writes what the run wrote before;
    * with ``ops_prefix_quality_method`` 'weighted_majority' (item 988,
      alpha): cells are called by their barcodes' summed read weights
      (:func:`prefix_cell_calls`, classes :data:`WEIGHTED_CLASSES`), the
      tuning also tries the weight axes (:data:`WEIGHT_GRID_KEYS`;
      :data:`PREFIX_TUNING_GRID_WEIGHTED` when the grid is empty), and the
      cell table gains the weight columns. With a distance term the read
      table gains ``nuc_gap_px`` and ``nuc_gap_fallback``, measured to the
      nuclei of ``ops_prefix_nuclei_masks``;
    * with ``ops_keep_multi_guide_cells`` (item 988, alpha): per well
      ``guide_multiplicity_<plate>_<well_id>.csv`` (the share of cells by
      number of guides, and the share of two-guide cells whose runner-up is
      a touching cell's top guide) and ``multi_guide_cells_<plate>_<well_id>.csv``
      (the cells with two or more guides of ``ops_multi_guide_min_reads``
      reads, none of them from a neighbour). With both item-988 settings
      off the run writes what it wrote before.
    * with ``ops_prefix_tuning_min_sites`` above 0 (item 982 small-well
      guard, alpha): a tuned well with fewer sites keeps the read-quality
      floor at :data:`SMALL_WELL_FLOOR` and tunes only the other settings;
      the log says so, and the well's tuning json and ``tuning`` entry gain
      ``small_well_floor`` and ``small_well_sites``. 0, the default, writes
      what the run wrote before.

    Never-barcode calibration (item 1014) adds independent distance-one
    and distance-two control passes through the same prefix matcher and
    cell votes. Their calls never replace production calls. The shared
    estimator calibrates on tuning sites and reports held-out sites;
    fixed thresholds use a one-setting grid. The shuffle call rate is
    reported alongside never calibration and enters its scale only with
    ``'never+shuffle'``. Each well writes ``fdr_calibration_<well>.json``.

    ``n_workers`` sites are decoded at once, each in its own process (item
    1224), fewer when the free RAM does not hold them. The sites are put
    together in order, so no output depends on the number of processes.

    :param settings: the OPS settings: ``dst_root``, the ``cpg_*`` reader
        settings, the item-920, item-942, item-949, item-967 and item-988
        settings
        (:func:`prefix_settings`)
        and, for tuning, the shared tuner's settings
        (``ops_decode_auto_objective``, ``ops_decode_auto_f_beta``,
        ``ops_decode_auto_unreachable``, ``ops_decode_auto_ci``,
        ``ops_decode_auto_tune_fraction`` and ``ops_decode_auto_seed``).
    :param report: called with progress lines.
    :returns: the output paths, the library summary and the run's totals;
        with any item-942 setting on also ``seconds_per_well``, ``fdr`` (per
        well) and ``tuning`` (per well: the choice and its numbers); with
        the shuffle calibration also ``calibration`` (per well); with the
        minority-read rule (item 967) also ``minority_rescued`` (genotyped
        cells rescued, per well); with ``ops_keep_multi_guide_cells`` (item
        988) also ``multi_guide`` (per well: the two table paths and the
        number of multi-guide cells); with tuning also ``well_choices``, one
        line per well (item 966): the read mode and thresholds chosen and
        the decoy FDR on the tuning and the report sites, also sent to
        ``report`` last. An empty ``ops_read_mode`` is
        ``'auto'`` with tuning and ``'log'`` without.
    :raises ValueError: without ``dst_root`` or a library, when the layout
        has fewer sequencing cycles than the prefix needs, for tuning,
        near-miss decoys or a shuffle calibration without decoys, or for a
        distance term or the touching cells without the labels they need.
    """
    from . import __version__
    from .cpg_cropped import cpg_site_index
    from .ops_decode import _report_multiplicity, _warn_one_decoy, _write_cycle_report, fdr, fdr_report, tune_thresholds, _tuning_options, \
        write_tuning_curve, calibrate_fdr_scale, SHUFFLE_SEEDS, _write_calibration_report
    from .tabular import write_table

    say = report or (lambda text: None)
    destination = settings.get("dst_root")
    if not destination:
        raise ValueError("the prefix_decode phase needs dst_root")
    started = time.perf_counter()
    from .ops_insitu import _insitu_options, _run_combinatorial_decode

    chosen = prefix_settings(settings)
    insitu = _insitu_options(settings, chosen)
    if insitu["layout"] == "combinatorial":
        from .ops_decode import _neighbour_discount_state

        _neighbour_discount_state(settings, "prefix_combinatorial", False,
            discount=chosen["ops_read_neighbour_discount"],
            method="combinatorial", report=report)
        return _run_combinatorial_decode(settings, report=report)
    if insitu["min_reads"] is not None:
        chosen = {**chosen, "ops_quality_min_reads": insitu["min_reads"]}
    read_mode = _prefix_read_mode(settings, chosen)
    if read_mode == "auto" and chosen["ops_prefix_threshold_tuning"] != "per_well_decoy":
        raise ValueError("ops_read_mode 'auto' chooses the read per well from decoy "
                         "calls; set ops_prefix_threshold_tuning 'per_well_decoy' and "
                         "ops_prefix_decoy_k above 0, or choose 'log' or 'raw'")
    library = spacer_prefix_library(
        chosen["ops_library"], sequence_col=chosen["ops_library_sequence_col"],
        gene_col=chosen["ops_library_gene_col"], prefix_length=chosen["ops_prefix_length"],
        n_cycles=chosen["ops_sbs_cycles"], cycle_mask=chosen["ops_cycle_mask"],
        collision=chosen["ops_prefix_collision"])
    decoy_k = chosen["ops_prefix_decoy_k"]
    tuning = chosen["ops_prefix_threshold_tuning"] == "per_well_decoy"
    min_quality = chosen["ops_prefix_min_read_quality"]
    nearmiss_k = chosen["ops_prefix_nearmiss_decoy_k"]
    calibration_method = chosen["ops_prefix_fdr_calibration"]
    using_never = calibration_method.startswith("never") and decoy_k > 0
    calibration = calibration_method != "none" and decoy_k > 0
    report_shuffles = calibration
    minority_k = chosen["ops_prefix_minority_min_reads"]
    minority = minority_k > 1
    if nearmiss_k > 0 and decoy_k < 1:
        raise ValueError("ops_prefix_nearmiss_decoy_k reports near-miss decoys next to the "
                         "far decoys; set ops_prefix_decoy_k to 1 or more (4 recommended)")
    legacy = decoy_k == 0 and not tuning and min_quality <= 0
    item_949 = nearmiss_k > 0 or report_shuffles
    matching = _with_decoys(library, chosen)
    counted_k = _counted_k(matching, chosen)
    counted_nearmiss = _counted_k(matching, chosen, nearmiss=True)
    never_context = _prefix_never_context(library, matching, chosen) if using_never else None
    axes = _tuning_axes(chosen) if tuning else []
    plan = _weight_plan(chosen, axes)
    options = _tuning_options(settings) if tuning or calibration else {}
    control = (shuffled_library(library, chosen["ops_control_seed"])
               if chosen["ops_random_barcode_control"] else None)
    shuffles = ([shuffled_library(library, chosen["ops_control_seed"] + s)
                 for s in range(SHUFFLE_SEEDS)] if report_shuffles else [])
    check_masks_frame(chosen)
    built = cpg_site_index(settings, md5=False)
    pinned = built["pinned"]
    cycles = max(library.positions)
    if cycles > pinned["cpg_sbs_cycles"]:
        raise ValueError(f"the prefix needs cycles 1..{cycles}; cpg_sbs_cycles is "
                         f"{pinned['cpg_sbs_cycles']}")
    folder = os.path.join(_reports_dir(str(destination)), "ops_prefix")
    os.makedirs(folder, exist_ok=True)
    write_table(library.collisions, os.path.join(folder, "library_prefix_collisions.csv"),
                canonicalise=False)
    with open(os.path.join(folder, "library_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(matching.summary, handle, indent=1)
    method = chosen["ops_prefix_quality_method"]
    from .ops_decode import _neighbour_discount_state
    from .ops_field_cache import _open_cache_folder

    store_cache = bool(ops_setting(settings, "ops_store_field_cache"))
    ring_note = bool(ops_setting(settings, "ops_ring_owner"))
    if ring_note:
        say(f"prefix_decode: the ring owner (ops_ring_owner) is set aside: {RING_SKIPPED}")
    cache_floor = float(ops_setting(settings, "ops_read_cache_floor"))
    discount = chosen["ops_read_neighbour_discount"]
    enabled = (method == "weighted_majority"
               or (method == "recipe_simple" and chosen["ops_prefix_bleed_in_recipe"]))
    applied = bool(enabled and discount < 1.0)
    _neighbour_discount_state(settings, 'prefix_' + method, applied, discount=discount,
        method=method if not applied else None, report=report)
    class_names = (RECIPE_SIMPLE_CLASSES if method == "recipe_simple" else
                   WEIGHTED_CLASSES if method == "weighted_majority" else QUALITY_CLASSES)
    recorded = ({key: value for key, value in chosen.items() if key not in _ITEM_942_KEYS}
                if legacy else chosen)
    if not chosen["ops_prefix_bleed_in_recipe"]:
        recorded = {key: value for key, value in recorded.items()
                    if key != "ops_prefix_bleed_in_recipe"}
    if not item_949:
        recorded = {key: value for key, value in recorded.items() if key not in _ITEM_949_KEYS}
    if not minority:
        recorded = {key: value for key, value in recorded.items() if key not in _ITEM_967_KEYS}
    if not (plan["weighted"] or plan["multi"] or plan["recipe_bleed"]):
        recorded = {key: value for key, value in recorded.items() if key not in _ITEM_988_KEYS}
    if not chosen["ops_prefix_tuning_min_sites"]:
        recorded = {key: value for key, value in recorded.items()
                    if key not in _SMALL_WELL_KEYS}
    if chosen["ops_prefix_masks_frame"] == "sbs":
        recorded = {key: value for key, value in recorded.items()
                    if key not in _ITEM_919_FRAME_KEYS}
    if read_mode != "log":
        recorded = {**recorded, "ops_read_mode": read_mode}
    if "ops_decoy_rule" in recorded:
        recorded = {**recorded, "ops_decoy_rule": recorded["ops_decoy_rule"]._asdict()}
    if insitu["recorded"]:
        recorded = {**recorded, **insitu["recorded"]}
    with open(os.path.join(folder, "quality_classes.json"), "w", encoding="utf-8") as handle:
        json.dump({"method": method, "classes": class_names,
                   "source": RECIPE_SIMPLE_SOURCE if method == "recipe_simple" else None,
                   "settings": recorded,
                   "bases": pinned["cpg_sbs_bases"], "spacr_version": __version__},
                  handle, indent=1, default=str)
    index = built["index"]
    neighbours = (cpg_site_index({**settings, "cpg_sites": None}, md5=False)["index"]
                  if chosen["ops_prefix_masks_frame"] == "painting" else index)
    site_rows, all_cells, tuned, well_fdr, well_seconds = [], [], {}, {}, {}
    well_lines: List[str] = []
    calibrated: Dict[str, Any] = {}
    rescued_wells: Dict[str, int] = {}
    multi_paths: Dict[str, Dict[str, Any]] = {}
    cycle_reports: Dict[str, Any] = {}
    run = {"index": index, "neighbours": neighbours,
           "shifts": {str(k): {int(s): v for s, v in found.items()}
                      for k, found in (settings.get("cpg_checked_shifts") or {}).items()},
           "pinned": pinned, "cycles": cycles, "destination": str(destination),
           "chosen": chosen, "insitu": insitu, "plan": plan, "matching": matching,
           "spacers": tuple(sorted({guide for held in library.guides.values() for guide in held})),
           "control": control, "shuffles": shuffles, "never_context": never_context,
           "read_mode": read_mode, "method": method, "class_names": class_names, "axes": axes,
           "report_shuffles": report_shuffles, "legacy": legacy,
           "cache_floor": cache_floor if store_cache and not tuning else None}
    most = index.groupby(["plate", "well", "well_id"])["site"].nunique().max() if len(index) else 1
    with _site_pool(run, int(most), settings):
        for (plate, well, well_id), sites in index.groupby(["plate", "well", "well_id"], sort=True):
            well_started = time.perf_counter()
            site_list = [int(site) for site in sorted(sites["site"].unique())]
            site_reads: Dict[int, pd.DataFrame] = {}
            site_cells: Dict[int, pd.DataFrame] = {}
            site_cells_n: Dict[int, int] = {}
            site_shuffled: Dict[int, float] = {}
            site_frames: Dict[int, Dict[str, Any]] = {}
            tuned_sites: Dict[int, Dict[str, Any]] = {}
            well_multi: Dict[str, int] = {}
            multi_rows: List[pd.DataFrame] = []
            site_cycles: Dict[int, Any] = {}
            multi_cells = 0
            scale = chosen["ops_fdr_scale"]
            choice: Dict[str, Any] = {}
            if tuning:
                grid_axes, small_well = _small_well_axes(axes, len(site_list),
                                                         chosen["ops_prefix_tuning_min_sites"])
                if small_well:
                    say(f"prefix_decode {plate} {well_id}: {len(site_list)} sites, fewer than "
                        f"ops_prefix_tuning_min_sites {chosen['ops_prefix_tuning_min_sites']}; "
                        f"the read-quality floor stays at {SMALL_WELL_FLOOR} and is not tuned")
                well_axes = ([("read_mode", [1.0, 0.0])] if read_mode == "auto" else []) + grid_axes
                shape = tuple(len(values) for _, values in well_axes)
                counts = np.zeros((len(site_list),) + shape + (2,), np.int64)
                shuffled_grid = np.zeros((len(site_list),) + shape)
                never_grid = ({key: np.zeros((len(site_list),) + shape, np.int64)
                               for key in ([f'opp{d}_{name}' for name in ('L', 'D', 'N1', 'N2')
                                            for d in (1, 2, 3)]
                                           + [key for name in never_context['controls']
                                              for key in (f'never{name[-1]}_calls',
                                                          f'real_calls_{name.lower()}')])}
                              if using_never else None)
                for i, (site, found) in enumerate(zip(site_list, _each_site(
                        run, _tune_site, [{"plate": plate, "well": well, "well_id": well_id,
                                           "site": site, "grid_axes": grid_axes, "shape": shape}
                                          for site in site_list]))):
                    tuned_sites[site] = found
                    counts[i], shuffled_grid[i] = found.pop("counts"), found.pop("shuffled")
                    if using_never:
                        for key, value in found.pop("never").items():
                            never_grid[key][i] = value
                    if found["frame"] is not None:
                        site_frames[site] = found["frame"]
                    site_cells_n[site] = found["cells_n"]
                    say(f"prefix_decode {plate} {well_id} site {site}: {found['candidates']} spot "
                        f"candidates scored over {int(np.prod(shape))} settings")
                tune_args = dict(
                    k=counted_k, scale=chosen["ops_fdr_scale"],
                    fdr_max=chosen["ops_prefix_fdr_target_pct"],
                    tune_fraction=float(settings.get("ops_decode_auto_tune_fraction") or 0.5),
                    seed=int(settings.get("ops_decode_auto_seed") or 0), **options)
                if shuffles:
                    shuffled_grid /= float(len(shuffles))
                if calibration:
                    from .ops_decode import _never_payload

                    never = _never_payload(never_grid, never_context) if using_never else None
                    choice = calibrate_fdr_scale(
                        counts, shuffled_grid, [site_cells_n[s] for s in site_list], site_list,
                        well_axes, method=calibration_method, never=never,
                        error_model=chosen.get("ops_never_error_model", "distance_2"), **tune_args)
                    scale = choice["fdr_scale"]
                    for i, site in enumerate(site_list):
                        site_shuffled[site] = float(shuffled_grid[(i,) + tuple(choice["index"])])
                else:
                    choice = tune_thresholds(
                        counts, [site_cells_n[s] for s in site_list], site_list, well_axes,
                        **tune_args)
                if shuffles:
                    for i, site in enumerate(site_list):
                        site_shuffled[site] = float(shuffled_grid[(i,) + tuple(choice["index"])])
                stem = f"threshold_tuning_{plate}_{well_id}"
                paths = write_tuning_curve(choice, folder, stem,
                                           title=f"{plate} {well_id}: prefix decode tuning")
                best = choice["chosen"]
                well_mode = (("raw" if best["read_mode"] == 1.0 else "log")
                             if read_mode == "auto" else read_mode)
                mode_record = {"read_mode": well_mode} if read_mode != "log" else {}
                if small_well:
                    mode_record = {**mode_record, "small_well_floor": SMALL_WELL_FLOOR,
                                   "small_well_sites": len(site_list)}
                with open(os.path.join(folder, f"{stem}.json"), "w", encoding="utf-8") as handle:
                    json.dump({"plate": plate, "well": well_id,
                               **{key: value for key, value in choice.items() if key != "grid"},
                               **mode_record, "paths": paths}, handle, indent=1, default=str)
                tuned[f"{plate}_{well_id}"] = {**{key: choice[key] for key in (
                    "chosen", "auto_met", "fdr_lowest", "tune", "report", "all_fields")},
                    **mode_record}
                if calibration:
                    tuned[f"{plate}_{well_id}"].update(
                        {"fdr_scale": choice["fdr_scale"], "calibration": choice["calibration"]})
                say(f"prefix_decode {plate} {well_id}: tuned {choice['chosen']}, report sites "
                    f"{choice['report']['genotyped_pct']} % genotyped, FDR "
                    f"{choice['report']['fdr_per_100']} %")
                well_lines.append(_well_choice_line(plate, well_id, choice, well_mode, read_mode))
                if small_well:
                    well_lines[-1] += (f"; small well ({len(site_list)} sites): read-quality floor "
                                       f"kept at {SMALL_WELL_FLOOR}")
            if run["cache_floor"] is not None:
                _open_cache_folder(os.path.join(run["destination"], well_id, "decode_cache"))
            site_task = {"plate": plate, "well": well, "well_id": well_id, "scale": scale}
            if tuning:
                site_task.update(best=best, well_mode=well_mode)
            for site, found in zip(site_list, _each_site(
                    run, _call_site, ({**site_task, "site": site, "tuned": tuned_sites.pop(site, None),
                                       "shuffled": site_shuffled.get(site, 0.0)}
                                      for site in site_list))):
                reads, cells = found["reads"], found["cells"]
                site_cycles[site] = found["cycle_information"]
                if found["frame"] is not None:
                    site_frames[site] = found["frame"]
                if plan["multi"]:
                    site_counts, site_table = found["multiplicity"]
                    for key, value in site_counts.items():
                        well_multi[key] = well_multi.get(key, 0) + int(value)
                    multi_cells += int(found["cells_n"] or len(cells))
                    multi_rows.append(site_table)
                site_rows.append(found["row"])
                say(f"prefix_decode {plate} {well_id} site {site}: {len(reads)} reads, "
                    f"{len(cells)} cells")
                site_reads[site] = reads
                site_cells[site] = cells
            checked = _write_cycle_report(folder, plate, well_id, site_cycles,
                                         stem=f"{plate}_{well_id}",
                                         channels=list(pinned["cpg_sbs_bases"]), masks=True, log=say)
            if checked is not None:
                cycle_reports[f"{plate}_{well_id}"] = checked
            reads_all = pd.concat([site_reads.pop(s) for s in site_list], ignore_index=True)
            cells_all = pd.concat([site_cells.pop(s) for s in site_list], ignore_index=True)
            write_table(reads_all, os.path.join(folder, f"reads_{plate}_{well_id}.parquet"),
                        canonicalise=False)
            write_table(cells_all, os.path.join(folder, f"cells_{plate}_{well_id}.csv"),
                        canonicalise=False)
            if plan["multi"]:
                multi_paths[f"{plate}_{well_id}"] = _write_multiplicity(
                    folder, plate, well_id, well_multi, multi_cells, multi_rows,
                    chosen["ops_multi_guide_min_reads"])
                say(f"prefix_decode {plate} {well_id}: "
                    f"{multi_paths[f'{plate}_{well_id}']['multi_guide_cells']} multi-guide cells "
                    f"(ops_keep_multi_guide_cells)")
            if decoy_k > 0:
                here = [r for r in site_rows if r["plate"] == plate and r["well"] == well_id]
                if calibration and not tuning:
                    choice = _calibrate_fixed(here, chosen, counted_k, settings, options,
                                              never_context=never_context)
                    scale = choice["fdr_scale"]
                    for r in here:
                        r.update({"fdr_pct": fdr(r["cells_real"], r["cells_decoy"], counted_k, scale),
                                  "fdr_scale": scale})
                stats = pd.DataFrame([{"nuclei": r["cells_in_labels"],
                                       "assigned_real": r["cells_real"],
                                       "assigned_decoy": r["cells_decoy"]}
                                      for r in here])
                well_fdr[f"{plate}_{well_id}"] = fdr_report(
                    stats, plate=plate, well=well_id, k=counted_k, scale=scale,
                    calibration=choice["calibration"] if calibration else None,
                    derivation=chosen["ops_fdr_scale_derivation"])
                if "ops_decoy_rule" in chosen:
                    _report_multiplicity(well_fdr[f"{plate}_{well_id}"], decoy_k, counted_k)
                if item_949:
                    well_fdr[f"{plate}_{well_id}"].update(_well_report_949(
                        here, decoy_k=counted_k, scale=scale, nearmiss_k=counted_nearmiss,
                        entered_scale=chosen["ops_fdr_scale"],
                        choice=choice if calibration else None))
                    if calibration:
                        calibrated[f"{plate}_{well_id}"] = {
                            "fdr_scale": scale, "calibration": choice["calibration"]}
                well_fdr[f"{plate}_{well_id}"]["decoy_calls"] = _prefix_decoy_calls(
                    cells_all, matching, rule=_chosen_decoy_rule(chosen), k=counted_k, scale=scale,
                    real=well_fdr[f"{plate}_{well_id}"]["assigned"],
                    calibrated=calibration and calibration_method.startswith("never"))
                _warn_one_decoy(f"{plate} {well_id}", well_fdr[f"{plate}_{well_id}"]["decoy_calls"])
                if report_shuffles and not calibration:
                    from .ops_decode import shuffle_call_rate

                    well_fdr[f"{plate}_{well_id}"].update(shuffle_call_rate(
                        [r["shuffle_called"] for r in here], [r["cells_in_labels"] for r in here]))
                if using_never:
                    _write_calibration_report(folder, plate, well_id, choice['calibration'],
                                               csv=False, log=say)
                with open(os.path.join(folder, f"fdr_{plate}_{well_id}.json"), "w",
                          encoding="utf-8") as handle:
                    json.dump(well_fdr[f"{plate}_{well_id}"], handle, indent=1)
            if calibration_method.startswith("never") and decoy_k < 1:
                fallback = {"method": "none", "requested_method": calibration_method,
                            "status": "no_decoys", "entered_scale": scale, "scale": scale,
                            "rounds": [], "converged": False}
                _write_calibration_report(folder, plate, well_id, fallback, csv=False, log=say)
            all_cells.append(cells_all)
            if minority:
                here_rescued = sum(r["cells_minority_rescued"] for r in site_rows
                                   if r["plate"] == plate and r["well"] == well_id)
                rescued_wells[f"{plate}_{well_id}"] = int(here_rescued)
                say(f"prefix_decode {plate} {well_id}: the minority-read rule "
                    f"(ops_prefix_minority_min_reads {minority_k}) rescued {here_rescued} "
                    f"genotyped cells")
            if site_frames:
                write_table(pd.DataFrame([{"plate": plate, "well": well_id, "site": int(site), **found}
                                          for site, found in sorted(site_frames.items())]),
                            os.path.join(folder, f"label_frame_{plate}_{well_id}.csv"),
                            canonicalise=False)
                checks = pd.Series([found.get("check", "") for found in site_frames.values()])
                uncovered = sum(int(found.get("cells_uncovered", 0)) for found in site_frames.values())
                say(f"prefix_decode {plate} {well_id}: the sequencing crops under the painting "
                    f"fields read on {len(site_frames)} sites (cpg_align_source "
                    f"{chosen['cpg_align_source']}; shift check "
                    f"{ {str(k): int(v) for k, v in checks.value_counts().sort_index().items()} }); {uncovered} painting cells "
                    "lie on no sequencing crop")
                if f"{plate}_{well_id}" in well_fdr:
                    well_fdr[f"{plate}_{well_id}"]["cells_without_sequencing"] = int(uncovered)
                    with open(os.path.join(folder, f"fdr_{plate}_{well_id}.json"), "w",
                              encoding="utf-8") as handle:
                        json.dump(well_fdr[f"{plate}_{well_id}"], handle, indent=1)
            well_seconds[f"{plate}_{well_id}"] = round(time.perf_counter() - well_started, 1)
    summary = pd.DataFrame(site_rows)
    decoded = {(str(p), str(w)) for p, w in index[["plate", "well_id"]].drop_duplicates()
               .itertuples(index=False)}
    _write_well_summary(summary, os.path.join(folder, "site_summary.csv"), decoded,
                        ["plate", "well", "site"])
    cells = pd.concat(all_cells, ignore_index=True) if all_cells else pd.DataFrame()
    called = cells[cells["quality"].isin(("perfect", "great"))] if len(cells) else cells
    if len(called) and "decoy" in called.columns:
        called = called[~called["decoy"].astype(bool)]
    per_guide = (called.groupby(["plate", "well", "guide", "gene"]).size().rename("cells")
                 .reset_index() if len(called)
                 else pd.DataFrame(columns=["plate", "well", "guide", "gene", "cells"]))
    per_gene = (called.groupby(["plate", "well", "gene"]).size().rename("cells").reset_index()
                if len(called) else pd.DataFrame(columns=["plate", "well", "gene", "cells"]))
    _write_well_summary(per_guide, os.path.join(folder, "cells_per_guide.csv"), decoded,
                        ["plate", "well", "guide", "gene"])
    _write_well_summary(per_gene, os.path.join(folder, "cells_per_gene.csv"), decoded,
                        ["plate", "well", "gene"])
    totals = {key: int(summary[key].sum()) for key in
              ("reads", "exact", "corrected", "ambiguous", "collision", "out_of_library")} \
        if len(summary) else {}
    out = {"folder": folder, "library": library.summary, "sites": int(len(summary)),
           "totals": totals, "cells": int(len(cells)), "called_cells": int(len(called)),
           "seconds": round(time.perf_counter() - started, 1)}
    out["rule"] = {**prefix_rule(settings, bases=pinned["cpg_sbs_bases"],
                                 read_mode="raw" if read_mode == "auto" else read_mode),
                   "read_mode": read_mode}
    if ring_note:
        out["ring_skipped"] = RING_SKIPPED
    if not legacy:
        out.update({"seconds_per_well": well_seconds, "fdr": well_fdr, "tuning": tuned})
    if cycle_reports:
        out["cycle_information"] = cycle_reports
    if calibration:
        out["calibration"] = calibrated
    if minority:
        out["minority_rescued"] = rescued_wells
    if plan["multi"]:
        out["multi_guide"] = multi_paths
    if well_lines:
        out["well_choices"] = well_lines
        for line in well_lines:
            say(line)
    return out


def _well_key(plate: Any, well: Any) -> Tuple[str, str]:
    """The ``(plate, well)`` pair of a summary row; a missing well (a plate-level row) is ``''``."""
    return (str(plate), "" if well is None or well != well else str(well))


def _write_well_summary(frame: pd.DataFrame, path: str, wells: Iterable[Tuple[str, Any]],
                        order: Sequence[str]) -> None:
    """Write a per-run table, keeping the rows of the wells this run did not make (items 1229, 1231).

    The one writer of every per-plate table a run makes for its own wells: a
    cropped-site plate is decoded one well per run, and each run replaces
    only the rows of its own wells, so ``site_summary.csv``,
    ``cells_per_guide.csv``, ``cells_per_gene.csv`` and the stress-test table
    hold every well. The file is read again under a lock beside it, so
    two runs finishing together keep each other's rows. A file written before
    item 1229 (no ``plate`` and ``well`` columns) is replaced.

    :param frame: this run's rows, with ``plate`` and ``well`` columns.
    :param path: the table file.
    :param wells: the ``(plate, well)`` pairs this run made; a well of None
        names the plate-level rows.
    :param order: the columns the rows are sorted by.
    """
    from .ops_engine import _report_lock
    from .tabular import read_table, write_table

    folder = os.path.dirname(os.path.abspath(path))
    with _report_lock(os.path.join(folder, f".{os.path.basename(path)}.lock")):
        if os.path.isfile(path):
            old = read_table(path, canonicalise=False, report=None)
            if {"plate", "well"} <= set(old.columns) and len(old):
                ran = {_well_key(p, w) for p, w in wells}
                keep = [_well_key(p, w) not in ran for p, w in zip(old["plate"], old["well"])]
                frame = pd.concat([old[keep], frame], ignore_index=True) if len(frame) else old[keep]
        if len(frame) and set(order) <= set(frame.columns):
            frame = frame.sort_values(list(order), kind="stable").reset_index(drop=True)
        write_table(frame, path, canonicalise=False)


def _site_row(reads: pd.DataFrame, *, plate: str, well_id: str, site: int,
              chosen: Mapping[str, Any], method: str, class_names: Sequence[str],
              labelled: bool, n_labelled: Optional[int], decoy_k: int, nearmiss_k: int,
              scale: float, shuffled: Optional[float],
              weighting: Optional[Mapping[str, Any]] = None,
              sort: Optional[str] = None) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """One site's cell calls and its ``site_summary.csv`` row.

    :func:`run_prefix_decode` and the parameter grid (item 960,
    :mod:`spacr.ops_grid_search`) both call this, so a grid point counts its
    cells exactly as a run at that setting does.

    :param reads: the site's reads with ``plate``, ``well`` and ``site``.
    :param plate: the plate.
    :param well_id: the normalised well id.
    :param site: the site.
    :param chosen: from :func:`prefix_settings`; read for
        ``ops_quality_min_reads`` and ``ops_prefix_minority_min_reads``
        (item 967).
    :param method: the quality method.
    :param class_names: the method's quality classes.
    :param labelled: whether the site has cell labels.
    :param n_labelled: the labelled cells, or None.
    :param decoy_k: decoys per prefix.
    :param nearmiss_k: near-miss decoys per prefix.
    :param scale: the decoy FDR scale.
    :param shuffled: the shuffle-called cells with the shuffle calibration,
        else None.
    :param weighting: the item-988 read-weight arguments of
        :func:`prefix_cell_calls` under ``'weighted_majority'``; None or
        empty for none.
    :param sort: ``ops_call_sort`` (item 961); None keeps the decode's own rule.
    :returns: ``(row, cells)``.
    """
    from .ops_decode import fdr

    minority_k = int(chosen.get("ops_prefix_minority_min_reads") or 0)
    cells = _prefix_cell_calls(reads, min_reads=chosen["ops_quality_min_reads"],
                               method=method, sort=sort, minority_min_reads=minority_k,
                               **(weighting or {}))
    if decoy_k > 0:
        cells = _flag_decoy_cells(cells, nearmiss=nearmiss_k > 0)
    classes = cells["quality"].value_counts() if len(cells) else {}
    row = {"plate": plate, "well": well_id, "site": int(site),
           **read_fractions(reads), "labels": labelled,
           "cells_with_reads": int(len(cells)),
           "cells_with_exact_read": int(cells["has_exact_read"].sum())
           if len(cells) else 0,
           **{f"cells_{name}": int(classes.get(name, 0)) if len(cells) else 0
              for name in class_names}}
    if minority_k > 1:
        rescued = cells["minority_rescued"].astype(bool) if len(cells) else None
        if rescued is not None and "decoy" in cells.columns:
            rescued = rescued & ~cells["decoy"].astype(bool)
        row["cells_minority_rescued"] = int(rescued.sum()) if rescued is not None else 0
    if decoy_k > 0:
        if n_labelled is None or not labelled:
            n_labelled = int(len(cells))
        hit = cells[cells["quality"].isin(("perfect", "great"))] if len(cells) \
            else cells
        real = int((~hit["decoy"].astype(bool)).sum()) if len(hit) else 0
        far = (hit["decoy_class"].eq("far") if "decoy_class" in hit.columns
               else hit["decoy"].astype(bool)) if len(hit) else None
        decoy = int(far.sum()) if far is not None else 0
        row.update({"cells_in_labels": int(n_labelled), "cells_real": real,
                    "cells_decoy": decoy,
                    "fdr_pct": fdr(real, decoy, decoy_k, scale)})
        if nearmiss_k > 0:
            near = int(hit["decoy_class"].eq("nearmiss").sum()) if len(hit) else 0
            row.update({"cells_decoy_nearmiss": near,
                        "fdr_nearmiss_pct": fdr(real, near, nearmiss_k, 1.0)})
        if shuffled is not None:
            row.update({"shuffle_called": shuffled,
                        "shuffle_call_rate_pct": 100.0 * shuffled
                        / max(int(n_labelled), 1),
                        "fdr_scale": scale})
    return row, cells


def _prefix_read_mode(settings: Mapping[str, Any], chosen: Mapping[str, Any]) -> str:
    """The read mode of a spacer-prefix run (item 966).

    An empty ``ops_read_mode`` takes the spacer-prefix decode's own default:
    ``'auto'`` while ``ops_prefix_threshold_tuning`` is ``'per_well_decoy'``,
    since auto chooses the read from the tuning's decoy calls, and ``'log'``
    otherwise. The OPS barcode decode reads an empty value as ``'log'``
    (:func:`spacr.ops_sbs._read_mode_setting`), so the two decodes share the
    setting but not its default.

    :param settings: the run's settings.
    :param chosen: from :func:`prefix_settings`.
    :returns: ``'log'``, ``'raw'`` or ``'auto'``.
    :raises ValueError: for an unknown read mode.
    """
    from .ops_sbs import _read_mode_setting

    value = settings.get("ops_read_mode")
    if value is None or str(value).strip().lower() in ("", "none"):
        return "auto" if chosen["ops_prefix_threshold_tuning"] == "per_well_decoy" else "log"
    return _read_mode_setting(settings)


def _well_choice_line(plate: str, well_id: str, choice: Mapping[str, Any], well_mode: str,
                      read_mode: str) -> str:
    """One run-summary line for a tuned well (item 966).

    :param plate: the plate.
    :param well_id: the well.
    :param choice: :func:`spacr.ops_decode.tune_thresholds`'s result.
    :param well_mode: the read the well was decoded with.
    :param read_mode: the run's read mode (``'auto'`` chose ``well_mode``).
    :returns: the read mode and thresholds chosen and the decoy FDR of the
        tuning and the report half of the sites, as written to
        ``threshold_tuning_<plate>_<well_id>.json``.
    """
    best = choice["chosen"]
    tune, report = choice.get("tune") or {}, choice.get("report") or {}
    how = "chosen by auto" if read_mode == "auto" else "as set"
    tune_fdr, report_fdr = _fdr_text(tune.get("fdr_per_100")), _fdr_text(report.get("fdr_per_100"))
    return (f"prefix_decode {plate} {well_id} choice: read {well_mode} ({how}), read threshold "
            f"{best.get('ops_read_threshold')}, read quality "
            f"{best.get('ops_prefix_min_read_quality')}, mismatches "
            f"{best.get('ops_prefix_max_distance')}; decoy FDR {tune_fdr} % on the "
            f"{len(choice.get('tune_sites') or [])} tuning sites, {report_fdr} % on the "
            f"{len(choice.get('report_sites') or [])} report sites; target met "
            f"{choice.get('auto_met')}" + _weight_choice_text(best))


def _weight_choice_text(best: Mapping[str, Any]) -> str:
    """The weight settings a tuned weighted-majority well chose, for its summary line (item 988).

    :param best: the tuner's chosen setting.
    :returns: an empty string unless the setting has the weight axes.
    """
    if WEIGHT_GRID_KEYS[0] not in best:
        return ""
    length = float(best[WEIGHT_GRID_KEYS[0]])
    return (f"; weighted majority: decay length {length if length > 0 else 'off'}, "
            f"neighbour discount {best[WEIGHT_GRID_KEYS[1]]}, quality term "
            f"{'on' if best[WEIGHT_GRID_KEYS[2]] else 'off'}")


def _fdr_text(value: Any) -> str:
    """A decoy FDR in % to three decimals for a run-summary line, or 'n/a' (item 966).

    :param value: the FDR, or None.
    :returns: the text.
    """
    return "n/a" if value is None else f"{float(value):.3f}"


def _prefix_opportunities(prefixes, called, profiles):
    """Reduce selected real prefix winners to the shared distance-shell opportunities.

    :param prefixes: one production prefix per candidate cell.
    :param called: boolean mask selecting real called cells.
    :param profiles: aligned guide profiles from ``ops_decode._never_context``.
    :returns: twelve scalar opportunity totals from the selected winners.
    """
    from .ops_decode import _opportunity_index, _opportunity_totals

    index = _opportunity_index(tuple(profiles['guides']))
    real = [str(prefix) for prefix, keep in zip(prefixes, called) if keep]
    return _opportunity_totals(real, {name: values for name, values in profiles.items()
                                      if name != 'guides'}, index)


def _prefix_never_context(library, matching, chosen):
    """Wrap the shared independent never sets in the existing prefix whitelist type.

    :param library: the production prefix library with its cycle mask applied.
    :param matching: the production whitelist carrying far decoys.
    :param chosen: validated decode settings, including never-control options.
    :returns: the shared profiles and metadata, named control whitelists and
        independent match memos. Each control replaces the far decoys.
    """
    from .ops_decode import _never_context

    far = tuple(sorted(key for key, value in matching.callable_keys.items()
                       if value[1] == DECOY_GENE))
    context = _never_context(tuple(sorted(library.keys)), far,
                             chosen['ops_never_barcode_k'], chosen['ops_never_barcode_seed'],
                             chosen['ops_never_barcode_sets'], _chosen_decoy_rule(chosen),
                             tuple(library.positions))
    return {**context,
            'whitelists': {name: _with_prefix_decoys(library, data['barcodes'])
                           for name, data in context['controls'].items()},
            'memos': {}}


def _prefix_never_counts(reads, context, *, quality, distance, metric,
                         method, minority_k, plan, chosen, neighbours, sort=None):
    """Count production opportunities and control calls with the same prefix voters.

    :param reads: all reads at the selected detection threshold, before mismatch filtering.
    :param context: shared controls and prefix wrappers from ``_prefix_never_context``.
    :param quality: minimum read quality.
    :param distance: maximum correction distance.
    :param metric: existing prefix matching metric.
    :param method: existing cell vote method.
    :param minority_k: existing minority-read rule.
    :param plan: existing weighted-grid plan.
    :param chosen: validated prefix settings.
    :param neighbours: existing touching-cell pairs, or None.
    :param sort: optional production cell-call sort.
    :returns: production counts and the opportunity/control grids over any
        weight axes. Control calls never replace production calls.
    """
    base = _setting_counts(_at_setting(reads, quality, distance), method, minority_k,
                           plan, chosen, neighbours, opportunity_profiles=context['profiles'], sort=sort)
    out = dict(base['opportunities'])
    for name, library in context['whitelists'].items():
        control = _shuffle_frame(reads, library, context['memos'].setdefault((name, distance), {}),
                                  metric=metric, max_distance=distance)
        counts = np.asarray(_setting_counts(_at_setting(control, quality, distance),
                                            method, minority_k, plan, chosen, neighbours, sort=sort))
        out[f'never{name[-1]}_calls'] = counts[..., 1]
        out[f'real_calls_{name.lower()}'] = counts[..., 0]
    return {'counts': base['counts'], 'never': out}


def _shuffle_frame(reads: pd.DataFrame, shuffled_lib: PrefixLibrary, memo: Dict[str, tuple], *,
                   metric: str, max_distance: int) -> pd.DataFrame:
    """A site's reads matched against one shuffled whitelist instead of the library (item 949).

    :param reads: rows with ``y``, ``x``, ``cell``, ``quality`` and ``read``.
    :param shuffled_lib: from :func:`shuffled_library`.
    :param memo: the run's match memo for that whitelist.
    :param metric: the match metric.
    :param max_distance: the largest distance matched.
    :returns: the positions and qualities, and the nucleus distance when
        the reads carry one (item 988), with :func:`match_prefix_reads`'s
        columns against the shuffled whitelist (every key calls ``'control'``).
    """
    matched = _matched_rows(list(reads["read"]), shuffled_lib, memo, metric=metric,
                            max_distance=int(max_distance))
    kept = ["y", "x", "cell", "quality"] + [key for key in ("nuc_gap_px", "peak")
                                                    if key in reads.columns]
    return pd.concat([reads[kept].reset_index(drop=True), matched], axis=1)


def _prefix_decoy_calls(cells: pd.DataFrame, matching: PrefixLibrary, *, rule: _DecoyRule, k,
                        scale: float, real: int, calibrated: bool) -> Dict[str, Any]:
    """:func:`spacr.ops_decode._decoy_call_report` of the called cells of one well (item 1267).

    :param cells: the well's cell table, with ``prefix``, ``gene``, ``decoy`` and
        ``quality``.
    :param matching: the whitelist with its decoys.
    :param rule: the decoy rule of the run.
    :param k: decoys per prefix of the reported rate.
    :param scale: its FDR scale.
    :param real: its real calls.
    :param calibrated: whether the scale was measured against these calls.
    :returns: the report.
    """
    from .ops_decode import _decoy_call_report

    decoys = [key for key, value in matching.callable_keys.items() if value[1] == DECOY_GENE]
    hit = cells[cells["quality"].isin(("perfect", "great")) & cells["decoy"].astype(bool)] \
        if len(cells) else cells
    calls = {str(name): int(n) for name, n in hit["prefix"].value_counts().items()
             if matching.callable_keys.get(name, ("", ""))[1] == DECOY_GENE} if len(hit) else {}
    return _decoy_call_report(calls, real=real, k=k, scale=scale, decoys=decoys, rule=rule,
                             positions=matching.positions, calibrated=calibrated,
                             guides_under_rule=matching.summary.get("guides_under_rule"))


def _calibrate_fixed(rows: Sequence[Mapping[str, Any]], chosen: Mapping[str, Any], decoy_k: int,
                     settings: Mapping[str, Any], options: Mapping[str, Any], *,
                     never_context=None) -> Dict[str, Any]:
    """The selected FDR calibration of a well decoded at the entered thresholds (item 949).

    :param rows: the well's site summary rows (``site``, ``cells_in_labels``,
        ``cells_real``, ``cells_decoy``, ``shuffle_called``).
    :param chosen: from :func:`prefix_settings`.
    :param decoy_k: decoys per prefix.
    :param settings: read for ``ops_decode_auto_tune_fraction`` and
        ``ops_decode_auto_seed``.
    :param options: the shared tuning options (``ci`` and the objective).
    :param never_context: shared control metadata when rows carry never counts
        and opportunities; None for the existing shuffle method.
    :returns: :func:`spacr.ops_decode.calibrate_fdr_scale` on a one-setting
        grid, so the scale is set on the tuning half of the sites and the
        other half reports.
    """
    from .ops_decode import _SHELL_KEYS, calibrate_fdr_scale, _never_payload

    counts = np.array([[r["cells_real"], r["cells_decoy"]] for r in rows],
                      np.int64).reshape(len(rows), 1, 1, 1, 2)
    shuffled = np.array([r["shuffle_called"] for r in rows], float).reshape(len(rows), 1, 1, 1)
    axes = [("ops_read_threshold", [chosen["ops_read_threshold"]]),
            ("ops_prefix_min_read_quality", [chosen["ops_prefix_min_read_quality"]]),
            ("ops_prefix_max_distance", [float(chosen["ops_prefix_max_distance"])])]
    never = None
    if never_context is not None:
        keys = ['never2_calls', 'opp2_N2', 'opp2_L', 'opp1_L', 'real_calls_n2']
        if chosen['ops_never_barcode_sets'] == 'n1_n2':
            keys += ['never1_calls', 'opp1_N1', 'real_calls_n1']
        if chosen.get("ops_never_error_model", "distance_2") != "distance_2":
            keys += [key for key in _SHELL_KEYS
                     if chosen['ops_never_barcode_sets'] == 'n1_n2' or not key.endswith('N1')]
        never = {key: np.array([r[key] for r in rows], float).reshape(len(rows), 1, 1, 1)
                 for key in keys}
        never = _never_payload(never, never_context)
    return calibrate_fdr_scale(
        counts, shuffled, [r["cells_in_labels"] for r in rows], [r["site"] for r in rows],
        axes, k=decoy_k, scale=chosen["ops_fdr_scale"],
        fdr_max=chosen["ops_prefix_fdr_target_pct"],
        tune_fraction=float(settings.get("ops_decode_auto_tune_fraction") or 0.5),
        seed=int(settings.get("ops_decode_auto_seed") or 0),
        method=chosen["ops_prefix_fdr_calibration"], never=never,
        error_model=chosen.get("ops_never_error_model", "distance_2"), **options)


def _well_report_949(rows: Sequence[Mapping[str, Any]], *, decoy_k: int, scale: float,
                     nearmiss_k: int, entered_scale: float,
                     choice: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The item-949 keys of a well's FDR report: intervals, near-miss decoys, shuffle rate.

    :param rows: the well's site summary rows.
    :param decoy_k: far decoys per prefix.
    :param scale: the FDR scale used.
    :param nearmiss_k: near-miss decoys per prefix (0 for none).
    :param entered_scale: ``ops_fdr_scale``.
    :param choice: the calibration's result, or None without one.
    :returns: ``fdr_ci95`` (site bootstrap, :data:`spacr.ops_decode._AUTO_REPS`
        resamples, seed 1); with near-miss decoys ``assigned_decoy_nearmiss``,
        ``nearmiss_decoy_k``, ``fdr_nearmiss_per_100`` and its interval; with
        a calibration ``fdr_calibration``, ``fdr_scale_entered``,
        :func:`spacr.ops_decode.shuffle_call_rate`'s keys,
        ``shuffle_limit_pct`` (1.5 times the FDR), ``shuffle_le_limit`` and
        ``calibration``.
    """
    from .ops_decode import (SHUFFLE_FDR_RATIO, _AUTO_BOOT_SEED, _AUTO_REPS,
                             _bootstrap_rows, fdr, shuffle_call_rate)

    real = np.array([r["cells_real"] for r in rows], float)
    decoy = np.array([r["cells_decoy"] for r in rows], float)
    draws = _bootstrap_rows(len(rows), _AUTO_REPS, _AUTO_BOOT_SEED) if len(rows) > 1 else None
    weights = (np.stack([np.bincount(row, minlength=len(rows)) for row in draws])
               if draws is not None else None)

    def interval(numerator: np.ndarray, k: float, factor: float):
        """The site-bootstrap 95 % interval of a decoy FDR, or None for one site."""
        if weights is None:
            return None
        boot = 100.0 * max(float(factor), 1.0) / float(k) * (weights @ numerator) \
            / np.maximum(weights @ real, 1.0)
        return [round(float(np.percentile(boot, 2.5)), 4),
                round(float(np.percentile(boot, 97.5)), 4)]

    out: Dict[str, Any] = {"fdr_ci95": interval(decoy, decoy_k, scale)}
    if nearmiss_k > 0:
        near = np.array([r["cells_decoy_nearmiss"] for r in rows], float)
        out.update({"assigned_decoy_nearmiss": int(near.sum()),
                    "nearmiss_decoy_k": (int(nearmiss_k) if nearmiss_k == int(nearmiss_k)
                                         else round(float(nearmiss_k), 6)),
                    "fdr_nearmiss_per_100": round(fdr(int(real.sum()), int(near.sum()),
                                                      nearmiss_k, 1.0), 4),
                    "fdr_nearmiss_ci95": interval(near, nearmiss_k, 1.0)})
    if choice is not None:
        rate = shuffle_call_rate([r["shuffle_called"] for r in rows],
                                 [r["cells_in_labels"] for r in rows])
        limit = SHUFFLE_FDR_RATIO * fdr(int(real.sum()), int(decoy.sum()), decoy_k, scale)
        out.update({"fdr_calibration": choice["calibration"]["method"], "fdr_scale_entered": float(entered_scale),
                    **rate, "shuffle_limit_pct": limit,
                    "shuffle_le_limit": bool(rate["shuffle_call_rate_pct"] <= limit),
                    "calibration": choice["calibration"]})
    return out


#: The item-942 keys of :func:`prefix_settings`, left out of
#: ``quality_classes.json`` while every one is off, so such a run writes
#: what it wrote before.
_ITEM_942_KEYS = ("ops_prefix_decoy_k", "ops_prefix_decoy_seed", "ops_fdr_scale",
                  "ops_fdr_scale_derivation",
                  "ops_prefix_min_read_quality", "ops_prefix_threshold_tuning",
                  "ops_prefix_fdr_target_pct", "ops_prefix_tuning_grid")

#: The item-949 keys of :func:`prefix_settings`, left out of
#: ``quality_classes.json`` while both are off, so such a run writes what it
#: wrote before.
_ITEM_949_KEYS = ("ops_prefix_nearmiss_decoy_k", "ops_prefix_fdr_calibration",
                  "ops_never_barcode_k", "ops_never_barcode_seed", "ops_never_barcode_sets",
                  "ops_never_error_model")

#: The item-967 key of :func:`prefix_settings`, left out of
#: ``quality_classes.json`` while the minority-read rule is off, so such a
#: run writes what it wrote before.
_ITEM_967_KEYS = ("ops_prefix_minority_min_reads",)

#: The item-988 keys of :func:`prefix_settings`, left out of
#: ``quality_classes.json`` unless the weighted majority or the multi-guide
#: table is on, so such a run writes what it wrote before.
_ITEM_988_KEYS = ("ops_prefix_distance_weight", "ops_prefix_distance_decay_px",
                  "ops_prefix_distance_interior_px", "ops_prefix_distance_min_weight",
                  "ops_prefix_weighted_quality", "ops_prefix_weighted_min_share",
                  "ops_read_neighbour_discount", "ops_prefix_nuclei_masks",
                  "ops_keep_multi_guide_cells", "ops_multi_guide_min_reads")

#: The small-well guard's key (item 982), left out of
#: ``quality_classes.json`` while it is 0 (off).
_SMALL_WELL_KEYS = ("ops_prefix_tuning_min_sites",)


def _small_well_axes(axes: Sequence[Tuple[str, Sequence[float]]], n_sites: int,
                     min_sites: int) -> Tuple[List[Tuple[str, List[float]]], bool]:
    """The tuning axes of one well under the small-well guard (item 982).

    :param axes: from :func:`_tuning_axes` (read threshold, read-quality
        floor, mismatches and, under item 988, the weight axes).
    :param n_sites: the well's sites.
    :param min_sites: ``ops_prefix_tuning_min_sites``; 0 is off.
    :returns: ``(axes, guarded)``: with fewer than ``min_sites`` sites the
        read-quality floor axis holds :data:`SMALL_WELL_FLOOR` only and
        ``guarded`` is True; otherwise ``axes`` unchanged and False.
    """
    if min_sites <= 0 or n_sites >= min_sites:
        return [(name, list(values)) for name, values in axes], False
    return [(name, [SMALL_WELL_FLOOR] if name == "ops_prefix_min_read_quality"
             else list(values)) for name, values in axes], True


#: The cell rules of the matched-FDR sweep (item 955), from least to most
#: strict: ``'maxcount'`` keeps a cell whose top barcode has more matched
#: reads than any other, ``'purity50'`` also needs half of the cell's matched
#: reads on it, and ``'purity100'`` needs every matched read on one barcode.
FDR_SWEEP_RULES = ("maxcount", "purity50", "purity100")

_SWEEP_DEFAULTS: Dict[str, Any] = {
    "ops_fdr_sweep_targets": [0.5, 1.0, 2.0, 5.0],
    "ops_fdr_sweep_max_distance": [0, 1],
    "ops_fdr_sweep_min_reads": [1, 2, 3],
    "ops_fdr_sweep_rules": list(FDR_SWEEP_RULES),
    "ops_fdr_sweep_quality_quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "ops_fdr_sweep_bootstrap": 2000,
    "ops_fdr_sweep_seed": 0,
    "ops_fdr_sweep_shuffle_seeds": [0, 1, 2],
}

_SWEEP_KEY = ["method", "max_d", "min_reads", "rule", "qmin"]


def _sweep_list(value: Any, kind: Callable[[Any], Any]) -> List[Any]:
    """A list setting of the sweep, from a list or a comma-separated string.

    :param value: the setting's value.
    :param kind: the type of each element.
    :returns: the elements, in the order given.
    """
    if isinstance(value, str):
        value = [part for part in value.replace(";", ",").split(",") if part.strip()]
    return [kind(part.strip()) if isinstance(part, str) else kind(part) for part in value]


def _sweep_settings(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """The item-955 sweep settings, checked and with defaults filled in.

    :param settings: the OPS settings.
    :returns: the normalised ``ops_fdr_sweep_*`` values and the decoy and
        match settings the sweep uses.
    :raises ValueError: for an empty or invalid grid, an unknown rule, a
        quantile outside (0, 1), fewer than one bootstrap replicate or no
        decoys.
    """
    from .ops_decode import _decoy_rule
    from .settings import decoy_seed

    value = {key: (settings.get(key) if settings.get(key) not in (None, "", [])
                   else default) for key, default in _SWEEP_DEFAULTS.items()}
    out = {
        "ops_fdr_sweep_targets": _sweep_list(value["ops_fdr_sweep_targets"], float),
        "ops_fdr_sweep_max_distance": _sweep_list(value["ops_fdr_sweep_max_distance"], int),
        "ops_fdr_sweep_min_reads": _sweep_list(value["ops_fdr_sweep_min_reads"], int),
        "ops_fdr_sweep_rules": [str(rule).strip().lower() for rule in
                                _sweep_list(value["ops_fdr_sweep_rules"], str)],
        "ops_fdr_sweep_quality_quantiles": _sweep_list(
            value["ops_fdr_sweep_quality_quantiles"], float),
        "ops_fdr_sweep_bootstrap": int(value["ops_fdr_sweep_bootstrap"]),
        "ops_fdr_sweep_seed": int(value["ops_fdr_sweep_seed"]),
        "ops_fdr_sweep_shuffle_seeds": _sweep_list(value["ops_fdr_sweep_shuffle_seeds"], int),
        "ops_prefix_decoy_k": int(ops_setting(settings, "ops_prefix_decoy_k")),
        "ops_prefix_decoy_seed": decoy_seed(settings, prefix=True),
        "ops_decoy_rule": _decoy_rule(settings),
        "ops_prefix_metric": str(settings.get("ops_prefix_metric") or "hamming"),
    }
    if not all(out[key] for key in ("ops_fdr_sweep_targets", "ops_fdr_sweep_max_distance",
                                    "ops_fdr_sweep_min_reads", "ops_fdr_sweep_rules")):
        raise ValueError("the FDR sweep needs at least one target, max distance, "
                         "minimum read count and rule")
    if any(not target > 0 for target in out["ops_fdr_sweep_targets"]):
        raise ValueError("ops_fdr_sweep_targets must be above 0 (in %)")
    if any(d < 0 for d in out["ops_fdr_sweep_max_distance"]):
        raise ValueError("ops_fdr_sweep_max_distance must be 0 or more")
    if any(n < 1 for n in out["ops_fdr_sweep_min_reads"]):
        raise ValueError("ops_fdr_sweep_min_reads must be 1 or more")
    unknown = [rule for rule in out["ops_fdr_sweep_rules"] if rule not in FDR_SWEEP_RULES]
    if unknown:
        raise ValueError(f"unknown ops_fdr_sweep_rules {unknown}; choose from "
                         f"{list(FDR_SWEEP_RULES)}")
    if any(not 0 < q < 1 for q in out["ops_fdr_sweep_quality_quantiles"]):
        raise ValueError("ops_fdr_sweep_quality_quantiles must lie between 0 and 1")
    if out["ops_fdr_sweep_bootstrap"] < 1:
        raise ValueError("ops_fdr_sweep_bootstrap must be 1 or more")
    if out["ops_prefix_decoy_k"] < 1:
        raise ValueError("the FDR sweep counts decoy calls; set ops_prefix_decoy_k to 1 or "
                         "more (4 recommended)")
    return out


def _sweep_matched(frame: pd.DataFrame, library: PrefixLibrary, *, metric: str,
                   max_distance: int, decoy: bool) -> pd.DataFrame:
    """One method's reads matched against one whitelist, matched reads only.

    Each distinct read is matched once.

    :param frame: ``site``, ``cell``, ``read`` and ``quality`` per read.
    :param library: the whitelist (with decoys, or a shuffled one).
    :param metric: the match metric.
    :param max_distance: the largest distance matched.
    :param decoy: mark reads whose key is a decoy (gene :data:`DECOY_GENE`);
        False marks none.
    :returns: ``site``, ``cell``, ``prefix``, ``distance``, ``quality`` and
        ``decoy`` of the exact and corrected reads.
    """
    reads = frame["read"].astype(str).to_numpy()
    unique, inverse = np.unique(reads, return_inverse=True)
    matched = match_prefix_reads(list(unique), library, metric=metric,
                                 max_distance=int(max_distance))
    status = matched["status"].to_numpy()[inverse]
    keep = (status == "exact") | (status == "corrected")
    out = pd.DataFrame({
        "site": frame["site"].to_numpy()[keep],
        "cell": frame["cell"].to_numpy()[keep],
        "prefix": matched["prefix"].to_numpy()[inverse][keep],
        "distance": matched["distance"].to_numpy()[inverse][keep],
        "quality": frame["quality"].to_numpy(float)[keep],
        "decoy": (matched["gene"].to_numpy()[inverse][keep] == DECOY_GENE) if decoy
        else np.zeros(int(keep.sum()), bool)})
    return out


#: The core vote's ``min_fraction`` of each sweep rule (item 1127): ``maxcount``
#: calls a unique top barcode, ``purity50`` one that holds half of the reads and
#: ``purity100`` one that holds all of them.
_SWEEP_SHARE = {"maxcount": 0.0, "purity50": 0.5, "purity100": 1.0}


def _sweep_group(matched: pd.DataFrame, max_d: int, qmin: float) -> Tuple[dict, np.ndarray]:
    """One read filter's reads grouped by cell and barcode, for the core vote (item 1127).

    :param matched: from :func:`_sweep_matched`.
    :param max_d: the largest read distance kept.
    :param qmin: the lowest read quality kept; minus infinity keeps all.
    :returns: ``(groups, decoy)``: :func:`spacr.ops_sbs.group_matched_reads` of the
        kept reads (a cell is one object per site) and whether each barcode of
        ``groups['names']`` is a decoy.
    """
    from .ops_sbs import group_matched_reads

    keep = matched["distance"].to_numpy() <= max_d
    if qmin > -np.inf:
        keep &= matched["quality"].to_numpy() >= qmin
    reads = matched[keep]
    obj = (reads["site"].to_numpy(np.int64) << 32) + reads["cell"].to_numpy(np.int64)
    groups = group_matched_reads(obj, reads["prefix"].to_numpy(),
                                 reads["distance"].to_numpy(np.int64))
    flagged = set(reads.loc[reads["decoy"].to_numpy(bool), "prefix"].astype(str))
    return groups, np.array([name in flagged for name in groups["names"]], bool)


def _sweep_site_counts(groups: dict, decoy: np.ndarray, min_reads: int, rule: str,
                       sites: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Real and decoy calls per site: one array vote of the shared core per configuration.

    :param groups: from :func:`_sweep_group`.
    :param decoy: from :func:`_sweep_group`.
    :param min_reads: the top barcode's fewest reads.
    :param rule: one of :data:`FDR_SWEEP_RULES`.
    :param sites: the sites, in output order.
    :returns: ``(real, decoy)`` arrays over ``sites``.
    """
    from .ops_sbs import vote_matched_arrays

    vote = vote_matched_arrays((), (), (), np.zeros(groups["n"]), min_fraction=_SWEEP_SHARE[rule],
                               single_read_quality=0.0, min_support=int(min_reads),
                               groups=groups)
    hit = vote.called
    site = vote.owners[hit] >> 32
    fake = decoy[vote.guide[hit]]
    real = pd.Series(~fake).groupby(site).sum()
    drawn = pd.Series(fake).groupby(site).sum()
    return (real.reindex(list(sites), fill_value=0).to_numpy(np.int64),
            drawn.reindex(list(sites), fill_value=0).to_numpy(np.int64))


def _sweep_strictness(row: Mapping[str, Any]) -> Tuple[float, ...]:
    """A configuration's sort key among equals: stricter first.

    :param row: a pooled grid row.
    :returns: fewer mismatches, more reads, a stricter rule, a higher
        quality cut, in that order, as ascending sort keys.
    """
    return (float(row["max_d"]), -float(row["min_reads"]),
            -float(FDR_SWEEP_RULES.index(row["rule"])), -float(row["qmin"]))


def _sweep_frames(reads: Any) -> Dict[str, pd.DataFrame]:
    """The reads per method, with the columns the sweep reads.

    :param reads: ``{method: frame}`` or one frame with a ``method`` column;
        each frame has ``site``, ``cell`` and ``read`` and may have
        ``quality``.
    :returns: ``{method: frame}`` in the order given, cells above 0 only,
        ``quality`` in its stored precision (its quantiles are taken in it),
        filled with infinity where a method has none.
    :raises ValueError: without reads or when a column is missing.
    """
    if isinstance(reads, pd.DataFrame):
        if "method" in reads.columns:
            reads = {str(name): group for name, group in reads.groupby("method", sort=False)}
        else:
            reads = {"spacr": reads}
    if not reads:
        raise ValueError("the FDR sweep needs reads of at least one method")
    out = {}
    for name, frame in reads.items():
        missing = [col for col in ("site", "cell", "read") if col not in frame.columns]
        if missing:
            raise ValueError(f"the reads of method {name!r} lack columns {missing}")
        quality = (pd.to_numeric(frame["quality"], errors="coerce").to_numpy()
                   if "quality" in frame.columns else np.full(len(frame), np.inf))
        table = pd.DataFrame({"site": pd.to_numeric(frame["site"]).to_numpy(np.int64),
                              "cell": pd.to_numeric(frame["cell"]).to_numpy(np.int64),
                              "read": frame["read"].astype(str).to_numpy(),
                              "quality": quality})
        out[str(name)] = table[table["cell"] > 0].reset_index(drop=True)
    return out


def _sweep_cells(cells: Any) -> Dict[int, int]:
    """Cells per site, the genotyped share's denominator.

    :param cells: ``{site: cells}``, a :class:`pandas.Series` indexed by site,
        or a frame with ``site`` and ``cells``.
    :returns: ``{site: cells}``.
    """
    if isinstance(cells, pd.DataFrame):
        cells = dict(zip(cells["site"], cells["cells"]))
    elif isinstance(cells, pd.Series):
        cells = cells.to_dict()
    return {int(site): int(count) for site, count in dict(cells).items()}


class _SweepDraws:
    """The sweep's site-bootstrap resamples, drawn in blocks on first use.

    :param seed: the generator seed (``ops_fdr_sweep_seed``).
    :param reps: resamples per block (``ops_fdr_sweep_bootstrap``).
    :param n: report sites.
    """

    def __init__(self, seed: int, reps: int, n: int) -> None:
        """Start the generator; no block is drawn yet."""
        self.rng = np.random.default_rng(int(seed))
        self.reps = int(reps)
        self.n = int(n)
        self.blocks: List[np.ndarray] = []

    def block(self, i: int) -> np.ndarray:
        """The i-th block, drawing the blocks before it first.

        :param i: the block, from 0.
        :returns: ``(reps, n)`` site indices.
        """
        while len(self.blocks) <= i:
            self.blocks.append(self.rng.integers(0, self.n, (self.reps, self.n)))
        return self.blocks[i]


def _sweep_interval(values: np.ndarray) -> List[float]:
    """The 2.5th and 97.5th percentiles of bootstrap values.

    :param values: one value per resample.
    :returns: ``[low, high]``.
    """
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def fdr_sweep(reads: Any, cells: Any, library: PrefixLibrary,
              settings: Mapping[str, Any], *,
              selection_sites: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Genotyped share at matched decoy FDR, method by method (item 955).

    Every method's reads (spaCR's own, or another pipeline's per-spot reads)
    are matched by one matcher (:func:`match_prefix_reads`, ``hamming``
    unless ``ops_prefix_metric`` says otherwise, up to the largest
    ``ops_fdr_sweep_max_distance``) against the whitelist with decoys
    (:func:`prefix_decoy_library`, ``ops_prefix_decoy_k`` and
    ``ops_prefix_decoy_seed``) and, for the control, against shuffled
    whitelists (:func:`shuffled_library`, one per
    ``ops_fdr_sweep_shuffle_seeds``). A configuration is a largest read
    distance, a fewest top-barcode reads, a cell rule
    (:data:`FDR_SWEEP_RULES`) and, for a method whose reads carry a quality,
    a lowest read quality: no cut or the ``ops_fdr_sweep_quality_quantiles``
    of that method's reads in cells. Each site's calls are counted at every
    configuration; pooled over the selection sites, the decoy FDR is
    ``100 / k * decoys / real calls`` and the genotyped share
    ``100 * real calls / cells``.

    For each ``ops_fdr_sweep_targets`` value, and for the lowest FDR every
    method reaches (rounded up to 0.0001 %), each method's configuration is
    the one with the most real calls at a pooled FDR no higher than the
    target; among equals the lower FDR, then the stricter configuration
    (fewer mismatches, more reads, stricter rule, higher quality cut) is
    kept. Each chosen configuration is then scored on the report sites: its
    genotyped share and decoy FDR with site-bootstrap 95 % intervals, and its
    barcode-shuffle call rate (shuffle-called cells per 100 cells, the mean
    over the shuffled whitelists, :func:`spacr.ops_decode.shuffle_call_rate`).
    Between methods the paired difference in genotyped share at the same
    target gets a site-bootstrap 95 % interval. The bootstrap draws site
    indices from ``numpy.random.default_rng(ops_fdr_sweep_seed)``,
    ``ops_fdr_sweep_bootstrap`` resamples at a time: the first draw serves
    every share and FDR interval and the first target's differences, each
    later target with two or more chosen methods takes the next draw.

    :param reads: ``{method: frame}``, or one frame with a ``method``
        column; each frame has ``site``, ``cell`` (0 or less is outside
        every cell and dropped) and ``read`` (the called bases from cycle 1),
        and may have ``quality`` (a higher value is a better read).
    :param cells: cells per site, as ``{site: cells}``, a series indexed by
        site, or a frame with ``site`` and ``cells``; the same cells serve
        every method.
    :param library: the whitelist, from :func:`spacer_prefix_library`,
        without decoys.
    :param settings: the ``ops_fdr_sweep_*`` settings, ``ops_prefix_decoy_k``
        (1 or more), ``ops_prefix_decoy_seed`` and ``ops_prefix_metric``.
    :param selection_sites: the sites the configurations are chosen on; the
        others are the report sites. None chooses and reports on every site.
    :returns: ``settings`` (the values used), ``sites``,
        ``selection_sites``, ``report_sites``, ``decoys``,
        ``lowest_fdr_pct`` and ``quality_cuts`` per method, ``targets`` (per
        target ``label``, ``target_fdr_pct``, per method the chosen
        configuration with its selection and report numbers or None, and
        ``diffs``, the paired differences ``'<a> - <b>'``), ``table`` (one
        row per target and method), ``pooled`` (every configuration on the
        selection sites) and ``grid`` (every configuration per site) as
        frames.
    :raises ValueError: for invalid settings, missing columns, a site
        without a cell count, or selection sites that leave no report site.
    """
    from .ops_decode import shuffle_call_rate

    chosen = _sweep_settings(settings)
    frames = _sweep_frames(reads)
    counts = _sweep_cells(cells)
    sites = sorted({int(s) for frame in frames.values() for s in frame["site"].unique()}
                   | set(counts))
    lacking = [s for s in sites if s not in counts]
    if lacking:
        raise ValueError(f"no cell count for sites {lacking[:10]}")
    if selection_sites is None:
        select, report = list(sites), list(sites)
    else:
        select = sorted({int(s) for s in selection_sites} & set(sites))
        report = [s for s in sites if s not in set(select)]
        if not select or not report:
            raise ValueError("selection_sites must hold some sites and leave others to report")
    metric = chosen["ops_prefix_metric"]
    reach = max(chosen["ops_fdr_sweep_max_distance"])
    joint = _with_decoys(library, chosen)
    k = _counted_k(joint, chosen)
    cell_array = np.array([counts[s] for s in sites], np.int64)
    position = {s: i for i, s in enumerate(sites)}
    sel_idx = np.array([position[s] for s in select], np.int64)
    rep_idx = np.array([position[s] for s in report], np.int64)
    matched, cuts, rows = {}, {}, []
    per_site: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]] = {}
    for name, frame in frames.items():
        matched[name] = _sweep_matched(frame, joint, metric=metric, max_distance=reach, decoy=True)
        quality = frame.loc[frame["site"].isin(select), "quality"].to_numpy()
        finite = quality[np.isfinite(quality)]
        cuts[name] = sorted({-np.inf} | {float(np.quantile(finite, q)) for q in
                                         chosen["ops_fdr_sweep_quality_quantiles"]}
                            ) if finite.size else [-np.inf]
        for max_d in chosen["ops_fdr_sweep_max_distance"]:
            for qi, qmin in enumerate(cuts[name]):
                grouped, is_decoy = _sweep_group(matched[name], max_d, qmin)
                for min_reads in chosen["ops_fdr_sweep_min_reads"]:
                    for rule in chosen["ops_fdr_sweep_rules"]:
                        real, decoy = _sweep_site_counts(grouped, is_decoy, min_reads, rule,
                                                         sites)
                        per_site[(name, max_d, min_reads, rule, qmin)] = (real, decoy)
                        for i, site in enumerate(sites):
                            rows.append({"method": name, "max_d": max_d,
                                         "min_reads": min_reads, "rule": rule,
                                         "qmin": qmin, "quality_index": qi, "site": site,
                                         "real": int(real[i]), "decoy": int(decoy[i]),
                                         "cells": int(cell_array[i])})
    grid = pd.DataFrame(rows)
    pooled_rows = []
    for config, (real, decoy) in per_site.items():
        r, d, c = int(real[sel_idx].sum()), int(decoy[sel_idx].sum()), int(cell_array[sel_idx].sum())
        pooled_rows.append({**dict(zip(_SWEEP_KEY, config)),
                            "quality_index": cuts[config[0]].index(config[4]),
                            "real": r, "decoy": d, "cells": c,
                            "share": 100 * r / c if c else 0.0,
                            "fdr": 100 / k * d / max(r, 1)})
    pooled = pd.DataFrame(pooled_rows)
    lowest = {name: float(group.loc[group["real"] > 0, "fdr"].min())
              for name, group in pooled.groupby("method", sort=False)
              if (group["real"] > 0).any()}
    targets = [(f"<= {t:g} %", float(t)) for t in chosen["ops_fdr_sweep_targets"]]
    if lowest:
        common = math.ceil(max(lowest.values()) * 1e4 - 1e-9) / 1e4
        targets.append(("lowest common", common))
    draws_of = _SweepDraws(chosen["ops_fdr_sweep_seed"], chosen["ops_fdr_sweep_bootstrap"],
                           len(rep_idx))
    shuffles: Dict[Tuple[str, int], pd.DataFrame] = {}
    shuffle_libs = {seed: shuffled_library(library, seed)
                    for seed in chosen["ops_fdr_sweep_shuffle_seeds"]}
    rep_cells = cell_array[rep_idx]
    entries, table, compared = [], [], 0
    for label, target in targets:
        entry: Dict[str, Any] = {"label": label, "target_fdr_pct": target, "methods": {},
                                 "diffs": {}}
        picks = {}
        for name in frames:
            ok = pooled[(pooled["method"] == name) & (pooled["fdr"] <= target)]
            if ok.empty:
                entry["methods"][name] = None
                continue
            best = min(ok.to_dict("records"),
                       key=lambda row: (-row["real"] / max(row["cells"], 1), row["fdr"],
                                        _sweep_strictness(row)))
            config = tuple(best[key] for key in _SWEEP_KEY)
            real, decoy = per_site[config]
            r_rep, d_rep = real[rep_idx], decoy[rep_idx]
            draws = draws_of.block(0)
            boot_r, boot_d = r_rep[draws].sum(1), d_rep[draws].sum(1)
            boot_c = rep_cells[draws].sum(1)
            shuffled = []
            for seed, shuffled_lib in shuffle_libs.items():
                if (name, seed) not in shuffles:
                    shuffles[(name, seed)] = _sweep_matched(frames[name], shuffled_lib,
                                                            metric=metric, max_distance=reach,
                                                            decoy=False)
                grouped, is_decoy = _sweep_group(shuffles[(name, seed)], int(best["max_d"]),
                                                 best["qmin"])
                called, _ = _sweep_site_counts(grouped, is_decoy, int(best["min_reads"]),
                                               best["rule"], sites)
                shuffled.append(called[rep_idx].astype(float))
            rate = (shuffle_call_rate(np.mean(shuffled, axis=0), rep_cells)
                    if shuffled else None)
            per_seed = [100.0 * float(s.sum()) / max(float(rep_cells.sum()), 1.0)
                        for s in shuffled]
            pick = {
                "max_d": int(best["max_d"]), "min_reads": int(best["min_reads"]),
                "rule": best["rule"], "qmin": float(best["qmin"]),
                "quality_index": int(best["quality_index"]),
                "selection": {"real": int(best["real"]), "decoy": int(best["decoy"]),
                              "cells": int(best["cells"]), "share": float(best["share"]),
                              "fdr": float(best["fdr"])},
                "real": int(r_rep.sum()), "decoy": int(d_rep.sum()),
                "cells": int(rep_cells.sum()),
                "share": 100.0 * float(r_rep.sum()) / max(float(rep_cells.sum()), 1.0),
                "fdr": 100.0 / k * float(d_rep.sum()) / max(float(r_rep.sum()), 1.0),
                "share_ci95": _sweep_interval(100.0 * boot_r / np.maximum(boot_c, 1)),
                "fdr_ci95": _sweep_interval(100.0 / k * boot_d / np.maximum(boot_r, 1)),
                "shuffle_call_rate_pct": None if rate is None else rate["shuffle_call_rate_pct"],
                "shuffle_ci95": None if rate is None else rate["shuffle_ci95"],
                "shuffle_per_seed_pct": dict(zip(shuffle_libs, per_seed)),
            }
            entry["methods"][name] = pick
            picks[name] = (r_rep, pick)
        if len(picks) > 1:
            draws = draws_of.block(compared)
            compared += 1
            names = list(picks)
            share = {name: 100 * picks[name][0][draws].sum(1) / rep_cells[draws].sum(1)
                     for name in names}
            for a, b in itertools.combinations(names, 2):
                entry["diffs"][f"{a} - {b}"] = {
                    "diff_share_pts": picks[a][1]["share"] - picks[b][1]["share"],
                    "diff_ci95": _sweep_interval(share[a] - share[b])}
        entries.append(entry)
        first = next(iter(picks), None)
        for name, pick in entry["methods"].items():
            if pick is None:
                continue
            diff = entry["diffs"].get(f"{first} - {name}") if name != first else None
            table.append({
                "target": label, "target_fdr_pct": target, "method": name,
                "max_d": pick["max_d"], "min_reads": pick["min_reads"], "rule": pick["rule"],
                "qmin": pick["qmin"], "quality_index": pick["quality_index"],
                "genotyped_pct": pick["share"], "genotyped_ci95_lo": pick["share_ci95"][0],
                "genotyped_ci95_hi": pick["share_ci95"][1], "decoy_fdr_pct": pick["fdr"],
                "decoy_fdr_ci95_lo": pick["fdr_ci95"][0], "decoy_fdr_ci95_hi": pick["fdr_ci95"][1],
                "real": pick["real"], "decoy": pick["decoy"], "cells": pick["cells"],
                "shuffle_call_rate_pct": pick["shuffle_call_rate_pct"],
                "shuffle_ci95_lo": None if pick["shuffle_ci95"] is None else pick["shuffle_ci95"][0],
                "shuffle_ci95_hi": None if pick["shuffle_ci95"] is None else pick["shuffle_ci95"][1],
                **{f"shuffle_seed{seed}_pct": value
                   for seed, value in pick["shuffle_per_seed_pct"].items()},
                "selection_genotyped_pct": pick["selection"]["share"],
                "selection_decoy_fdr_pct": pick["selection"]["fdr"],
                "paired_diff_vs": None if diff is None else first,
                "paired_diff_pts": None if diff is None else -diff["diff_share_pts"],
                "paired_diff_ci95_lo": None if diff is None else -diff["diff_ci95"][1],
                "paired_diff_ci95_hi": None if diff is None else -diff["diff_ci95"][0]})
    return {"settings": chosen, "sites": sites, "selection_sites": select,
            "report_sites": report, "decoys": int(joint.summary.get("decoys", 0)),
            "lowest_fdr_pct": lowest, "quality_cuts": cuts, "targets": entries,
            "table": pd.DataFrame(table), "pooled": pooled, "grid": grid}


_SWEEP_COLUMNS = {"site": ("site",), "cell": ("cell", "Parent_Cells"),
                  "read": ("read", "Barcode_BarcodeCalled"), "quality": ("quality",)}


def _sweep_inputs(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """``ops_fdr_sweep_inputs`` as a dictionary.

    :param settings: the OPS settings.
    :returns: the inputs: empty, a dictionary as given, a JSON string read,
        or a ``.json`` file's contents.
    :raises ValueError: when the value is none of those.
    """
    value = settings.get("ops_fdr_sweep_inputs")
    if value in (None, "", {}):
        return {}
    if isinstance(value, str):
        text = value.strip()
        if not text.startswith("{") and os.path.isfile(os.path.expanduser(text)):
            with open(os.path.expanduser(text), encoding="utf-8") as handle:
                text = handle.read()
        try:
            value = json.loads(text)
        except ValueError as error:
            raise ValueError("ops_fdr_sweep_inputs must be a dictionary, JSON text or the "
                             "path of a .json file") from error
    if not isinstance(value, Mapping):
        raise ValueError("ops_fdr_sweep_inputs must be a dictionary")
    return dict(value)


def _sweep_read_files(spec: Any, sites: Optional[Sequence[int]]) -> pd.DataFrame:
    """One method's reads, from the files its input names.

    :param spec: a path, a glob, or a path with ``{site}``; or a dictionary
        with ``reads`` (that path) and optional ``site_col``, ``cell_col``,
        ``read_col`` and ``quality_col``. Without a column name the usual
        names are tried (``site``; ``cell`` or ``Parent_Cells``; ``read`` or
        ``Barcode_BarcodeCalled``; ``quality``, optional).
    :param sites: the sites to keep, and the sites a ``{site}`` path is
        filled with; None keeps every site.
    :returns: ``site``, ``cell``, ``read`` and, when present, ``quality``.
    :raises ValueError: when no file matches, a ``{site}`` path has no
        sites, or a column is missing.
    """
    import glob

    from .tabular import read_table

    spec = {"reads": spec} if not isinstance(spec, Mapping) else dict(spec)
    pattern = os.path.expanduser(str(spec.get("reads") or ""))
    if "{site}" in pattern:
        if not sites:
            raise ValueError(f"the read path {pattern!r} names {{site}}; give the sites")
        paths = [(pattern.format(site=s), int(s)) for s in sites]
        paths = [(p, s) for p, s in paths if os.path.isfile(p)]
    else:
        paths = [(p, None) for p in sorted(glob.glob(pattern))]
    if not paths:
        raise ValueError(f"no read file matches {pattern!r}")
    frames = []
    for path, site in paths:
        frame = read_table(path, canonicalise=False, report=None)
        out = {}
        for name, options in _SWEEP_COLUMNS.items():
            given = spec.get(f"{name}_col")
            found = [given] if given else [col for col in options if col in frame.columns]
            if found and found[0] in frame.columns:
                out[name] = frame[found[0]].to_numpy()
            elif name == "site" and site is not None:
                out[name] = np.full(len(frame), site, np.int64)
            elif name != "quality":
                raise ValueError(f"{path} has no {name} column (tried {found or list(options)})")
        frames.append(pd.DataFrame(out))
    reads = pd.concat(frames, ignore_index=True)
    if sites:
        reads = reads[reads["site"].isin([int(s) for s in sites])]
    return reads.reset_index(drop=True)


def _run_fdr_sweep_phase(settings: Mapping[str, Any],
                         report: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """The ``prefix_fdr_sweep`` phase: :func:`fdr_sweep` over a run's reads (item 955).

    ``ops_fdr_sweep_inputs`` names the reads: ``methods`` maps each method
    to its read files (see :func:`_sweep_read_files`); without it the
    method ``'spacr'`` reads ``<dst_root>/results/ops_prefix/reads_*.parquet``
    (the ``prefix_decode`` phase's reads). ``cells`` is a table with
    ``site`` and a cell count (``cells``, ``Count_Cells`` or ``count_col``);
    without it a site's cells are the cells with any read of any method.
    ``sites`` keeps some sites; ``selection_sites`` chooses the
    configurations on those and reports on the rest. Writes, under
    ``<dst_root>/results/ops_prefix/``, ``fdr_sweep_result.json`` (the
    result without its frames), ``fdr_sweep_table.csv`` (one row per target
    and method), ``fdr_sweep_pooled.csv`` and ``fdr_sweep_grid.csv``.

    :param settings: the OPS settings: ``dst_root``, the item-920 library
        settings (:func:`prefix_settings`), the ``ops_fdr_sweep_*`` settings
        and ``ops_prefix_decoy_k`` and ``ops_prefix_decoy_seed``.
    :param report: called with progress lines.
    :returns: the output paths, the cells' source and the result summary.
    :raises ValueError: without ``dst_root``, a library or reads.
    """
    from .tabular import read_table, write_table

    say = report or (lambda text: None)
    destination = settings.get("dst_root")
    if not destination:
        raise ValueError("the prefix_fdr_sweep phase needs dst_root")
    started = time.perf_counter()
    chosen = prefix_settings(settings)
    _sweep_settings(settings)
    library = spacer_prefix_library(
        chosen["ops_library"], sequence_col=chosen["ops_library_sequence_col"],
        gene_col=chosen["ops_library_gene_col"], prefix_length=chosen["ops_prefix_length"],
        n_cycles=chosen["ops_sbs_cycles"], cycle_mask=chosen["ops_cycle_mask"],
        collision=chosen["ops_prefix_collision"])
    inputs = _sweep_inputs(settings)
    folder = os.path.join(_reports_dir(str(destination)), "ops_prefix")
    sites = [int(s) for s in inputs.get("sites") or []] or None
    methods = inputs.get("methods") or {
        "spacr": os.path.join(folder, "reads_*.parquet")}
    reads = {}
    for name, spec in methods.items():
        reads[str(name)] = _sweep_read_files(spec, sites)
        say(f"prefix_fdr_sweep: {name} {len(reads[str(name)])} reads")
    cell_spec = inputs.get("cells")
    if cell_spec:
        cell_spec = {"path": cell_spec} if not isinstance(cell_spec, Mapping) else dict(cell_spec)
        table = read_table(os.path.expanduser(str(cell_spec["path"])), canonicalise=False,
                           report=None)
        count_col = cell_spec.get("count_col") or next(
            col for col in ("cells", "Count_Cells") if col in table.columns)
        site_col = cell_spec.get("site_col") or "site"
        cells = {int(s): int(n) for s, n in zip(table[site_col], table[count_col])}
        source = f"{cell_spec['path']}:{count_col}"
    else:
        union = pd.concat([frame.loc[pd.to_numeric(frame["cell"]) > 0, ["site", "cell"]]
                           for frame in reads.values()]).drop_duplicates()
        cells = union.groupby("site").size().to_dict()
        source = "cells with any read"
    if sites:
        cells = {s: n for s, n in cells.items() if s in set(sites)}
    present = {int(s) for frame in reads.values() for s in frame["site"].unique()}
    cells = {s: n for s, n in cells.items() if s in present or sites}
    result = fdr_sweep(reads, cells, library, settings,
                       selection_sites=inputs.get("selection_sites"))
    os.makedirs(folder, exist_ok=True)
    paths = {name: os.path.join(folder, f"fdr_sweep_{name}.csv")
             for name in ("table", "pooled", "grid")}
    for name, path in paths.items():
        write_table(result[name], path, canonicalise=False)
    summary = {key: value for key, value in result.items() if key not in paths}
    summary.update({"cells_source": source, "methods": list(reads),
                    "seconds": round(time.perf_counter() - started, 1)})
    paths["result"] = os.path.join(folder, "fdr_sweep_result.json")
    with open(paths["result"], "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1, default=float)
    say(f"prefix_fdr_sweep: {len(result['targets'])} targets, {len(result['sites'])} sites "
        f"-> {paths['result']}")
    return {"paths": paths, **summary}
