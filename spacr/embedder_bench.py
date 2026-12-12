"""The embedder bench: a fast, cached evaluation of image encoders against the measured features S (item 1204 step 3).

The bench measures how much information an encoder, under given training
parameters, captures beyond the measured features. It gives curves of cheap,
comparable scores, run many times on a fixed set of cells:

- :func:`build_eval_cache` draws a fixed, seeded, gene-stratified subset of
  cells ONCE (with held-out genes and a share of non-targeting controls),
  and writes everything a score needs into one folder: the cells' keys, their
  native bounding-box crops in one flat array store, their measured features
  S (a small spaCR store, row for row), the gene-level S profiles made by
  spaCR's own profile code, and the CORUM / STRING pair tables. A manifest
  records the sources' fingerprints, every file's SHA-256, the code commit and
  a stable cache id; a cache whose sources or files changed is refused.
- :func:`score` embeds the cached crops through the code path of
  :func:`spacr.embedder.embed_project` (its crop stack, channel-scale rule and
  chunked :func:`spacr.embeddings.embed_array` loop), or takes precomputed
  embeddings, and appends ONE result row to a results Parquet: a kNN and a
  linear probe of gene identity on the held-out genes; gene-profile retrieval
  (mAP and recall at 5 % FDR, CORUM and STRING) of E, S and S+E, fused and
  scored exactly as :func:`spacr.embedder.evaluate_s_plus_e` does; and the
  two measures of information beyond S: (a) the PRIMARY one, the paired
  difference S+E minus S of fused-profile retrieval, with its bootstrap
  interval over genes; (b) the ridge residual: E less its cross-fitted ridge
  prediction from S, profiled and scored like an embedding.
- Tier 0 is a small subset (minutes); tiers 1 and 2 are the same call on
  bigger subsets (whole wells or plates), for :func:`successive_halving`.
- Baselines go through the same call (:func:`baseline_choices`): S alone,
  the plate A PT spaCRem, DINOv3, SubCell and Cell-DINO (local file only).

Cached crops keep their saved size; they meet the encoder under one
:class:`spacr.embedder.InputPolicy` (``input_policy``), as in
:func:`spacr.embedder.embed_project`, so several input policies can be
benched on the same cache. The policy and its hash are part of the result
row's config hash.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .tabular import write_table

LOG = logging.getLogger("spacr.embedder_bench")

__all__ = [
    "BenchError", "SubsetSpec", "TIER_PRESETS", "CACHE_VERSION", "EvalCache", "build_eval_cache",
    "open_eval_cache", "score", "BASELINE_S", "baseline_choices", "successive_halving",
    "read_results", "PRIMARY_METRIC", "main",
]

#: The layout version of a cache folder; a cache of another version is refused.
CACHE_VERSION = 1

#: The manifest file of a cache folder.
MANIFEST = "manifest.json"

#: The result column the curves and :func:`successive_halving` rank by: S+E minus S
#: fused-profile retrieval mAP against the cache's first reference.
PRIMARY_METRIC = "info_beyond_s"

#: The scored references, by default: CORUM and STRING (combined score >= 0.7).
DEFAULT_REFERENCES = ("CORUM", "STRING>=0.7")

#: What the subset of each tier is, when :meth:`SubsetSpec.for_tier` builds it.
#: Tier 0 takes minutes; tier 1 and 2 are bigger samples of the same cells
#: (``cells_per_gene`` None takes every eligible cell of the chosen wells or plates).
TIER_PRESETS: Dict[int, Dict[str, Any]] = {
    0: {"cells_per_gene": 40},
    1: {"cells_per_gene": 400},
    2: {"cells_per_gene": None},
}

#: Profile settings a small subset needs: a guide with 3 cells is profiled (the
#: run default of 10 would drop most guides of a 40-cells-per-gene subset).
TIER_PROFILE_SETTINGS: Dict[str, Any] = {"ops_profile_min_cells": 3}

#: The precomputed-embedding and baseline name that scores the measured features themselves.
BASELINE_S = "S"

_KEYS = ("plate", "well", "site", "label")
_ARMS = ("S", "E", "S+E", "E_resid")
_RIDGE_ALPHAS = tuple(float(a) for a in np.logspace(-2, 4, 7))


class BenchError(ValueError):
    """Raised when a cache cannot be built, is stale, or a score cannot be made."""


@dataclass(frozen=True)
class SubsetSpec:
    """Which cells a cache holds; with the sources it fixes the cache id.

    :param seed: the seed of every draw (genes, held-out genes, cells, controls).
    :param cells_per_gene: cells drawn per targeting gene (fewer when a gene has
        fewer); None takes every eligible cell.
    :param genes: the targeting genes: None for all, a count drawn at random,
        or a list of gene names.
    :param held_out: the held-out genes: a list of names, a count, or a share
        (0 to 1) of the chosen genes, drawn at random. They are left out of
        :meth:`EvalCache.rows` ``("train")`` and are the genes the probes score.
    :param control_share: the share of the subset's cells that are
        non-targeting controls (the TVN and the pseudo-genes need them).
    :param plates: the plates to draw from; empty takes all.
    :param wells: the wells to draw from (names); empty takes all.
    :param object_type: the crop class.
    :param table: the store table of the cells and their measured features.
    :param cell_state: ``'interphase_rule'`` or ``'all'``, as the profile chooses cells.
    :param tier: the tier label (0, 1 or 2) recorded with every score.
    """

    seed: int = 0
    cells_per_gene: Optional[int] = 40
    genes: Union[None, int, Tuple[str, ...]] = None
    held_out: Union[int, float, Tuple[str, ...]] = 0.25
    control_share: float = 0.1
    plates: Tuple[str, ...] = ()
    wells: Tuple[str, ...] = ()
    object_type: str = "cell"
    table: str = "cells"
    cell_state: str = "interphase_rule"
    tier: int = 0

    def __post_init__(self) -> None:
        """Coerce the sequences to sorted tuples and refuse impossible values."""
        if isinstance(self.genes, (list, tuple, set, frozenset)):
            object.__setattr__(self, "genes", tuple(sorted(str(g) for g in self.genes)))
        if isinstance(self.held_out, (list, tuple, set, frozenset)):
            object.__setattr__(self, "held_out", tuple(sorted(str(g) for g in self.held_out)))
        object.__setattr__(self, "plates", tuple(sorted(str(p) for p in self.plates)))
        object.__setattr__(self, "wells", tuple(sorted(str(w) for w in self.wells)))
        if self.cells_per_gene is not None and int(self.cells_per_gene) < 1:
            raise BenchError("cells_per_gene must be 1 or more, or None for every cell")
        if not 0 <= float(self.control_share) < 1:
            raise BenchError("control_share must be at least 0 and below 1")
        if isinstance(self.held_out, float) and not 0 <= self.held_out < 1:
            raise BenchError("a held-out share must be at least 0 and below 1")
        if self.cell_state not in ("interphase_rule", "all"):
            raise BenchError("cell_state must be 'interphase_rule' or 'all'")

    @classmethod
    def for_tier(cls, tier: int, **overrides: Any) -> "SubsetSpec":
        """The spec of a tier (:data:`TIER_PRESETS`), with ``overrides``.

        :param tier: 0, 1 or 2.
        :param overrides: further fields.
        """
        if int(tier) not in TIER_PRESETS:
            raise BenchError(f"tier must be one of {sorted(TIER_PRESETS)}")
        return cls(**{**TIER_PRESETS[int(tier)], "tier": int(tier), **overrides})

    @classmethod
    def from_mapping(cls, spec: Any) -> "SubsetSpec":
        """A spec from a :class:`SubsetSpec`, a mapping (a ``tier`` key starts from that preset) or None.

        :param spec: the spec, mapping or None.
        """
        if isinstance(spec, SubsetSpec):
            return spec
        spec = dict(spec or {})
        unknown = sorted(set(spec) - {f.name for f in dataclasses.fields(cls)})
        if unknown:
            raise BenchError(f"unknown subset_spec keys {unknown}")
        return cls.for_tier(int(spec.pop("tier", 0)), **spec)

    def record(self) -> Dict[str, Any]:
        """The spec as JSON-ready values."""
        out = dataclasses.asdict(self)
        for key in ("genes", "held_out", "plates", "wells"):
            if isinstance(out[key], tuple):
                out[key] = list(out[key])
        return out


def _canonical(value: Any) -> str:
    """A stable JSON text of ``value``, for hashing."""
    return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))


def _digest(value: Any, n: int = 16) -> str:
    """The first ``n`` hexadecimal characters of the SHA-256 of ``value``'s canonical JSON."""
    return hashlib.sha256(_canonical(value).encode()).hexdigest()[:n]


def _file_sha256(path: Any) -> str:
    """The SHA-256 of a file, read in 4 MB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _code_sha() -> Optional[str]:
    """The spaCR commit (with a dirty marker), as the embedding record writes it."""
    from .run_journal import _git_hash

    return _git_hash(full=True)


def _sources(projects: Any) -> List[Dict[str, str]]:
    """``[{"project", "store"}]``: each project's crop folder and its measurement store."""
    from .embedder import _embedding_store

    items = projects if isinstance(projects, (list, tuple)) else [projects]
    out = []
    for item in items:
        if isinstance(item, Mapping):
            project = item["project"]
            store = item.get("store")
        else:
            project, store = item, None
        out.append({"project": str(Path(project).resolve()),
                    "store": str(_embedding_store(project, store).resolve())})
    if not out:
        raise BenchError("give at least one project")
    return out


def _source_fingerprint(sources: Sequence[Mapping[str, str]], table: str, object_type: str,
                        parts: Mapping[int, Mapping[Tuple[str, str], List[str]]]) -> Dict[str, Any]:
    """What a stale cache is recognised by: every store part's size and mtime and every crop commit's SHA-256."""
    from . import crop_store

    out = []
    for index, source in enumerate(sources):
        stamps = []
        for (plate, well), paths in sorted(parts[index].items()):
            for path in paths:
                stat = os.stat(path)
                stamps.append([plate, well, os.path.basename(path), stat.st_size, stat.st_mtime_ns])
        commits = []
        for root, suffix in crop_store._CROP_ROOTS:
            for record in sorted((Path(source["project"]) / root).glob(
                    f"plate=*/well=*{suffix}/{object_type}/spacr_commit.json")):
                commits.append([str(record.relative_to(source["project"])), _file_sha256(record)])
        out.append({"project": source["project"], "store": source["store"], "table": table,
                    "parts": stamps, "crop_commits": commits})
    return {"sources": out, "sha256": _digest(out, 64)}


def _store_parts(store: str, table: str, spec: SubsetSpec) -> Dict[Tuple[str, str], List[str]]:
    """The store parts of the spec's plates and wells."""
    from . import ops_tvn

    parts = ops_tvn.store_well_parts(store, table)
    return {k: v for k, v in parts.items()
            if (not spec.plates or k[0] in spec.plates) and (not spec.wells or k[1] in spec.wells)}


def _read_parts(paths: Sequence[str], columns: Sequence[str]):
    """The ``columns`` the parts have, concatenated in part order."""
    import pandas as pd
    import pyarrow.parquet as pq

    frames = []
    for path in paths:
        have = set(pq.ParquetFile(path).schema_arrow.names)
        frames.append(pq.read_table(path, columns=[c for c in columns if c in have]).to_pandas())
    return pd.concat(frames, ignore_index=True)


def _eligible(sources, parts, spec: SubsetSpec, resolved: Mapping[str, Any], prefix: str):
    """Every cell the profile would take that has a crop: keys, gene, guide, its well row and crop row."""
    import pandas as pd

    from . import crop_store, ops_tvn
    from . import ops_embedding_profiles as oep

    narrow = ["site", "label", "gene", "sgRNA", "mitotic", "object_key", *ops_tvn.RESCUE_BIAS_COLUMNS]
    found, crops = [], []
    for index, source in enumerate(sources):
        rows = [r for r in crop_store.committed_rows(source["project"])
                if str(r.get("object_type")) == spec.object_type]
        if not rows:
            raise BenchError(f"{source['project']} holds no committed {spec.object_type} crops")
        keys = pd.DataFrame({
            "plate": [str(r["plate"]) for r in rows], "well": [str(r["well"]) for r in rows],
            "site": oep._key_values(pd.Series([crop_store._row_field(r, "field") for r in rows]), "field"),
            "label": oep._key_values(pd.Series([r["object_label"] for r in rows]), "object_label")})
        keys["crop_index"] = np.arange(len(rows))
        if keys.duplicated(list(_KEYS)).any():
            raise BenchError(f"{source['project']} has two {spec.object_type} crops of one cell")
        crops.append(rows)
        for (plate, well), paths in sorted(parts[index].items()):
            frame = _read_parts(paths, narrow)
            if spec.cell_state == "interphase_rule" and "mitotic" not in frame:
                raise BenchError(f"{plate} {well}: the cells have no mitotic column for the interphase rule; "
                                 "use cell_state='all'")
            keep = oep._profiled_cell(frame, state=spec.cell_state, settings=resolved, prefix=prefix,
                                      genotyped_only=True, controls=set())
            cells = pd.DataFrame({"plate": str(plate), "well": str(well),
                                  "site": oep._key_values(frame["site"], "site").to_numpy(),
                                  "label": oep._key_values(frame["label"], "label").to_numpy(),
                                  "gene": frame["gene"].astype(str).to_numpy(),
                                  "sgRNA": frame["sgRNA"].astype(str).to_numpy(),
                                  "well_row": np.arange(len(frame))})[np.asarray(keep, bool)]
            cells = cells.merge(keys, on=list(_KEYS), how="inner", sort=False)
            cells["source"] = index
            found.append(cells)
    if not found:
        raise BenchError("no well of the chosen plates and wells has cells")
    eligible = pd.concat(found, ignore_index=True)
    plates = eligible.groupby("source").plate.unique()
    seen: Dict[str, int] = {}
    for source, names in plates.items():
        for name in names:
            if seen.setdefault(name, source) != source:
                raise BenchError(f"plate {name} is in two projects; plates must be named apart")
    return eligible.sort_values(["plate", "well", "well_row"], kind="stable").reset_index(drop=True), crops


def _draw(eligible, spec: SubsetSpec, prefix: str):
    """The subset: genes, held-out genes, cells per gene and controls, each draw from its own seeded stream."""
    def rng(step: int):
        """The generator of one draw."""
        return np.random.default_rng([int(spec.seed), step])

    control = eligible.gene.str.startswith(prefix).to_numpy()
    targeting = sorted(set(eligible.gene[~control]))
    if isinstance(spec.genes, tuple):
        missing = sorted(set(spec.genes) - set(targeting))
        if missing:
            raise BenchError(f"{len(missing)} listed genes have no eligible cell with a crop "
                             f"(for example {missing[:5]})")
        genes = list(spec.genes)
    elif spec.genes is not None:
        if int(spec.genes) > len(targeting):
            raise BenchError(f"{spec.genes} genes asked for; {len(targeting)} have eligible cells")
        genes = sorted(rng(1).choice(targeting, int(spec.genes), replace=False).tolist())
    else:
        genes = targeting
    if isinstance(spec.held_out, tuple):
        missing = sorted(set(spec.held_out) - set(genes))
        if missing:
            raise BenchError(f"held-out genes {missing[:5]} are not among the subset's genes")
        held = list(spec.held_out)
    else:
        count = (int(round(float(spec.held_out) * len(genes))) if isinstance(spec.held_out, float)
                 else int(spec.held_out))
        if count > len(genes):
            raise BenchError(f"{count} held-out genes asked for; the subset has {len(genes)}")
        held = sorted(rng(2).choice(genes, count, replace=False).tolist()) if count else []
    chosen = []
    draw = rng(3)
    by_gene = eligible[~control].groupby("gene").groups
    for gene in genes:
        members = np.asarray(by_gene[gene], np.int64)
        if spec.cells_per_gene is not None and len(members) > int(spec.cells_per_gene):
            members = np.sort(draw.choice(members, int(spec.cells_per_gene), replace=False))
        chosen.append(members)
    picked = np.concatenate(chosen) if chosen else np.zeros(0, np.int64)
    controls = np.flatnonzero(control)
    if spec.control_share > 0 and len(controls):
        share = float(spec.control_share)
        want = int(round(share * len(picked) / (1 - share)))
        if want < len(controls):
            controls = np.sort(rng(4).choice(controls, want, replace=False))
    else:
        controls = np.zeros(0, np.int64)
    rows = np.sort(np.concatenate([picked, controls]))
    subset = eligible.iloc[rows].reset_index(drop=True)
    subset["is_control"] = subset.gene.str.startswith(prefix)
    subset["held_out"] = subset.gene.isin(set(held))
    return subset, genes, held


def _write_crops(out: Path, subset, sources, crops, read_batch: int = 512):
    """The subset's crops in one flat pixel buffer and one flat mask buffer, with their geometry."""
    import pandas as pd

    from . import crop_store

    rows = [crops[s][i] for s, i in zip(subset.source, subset.crop_index)]
    first = crop_store.read_crops(sources[int(subset.source.iloc[0])]["project"], rows[:1])[0][0]
    channels, dtype = int(first.shape[0]), first.dtype
    sizes = np.array([channels * int(r["height"]) * int(r["width"]) for r in rows], np.int64)
    areas = sizes // channels
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    mask_offsets = np.concatenate([[0], np.cumsum(areas)[:-1]])
    pixels = np.lib.format.open_memmap(out / "crops_pixels.npy", "w+", dtype, (int(sizes.sum()),))
    masks = np.lib.format.open_memmap(out / "crops_masks.npy", "w+", np.uint8, (int(areas.sum()),))
    for source in sorted(set(subset.source)):
        members = np.flatnonzero(subset.source.to_numpy() == source)
        for start in range(0, len(members), int(read_batch)):
            picked = members[start:start + int(read_batch)]
            pairs = crop_store.read_crops(sources[int(source)]["project"], [rows[i] for i in picked])
            for i, (pix, mask) in zip(picked, pairs):
                if pix.shape != (channels, int(rows[i]["height"]), int(rows[i]["width"])):
                    raise BenchError(f"crop {i} has shape {pix.shape}; its row says "
                                     f"{(channels, rows[i]['height'], rows[i]['width'])}")
                if pix.dtype != dtype:
                    raise BenchError(f"crop {i} is {pix.dtype}; the first crop is {dtype}")
                pixels[offsets[i]:offsets[i] + sizes[i]] = pix.ravel()
                masks[mask_offsets[i]:mask_offsets[i] + areas[i]] = (np.asarray(mask) > 0).ravel()
    pixels.flush()
    masks.flush()
    del pixels, masks
    geometry = pd.DataFrame({
        "offset": offsets, "mask_offset": mask_offsets, "channels": channels,
        "height": [int(r["height"]) for r in rows], "width": [int(r["width"]) for r in rows],
        **{k: [int(crop_store._row_field(r, k) or 0) for r in rows]
           for k in ("bbox_y0", "bbox_x0", "bbox_y1", "bbox_x1")},
        "object_key": [str(r.get("object_key")) if r.get("object_key") is not None else "" for r in rows],
        "crop_key": [str(r.get("crop_key")) if r.get("crop_key") is not None else "" for r in rows]})
    return geometry, {"channels": channels, "dtype": str(dtype), "pixels": int(sizes.sum()),
                      "largest": [int(geometry.height.max()), int(geometry.width.max())]}


def _write_s(out: Path, subset, sources, table: str, measured: Sequence[str]):
    """The subset's measured features: a small spaCR store (``cells``) and the aligned per-cell matrix."""
    from . import ops_tvn
    from . import store as spacr_store

    base = ["site", "label", "gene", "sgRNA", "mitotic", "object_key"]
    store = out / "store"
    matrix = np.zeros((len(subset), len(measured)), np.float32)
    for (source, plate, well), part in subset.groupby(["source", "plate", "well"], sort=True):
        paths = ops_tvn.store_well_parts(sources[int(source)]["store"], table, [(plate, well)])[(plate, well)]
        frame = _read_parts(paths, base + list(measured)).iloc[part.well_row.to_numpy()]
        frame = frame.reset_index(drop=True)
        values = frame[list(measured)].to_numpy(np.float32)
        matrix[part.index.to_numpy()] = values
        written = frame[[c for c in base if c in frame]].copy()
        if "mitotic" not in written:
            written["mitotic"] = False
        for j, name in enumerate(measured):
            written[name] = values[:, j]
        written["cache_row"] = part.index.to_numpy().astype(np.int64)
        spacr_store.write_table(str(store), table, written, plate=plate, well=well, sort_by=())
    spacr_store.register(str(store))
    np.save(out / "s_cells.npy", matrix)
    return store


def _reference_tables(out: Path, genes: Sequence[str], references: Sequence[str], reference_dir: Any,
                      pairs: Optional[Mapping[str, Any]], groups: Optional[Mapping[str, Any]]):
    """The pair table of each reference and the CORUM groups, restricted to the subset's genes."""
    import pandas as pd

    from . import ops_reference

    have = set(genes)
    records: Dict[str, Any] = {}
    files: Dict[str, str] = {}
    given = dict(pairs or {})
    for index, name in enumerate(references):
        if name in given:
            found = {tuple(sorted((str(a), str(b)))) for a, b in given[name]}
            records[name] = {"reference": name, "source": "given pairs"}
        else:
            if reference_dir is None:
                raise BenchError("give reference_dir (the folder of the reference files) or the pairs")
            found = set(ops_reference.reference_pairs(name, reference_dir))
            records[name] = {"reference": name, **ops_reference.reference_record([name], reference_dir)[name]}
        kept = sorted((a, b) for a, b in found if a in have and b in have and a != b)
        records[name]["pairs_in_subset"] = len(kept)
        path = f"pairs_{index}.parquet"
        write_table(pd.DataFrame(kept, columns=["gene_a", "gene_b"]), out / path, canonicalise=False)
        files[name] = path
    if groups is None and reference_dir is not None and "CORUM" in references and "CORUM" not in given:
        groups = ops_reference.reference_groups("CORUM", reference_dir)
    rows = [(str(g), str(m)) for g, members in (groups or {}).items() for m in members if str(m) in have]
    write_table(pd.DataFrame(rows, columns=["group", "gene"]), out / "groups.parquet", canonicalise=False)
    return records, files


def _hashed(relative: Path) -> bool:
    """Whether a cache file's SHA-256 is recorded: every data file; of the store only its Parquet
    parts (its catalogue database and run records change whenever the store is opened)."""
    parts = relative.parts
    if parts[0] == "store":
        return relative.suffix == ".parquet"
    return parts[0] not in ("nulls",)


def build_eval_cache(projects: Any, subset_spec: Any, out_dir: Any, *,
                     references: Sequence[str] = DEFAULT_REFERENCES, reference_dir: Any = None,
                     pairs: Optional[Mapping[str, Any]] = None, groups: Optional[Mapping[str, Any]] = None,
                     features: Optional[Sequence[str]] = None, recipe: str = "cell_tvn_nt",
                     profile_settings: Optional[Mapping[str, Any]] = None, pca_components: Any = None,
                     memory_gb: float = 4.0, overwrite: bool = False,
                     report: Optional[Callable[[str], None]] = None) -> "EvalCache":
    """Build the evaluation cache of a subset of cells ONCE (item 1204 step 3).

    The subset is drawn from the cells the profile would take (genotyped,
    in ``cell_state``, without biased seam rescues; the rule of
    :func:`spacr.ops_embedding_profiles.profile_from_embedding`) that have a
    committed crop: per targeting gene ``cells_per_gene`` cells, plus
    non-targeting controls to make up ``control_share`` of the cells. Every
    draw is seeded, so the same spec on the same sources gives the same rows
    and the same cache id.

    The folder holds: ``cells.parquet`` (one row per cell: keys ``plate``,
    ``well``, ``site``, ``label``, ``object_key``, ``crop_key``, gene, guide,
    ``held_out``, ``is_control`` and the crop geometry: offsets into the flat
    buffers, channels, height, width, bounding box); ``crops_pixels.npy`` and
    ``crops_masks.npy`` (every native crop, uint16 as stored, and its object
    mask, flat, memory-mapped on reading); ``store/`` (a spaCR store whose
    ``cells`` table holds the subset's measured features, row for row) and
    ``s_cells.npy`` (the same features as one float32 matrix in cache row
    order); ``s_profiles.parquet`` (the gene-level S profiles, made by
    :func:`spacr.embedder._profile_arm`, the S arm of
    :func:`spacr.embedder.evaluate_s_plus_e`); ``pairs_<i>.parquet`` (each
    reference's pairs among the subset's genes) and ``groups.parquet`` (the
    CORUM groups); and ``manifest.json``.

    :param projects: a project folder, or a list of them, or of
        ``{"project": crop folder, "store": measurement store}``.
    :param subset_spec: a :class:`SubsetSpec` or a mapping of its fields
        (``tier`` starts from :data:`TIER_PRESETS`).
    :param out_dir: the cache folder. An existing cache of the same id whose
        sources are unchanged is opened and returned; any other content is
        refused unless ``overwrite``.
    :param references: the references scored (default CORUM and STRING >= 0.7).
    :param reference_dir: the folder of the reference files.
    :param pairs: ``{reference: pairs}`` given in place of reference files (tests).
    :param groups: ``{group: genes}`` in place of the CORUM file.
    :param features: the measured features S; None takes
        :func:`spacr.ops_tvn.store_feature_columns` (common to every source).
    :param recipe: the profile recipe of every arm.
    :param profile_settings: the ``ops_*`` profile settings of every arm;
        None is :data:`TIER_PROFILE_SETTINGS`.
    :param pca_components: the principal-component rule of every arm; None
        is the embedding default of :func:`spacr.ops_embedding_profiles.profile_from_embedding`.
    :param memory_gb: the memory budget of the S profile.
    :param overwrite: replace a folder holding something else.
    :param report: called with progress lines.
    :returns: the opened :class:`EvalCache`.
    :raises spacr.embedder_bench.BenchError: on missing crops, genes or
        references, or a folder holding another cache.
    """
    import pandas as pd

    from . import ops_tvn
    from . import ops_embedding_profiles as oep
    from .embedder import _profile_arm

    say = report or (lambda text: LOG.info("%s", text))
    spec = SubsetSpec.from_mapping(subset_spec)
    sources = _sources(projects)
    settings = dict(TIER_PROFILE_SETTINGS if profile_settings is None else profile_settings)
    resolved_recipe, resolved = ops_tvn.resolve_profile_settings({**settings, "ops_profile_recipe": recipe})
    prefix = str(resolved.get("ops_control_prefix") or "nontargeting")
    parts = {i: _store_parts(s["store"], spec.table, spec) for i, s in enumerate(sources)}
    if not any(parts.values()):
        raise BenchError("no store well matches the spec's plates and wells")
    fingerprint = _source_fingerprint(sources, spec.table, spec.object_type, parts)
    if features is None:
        common = None
        for i in parts:
            found = ops_tvn.store_feature_columns(parts[i], table=spec.table)
            common = found if common is None else [c for c in common if c in set(found)]
        measured = list(common or [])
    else:
        measured = [str(c) for c in features]
    if not measured:
        raise BenchError("no measured feature column is common to the sources")
    identity = {"version": CACHE_VERSION, "spec": spec.record(), "sources": fingerprint["sha256"],
                "features": measured, "references": list(references), "recipe": recipe,
                "profile_settings": settings, "pca_components": pca_components,
                "given_pairs": _digest({k: sorted(map(list, map(sorted, v))) for k, v in (pairs or {}).items()}),
                "given_groups": _digest({k: sorted(map(str, v)) for k, v in (groups or {}).items()})}
    cache_id = _digest(identity)
    out = Path(out_dir)
    if (out / MANIFEST).is_file() and not overwrite:
        found = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
        if found.get("cache_id") == cache_id:
            say(f"embedder bench: cache {cache_id} exists; checking it")
            return open_eval_cache(out)
        raise BenchError(f"{out} holds cache {found.get('cache_id')}, not {cache_id}; "
                         "choose another folder or pass overwrite=True")
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise BenchError(f"{out} is not empty; choose another folder or pass overwrite=True")
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".bench_build_", dir=str(out.parent)))
    try:
        started = time.monotonic()
        eligible, crops = _eligible(sources, parts, spec, resolved, prefix)
        subset, genes, held = _draw(eligible, spec, prefix)
        if subset.empty:
            raise BenchError("the spec draws no cell")
        say(f"embedder bench: {len(subset)} cells of {len(genes)} genes ({len(held)} held out), "
            f"{int(subset.is_control.sum())} controls")
        geometry, crop_record = _write_crops(tmp, subset, sources, crops)
        _write_s(tmp, subset, sources, spec.table, measured)
        cells = pd.concat([subset[["plate", "well", "site", "label", "gene", "sgRNA", "held_out",
                                   "is_control", "source"]].reset_index(drop=True), geometry], axis=1)
        cells.insert(0, "cache_row", np.arange(len(cells), dtype=np.int64))
        write_table(cells, tmp / "cells.parquet", canonicalise=False)
        records, pair_files = _reference_tables(tmp, genes, list(references), reference_dir, pairs, groups)
        say("embedder bench: profiling S")
        s_profiles, info = _profile_arm(
            tmp / "store", oep.store_table_source(str(tmp / "store"), spec.table, measured), fuse=False,
            measured=measured, recipe=recipe, memory_gb=memory_gb, settings=settings, table=spec.table,
            scratch_dir=str(tmp / "scratch"), pca_components=pca_components,
            cells=cells[list(_KEYS)], report=None)
        shutil.rmtree(tmp / "scratch", ignore_errors=True)
        write_table(s_profiles, tmp / "s_profiles.parquet", canonicalise=False)
        files = sorted(str(p.relative_to(tmp)) for p in tmp.rglob("*") if _hashed(p.relative_to(tmp)))
        manifest = {
            "cache_id": cache_id, "version": CACHE_VERSION, "identity": identity,
            "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "code_sha": _code_sha(), "source_fingerprint": fingerprint, "sources": sources,
            "spec": spec.record(), "tier": int(spec.tier), "cells": int(len(cells)),
            "genes": genes, "held_out_genes": held, "control_prefix": prefix,
            "controls": int(cells.is_control.sum()), "features": measured, "table": spec.table,
            "recipe": recipe, "resolved_recipe": resolved_recipe, "profile_settings": settings,
            "pca_components": pca_components, "s_profile": {"pca": info.get("pca"), "pcs": info.get("pcs"),
                                                            "genes": int(len(s_profiles))},
            "crops": crop_record, "references": records, "pair_files": pair_files,
            "files": {name: _file_sha256(tmp / name) for name in files},
            "build_seconds": round(time.monotonic() - started, 3)}
        (tmp / MANIFEST).write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
        if out.exists():
            out.rmdir()
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    say(f"embedder bench: cache {cache_id} written to {out}")
    return open_eval_cache(out)


class EvalCache:
    """An opened evaluation cache (see :func:`build_eval_cache`); ``cells`` holds one row per
    cached cell, in cache row order.

    :param path: the cache folder.
    :param manifest: its manifest.
    """

    def __init__(self, path: Any, manifest: Mapping[str, Any]) -> None:
        """Hold the folder and its manifest; the arrays are opened on first use."""
        import pandas as pd

        self.path = Path(path)
        self.manifest = dict(manifest)
        self.cells = pd.read_parquet(self.path / "cells.parquet")
        self._pixels = None
        self._masks = None

    @property
    def cache_id(self) -> str:
        """The stable id: the hash of the spec, the sources' fingerprint, the features and the references."""
        return str(self.manifest["cache_id"])

    @property
    def tier(self) -> int:
        """The tier label of the subset."""
        return int(self.manifest["tier"])

    @property
    def store(self) -> Path:
        """The cache's spaCR store of the measured features."""
        return self.path / "store"

    @property
    def features(self) -> List[str]:
        """The measured feature columns S."""
        return list(self.manifest["features"])

    @property
    def held_out_genes(self) -> List[str]:
        """The held-out genes."""
        return list(self.manifest["held_out_genes"])

    @property
    def references(self) -> List[str]:
        """The scored references, the first being the one :data:`PRIMARY_METRIC` reads."""
        return list(self.manifest["pair_files"])

    def rows(self, split: str = "all"):
        """The cells of ``split``: ``'all'``, ``'train'`` (no held-out gene) or ``'held_out'``.

        A trainer takes ``'train'``: its genes never include a held-out one.
        """
        if split == "all":
            return self.cells
        if split == "train":
            return self.cells[~self.cells.held_out]
        if split == "held_out":
            return self.cells[self.cells.held_out]
        raise BenchError("split must be 'all', 'train' or 'held_out'")

    def keys(self):
        """The four profile keys of every cell, as text, in cache row order."""
        return self.cells[list(_KEYS)].astype(str)

    def pairs(self, reference: str):
        """The pairs of ``reference`` among the subset's genes, as a set of sorted tuples.

        :param reference: a name of :attr:`references`.
        """
        import pandas as pd

        frame = pd.read_parquet(self.path / self.manifest["pair_files"][reference])
        return frozenset(zip(frame.gene_a.astype(str), frame.gene_b.astype(str)))

    def groups(self) -> Dict[str, List[str]]:
        """The CORUM groups among the subset's genes."""
        import pandas as pd

        frame = pd.read_parquet(self.path / "groups.parquet")
        return {str(g): sorted(part.gene.astype(str)) for g, part in frame.groupby("group")}

    def s_profiles(self):
        """The gene-level S profiles."""
        import pandas as pd

        return pd.read_parquet(self.path / "s_profiles.parquet")

    def s_matrix(self, clean: bool = True) -> np.ndarray:
        """The per-cell measured features in cache row order; ``clean`` fills gaps with column medians,
        drops columns without spread and standardises each column (the S of the ridge and the probes)."""
        raw = np.load(self.path / "s_cells.npy").astype(np.float64)
        if not clean:
            return raw
        raw[~np.isfinite(raw)] = np.nan
        median = np.nanmedian(np.where(np.isnan(raw).all(0, keepdims=True), 0.0, raw), axis=0)
        filled = np.where(np.isnan(raw), median[None, :], raw)
        return _standardised(filled).astype(np.float64)

    def _arrays(self):
        """The flat pixel and mask buffers, memory-mapped."""
        if self._pixels is None:
            self._pixels = np.load(self.path / "crops_pixels.npy", mmap_mode="r")
            self._masks = np.load(self.path / "crops_masks.npy", mmap_mode="r")
        return self._pixels, self._masks

    def crop_rows(self) -> List[Dict[str, Any]]:
        """One row per cell for :class:`spacr.embedder._PolicyStack`: its cache row, height and width."""
        return [{"cache_row": int(r), "height": int(h), "width": int(w)}
                for r, h, w in zip(self.cells.cache_row, self.cells.height, self.cells.width)]

    def read_crops(self, rows: Sequence[Mapping[str, Any]], *,
                   context: bool = True) -> List[Tuple[np.ndarray, np.ndarray]]:
        """The cached crops of ``rows`` at their saved size, as :func:`spacr.crop_store.read_crops` gives them.

        ``context`` is applied by the crop store's own
        :func:`spacr.crop_store._finish_crop`, so a cached crop reaches the
        input policy exactly as a stored one would.

        :param rows: mappings with ``cache_row``.
        :param context: keep the pixels around each object.
        """
        from .crop_store import _finish_crop

        pixels, masks = self._arrays()
        cells = self.cells
        out = []
        for row in rows:
            i = int(row["cache_row"])
            c, h, w = int(cells.channels.iat[i]), int(cells.height.iat[i]), int(cells.width.iat[i])
            start, mstart = int(cells.offset.iat[i]), int(cells.mask_offset.iat[i])
            pix = np.asarray(pixels[start:start + c * h * w]).reshape(c, h, w)
            mask = np.asarray(masks[mstart:mstart + h * w]).reshape(h, w).astype(bool)
            out.append(_finish_crop(pix, mask, context, None))
        return out

    def verify(self, *, sources: bool = True, files: bool = True) -> None:
        """Refuse a stale or altered cache.

        :param sources: recompute the sources' fingerprint (store parts'
            sizes and times, crop commits' digests) and compare it.
        :param files: recompute every cache file's SHA-256 and compare it.
        :raises spacr.embedder_bench.BenchError: naming what changed.
        """
        if int(self.manifest.get("version", -1)) != CACHE_VERSION:
            raise BenchError(f"{self.path} is a version {self.manifest.get('version')} cache; this spaCR "
                             f"reads version {CACHE_VERSION}; build it again")
        if files:
            for name, digest in self.manifest["files"].items():
                path = self.path / name
                if not path.is_file() or _file_sha256(path) != digest:
                    raise BenchError(f"the cache file {name} is missing or changed since the cache was built; "
                                     "build the cache again")
        if sources:
            spec = SubsetSpec.from_mapping({k: (tuple(v) if isinstance(v, list) else v)
                                            for k, v in self.manifest["spec"].items()})
            found_sources = [dict(s) for s in self.manifest["sources"]]
            try:
                parts = {i: _store_parts(s["store"], spec.table, spec) for i, s in enumerate(found_sources)}
                now = _source_fingerprint(found_sources, spec.table, spec.object_type, parts)
            except (OSError, ValueError) as error:
                raise BenchError(f"the cache's sources cannot be read ({error}); the cache is stale") from error
            if now["sha256"] != self.manifest["source_fingerprint"]["sha256"]:
                raise BenchError(f"the sources of cache {self.cache_id} changed since it was built (a store part "
                                 "or a crop commit differs); the cache is stale, build it again")


def open_eval_cache(path: Any, *, check_sources: bool = True, check_files: bool = True) -> EvalCache:
    """Open a cache folder, refusing a stale or altered one (:meth:`EvalCache.verify`).

    :param path: the cache folder.
    :param check_sources: compare the sources' fingerprint with the manifest's.
    :param check_files: compare every cache file's SHA-256 with the manifest's.
    :returns: the :class:`EvalCache`.
    """
    path = Path(path)
    if not (path / MANIFEST).is_file():
        raise BenchError(f"{path} has no {MANIFEST}; build the cache with build_eval_cache")
    manifest = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
    cache = EvalCache(path, manifest)
    cache.verify(sources=check_sources, files=check_files)
    return cache


def _encoder_record(encoder: Any, choice: Any, encoder_id: Optional[str]) -> Tuple[str, Dict[str, Any]]:
    """The encoder id and the record its config hash is made of."""
    from .embedder import EmbedderChoice, weights_record

    if isinstance(encoder, EmbedderChoice) or (encoder is None and choice is not None):
        chosen = encoder if isinstance(encoder, EmbedderChoice) else choice
        record = {"kind": "embedder", "choice": dataclasses.asdict(chosen)}
        try:
            record["weights"] = weights_record(chosen)
        except Exception as error:  # noqa: BLE001 - a record that cannot be made is noted, not fatal
            record["weights"] = f"unrecorded: {error}"
        name = encoder_id or f"{chosen.name}:{chosen.variant or 'default'}"
        return name, record
    if callable(encoder):
        own = getattr(encoder, "record", None)
        own = own() if callable(own) else own
        record = {"kind": "callable", "name": getattr(encoder, "__qualname__", type(encoder).__name__),
                  "record": own if isinstance(own, Mapping) else None,
                  "choice": dataclasses.asdict(choice) if choice is not None else None}
        return encoder_id or str(getattr(encoder, "bench_id", record["name"])), record
    raise BenchError("encoder must be an EmbedderChoice, a callable, precomputed embeddings or 'S'")


def _aligned(embeddings: Any, cache: EvalCache) -> np.ndarray:
    """Precomputed embeddings in cache row order: an array row for row, or a table keyed by
    ``cache_row`` or by the four profile keys."""
    import pandas as pd

    if isinstance(embeddings, (str, os.PathLike)):
        path = str(embeddings)
        embeddings = np.load(path) if path.endswith(".npy") else pd.read_parquet(path)
    if isinstance(embeddings, pd.DataFrame):
        frame = embeddings
        values = [c for c in frame.columns if c not in (*_KEYS, "cache_row", "object_key", "crop_key")]
        if "cache_row" in frame:
            index = frame.cache_row.to_numpy(np.int64)
        elif set(_KEYS) <= set(frame.columns):
            keys = cache.keys().assign(cache_row=cache.cells.cache_row.to_numpy())
            index = frame[list(_KEYS)].astype(str).merge(keys, on=list(_KEYS), how="left").cache_row
            if index.isna().any():
                raise BenchError(f"{int(index.isna().sum())} embedding rows name cells the cache does not hold")
            index = index.to_numpy(np.int64)
        else:
            raise BenchError("a table of embeddings needs cache_row or plate, well, site and label")
        if len(set(index)) != len(index) or len(index) != len(cache.cells):
            raise BenchError(f"the embeddings must name each of the {len(cache.cells)} cached cells once")
        out = np.zeros((len(index), len(values)), np.float32)
        out[index] = frame[values].to_numpy(np.float32)
        return out
    out = np.asarray(embeddings, np.float32)
    if out.ndim != 2 or out.shape[0] != len(cache.cells):
        raise BenchError(f"embeddings must be ({len(cache.cells)}, dims) in cache row order; got {out.shape}")
    return out


def _embed(cache: EvalCache, encoder: Any, choice: Any, *, input_policy: Any, context: bool,
           chunk: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    """The cached crops through :func:`spacr.embedder.embed_project`'s code path: its input policy
    (resolved against the encoder), its policy stack (with the cache as reader), its channel-scale
    rule and its encode loop."""
    from . import embeddings as _emb
    from .embedder import (EmbedderChoice, InputPolicy, _encode_rows, _policy_stack, _resolved_policy,
                           _stack_spec, default_input_policy, embedder_spec)

    if isinstance(encoder, EmbedderChoice):
        choice, run = encoder, None
    else:
        run = encoder
        if choice is None:
            channels = tuple(range(int(cache.cells.channels.iat[0])))
            choice = EmbedderChoice("dinov3", channels=channels)
    project = cache.manifest["sources"][0]["project"]
    spec = embedder_spec(choice, project)
    policy = InputPolicy.from_any(input_policy) or default_input_policy(choice, spec)
    run = run if run is not None else _emb._loaded_encoder(spec)
    policy = _resolved_policy(choice, spec, run, policy)
    stack = _policy_stack(project, cache.crop_rows(), choice, spec, run, policy, context=context,
                          reader=cache.read_crops)
    spec = _stack_spec(stack, spec, run)
    result, _sizes = _encode_rows(stack, list(range(len(stack))), spec, run, int(chunk))
    return np.asarray(result.values, np.float32), {
        "input_policy": policy.to_dict(), "input_policy_hash": policy.policy_hash,
        "frame": list(stack.shape[1:]), "channel_scale": list(spec.channel_scale or ()),
        "dims": int(result.values.shape[1]), "fingerprint": getattr(result.spec, "fingerprint", None)}


def _ridge_residual(s: np.ndarray, e: np.ndarray, groups: np.ndarray, folds: int,
                    seed: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    """E less its cross-fitted ridge prediction from S: folds by gene, so no gene predicts itself."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold

    n_groups = len(set(groups))
    splits = max(2, min(int(folds), n_groups))
    predicted = np.zeros_like(e, dtype=np.float64)
    alphas = []
    for train, test in GroupKFold(n_splits=splits).split(s, e, groups):
        model = RidgeCV(alphas=_RIDGE_ALPHAS).fit(s[train], e[train])
        predicted[test] = model.predict(s[test])
        alphas.append(float(model.alpha_))
    residual = e.astype(np.float64) - predicted
    total = float(((e - e.mean(0)) ** 2).sum())
    share = float((residual ** 2).sum() / total) if total > 0 else float("nan")
    return residual.astype(np.float32), {"residual_share": share, "r2": 1.0 - share, "folds": splits,
                                         "alphas": alphas, "seed": int(seed)}


def _standardised(x: np.ndarray) -> np.ndarray:
    """Columns centred and scaled; a column without spread is dropped."""
    from .ops_tvn import _column_mean_sd

    x = np.asarray(x, np.float64)
    mean, std = _column_mean_sd(x, zero_sd="keep")
    keep = std > 1e-12
    return (x[:, keep] - mean[keep]) / std[keep]


def _probe(features: Mapping[str, np.ndarray], cells, *, folds: int, k: int, seed: int) -> Dict[str, Any]:
    """kNN and linear probes of gene identity on the held-out genes' cells.

    Folds are stratified by gene and grouped by guide (a guide's cells are
    never both trained and tested on) when every gene has two guides or more,
    else stratified by gene alone. Each fold standardises on its training
    cells. Scores are balanced accuracies, with chance 1 / genes.
    """
    from .sklearn_compat import logistic_regression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    from sklearn.neighbors import KNeighborsClassifier
    from .ops_tvn import _column_mean_sd

    chosen = (cells.held_out & ~cells.is_control).to_numpy()
    genes = cells.gene.to_numpy()[chosen]
    guides = cells.sgRNA.to_numpy()[chosen]
    out: Dict[str, Any] = {"genes": int(len(set(genes))), "cells": int(chosen.sum())}
    if out["genes"] < 2:
        out["skipped"] = "fewer than two held-out genes"
        return out
    per_gene = {g: (genes == g).sum() for g in set(genes)}
    guides_per_gene = {g: len(set(guides[genes == g])) for g in set(genes)}
    grouped = min(guides_per_gene.values()) >= 2
    splits = max(2, min(int(folds), min(guides_per_gene.values()) if grouped else min(per_gene.values())))
    if not grouped and min(per_gene.values()) < 2:
        out["skipped"] = "a held-out gene has one cell"
        return out
    cv = (StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=seed) if grouped
          else StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed))
    split = list(cv.split(np.zeros(len(genes)), genes, guides if grouped else None))
    out.update(folds=splits, grouped_by="guide" if grouped else "none", chance=1.0 / out["genes"])
    for arm, matrix in features.items():
        x = np.asarray(matrix, np.float64)[chosen]
        knn, linear = [], []
        for train, test in split:
            mean, sd = _column_mean_sd(x[train], zero_sd="exact")
            a, b = (x[train] - mean) / sd, (x[test] - mean) / sd
            neighbours = KNeighborsClassifier(n_neighbors=min(int(k), len(train)), metric="cosine")
            knn.append(balanced_accuracy_score(genes[test], neighbours.fit(a, genes[train]).predict(b)))
            model = logistic_regression(C=1.0, max_iter=300)
            linear.append(balanced_accuracy_score(genes[test], model.fit(a, genes[train]).predict(b)))
        out[f"knn_{arm}"] = float(np.mean(knn))
        out[f"linear_{arm}"] = float(np.mean(linear))
    return out


def _write_embedding(path: Path, keys, values: np.ndarray) -> Path:
    """A Parquet embedding source keyed by plate, well, site and label."""
    import pandas as pd

    frame = keys.reset_index(drop=True).copy()
    frame = pd.concat([frame, pd.DataFrame(values.astype(np.float32),
                                           columns=[f"emb_{j:04d}" for j in range(values.shape[1])])], axis=1)
    write_table(frame, path, canonicalise=False)
    return path


def _reference_tag(index: int, name: str) -> str:
    """The column prefix of a reference: ``corum``, ``string`` or the name made safe."""
    base = name.split(">")[0].split("@")[0].lower()
    return "".join(ch if ch.isalnum() else "_" for ch in base) or f"ref{index}"


def score(encoder_or_embeddings: Any, cache: Union[EvalCache, str, os.PathLike], tier: Optional[int] = None, *,
          choice: Any = None, encoder_id: Optional[str] = None, results: Any = None,
          input_policy: Any = None, context: bool = True, chunk: int = 256, n_boot: int = 200, seed: int = 0,
          null_size: int = 1000, probe_folds: int = 5, knn_k: int = 10, ridge_folds: int = 5,
          memory_gb: float = 4.0, scratch_dir: Optional[str] = None, extra: Optional[Mapping[str, Any]] = None,
          report: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Score one encoder on a cache and append ONE result row to the results Parquet (item 1204 step 3).

    E, the encoder's per-cell embedding, comes from (in this order): ``'S'``
    (:data:`BASELINE_S`, the cleaned measured features themselves, a check
    row); precomputed embeddings (an array in cache row order, a table keyed
    by ``cache_row`` or the four profile keys, or a ``.npy`` / Parquet file);
    an :class:`spacr.embedder.EmbedderChoice` (its backbone is loaded); or a
    callable encoder (``choice`` sets its channels and scaling; None is
    every channel, scaled to [0, 1] per channel as DINOv3 is). Crops are
    embedded through :func:`spacr.embedder.embed_project`'s code path, under
    ``input_policy``; the policy record and its hash are part of the
    encoder record and so of the config hash.

    Then, on the cached cells:

    - probes: kNN (cosine, ``knn_k``) and logistic-regression probes of gene
      identity on the held-out genes' cells, folds stratified by gene and
      grouped by guide, for E, S and S+E (balanced accuracy, chance 1 / genes);
    - retrieval: E and S+E gene profiles (fused as
      :func:`spacr.embedder.evaluate_s_plus_e` fuses them, by the same
      :func:`spacr.embedder._profile_arm`) and the cached S profiles, scored by
      the same :func:`spacr.embedder._score_arms` against each reference: mAP
      and recall (share of genes with q < 0.05), on all genes and on the
      held-out genes;
    - information beyond S: (a) PRIMARY, S+E minus S mAP with its bootstrap
      interval over genes (``info_beyond_s``, first reference); (b) the ridge
      residual: E less its ridge prediction from S, cross-fitted with folds
      by gene, profiled and scored as an embedding (``E_resid``), with the
      share of E's variance S does not predict.

    :param encoder_or_embeddings: see above.
    :param cache: an :class:`EvalCache` or its folder (opened and checked).
    :param tier: the tier the cache must be; None takes the cache's.
    :param choice: the embedder choice of a callable encoder.
    :param encoder_id: the name in the result row; None derives one.
    :param results: the results Parquet appended to; None is
        ``<cache>/results.parquet``; False appends nothing.
    :param input_policy: an :class:`spacr.embedder.InputPolicy` (or its
        record, JSON text or mode name); None takes
        :func:`spacr.embedder.default_input_policy` of the choice. Its patch
        is filled from the encoder.
    :param context: keep the pixels around each object.
    :param chunk: crops encoded at a time.
    :param n_boot: bootstrap resamples over genes.
    :param seed: the seed of the bootstrap, the probe folds and the ridge.
    :param null_size: random rankings per list shape for the recall's q values
        (kept in ``<cache>/nulls``).
    :param probe_folds: the most probe folds.
    :param knn_k: the kNN probe's neighbours.
    :param ridge_folds: the ridge's gene folds.
    :param memory_gb: the memory budget of each profile.
    :param scratch_dir: the scratch folder of the profiles; None is a temporary folder.
    :param extra: further columns for the row (a training run's step, a sweep axis).
    :param report: called with progress lines.
    :returns: the result row (also appended to ``results``), with the
        nested detail under ``detail``.
    :raises spacr.embedder_bench.BenchError: for a cache of another tier, or
        embeddings that do not match the cache.
    """
    import pandas as pd

    from . import embedder as emb

    say = report or (lambda text: LOG.info("%s", text))
    started = time.monotonic()
    if not isinstance(cache, EvalCache):
        cache = open_eval_cache(cache)
    if tier is not None and int(tier) != cache.tier:
        raise BenchError(f"cache {cache.cache_id} is a tier {cache.tier} cache; tier {tier} was asked for")
    cells = cache.cells
    s_clean = cache.s_matrix(clean=True)
    embed_record: Dict[str, Any] = {}
    if isinstance(encoder_or_embeddings, str) and encoder_or_embeddings == BASELINE_S:
        values = s_clean.astype(np.float32)
        name, record = encoder_id or BASELINE_S, {"kind": "baseline", "name": BASELINE_S}
    elif isinstance(encoder_or_embeddings, (np.ndarray, pd.DataFrame, str, os.PathLike)):
        values = _aligned(encoder_or_embeddings, cache)
        name = encoder_id or "precomputed"
        record = {"kind": "precomputed", "sha256": hashlib.sha256(np.ascontiguousarray(values)).hexdigest()}
    else:
        name, record = _encoder_record(encoder_or_embeddings, choice, encoder_id)
        say(f"embedder bench: embedding {len(cells)} cached crops with {name}")
        values, embed_record = _embed(cache, encoder_or_embeddings, choice, input_policy=input_policy,
                                      context=context, chunk=chunk)
        record.update(input_policy=embed_record["input_policy"],
                      input_policy_hash=embed_record["input_policy_hash"], context=bool(context))
    embed_seconds = time.monotonic() - started
    if not np.isfinite(values).all():
        raise BenchError(f"the embedding of {name} has {int((~np.isfinite(values)).sum())} non-finite values")
    settings_record = {"n_boot": int(n_boot), "seed": int(seed), "null_size": int(null_size),
                       "probe_folds": int(probe_folds), "knn_k": int(knn_k), "ridge_folds": int(ridge_folds)}
    config_hash = _digest({"encoder": record, "score": settings_record})
    groups = np.where(cells.is_control, "ctrl:" + cells.sgRNA.astype(str), cells.gene.astype(str))
    residual, ridge = _ridge_residual(s_clean, values, groups, ridge_folds, seed)
    s_block, e_block = _standardised(s_clean), _standardised(values)
    s_e = np.hstack([s_block / np.sqrt(max(s_block.shape[1], 1)), e_block / np.sqrt(max(e_block.shape[1], 1))])
    probes = _probe({"E": values, "S": s_clean, "S+E": s_e}, cells, folds=probe_folds, k=knn_k, seed=seed)
    keys = cache.keys()
    common = dict(recipe=cache.manifest["recipe"], memory_gb=memory_gb,
                  settings=cache.manifest["profile_settings"], table=cache.manifest["table"],
                  pca_components=cache.manifest["pca_components"], cells=keys, report=None)
    profiles = {"S": cache.s_profiles()}
    profile_info: Dict[str, Any] = {}
    work = Path(tempfile.mkdtemp(prefix="spacr_bench_", dir=scratch_dir))
    try:
        e_path = _write_embedding(work / "e.parquet", keys, values)
        r_path = _write_embedding(work / "r.parquet", keys, residual)
        for arm, path, fuse in (("E", e_path, False), ("S+E", e_path, True), ("E_resid", r_path, False)):
            say(f"embedder bench: profiling {arm}")
            try:
                profiles[arm], info = emb._profile_arm(cache.store, str(path), fuse=fuse, measured=cache.features,
                                                       scratch_dir=str(work / "scratch"), **common)
                profile_info[arm] = {"pca": info.get("pca"), "cells": info.get("cells")}
            except (ValueError, np.linalg.LinAlgError) as error:
                if arm != "E_resid":
                    raise
                profile_info[arm] = {"error": str(error)}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    held = set(cache.held_out_genes)
    row: Dict[str, Any] = {"encoder_id": name, "config_hash": config_hash, "cache_id": cache.cache_id,
                           "tier": cache.tier, "cells": int(len(cells)), "dims": int(values.shape[1])}
    detail: Dict[str, Any] = {"encoder": record, "embedding": embed_record, "score_settings": settings_record,
                              "profiles": profile_info, "ridge": ridge, "probes": probes, "retrieval": {}}
    for index, reference in enumerate(cache.references):
        tag = _reference_tag(index, reference)
        pairs = cache.pairs(reference)
        for scope, keep in (("all", None), ("held_out", held)):
            if keep is not None and not keep:
                continue
            try:
                scored = emb._score_arms(profiles, pairs, keep=keep, n_boot=n_boot, seed=seed,
                                         null_size=null_size, null_cache=str(cache.path / "nulls"))
            except emb.EmbedderError as error:
                detail["retrieval"][f"{tag}_{scope}"] = {"error": str(error)}
                continue
            scored.pop("per_gene")
            detail["retrieval"][f"{tag}_{scope}"] = scored
            suffix = "" if scope == "all" else "_heldout"
            for arm, found in scored["arms"].items():
                row[f"{tag}{suffix}_mAP_{arm}"] = found["mAP"]
                row[f"{tag}{suffix}_recall_{arm}"] = found.get("recall")
            delta = scored["effect"].get("s_plus_e_minus_s", {})
            row[f"{tag}{suffix}_delta_SE_S"] = delta.get("mean")
            row[f"{tag}{suffix}_delta_SE_S_lo"] = delta.get("ci_low")
            row[f"{tag}{suffix}_delta_SE_S_hi"] = delta.get("ci_high")
            row[f"{tag}{suffix}_genes"] = delta.get("genes")
    first = _reference_tag(0, cache.references[0]) if cache.references else None
    row[PRIMARY_METRIC] = row.get(f"{first}_delta_SE_S") if first else None
    row["ridge_residual_share"] = ridge["residual_share"]
    row["ridge_r2"] = ridge["r2"]
    first_tag = first or ""
    row["ridge_residual_mAP"] = row.get(f"{first_tag}_mAP_E_resid")
    for key, value in probes.items():
        if key.startswith(("knn_", "linear_")) or key in ("chance", "genes", "cells"):
            row[f"probe_{key}"] = value
    total = time.monotonic() - started
    row.update(embed_seconds=round(embed_seconds, 3), score_seconds=round(total - embed_seconds, 3),
               total_seconds=round(total, 3), code_sha=_code_sha(),
               scored_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    row.update(dict(extra or {}))
    row["detail"] = json.dumps(detail, default=str)
    if results is not False:
        _append(Path(results) if results else cache.path / "results.parquet", row)
    say(f"embedder bench: {name}: {PRIMARY_METRIC} {row[PRIMARY_METRIC]}, ridge residual share "
        f"{ridge['residual_share']:.3g}, {total:.1f} s")
    return row


def _append(path: Path, row: Mapping[str, Any]) -> None:
    """Append one row to a results Parquet, written whole to a temporary file and moved into place."""
    import pandas as pd

    frame = pd.DataFrame([dict(row)])
    if path.is_file():
        frame = pd.concat([pd.read_parquet(path), frame], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{os.getpid()}.{path.name}")
    write_table(frame, tmp, canonicalise=False)
    os.replace(tmp, path)


def read_results(path: Any):
    """The results Parquet as a table (one row per score).

    :param path: the results Parquet.
    """
    import pandas as pd

    return pd.read_parquet(path)


def baseline_choices(channels: Sequence[int], *, stains: Sequence[str] = (),
                     spacrem_weights: Optional[str] = None, spacrem_sha256: Optional[str] = None,
                     dinov3_variant: Optional[str] = None, subcell_variant: Optional[str] = None,
                     subcell_channels: Optional[Sequence[int]] = None,
                     cell_dino_weights: Optional[str] = None, cell_dino_sha256: Optional[str] = None,
                     cell_dino_variant: Optional[str] = None,
                     cell_dino_channels: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """The baselines scored through the same :func:`score` call, by name.

    Always ``'S'`` (:data:`BASELINE_S`) and DINOv3 (pinned download, the
    one-time licence notice). The plate A PT spaCRem needs its local file and
    SHA-256 (it is not published); SubCell needs its variant and model-order
    channels; Cell-DINO needs its local file and SHA-256 (nothing is
    downloaded). A baseline without its inputs is left out.

    :param channels: the crop channels of DINOv3 and spaCRem, in model order.
    :param stains: their stain names.
    :returns: ``{name: 'S' or EmbedderChoice}``.
    """
    from .embedder import EmbedderChoice

    out: Dict[str, Any] = {"S": BASELINE_S,
                           "dinov3": EmbedderChoice("dinov3", variant=dinov3_variant, channels=tuple(channels),
                                                    stains=tuple(stains))}
    if spacrem_weights:
        out["spacrem_plate_a_pt"] = EmbedderChoice("spacrem", variant="trained", weights=spacrem_weights,
                                                   weights_sha256=spacrem_sha256, channels=tuple(channels),
                                                   stains=tuple(stains))
    if subcell_variant and subcell_channels:
        out["subcell"] = EmbedderChoice("subcell", variant=subcell_variant, channels=tuple(subcell_channels))
    if cell_dino_weights and cell_dino_variant:
        out["cell_dino"] = EmbedderChoice("cell_dino", variant=cell_dino_variant, weights=cell_dino_weights,
                                          weights_sha256=cell_dino_sha256,
                                          channels=tuple(cell_dino_channels or channels))
    return out


def successive_halving(candidates: Mapping[str, Any], caches: Sequence[Any], *, keep: float = 0.5,
                       metric: str = PRIMARY_METRIC, **score_kwargs: Any) -> List[Dict[str, Any]]:
    """Score every candidate on the first cache, keep the best share, score those on the next, and so on.

    :param candidates: ``{encoder_id: encoder}`` as :func:`score` takes them.
    :param caches: the caches of rising tiers.
    :param keep: the share kept after each round (at least one).
    :param metric: the result column ranked, higher is better.
    :param score_kwargs: passed to :func:`score`.
    :returns: one ``{"cache_id", "tier", "rows", "kept"}`` per round.
    """
    if not 0 < float(keep) <= 1:
        raise BenchError("keep must be above 0 and at most 1")
    alive = dict(candidates)
    rounds = []
    for cache in caches:
        cache = cache if isinstance(cache, EvalCache) else open_eval_cache(cache)
        rows = [score(encoder, cache, encoder_id=name, **score_kwargs) for name, encoder in alive.items()]
        ranked = sorted(rows, key=lambda r: -np.nan_to_num(float(r.get(metric) or np.nan), nan=-np.inf))
        kept = [r["encoder_id"] for r in ranked[:max(1, int(np.ceil(len(ranked) * float(keep))))]]
        rounds.append({"cache_id": cache.cache_id, "tier": cache.tier, "rows": rows, "kept": kept})
        alive = {name: alive[name] for name in kept}
    return rounds


def _int_list(text: Optional[str]) -> Tuple[int, ...]:
    """``'0,2'`` as ``(0, 2)``."""
    return tuple(int(v) for v in str(text).split(",") if v.strip()) if text else ()


def _names(text: Optional[str]) -> Optional[Tuple[str, ...]]:
    """A file of names (one per line) or a comma-separated list."""
    if not text:
        return None
    if os.path.isfile(text):
        return tuple(line.strip() for line in Path(text).read_text(encoding="utf-8").splitlines() if line.strip())
    return tuple(v.strip() for v in text.split(",") if v.strip())


def _parser() -> argparse.ArgumentParser:
    """The ``spacr embed-bench`` parser."""
    parser = argparse.ArgumentParser(prog="spacr embed-bench",
                                     description="Fast cached evaluation of image encoders against the "
                                                 "measured features (item 1204).")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build-cache", help="draw a subset and write its evaluation cache once")
    build.add_argument("--project", action="append", required=True,
                       help="a project folder (repeat for several); PROJECT=STORE names its store")
    build.add_argument("--out", required=True, help="the cache folder")
    build.add_argument("--tier", type=int, default=0, choices=sorted(TIER_PRESETS))
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--cells-per-gene", type=int, default=None, help="default: the tier's")
    build.add_argument("--all-cells", action="store_true", help="every eligible cell (cells_per_gene None)")
    build.add_argument("--genes", default=None, help="a count, a comma list or a file of gene names")
    build.add_argument("--held-out", default="0.25", help="a share, a count, a comma list or a file")
    build.add_argument("--control-share", type=float, default=0.1)
    build.add_argument("--plates", default=None, help="comma list")
    build.add_argument("--wells", default=None, help="comma list")
    build.add_argument("--object-type", default="cell")
    build.add_argument("--cell-state", default="interphase_rule", choices=("interphase_rule", "all"))
    build.add_argument("--reference-dir", default=None)
    build.add_argument("--references", nargs="+", default=list(DEFAULT_REFERENCES))
    build.add_argument("--pca-components", default=None)
    build.add_argument("--overwrite", action="store_true")
    run = commands.add_parser("score", help="score one encoder or embedding on a cache; append a result row")
    run.add_argument("--cache", required=True)
    run.add_argument("--tier", type=int, default=None)
    what = run.add_mutually_exclusive_group(required=True)
    what.add_argument("--embedder", choices=("spacrem", "subcell", "cell_dino", "dinov3"))
    what.add_argument("--embeddings", help="a .npy (cache row order) or Parquet (cache_row or keys) file")
    what.add_argument("--baseline", choices=(BASELINE_S,))
    run.add_argument("--variant", default=None)
    run.add_argument("--weights", default=None)
    run.add_argument("--weights-sha256", default=None)
    run.add_argument("--channels", default=None, help="comma list, model order")
    run.add_argument("--device", default=None)
    run.add_argument("--batch-size", type=int, default=64)
    run.add_argument("--encoder-id", default=None)
    run.add_argument("--results", default=None, help="default: <cache>/results.parquet")
    run.add_argument("--input-policy", default=None,
                     help="the network-input policy as JSON, for example "
                          "'{\"mode\": \"resize_square\", \"size\": 224}', or native; "
                          "default: the embedder's default policy")
    run.add_argument("--no-context", action="store_true")
    run.add_argument("--n-boot", type=int, default=200)
    run.add_argument("--seed", type=int, default=0)
    show = commands.add_parser("show", help="print a results Parquet")
    show.add_argument("results")
    return parser


def _held_out_arg(text: str) -> Any:
    """``--held-out`` as a share, a count or names."""
    try:
        value = float(text)
    except ValueError:
        return _names(text)
    return value if "." in text else int(value)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``spacr embed-bench build-cache | score | show``: exit 0 on success, 2 on a refused input."""
    args = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        if args.command == "build-cache":
            projects = []
            for item in args.project:
                project, _, store = item.partition("=")
                projects.append({"project": project, "store": store or None})
            spec: Dict[str, Any] = {"tier": args.tier, "seed": args.seed, "control_share": args.control_share,
                                    "held_out": _held_out_arg(args.held_out), "object_type": args.object_type,
                                    "cell_state": args.cell_state, "plates": _names(args.plates) or (),
                                    "wells": _names(args.wells) or ()}
            if args.all_cells:
                spec["cells_per_gene"] = None
            elif args.cells_per_gene is not None:
                spec["cells_per_gene"] = args.cells_per_gene
            if args.genes:
                spec["genes"] = int(args.genes) if args.genes.isdigit() else _names(args.genes)
            cache = build_eval_cache(projects, spec, args.out, references=args.references,
                                     reference_dir=args.reference_dir, pca_components=args.pca_components,
                                     overwrite=args.overwrite, report=print)
            print(json.dumps({"cache_id": cache.cache_id, "path": str(cache.path), "cells": len(cache.cells),
                              "tier": cache.tier}))
            return 0
        if args.command == "score":
            from .embedder import EmbedderChoice

            if args.baseline:
                target: Any = args.baseline
            elif args.embeddings:
                target = args.embeddings
            else:
                target = EmbedderChoice(args.embedder, variant=args.variant, weights=args.weights,
                                        weights_sha256=args.weights_sha256, channels=_int_list(args.channels),
                                        device=args.device, batch_size=args.batch_size)
            row = score(target, args.cache, args.tier, encoder_id=args.encoder_id, results=args.results,
                        input_policy=args.input_policy, context=not args.no_context, n_boot=args.n_boot, seed=args.seed,
                        report=print)
            row.pop("detail", None)
            print(json.dumps(row, default=str))
            return 0
        frame = read_results(args.results).drop(columns=["detail"], errors="ignore")
        print(frame.to_string())
        return 0
    except (BenchError, ValueError) as error:
        print(f"spacr embed-bench: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
