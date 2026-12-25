"""Item 1108: one decode implementation for the barcode and the spacer-prefix paths.

The fixtures in ``tests/data/one_decode_1108`` were frozen from the build
before item 1108 (commit 08da685c85) on synthetic data: the prefix matcher's
rows for four limits and two metrics, and the cell tables of every quality
method. A change of the shared core must reproduce them exactly.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from spacr import ops_prefix as P
from spacr.ops_sbs import LibraryMatcher

DATA = os.path.join(os.path.dirname(__file__), "data", "one_decode_1108")


def _whitelist(collision: str):
    table = pd.read_csv(os.path.join(DATA, "library.csv"))
    lib = P.spacer_prefix_library(table, prefix_length=10, collision=collision)
    return lib, P.prefix_decoy_library(lib, 3, 1)


def _text(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.astype(object).where(frame.notna(), "").astype(str)


@pytest.mark.parametrize("collision", ["exclude", "gene_level"])
@pytest.mark.parametrize("metric,limit", [("hamming", 0), ("hamming", 1), ("hamming", 2),
                                          ("levenshtein", 0), ("levenshtein", 1)])
def test_prefix_matcher_keeps_statuses_1108(collision, metric, limit):
    """match_prefix_reads gives the rows the pre-1108 implementation gave."""
    _, whitelist = _whitelist(collision)
    reads = pd.read_csv(os.path.join(DATA, f"match_reads_{collision}.csv"),
                        keep_default_na=False)["read"].astype(str).tolist()
    frozen = pd.read_csv(os.path.join(DATA, f"match_{collision}_{metric}_{limit}.csv"),
                         keep_default_na=False, dtype=str)
    got = P.match_prefix_reads(reads, whitelist, metric=metric, max_distance=limit)
    pd.testing.assert_frame_equal(_text(got), frozen, check_exact=True)
    assert set(got["status"]) >= {"exact", "out_of_library"}


def test_library_matcher_detail_agrees_with_match_1108():
    """match_detail and match agree on target and distance, and tell the failures apart."""
    rng = np.random.default_rng(3)
    entries = ["".join(rng.choice(list("ACGT"), 8)) for _ in range(200)]
    entries += [entries[0][:3] + ("A" if entries[0][3] != "A" else "C") + entries[0][4:]]
    matcher = LibraryMatcher(entries)
    seen = set()
    for _ in range(600):
        read = list(entries[int(rng.integers(len(entries)))])
        for position in rng.choice(8, int(rng.integers(0, 4)), replace=False):
            read[position] = str(rng.choice(list("ACGTN")))
        read = "".join(read)
        for limit in (0, 1, 2):
            target, distance, status = matcher.match_detail(read, limit)
            assert matcher.match(read, limit) == ((target, distance) if status in
                                                  ("exact", "corrected") else (None, -1))
            seen.add(status)
            if status == "ambiguous":
                assert target is None and distance >= 0
            if status == "out_of_library":
                assert target is None and distance == -1
    assert {"exact", "corrected", "ambiguous", "out_of_library"} <= seen


def test_non_callable_entry_matches_as_collision_1108():
    """An entry outside callable_entries is a collision, and gives match no barcode."""
    matcher = LibraryMatcher(["AAAAAAAA", "CCCCCCCC", "GGGGGGGG"], callable_entries=["AAAAAAAA", "GGGGGGGG"])
    assert matcher.match_detail("CCCCCCCC", 1) == ("CCCCCCCC", 0, "collision")
    assert matcher.match_detail("CCCCCCCA", 1) == ("CCCCCCCC", 1, "collision")
    assert matcher.match("CCCCCCCA", 1) == (None, -1)
    assert matcher.match_detail("AAAAAAAT", 1) == ("AAAAAAAA", 1, "corrected")
    assert matcher.match_detail("AAAAAAAA", 0) == ("AAAAAAAA", 0, "exact")


def test_prefix_settings_read_ops_defaults_1108():
    """Every prefix setting of an empty mapping is the OPS default (one default per setting)."""
    from spacr.ops_settings import OPS_DEFAULTS

    chosen = P.prefix_settings({"ops_library": "Barcodes.csv"})
    for key, value in chosen.items():
        if key in ("ops_library", "ops_prefix_threshold_tuning", "ops_prefix_fdr_calibration",
                   "ops_fdr_scale_derivation"):
            continue
        if key == "ops_decoy_rule":
            assert (list(value.scaffolds), value.upstream, value.max_run, value.multiplicity) == tuple(
                OPS_DEFAULTS[name] for name in ("ops_guide_scaffolds", "ops_guide_upstream",
                                                "ops_decoy_max_run", "ops_decoy_multiplicity"))
            continue
        if key == "ops_fdr_scale":
            # resolved since 1129 (815d8e4b5b): the default 'auto' is carried as its number
            assert OPS_DEFAULTS[key] == "auto" and value == chosen["ops_fdr_scale_derivation"]["scale"]
            continue
        # item 1214: this mapping keeps the older name of the seed, its stored outputs carry it
        declared = OPS_DEFAULTS["ops_decoy_seed" if key == "ops_prefix_decoy_seed" else key]
        assert value == declared or (value in (None, "", []) and declared in (None, "", [])), key
    # item 1129 (815d8e4b5b): the FDR scale is resolved, 'auto' giving its number and derivation
    from spacr.ops_decode import fdr_scale_resolution
    resolved = fdr_scale_resolution({"ops_fdr_scale": OPS_DEFAULTS["ops_fdr_scale"]}, "prefix")
    assert chosen["ops_fdr_scale"] == resolved["scale"]
    assert chosen["ops_fdr_scale_derivation"]["mode"] == resolved["mode"]
    # the two settings whose partial-mapping fallback the tests of items 944 to 967 pin
    assert chosen["ops_prefix_threshold_tuning"] == "none"
    assert chosen["ops_prefix_fdr_calibration"] == "none"


def test_prefix_rule_maps_the_settings_onto_the_shared_rule_1108():
    """The prefix rule carries the cell-mask assignment, the floor, the share and the ring reason."""
    rule = P.prefix_rule({"ops_library": "x", "ops_prefix_quality_method": "recipe_simple",
                          "ops_prefix_min_read_quality": 0.1, "ops_read_mode": "raw"})
    assert rule["read_assignment"] == "cell_mask" and rule["footprint"] == 0.0
    assert rule["read_quality_floor"] == 0.1 and rule["min_top_share"] == 1.0
    assert rule["vote"]["minority_min_reads"] == 3 and rule["values_key"] == "values_raw"
    assert rule["ring_skipped"] == P.RING_SKIPPED and not rule["pixels"]
    spacr = P.prefix_rule({"ops_library": "x", "ops_prefix_quality_method": "spacr",
                           "ops_read_mode": "log"})
    assert spacr["min_top_share"] == 0.0 and spacr["values_key"] == "values"
    with pytest.raises(ValueError, match="auto"):
        P.prefix_rule({"ops_library": "x", "ops_read_mode": "auto"})


# --- the shared vote (step 2) and the prefix cell calls (step 5) ---

def test_minority_rule_in_the_core_1108():
    """Two barcodes of 5 and 2 reads: called at minority 3, refused at 0 under share 1."""
    from spacr.ops_sbs import vote_matched_reads

    objects = [1] * 7
    targets = ["AAA"] * 5 + ["CCC"] * 2
    distances = [0] * 7
    quality = [0.5] * 7
    common = dict(min_fraction=1.0, single_read_quality=0.0)
    assert vote_matched_reads(objects, targets, distances, quality, **common) == {}
    called = vote_matched_reads(objects, targets, distances, quality, minority_min_reads=3,
                                **common)
    assert called[1]["guide"] == "AAA" and called[1]["n_matched"] == 7 and called[1]["n_guides"] == 1
    # tied barcodes are never dropped
    tied = vote_matched_reads([1] * 4, ["AAA"] * 2 + ["CCC"] * 2, [0] * 4, [0.5] * 4,
                              minority_min_reads=3, min_fraction=0.0, single_read_quality=0.0)
    assert tied == {}
    # without the rule the barcode decode votes as before
    plain = vote_matched_reads(objects, targets, distances, quality, min_fraction=0.6,
                               single_read_quality=0.0)
    assert plain[1]["guide"] == "AAA" and plain[1]["n_guides"] == 2


def _freeze(obj, path):
    """Write a frozen frame (RangeIndex) or a mixed-type Series as a pickle-free ``.npz``.

    A pickle written under numpy 2 names ``numpy._core`` and cannot be read at
    the numpy 1.26 floor; plain arrays load the same under both. Frames:
    ``columns``, then per column ``c<i>`` (numeric or bool dtypes kept as they
    are) or ``s<i>`` text plus ``m<i>`` missing mask (text columns hold ``str``
    or ``None``). Series: ``index``, ``tag`` (b, i, f or s per value) and one
    aligned array per tag.
    """
    out = {}
    if isinstance(obj, pd.DataFrame):
        assert isinstance(obj.index, pd.RangeIndex) and obj.index.start == 0
        out["kind"] = np.array("frame")
        out["columns"] = np.array([str(c) for c in obj.columns], dtype=str)
        for i, column in enumerate(obj.columns):
            values = obj[column]
            if values.dtype == object:
                missing = values.isna().to_numpy()
                assert all(v is None for v in values[missing]), "only None is frozen as missing"
                out[f"s{i}"] = np.array(["" if m else v for v, m in zip(values, missing)], dtype=str)
                out[f"m{i}"] = missing
            else:
                out[f"c{i}"] = values.to_numpy()
    else:
        out["kind"] = np.array("series")
        out["index"] = np.array([str(k) for k in obj.index], dtype=str)
        tags = []
        for v in obj.values:
            tags.append("b" if isinstance(v, (bool, np.bool_)) else
                        "i" if isinstance(v, (int, np.integer)) else
                        "f" if isinstance(v, (float, np.floating)) else "s")
            assert isinstance(v, (str, bool, int, float, np.generic)), type(v)
        out["tag"] = np.array(tags, dtype=str)
        out["b"] = np.array([bool(v) if t == "b" else False for v, t in zip(obj.values, tags)])
        out["i"] = np.array([int(v) if t == "i" else 0 for v, t in zip(obj.values, tags)], np.int64)
        out["f"] = np.array([float(v) if t == "f" else 0.0 for v, t in zip(obj.values, tags)])
        out["s"] = np.array([v if t == "s" else "" for v, t in zip(obj.values, tags)], dtype=str)
    np.savez_compressed(path, **out)


def _frozen(name):
    """The frozen frame or Series ``name`` (an ``.npz`` written by :func:`_freeze`)."""
    with np.load(os.path.join(DATA, name), allow_pickle=False) as z:
        if str(z["kind"]) == "frame":
            columns = [str(c) for c in z["columns"]]
            data = {}
            for i, column in enumerate(columns):
                if f"s{i}" in z:
                    data[column] = pd.Series(
                        [None if m else str(v) for v, m in zip(z[f"s{i}"], z[f"m{i}"])],
                        dtype=object)
                else:
                    data[column] = z[f"c{i}"]
            frame = pd.DataFrame(data)
            frame.columns = pd.Index(columns, dtype=object)
            return frame
        values = []
        for j, tag in enumerate(z["tag"]):
            values.append({"b": lambda: bool(z["b"][j]), "i": lambda: int(z["i"][j]),
                           "f": lambda: float(z["f"][j]),
                           "s": lambda: str(z["s"][j])}[str(tag)]())
        return pd.Series(values, index=pd.Index([str(k) for k in z["index"]], dtype=object),
                         dtype=object)


@pytest.mark.parametrize("name,config", [
    ("recipe_m0", dict(method="recipe_simple", minority=0)),
    ("recipe_m3", dict(method="recipe_simple", minority=3)),
    ("spacr_m0", dict(method="spacr", minority=0)),
    ("spacr_m3", dict(method="spacr", minority=3)),
    ("spacr_sort_count", dict(method="spacr", minority=0, sort="count")),
    ("spacr_sort_quality", dict(method="spacr", minority=3, sort="quality")),
    ("spacr_sort_peak", dict(method="spacr", minority=0, sort="peak")),
    ("weighted_off", dict(method="weighted_majority", minority=0,
                          w=dict(distance_weight="off", discount=1.0, quality=True, share=0.6))),
    ("weighted_decay", dict(method="weighted_majority", minority=0,
                            w=dict(distance_weight="decay", decay=6.0, discount=1.0,
                                   quality=True, share=0.6))),
    ("weighted_decay_bleed", dict(method="weighted_majority", minority=0, pairs=True,
                                  w=dict(distance_weight="decay", decay=6.0, discount=0.25,
                                         quality=False, share=0.7))),
    ("recipe_bleed", dict(method="recipe_simple", minority=3, bleed=True, pairs=True)),
])
def test_prefix_calls_come_from_the_shared_vote_1108(name, config):
    """The cell table of every quality method equals the pre-1108 table frozen on synthetic reads."""
    import numpy as np

    reads = _frozen("cells_input.npz")
    pairs = np.array([[i, i + 1] for i in range(1, 60, 2)]
                     + [[i + 1, i] for i in range(1, 60, 2)], np.int64)
    chosen = dict(P.prefix_settings({"ops_library": "x", "ops_prefix_length": 10,
                                     "ops_prefix_decoy_k": 3,
                                     "ops_prefix_minority_min_reads": config["minority"]}),
                  ops_quality_min_reads=2)
    weighting = None
    if "w" in config:
        w = config["w"]
        weighting = dict(distance_weight=w["distance_weight"], decay_px=w.get("decay", 8.0),
                         interior_px=0.0, min_weight=0.05, weighted_quality=w["quality"],
                         neighbour_discount=w["discount"], weighted_min_share=w["share"],
                         neighbours=P._neighbour_table(pairs, "PL", "W1", 3)
                         if config.get("pairs") else None)
    elif config.get("bleed"):
        chosen["ops_prefix_bleed_in_recipe"] = True
        weighting = dict(neighbour_discount=0.25, bleed_in_recipe=True,
                         neighbours=P._neighbour_table(pairs, "PL", "W1", 3))
    classes = (P.RECIPE_SIMPLE_CLASSES if config["method"] == "recipe_simple" else
               P.WEIGHTED_CLASSES if config["method"] == "weighted_majority"
               else P.QUALITY_CLASSES)
    row, cells = P._site_row(reads, plate="PL", well_id="W1", site=3, chosen=chosen,
                             method=config["method"], class_names=classes, labelled=True,
                             n_labelled=60, decoy_k=3, nearmiss_k=0, scale=1.0, shuffled=None,
                             weighting=weighting, sort=config.get("sort"))
    frozen = _frozen(f"cells_{name}.npz")
    if config["method"] == "weighted_majority":
        # the distance term is math.exp on the barcode path and np.exp before 1108: 1 ulp
        for column in ("weight_top", "weight_total", "d_weight_top"):
            np.testing.assert_allclose(cells[column], frozen[column], rtol=1e-12, atol=0)
            cells[column], frozen[column] = 0.0, 0.0
    pd.testing.assert_frame_equal(_plain_strings(cells), _plain_strings(frozen), check_exact=True)
    got_row = pd.Series(row)
    got_row.index = pd.Index(list(got_row.index), dtype=object)
    pd.testing.assert_series_equal(got_row, _frozen(f"row_{name}.npz"), check_exact=True)


def _plain_strings(frame):
    """The frame with text labels and text columns as object, as pandas 2 pickled them.

    pandas 3 infers its str dtype (NaN for a missing value) for the same
    columns, which is a dtype difference, not a different call.
    """
    import pandas as pd

    out = frame.copy()
    out.columns = pd.Index(list(out.columns), dtype=object)
    for column in out.columns:
        if pd.api.types.is_string_dtype(out[column].dtype) and out[column].dtype != object:
            out[column] = out[column].astype(object).where(out[column].notna(), None)
    return out


# --- the prefix field cache, its replay and the revote grid (step 7) ---

def _cropped_run(tmp_path, **extra):
    """Two synthetic cropped sites decoded by the prefix phase, with the field cache stored."""
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    from test_ops_spacer_prefix_decode_920 import (SPACERS, library_table, synthetic_site,
                                                    write_cpg_site)

    stack, labels = synthetic_site()
    for site in (1, 2):
        write_cpg_site(tmp_path, site, stack, labels)
    library = tmp_path / "Barcodes.csv"
    library_table(SPACERS).to_csv(library, index=False)
    settings = {"ops_layout": "cpg_cropped", "ops_library_mode": "spacer_prefix",
                "cpg_root": str(tmp_path / "images_corrected_cropped"),
                "cpg_phenotype_channels": ["CorrDNA"], "ops_library": str(library),
                "ops_prefix_masks": str(tmp_path / "masks" / "{plate}_{well}_{site}_cells.tiff"),
                "ops_read_threshold": 10.0, "n_workers": 1, "ops_store_field_cache": True,
                "ops_prefix_quality_method": "spacr", "dst_root": str(tmp_path / "run"), **extra}
    return settings, P.run_prefix_decode(settings)


def test_prefix_field_cache_replays_the_run_1108(tmp_path):
    """A run writes decode_cache.zarr; its replay at the run settings returns the run tables."""
    from spacr.tabular import read_table

    settings, report = _cropped_run(tmp_path)
    folder = os.path.join(settings["dst_root"], "W1", "decode_cache")
    assert os.path.isdir(os.path.join(settings["dst_root"], "decode_cache.zarr", "W1"))
    replay = P.decode_cached_prefix_well(folder, settings, plate="CP9", well_id="W1")
    assert replay["sites"] == [1, 2]
    run_cells = read_table(os.path.join(report["folder"], "cells_CP9_W1.csv"),
                           canonicalise=False, report=None)
    run_reads = read_table(os.path.join(report["folder"], "reads_CP9_W1.parquet"),
                           canonicalise=False, report=None)
    pd.testing.assert_frame_equal(replay["cells"].reset_index(drop=True), run_cells,
                                  check_dtype=False)
    pd.testing.assert_frame_equal(replay["reads"].reset_index(drop=True), run_reads,
                                  check_dtype=False)
    # a higher quality floor leaves a subset of the calls, a lower top share a superset
    strict = P.decode_cached_prefix_well(folder, settings, plate="CP9", well_id="W1",
                                         overrides={"ops_prefix_min_read_quality": 1e9})
    called = lambda frame: set(map(tuple, frame[frame["quality"].isin(("perfect", "great"))]
                                   [["site", "cell", "prefix"]].to_numpy().tolist()))
    assert called(strict["cells"]) <= called(replay["cells"])
    assert len(strict["reads"]) < len(replay["reads"])


def test_prefix_ring_is_set_aside_with_a_reason_1108(tmp_path):
    """The report names why the ring owner does not act, and the log says so once.

    The ring owner is off by default since item 1152, so the test turns it on.
    """
    lines = []
    settings, _ = _cropped_run(tmp_path)
    report = P.run_prefix_decode({**settings, "dst_root": str(tmp_path / "again"),
                                  "ops_ring_owner": True},
                                 report=lines.append)
    assert report["ring_skipped"] == P.RING_SKIPPED
    assert report["rule"]["read_assignment"] == "cell_mask"
    assert sum(P.RING_SKIPPED in line for line in lines) == 1


def test_prefix_fdr_measurable_1108(tmp_path):
    """Decoys k 4 make the false-call rate measurable; k 0 says why not."""
    from spacr.ops_decode import fdr_report

    _, report = _cropped_run(tmp_path)
    assert report["fdr"]["CP9_W1"]["fdr_measurable"] is True
    stats = pd.DataFrame({"nuclei": [8], "assigned_real": [6], "assigned_decoy": [0]})
    none = fdr_report(stats, plate="CP9", well="W1", k=0, scale=1.0)
    assert none["fdr_measurable"] is False and "ops_decoy_library_k is 0" in none[
        "fdr_unmeasurable_reason"]


def test_revote_grid_equals_single_revotes_1108(tmp_path):
    """Every grid point equals the vote of that setting alone; M on the prefix path is dropped."""
    from spacr.ops_decode import revote_axis_key, revote_grid
    from spacr.ops_field_cache import load_field_cache

    settings, report = _cropped_run(tmp_path, ops_prefix_quality_method="recipe_simple")
    folder = os.path.join(settings["dst_root"], "W1", "decode_cache")
    from spacr.ops_decode import _cache_paths

    paths = _cache_paths(folder)
    chosen = P.prefix_settings(settings)
    _, matching, _ = P._prefix_library_of(chosen)
    rule = P.prefix_rule(settings, read_mode="log")
    assert revote_axis_key(rule, "M")[0] is None and "no ring" in revote_axis_key(rule, "M")[1]
    assert revote_axis_key(rule, "Q")[0] == "read_quality_floor"
    grid = revote_grid(paths, rule, matching, [], {"Q": [0.0, 1e9], "T": [0.0, 1.0],
                                                   "M": [1.0, 2.0]}, keep_calls=True)
    assert "M" in grid["dropped"] and list(grid["axes"]) == ["Q", "T"]
    assert grid["counts"].shape == (2, 2, 2, 2)
    for i, path in enumerate(paths):
        with load_field_cache(path) as stored:
            evidence = {key: stored[key] for key in stored.files}
        for a, q in enumerate([0.0, 1e9]):
            for b, t in enumerate([0.0, 1.0]):
                alone = P._prefix_point_counts(
                    evidence, {**rule, "read_quality_floor": q, "min_top_share": t}, matching)
                assert tuple(grid["counts"][i, a, b]) == alone[:2]
