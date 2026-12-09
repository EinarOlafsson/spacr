"""Item 1191: the decode QC panels on the inputs that are easy to get wrong.

Empty fields, a missing geometry table, saved thresholds, a field cache read
back from disk, and a bleed model fitted from too little evidence.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

from spacr import ops_decode_qc_panels as P
from spacr.ops_decode import _cached_rule, resolve_settings
from spacr.ops_settings import ops_defaults
from tests.test_ops_decode_qc_panels_1042_1043 import (
    _bleed_field, _depth, _depth_field, _exact, _field, _library)


def _pairs(field, library):
    """Run the bleed pass over one field and return its result."""
    exact, is_decoy = _exact(field, library)
    return P.bleed_field(field, exact, is_decoy, 315.0, np.random.default_rng(1), draws=20)


def test_a_field_without_a_minority_read_has_no_bleed_pairs():
    """Reads that all name the top guide leave nothing to measure."""
    library = _library(10)
    reads = [(library[0], 1, 2, 1.0, 8.0, 60, 60) for _ in range(4)]
    field = _field([(1, 60, 60, 300.0), (2, 60, 74, 300.0)], reads)
    assert _pairs(field, library) == (None, None)


def test_a_minority_read_naming_an_unknown_neighbour_is_dropped():
    """A neighbour that is not a stored nucleus cannot give a distance."""
    library = _library(10)
    reads = [(library[0], 1, 2, 1.0, 8.0, 60, 60) for _ in range(3)]
    reads.append((library[1], 1, 999, 2.0, 2.0, 60, 60))
    field = _field([(1, 60, 60, 300.0), (2, 60, 74, 300.0)], reads)
    assert _pairs(field, library) == (None, None)


def _wide_field(library):
    """A depth field plus a far, read-free nucleus so an estimated tile is large enough."""
    z = _depth_field(library)
    z["nuc_ids"] = np.append(z["nuc_ids"], 99)
    z["nuc_centroids"] = np.vstack([z["nuc_centroids"], [[1000.0, 1100.0]]])
    z["nuc_areas"] = np.append(z["nuc_areas"], 300.0)
    return z


def test_a_silver_set_is_empty_without_library_reads_or_anchors():
    """Decoy-only reads, a single read and an edge cell never give a silver cell."""
    library = _library(10)
    decoys = [library[0]]
    names, index, is_decoy = P.universe_index(library[1:], decoys)
    only_decoy = _field([(1, 500, 500, 300.0)],
                        [(decoys[0], 1, -1, 1.0, 30.0, 500, 500) for _ in range(6)])
    exact = P.exact_matches(only_decoy, index, {"calibration": False}, library[1:], "none")
    assert len(P.silver_field(only_decoy, exact, is_decoy, {}, (1000.0, 1000.0), 315.0)) == 0
    names, index, is_decoy = P.universe_index(library, [])
    single = _field([(1, 500, 500, 300.0)], [(library[0], 1, -1, 1.0, 30.0, 500, 500)])
    exact = P.exact_matches(single, index, {"calibration": False}, library, "none")
    assert len(P.silver_field(single, exact, is_decoy, {}, (1000.0, 1000.0), 315.0)) == 0
    edge = _depth_field(library, cells=1)
    edge["nuc_centroids"][0] = [3.0, 3.0]
    exact = P.exact_matches(edge, index, {"calibration": False}, library, "none")
    assert len(P.silver_field(edge, exact, is_decoy, {}, (1000.0, 1000.0), 315.0)) == 0


def test_a_depth_summary_without_an_all_level_has_no_null():
    """Without the 'all' level there is nothing to permute and the null is NaN."""
    out = _depth(levels=(1, 2))
    assert np.isnan(out["depth_null"]["mean_pct"])
    cells = out["depth_cells"]
    assert set(cells.k) == {"1", "2"} or set(map(str, cells.k)) == {"1", "2"}


def test_the_depth_figure_is_drawn_with_and_without_a_null(tmp_path):
    """The depth figure writes a PNG whether or not a null line and a title are given."""
    out = _depth()
    first = P.depth_figure(out["depth_summary"], out["depth_null"], str(tmp_path / "a.png"), "well")
    nan_null = {"mean_pct": float("nan"), "lo": float("nan"), "hi": float("nan")}
    second = P.depth_figure(out["depth_summary"], nan_null, str(tmp_path / "b.png"))
    assert os.path.getsize(first) > 0 and os.path.getsize(second) > 0


def test_the_bleed_figure_is_drawn_without_a_title(tmp_path):
    """The bleed figure draws untitled as well."""
    from tests.test_ops_decode_qc_panels_1042_1043 import _bleed

    summary, _, _ = _bleed(True)
    path = P.bleed_figure(summary, str(tmp_path / "bleed.png"))
    assert os.path.getsize(path) > 0


def test_a_tile_size_comes_from_the_geometry_table_or_the_cache_extent(tmp_path):
    """A missing geometry table gives no sizes; the cache extent stands in for it."""
    from spacr.ops_store import write_table

    db = str(tmp_path / "measurements.db")
    assert P._tile_shapes(db, "plate", "A1") == {}
    frame = pd.DataFrame({"plate": ["plate", "plate", "other"], "well": ["A1", "A1", "A1"],
                          "site": [0, 1, 0], "cycle": [1, 2, 1],
                          "tile_height": [100.0, 90.0, 80.0], "tile_width": [200.0, 190.0, 180.0]})
    write_table(db, "ops_geometry", frame)
    assert P._tile_shapes(db, "plate", "A1") == {0: (100.0, 200.0)}
    cache = {"peaks": np.array([[3, 4], [10, 20]]), "pix_yx": np.zeros((0, 2)),
             "nuc_centroids": np.array([[30.0, 5.0]])}
    assert P._extent(cache) == (31.0, 21.0)


def test_saved_thresholds_win_over_the_settings(tmp_path):
    """A well decoded with tuned thresholds is scored at those thresholds."""
    from spacr.ops_decode import results_folder

    db = str(tmp_path / "measurements.db")
    settings = {"ops_read_threshold": 300, "ops_single_read_quality": 0.5,
                "ops_pixel_quality": 0.25}
    assert P._well_thresholds(db, "A1", settings) == (300.0, 0.5, 0.25, [])
    path = os.path.join(results_folder(db), "decode_thresholds_A1.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"read_threshold": 410, "single_read_quality": 0.7, "pixel_quality": 0.3,
                   "tune_sites": [1, 2]}, handle)
    assert P._well_thresholds(db, "A1", settings) == (410.0, 0.7, 0.3, [1, 2])


def test_a_field_cache_read_back_from_disk_gives_the_same_bleed(tmp_path):
    """An opened .npz cache is read like the in-memory one."""
    library = _library(60)
    z = _bleed_field(library, True)
    path = tmp_path / "field.npz"
    np.savez(path, **z)
    settings = resolve_settings(ops_defaults({"ops_ring_owner": False}))
    rule, lib, decoys, crosstalk = _cached_rule(
        settings, library, read_threshold=315.0, single_read_quality=1e9, pixel_quality=0.1)
    rule["pixels"] = False
    with np.load(path) as opened:
        out = P.qc_panels([{"site": 3, "z": opened}], rule, lib, decoys, crosstalk, seed=1,
                          bleed=True, depth=False, tile_shapes={}, null_draws=20)
    assert len(out["bleed_pairs"]) > 0 and set(out["bleed_pairs"].site) == {3}


def test_depth_panels_fall_back_to_the_cache_extent_and_skip_tuning_fields(tmp_path):
    """Without tile shapes the extent is used; a tuned-only well still scores its fields."""
    library = _library(40, seed=2)
    z = _wide_field(library)
    settings = resolve_settings(ops_defaults({"ops_ring_owner": False}))
    rule, lib, decoys, crosstalk = _cached_rule(
        settings, library, read_threshold=315.0, single_read_quality=1e9, pixel_quality=0.1)
    rule["pixels"] = False
    out = P.qc_panels([{"site": 0, "z": z}], rule, lib, decoys, crosstalk, seed=1, bleed=False,
                      depth=True, tile_shapes={}, tune_sites=[0], depth_levels=(1, "all"),
                      depth_draws=2, depth_null_draws=10)
    assert len(out["silver"]) > 0 and "depth_summary" in out


def test_run_qc_panels_writes_the_depth_files_and_needs_stored_fields(tmp_path):
    """The depth panel writes its tables and figure; a well with no cache is refused."""
    library = _library(40, seed=2)
    z = _wide_field(library)
    db = str(tmp_path / "measurements.db")
    folder = tmp_path / "results" / "ops_decode_qc"
    folder.mkdir(parents=True)
    settings = resolve_settings(ops_defaults({
        "ops_decode_qc_depth_curve": True, "ops_ring_owner": False,
        "ops_decode_qc_bleed_panel": True}))
    report = P.run_qc_panels(db, "plate", ["A1"], settings, library, str(folder),
                             fields_of_well={"A1": [{"site": 0, "z": z}]})
    assert {"depth_curve", "depth_cells", "depth_figure", "silver_cells"} <= set(report["A1"])
    assert os.path.getsize(report["A1"]["depth_figure"]) > 0
    with pytest.raises(ValueError, match="field evidence"):
        P.run_qc_panels(db, "plate", ["A1"], settings, library, str(folder),
                        fields_of_well={"A1": []})


def test_the_bleed_model_refuses_nothing_to_fit_and_fills_sparse_cells():
    """No pairs is an error; a sparse table takes the gap rate or the overall rate."""
    with pytest.raises(ValueError, match="needs bleed pairs"):
        P.fit_bleed_model([], [], [], [], source="none")
    table = np.full((2, 2), np.nan)
    pairs = np.zeros((2, 2), int)
    gap_rate = np.array([0.3, np.nan])
    filled = P._filled(table, pairs, gap_rate, 0.1, 5)
    assert filled[0].tolist() == [0.3, 0.3] and filled[1].tolist() == [0.1, 0.1]


def test_a_bleed_model_is_fitted_from_a_pair_table_with_flags():
    """Pairs without a neighbour guide, and sisters, are left out of the fit."""
    frame = pd.DataFrame({"gbin": [0, 1, 2, 3], "pbin": [0, 0, 1, 1],
                          "match": [1.0, 0.0, 1.0, 0.0],
                          "has_topj": [True, True, False, True],
                          "sister": [False, False, False, True]})
    model = P._model_from_pairs(frame, "test")
    assert model["source"] == "test" and sum(map(sum, model["pairs"])) == 2
    plain = P._model_from_pairs(frame[["gbin", "pbin", "match"]], "plain")
    assert sum(map(sum, plain["pairs"])) == 4


def test_fitting_from_caches_skips_fields_without_pairs_and_refuses_none():
    """Fields that give no bleed pairs end in a plain error, not an empty model."""
    library = _library(10)
    reads = [(library[0], 1, 2, 1.0, 8.0, 60, 60) for _ in range(4)]
    field = _field([(1, 60, 60, 300.0), (2, 60, 74, 300.0)], reads)
    settings = resolve_settings(ops_defaults({"ops_ring_owner": False}))
    rule, lib, decoys, crosstalk = _cached_rule(
        settings, library, read_threshold=315.0, single_read_quality=1e9, pixel_quality=0.1)
    with pytest.raises(ValueError, match="found no bleed pairs"):
        P.fit_bleed_model_from_caches([{"site": 0, "z": field}], rule, lib, decoys, crosstalk,
                                      seed=1)
