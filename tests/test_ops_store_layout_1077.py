"""Item 1077 S7 and S8a: the store layout settings, their guard, and the layout comparison harness.

The harness (design test 2) runs the same small synthetic plate under two
layouts and compares label digests, dtypes, the spacr-store tables and the
crop stream. Only ``split`` exists; the ``plate`` run is skipped until S3.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from spacr import ops_engine, settings as spacr_settings
from spacr.ops_settings import OPS_DEFAULTS, OPS_TOOLTIPS
from tests import test_ops_phenotype_run_v2 as fixture

models = fixture.models

PLATE_LAYOUT_BUILT = False  # flip when item 1077 S3 lands


def test_layout_settings_declared_with_row_991():
    assert OPS_DEFAULTS["ops_ph_store_layout"] == "split"
    assert OPS_DEFAULTS["ops_ph_merged_export"] is False
    assert spacr_settings.DEFAULT_CHANGES[991] == {
        "ops_ph_store_layout": "split", "ops_ph_merged_export": True}
    assert 989 not in spacr_settings.DEFAULT_CHANGES
    assert spacr_settings.SETTINGS_SCHEMA_VERSION >= 991
    for key in ("ops_ph_store_layout", "ops_ph_merged_export"):
        assert key in OPS_TOOLTIPS and "'s " not in OPS_TOOLTIPS[key]


def test_old_stamp_replays_split_layout():
    for stamp in (0, 948, 988, 989, 990):
        filled = {}
        spacr_settings._fold_older_defaults(filled, stamp)
        assert filled["ops_ph_store_layout"] == "split"
        assert filled["ops_ph_merged_export"] is True
    filled = {}
    spacr_settings._fold_older_defaults(filled, 991)
    assert "ops_ph_store_layout" not in filled


def test_plate_layout_refuses_until_built():
    assert ops_engine._ph_store_layout({}) == "split"
    assert ops_engine._ph_store_layout({"ops_ph_store_layout": "split"}) == "split"
    assert ops_engine._ph_store_layout(
        {"ops_ph_store_layout": "plate", "ops_ph_image_format": "npz"}) == "split"
    with pytest.raises(ValueError, match="not available yet"):
        ops_engine._ph_store_layout({"ops_ph_store_layout": "plate"})
    with pytest.raises(ValueError, match="split or plate"):
        ops_engine._ph_store_layout({"ops_ph_store_layout": "bogus"})


def _digest(array):
    array = np.ascontiguousarray(array)
    return hashlib.sha256(str(array.dtype).encode() + str(array.shape).encode()
                          + array.tobytes()).hexdigest()


def _run_layout(root, layout):
    """Run the synthetic plate end to end under one layout and collect its outputs."""
    from spacr import store
    from spacr.ops_run_infra import stream_crops
    from spacr.tabular import read_table

    root.mkdir()
    sites = (1, 2, 10)
    settings = {**fixture.SETTINGS, "ops_ph_store_layout": layout,
                "dst_root": str(root / "run"), "phenotype_source": str(root / "tiles"),
                "ops_design": str(root / "design.csv"), "ops_merged_root": str(root / "nas"),
                "ops_crop_masks": False, "ops_crop_control_fraction": 0.0,
                "ops_ph_measure_gpu": False}
    fixture._write_tiles(root / "tiles", sites=sites)
    run = root / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    fixture._placed(db, sites=sites)
    ops_engine.run_ops(settings, phases=("ph_segment", "ph_measure"))
    cells = read_table(ops_engine._ph_cells_path(str(run), "A1"), canonicalise=False, report=None)
    fixture._sequencing(db, root, cells)
    report = ops_engine.run_ops(settings, phases=fixture.FULL)
    paths = ops_engine._ph_mask_paths(str(run), fixture.PLATE, "A1", settings)
    labels = {}
    for site, path in paths.items():
        for role, array in ops_engine._ph_read_masks(path).items():
            labels[(site, role)] = (str(array.dtype), _digest(array))
    tables = {}
    with store.open(report["ph_tables"]["store"]) as opened:
        for table, key in (("cell", "prcfo"), ("nucleus", "prcfo"),
                           ("cytoplasm", "prcfo"), ("image", "prcf")):
            frame = opened.query(table=table).sort_values(key).reset_index(drop=True)
            tables[table] = frame.drop(columns=[c for c in ("crop_store", "crop_index")
                                                if c in frame.columns])
    crops = [(row["prcfo"], _digest(image)) for row, image, _ in
             stream_crops(str(root / "nas"), fixture.PLATE, shuffle=False)]
    return labels, tables, crops


def _compare(base, other):
    assert base[0] == other[0]
    assert set(base[1]) == set(other[1])
    for table in base[1]:
        pd.testing.assert_frame_equal(base[1][table], other[1][table], check_exact=True)
    assert base[2] == other[2]


@pytest.mark.parametrize("layout", [
    "split",
    pytest.param("plate", marks=pytest.mark.skipif(
        not PLATE_LAYOUT_BUILT, reason="plate layout not built until item 1077 S3")),
])
def test_layout_matches_split_reference(tmp_path, models, layout):
    reference = _run_layout(tmp_path / "reference", "split")
    other = _run_layout(tmp_path / layout, layout)
    assert reference[0] and reference[2]
    _compare(reference, other)
