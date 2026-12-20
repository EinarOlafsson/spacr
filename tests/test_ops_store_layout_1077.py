"""Items 1077 S7/S8a and 1138: the retired store layout setting and the layout comparison harness.

The harness (design test 2) runs the same small synthetic plate with the
masks as ``site-<n>.npz`` files and as labels of the image field (item 1138,
the only layout a new run writes) and compares label digests, dtypes, the
spacr-store tables and the crop stream.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from spacr import ops_engine, settings as spacr_settings
from spacr.ops_settings import OPS_DEFAULTS, OPS_TOOLTIPS
from tests import test_ops_phenotype_run_v2 as fixture

models = fixture.models

def test_layout_setting_retired_with_row_1153():
    """Item 1138: ops_ph_store_layout is gone; row 1153 records what older files asked for."""
    from spacr.validate import RETIRED_SETTINGS

    assert "ops_ph_store_layout" not in OPS_DEFAULTS
    assert "ops_ph_store_layout" not in OPS_TOOLTIPS
    assert RETIRED_SETTINGS["ops_ph_store_layout"] == ""
    assert OPS_DEFAULTS["ops_ph_merged_export"] is False
    assert spacr_settings.DEFAULT_CHANGES[1001] == {"ops_ph_merged_export": True}
    assert spacr_settings.DEFAULT_CHANGES[1153] == {"_meta_ph_store_layout": "split"}
    assert 989 not in spacr_settings.DEFAULT_CHANGES
    assert spacr_settings.SETTINGS_SCHEMA_VERSION >= 1153
    assert "'s " not in OPS_TOOLTIPS["ops_ph_merged_export"]
    assert not hasattr(ops_engine, "_ph_store_layout")


def test_old_stamp_records_its_layout():
    for stamp in (0, 948, 988, 989, 990, 1000):
        filled = {}
        spacr_settings._fold_older_defaults(filled, stamp)
        assert filled["_meta_ph_store_layout"] == "split"
        assert "ops_ph_store_layout" not in filled
        assert filled["ops_ph_merged_export"] is True
    filled = {}
    spacr_settings._fold_older_defaults(filled, 1001)
    assert filled["_meta_ph_store_layout"] == "split" and "ops_ph_merged_export" not in filled
    filled = {"ops_ph_store_layout": "plate"}
    spacr_settings._fold_older_defaults(filled, 1006)
    # Rows between 1006 and 1153 (1152, ops_ring_owner) fold in as well.
    assert filled["_meta_ph_store_layout"] == "plate" and "ops_ph_store_layout" not in filled
    filled = {}
    spacr_settings._fold_older_defaults(filled, 1153)
    assert "_meta_ph_store_layout" not in filled


def _digest(array):
    array = np.ascontiguousarray(array)
    return hashlib.sha256(str(array.dtype).encode() + str(array.shape).encode()
                          + array.tobytes()).hexdigest()


def _run_layout(root, image_format):
    """Run the synthetic plate end to end with one phenotype mask format and collect its outputs."""
    from spacr import store
    from spacr.ops_run_infra import stream_crops
    from spacr.tabular import read_table

    root.mkdir()
    sites = (1, 2, 10)
    settings = {**fixture.SETTINGS, "ops_ph_image_format": image_format,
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


def test_field_labels_match_the_npz_reference(tmp_path, models):
    """Item 1138: masks as field labels give the same masks, tables and crops as the npz files."""
    reference = _run_layout(tmp_path / "reference", "npz")
    other = _run_layout(tmp_path / "field", "ome-zarr")
    assert reference[0] and reference[2]
    assert (tmp_path / "field" / "run" / "fov.ome.zarr" / "zarr.json").is_file()
    _compare(reference, other)


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
