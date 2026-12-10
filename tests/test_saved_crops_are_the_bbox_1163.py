"""Schema 1163: a saved crop is the object's bounding box at its own size.

The maintainer (2026-12-10): "save the bbox, not bbox and padding". An OPS
crop (``ph_crops``, ``spacr crops``) is the cell's bounding box plus
``crop_margin_px`` 0 by default, with the cell mask stored beside it, and
every crop row records its ``geometry``. A fixed window is an opt-in
(``ops_crop_size`` set and ``crop_margin_px`` empty, or ``spacr crops
--crop-size``), recorded the same way. OPS files stamped before 1163 keep
the 96-pixel window and no mask; Measure files keep ``crop_margin_px`` 0.
A reader that needs one crop size refuses crops of several with the cause
and the fix, not a bare ``np.stack`` error.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from spacr import crop_store
from spacr.ops_settings import OPS_DEFAULTS
from spacr.settings import DEFAULT_CHANGES, SETTINGS_SCHEMA_VERSION, _fold_older_defaults

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("zarr")

from tests import test_cut_project_crops_1187 as project  # noqa: E402
from tests import test_ops_phenotype_run_v2 as fixture  # noqa: E402

models = fixture.models


def test_the_ops_defaults_save_the_bounding_box_with_its_mask():
    assert OPS_DEFAULTS["ops_crop_size"] is None
    assert OPS_DEFAULTS["crop_margin_px"] == 0
    assert OPS_DEFAULTS["ops_crop_masks"] is True
    assert OPS_DEFAULTS["crop_zero_outside"] is False


def test_files_stamped_before_1163_keep_the_window_and_measure_keeps_margin_0():
    assert SETTINGS_SCHEMA_VERSION >= 1163
    assert DEFAULT_CHANGES[1163] == {"ops_crop_size": 96, "crop_margin_px": None,
                                     "ops_crop_masks": False}
    ops = {}
    _fold_older_defaults(ops, 1162, known=set(OPS_DEFAULTS))
    assert (ops["ops_crop_size"], ops["crop_margin_px"], ops["ops_crop_masks"]) == (96, None, False)
    measure = {}
    _fold_older_defaults(measure, 1162, known={"crop_margin_px", "crop_zero_outside", "save_png"})
    assert "crop_margin_px" not in measure
    current = {}
    _fold_older_defaults(current, 1163, known=set(OPS_DEFAULTS))
    assert not {"ops_crop_size", "crop_margin_px", "ops_crop_masks"} & set(current)


def test_each_ops_crop_row_records_its_geometry():
    from spacr.ops_engine import _PH_CROP_INDEX_TYPES, _ph_crop_geometry

    bbox = crop_store.CropGeometry.from_json(_ph_crop_geometry(None, 0, False))
    assert (bbox.box, bbox.margin, bbox.size, bbox.edge, bbox.keep) == ("bbox", 0, None, "clip", "all")
    zeroed = crop_store.CropGeometry.from_json(_ph_crop_geometry(None, 4, True))
    assert (zeroed.margin, zeroed.keep) == (4, "object")
    window = crop_store.CropGeometry.from_json(_ph_crop_geometry(96, None, False))
    assert (window.box, window.size, window.edge, window.keep) == ("window", (96, 96), "pad", "object")
    assert _PH_CROP_INDEX_TYPES["geometry"] == "string"


def test_crops_of_several_sizes_are_refused_with_the_cause_and_the_fix():
    same = crop_store.stack_crops([np.zeros((2, 5, 7)), np.ones((2, 5, 7))], reader="test")
    assert same.shape == (2, 2, 5, 7)
    with pytest.raises(ValueError) as error:
        crop_store.stack_crops([np.zeros((2, 5, 7)), np.zeros((2, 9, 4))], reader="CropPoolArray")
    text = str(error.value)
    assert "CropPoolArray needs crops of one size" in text and "2 sizes" in text
    assert "--crop-size" in text and "network" in text


def test_crop_pool_array_refuses_ragged_crops_plainly():
    from spacr.architecture_training import CropPoolArray

    pool = CropPoolArray.__new__(CropPoolArray)
    pool.rows = [{}, {}]
    pool._read = lambda index: [np.zeros((3, 10, 12)) if i == 0 else np.zeros((3, 14, 9)) for i in index]
    assert pool[0].shape == (3, 10, 12)
    with pytest.raises(ValueError, match="CropPoolArray needs crops of one size"):
        pool[0:2]


@pytest.fixture
def cut(tmp_path, models):
    """A real two-field OPS run through ph_crops at today's defaults (crops streamed)."""
    root = tmp_path / "p"
    settings, report = project._build(root, False)
    return root, settings, report, project._rows(root)


def test_the_default_cut_is_the_bounding_box_and_a_window_is_an_opt_in(cut):
    from spacr import crops as crops_module

    root, _settings, report, rows = cut
    assert report["ph_crops"]["options"]["size"] is None
    assert report["ph_crops"]["options"]["margin_px"] == 0
    geometry = [json.loads(r["geometry"]) for r in rows]
    assert geometry and all(g["box"] == "bbox" and g["margin"] == 0 for g in geometry)
    assert all(bool(r["has_mask"]) for r in rows)
    boxes = [(int(r["bbox_y1"]) - int(r["bbox_y0"]), int(r["bbox_x1"]) - int(r["bbox_x0"])) for r in rows]
    assert [(int(r["height"]), int(r["width"])) for r in rows] == boxes
    assert max(max(box) for box in boxes) < 24
    pairs = crop_store.read_crops(str(root / "nas"), rows)
    for row, (pixels, mask) in zip(rows, pairs):
        assert pixels.shape[1:] == (int(row["height"]), int(row["width"])) == mask.shape
        assert (mask > 0).any()
    project._forget(root)
    window = crops_module.cut_project_crops(root / "run", crop_size=24)
    assert window["options"]["size"] == 24 and "margin_px" not in window["options"]
    rows = project._rows(root)
    geometry = [json.loads(r["geometry"]) for r in rows]
    assert all(g["box"] == "window" and g["size"] == [24, 24] for g in geometry)
    assert {(int(r["height"]), int(r["width"])) for r in rows} == {(24, 24)}
