"""Item 1286: a cell is not rescued into a part of its nearest field that has no image.

PERISCOPE CP186C W3: fields 51 to 55 have a black strip of 600 to 810 pixels
where the images were registered to the sequencing. Their neighbours imaged the
cells there well, but the strip lies nearer the centre of the black fields, so
1,732 cells were moved into the strip and measured as 0 in every channel. Such
a cell now stays with its source field.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

import tests.test_seam_rescue_1139b as seam
from spacr import ops_engine
from tests.test_field_metadata_1253 import CHANNELS, PLATE, WELL, run  # noqa: F401
from tests.test_seam_rescue_1139b import NORMAL, SEAM


def _black(monkeypatch, columns):
    """Field 1 of the synthetic well has no image left of ``columns``."""
    monkeypatch.setattr(ops_engine, "_ph_rescue_files",
                        lambda settings, destination, well: {s: {"site": str(s)} for s in (0, 1)})

    def read(files, channels, unreadable, secondary=None):
        """A constant field, black on the left of field 1."""
        site = int(files["site"])
        image = np.full((seam.SIDE, seam.SIDE, len(channels)), site + 1.0, np.float32)
        image[:, :columns if site == 1 else 0] = 0
        return image

    monkeypatch.setattr(ops_engine, "_ph_read_field", read)


def _own(root, monkeypatch, columns):
    """The ownership phase again on a stored well; ``(ownership, path of the rescued rows)``."""
    _black(monkeypatch, columns)
    ops_engine._ph_cross_field_ownership(
        str(root / "measurements.db"), seam.PLATE, "A1",
        seam._settings(ops_ph_measure_workers=1), str(root))
    return (pd.read_parquet(ops_engine._ph_cross_field_path(str(root), "A1")),
            Path(ops_engine._ph_rescued_path(str(root), "A1")))


@pytest.fixture
def well(tmp_path, monkeypatch):
    """A stored well whose seam cell (columns 43 to 67 of field 1) was rescued into field 1."""
    _db, report = seam._run(tmp_path, NORMAL + [SEAM], raw=False, monkeypatch=monkeypatch)
    assert report["rescued"] == 1
    return tmp_path


@pytest.mark.parametrize("columns", [80, 45], ids=["whole cell black", "edge of the cell black"])
def test_a_cell_without_an_image_in_the_nearest_field_stays_where_it_was_imaged(
        well, monkeypatch, columns):
    table, rescued = _own(well, monkeypatch, columns)
    mine = table[table["component"].eq(
        table.loc[(table["site"] == 0) & (table["label"] == 4), "component"].iloc[0])]
    assert mine[["site", "label", "owner_field", "owner_label"]].astype(int).values.tolist() == [
        [0, 4, 0, 4]]
    assert mine["is_owner"].tolist() == [True]
    assert mine["owner_status"].tolist() == ["nearest_missed"]
    assert mine["rescue_failed"].tolist() == ["blank_in_nearest_field"]
    assert not rescued.exists(), "the rescued rows of the earlier run are gone"
    passed = pd.read_parquet(ops_engine._ph_maskpass_path(str(well), "A1"))
    assert "rescue_source_field" not in passed or passed["rescue_source_field"].isna().all()
    held = ops_engine._ph_read_masks(ops_engine._ph_rescue_path(str(well), "A1", 1))
    assert not held["cells"].any() and not held["nuclei"].any()


def test_a_black_strip_beside_the_cell_changes_nothing(well, monkeypatch):
    table, rescued = _own(well, monkeypatch, 40)
    owner = table[table["owner_status"].eq("rescued") & table["is_owner"]]
    assert owner[["site", "label", "rescue_source_field", "rescue_source_label"]].astype(
        int).values.tolist() == [[1, 4, 0, 4]]
    assert owner["rescue_failed"].isna().all()
    assert pd.read_parquet(rescued)["cell_dapi_mean_intensity"].tolist() == [2.0]


def test_the_share_is_read_from_the_plate_store_window_by_window(run):  # noqa: F811
    from spacr.image_store import _stack_writer, _write_stack_field

    stack = np.full((96, 96, 4), 500, np.uint16)
    stack[:, :30] = 0
    stack[60:, :, 1] = 0
    writer = _stack_writer(str(run[0]), PLATE)
    _write_stack_field(writer, ops_engine._ph_field_name(PLATE, WELL, 2), stack, CHANNELS)
    store = {"store_field": {"store": str(writer.path),
                             "name": ops_engine._ph_field_name(PLATE, WELL, 2)}}
    square = np.ones((10, 10), bool)
    corner = np.zeros((10, 10), bool)
    corner[:, 9] = True
    items = [(1, (10, 20, 10, 20), square), (2, (10, 20, 25, 35), square),
             (3, (70, 80, 50, 60), square), (4, (10, 20, 25, 35), corner)]
    assert ops_engine._ph_blank_shares(items, CHANNELS, store, None) == {
        1: 1.0, 2: 0.5, 3: 0.0, 4: 0.0}
    missing = {"store_field": {**store["store_field"], "name": "not there"}}
    assert ops_engine._ph_blank_shares(items, CHANNELS, missing, None) == {}
