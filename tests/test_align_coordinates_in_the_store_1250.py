"""Tile coordinates of Align go into the project's store (item 1250)."""
from __future__ import annotations

import os

import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from spacr import measurement_store, store  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh():
    """No open store outlives a test."""
    yield
    store.release_shared()
    measurement_store.forget_sessions()


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    """A plate imported with drawn masks and measured with the default settings."""
    from tests.test_golden_pipeline import CELLS_PER_WELL, WELLS, _import

    root = tmp_path_factory.mktemp("analyses1250")
    project = str(root / "plate1")
    _import(str(root / "in"), project, wells=WELLS, cells_per_well=CELLS_PER_WELL, extra={})
    names = measurement_store.tables(project)
    assert "png_list" not in names and "ssCell_Crops" in names
    return project


def test_tile_coordinates_go_into_the_store(measured):
    from spacr import align

    database = os.path.join(measured, "measurements", "measurements.db")
    frame = pd.DataFrame([{c: None for c in align.ALIGN_COLUMNS}] * 2).assign(
        plateID="plate1", rowID="r1", columnID="c1", fieldID=["f1", "f2"])
    original, align._coordinate_rows = align._coordinate_rows, lambda *_a: frame.to_dict("records")
    try:
        assert align.save_coordinates([object()], database) == 2
        assert align.save_coordinates([object()], database) == 2
    finally:
        align._coordinate_rows = original
    assert not os.path.exists(database)
    assert sorted(align.read_coordinates(database)["fieldID"]) == ["f1", "f2"]
