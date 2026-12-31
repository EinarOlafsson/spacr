"""The first merge of a plate whose wells are all placed already.

The merge adds the transform it solves (``refined*``) to ``ops_phenotype``. With
another well placed and not merged, the store refused the new columns and the
run stopped. Placing and merging well by well never met this, and its table must
be the same.
"""
from __future__ import annotations

import shutil

import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("tifffile")

from spacr import ops_engine, store_columns
from spacr.ops_store import read_table
from tests import test_ops_phenotype_run_v2 as base
from tests.test_ops_phenotype_run_v2 import models  # noqa: F401  (fixture)

WELLS = ("A1", "A2")


def _place(db, well):
    """The placement rows of one well, written as the ``phenotype`` phase writes them."""
    frame = pd.DataFrame([{
        "plate": base.PLATE, "well": well, "site": site, "centre_y": 1000.0 + 100 * site,
        "centre_x": 1000.0, "sbs_site": 0, "is_anchor": int(site == 0), "inliers": 4,
        "alignment_residual_px": 0.1, "raster_residual_px": float("nan")} for site in (0, 1)])
    ops_engine._replace_well_rows(db, "ops_phenotype", ops_engine._ph_transform_columns(
        frame, 0.25, 0.0, (base.SIZE, base.SIZE)), base.PLATE, well)


def _run(folder, order):
    """The phases of ``order``, ``(well, phase)`` one after the other, on a new run folder."""
    tiles = base._write_tiles(folder / "tiles")
    for path in list(tiles.iterdir()):
        shutil.copy(path, tiles / path.name.replace("_A1_", "_A2_"))
    run = folder / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    for well, phase in order:
        if phase == "place":
            _place(db, well)
            continue
        if phase == "merge":
            cells = pd.read_parquet(ops_engine._ph_cells_path(str(run), well))
            placed = read_table(db, "ops_phenotype")
            rows = []
            for record in placed[placed["well"] == well].itertuples():
                mine = cells[cells["site"] == record.site]
                points = base.field_to_well(
                    mine[["centroid_row", "centroid_col"]].to_numpy(float),
                    (record.scale, base.np.eye(2), base.np.array([record.offset_y, record.offset_x])))
                rows += [{"plate": base.PLATE, "well": well, "object_id": len(rows) + n + 1,
                          "centroid_y": y, "centroid_x": x} for n, (y, x) in enumerate(points)]
            ops_engine._replace_well_rows(db, "ops_objects", pd.DataFrame(rows), base.PLATE, well)
        ops_engine.run_ops(
            {**base.SETTINGS, "dst_root": str(run), "phenotype_source": str(tiles)}, wells=[well],
            phases=("merge",) if phase == "merge" else ("ph_segment", "ph_measure"))
    return read_table(db, "ops_phenotype"), read_table(db, "ops_merge")


def test_placing_every_well_first_gives_the_table_of_well_by_well(tmp_path, models):  # noqa: F811
    """Same rows, columns, order and types; no field of either well lacks its transform."""
    by_well = [(w, p) for w in WELLS for p in ("place", "fields", "merge")]
    together = [(w, p) for p in ("place", "fields", "merge") for w in WELLS]
    (tmp_path / "by_well").mkdir(), (tmp_path / "together").mkdir()
    expected, links = _run(tmp_path / "by_well", by_well)
    found, found_links = _run(tmp_path / "together", together)
    assert list(found.columns) == list(expected.columns)
    keys = ["well", "site"]
    pd.testing.assert_frame_equal(found.sort_values(keys).reset_index(drop=True),
                                  expected.sort_values(keys).reset_index(drop=True))
    assert len(found) == 4 and found["refined"].notna().all()
    order = ["well", *[c for c in links.columns if c != "well"]]
    pd.testing.assert_frame_equal(
        found_links.sort_values(order).reset_index(drop=True),
        links.sort_values(order).reset_index(drop=True))


def test_every_column_the_merge_adds_is_declared_with_its_type():
    """The columns of the engine, with and without tile transforms."""
    declared = {name: kind for name, kind in store_columns.declared("phenotype").items()
                if not name.startswith("secondary_")}  # written when the files are registered
    assert set(declared) == set(ops_engine._ph_merge_owned_columns(declared))
    assert {c for c in declared if declared[c] == "string"} == {
        "align_model", "align_device", "align_tile_transforms"}
    import inspect
    import re

    source = inspect.getsource(ops_engine._ph_merge) + inspect.getsource(ops_engine._ph_align_fields)
    added = set(re.findall(r'"((?:refined(?:_\w+)?|align_(?:model|device|a\d\d|ty|tx|tile_\w+)))":', source))
    added -= {"refined_nulled", "refined_rows", "refined_shift_px_median"}
    assert {"refined", "refined_shift_px", "align_tile_transforms"} <= added <= set(declared)
