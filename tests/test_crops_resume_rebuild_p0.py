"""A resumed or finished OPS run always has readable crops (P0, 2026-12-17).

A resumed run on a08a069441 kept 1,191,014 ``crop_index`` rows while the
well's crop store and its ``ops_crop_source.json`` were gone, so every
crop read failed. A resumed ``ph_crops`` now checks the cut it would skip
(:func:`spacr.crops._crops_intact`): the done record, the committed pools,
the source record of a streamed cut and the well's index rows must agree,
or the well is cut again. ``spacr crops --rebuild`` cuts a finished plate
again from its labels and images, also when its fields are symbolic links
to another disk. Both crop roots are covered: the run folder itself and a
separate ``ops_merged_root``.
"""
from __future__ import annotations

import os
import shutil

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("zarr")

from spacr import crops as crops_module
from spacr import ops_engine
from spacr.crop_store import _index_rows, class_dir, read_crop, read_crops
from tests import test_ops_ome_zarr_defaults_986 as defaults
from tests import test_ops_phenotype_run_v2 as fixture

models = fixture.models


def _build(root, save, merged_root):
    """A real two-field OPS run through ph_crops, its crops under ``nas`` or the run."""
    root.mkdir()
    settings = {**defaults._settings(root, False, True), "save_png": save}
    if not merged_root:
        settings.pop("ops_merged_root")
    fixture._write_tiles(root / "tiles", sites=(0, 1))
    run = root / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    fixture._placed(db, sites=(0, 1))
    ops_engine.run_ops(settings, phases=("ph_segment", "ph_measure"))
    from spacr.tabular import read_table

    cells = read_table(ops_engine._ph_cells_path(str(run), "A1"), canonicalise=False,
                       report=None)
    fixture._sequencing(db, root, cells)
    ops_engine.run_ops(settings, phases=fixture.FULL)
    return settings


def _crop_root(root, settings):
    return root / "nas" if settings.get("ops_merged_root") else root / "run"


def _rows(root):
    return _index_rows(root / "run" / "measurements", fixture.PLATE, "A1", "cell")


def _pixels(crop_root, rows):
    return [(p.copy(), m.copy()) for p, m in read_crops(str(crop_root), rows)]


@pytest.fixture(params=[(False, True), (True, True), (False, False)],
                ids=["streamed-nas", "saved-nas", "streamed-run"])
def built(request, tmp_path, models):
    save, merged = request.param
    root = tmp_path / "p"
    settings = _build(root, save, merged)
    crop_root = _crop_root(root, settings)
    rows = _rows(root)
    assert len(rows) == 8
    return root, settings, crop_root, rows, _pixels(crop_root, rows)


def _same(first, second):
    assert len(first) == len(second)
    for (p1, m1), (p2, m2) in zip(first, second):
        assert p1.dtype == p2.dtype and np.array_equal(p1, p2) and np.array_equal(m1, m2)


def test_a_resume_cuts_a_well_whose_crop_store_is_gone(built):
    """Index rows kept, crop store removed: the resumed ph_crops cuts the well again."""
    root, settings, crop_root, rows, pixels = built
    shutil.rmtree(class_dir(crop_root, fixture.PLATE, "A1", "cell"))
    report = ops_engine.run_ops(settings, phases=("ph_crops",))
    assert not report["ph_crops"]["wells"]["A1"].get("resumed")
    again = _rows(root)
    assert len(again) == 8
    _same(_pixels(crop_root, again), pixels)


def test_a_resume_rewrites_a_lost_source_record(built):
    """A streamed cut whose ops_crop_source.json is lost is not resumed but cut again."""
    root, settings, crop_root, rows, pixels = built
    if not settings.get("save_png"):
        source = class_dir(crop_root, fixture.PLATE, "A1", "cell") / ops_engine.OPS_CROP_SOURCE
        source.unlink()
        with pytest.raises(FileNotFoundError, match="--rebuild"):
            read_crop(str(crop_root), rows[0])
    report = ops_engine.run_ops(settings, phases=("ph_crops",))
    resumed = bool(report["ph_crops"]["wells"]["A1"].get("resumed"))
    assert resumed == bool(settings.get("save_png"))
    again = _rows(root)
    _same(_pixels(crop_root, again), pixels)


def test_a_resume_cuts_again_when_the_index_rows_are_not_the_cut(built):
    """Index rows of another cut (here: half of them dropped) do not count as done."""
    root, settings, crop_root, rows, pixels = built
    from spacr.crop_store import _well_index_frame

    assert _well_index_frame(str(root / "run" / "measurements"), fixture.PLATE, "A1",
                             "cell") is not None
    done = crops_module._crops_intact(
        str(crop_root), fixture.PLATE, "A1", str(root / "run" / "measurements"),
        {"options": {}, "index_sha256": "0" * 64})
    assert done is False
    assert crops_module._crops_intact(
        str(crop_root), fixture.PLATE, "A1", str(root / "run" / "measurements"),
        {"options": {}}) is True


def test_rebuild_a_finished_plate_with_symlinked_fields(built, tmp_path):
    """spacr crops --rebuild on the finished run folder, its fields on another disk."""
    root, settings, crop_root, rows, pixels = built
    from spacr.crops import crops_main

    store = root / "run" / "fov.ome.zarr"
    row_dir = store / "A"
    other = tmp_path / "other_disk"
    other.mkdir()
    for column in sorted(p for p in row_dir.iterdir() if p.is_dir()):
        target = other / column.name
        shutil.move(str(column), str(target))
        os.symlink(target, column)
    shutil.rmtree(class_dir(crop_root, fixture.PLATE, "A1", "cell"))
    report = crops_module.cut_project_crops(root / "run", rebuild=True)
    assert report["wells"]["A1"]["crops"] == 8
    _same(_pixels(crop_root, _rows(root)), pixels)
    assert crops_main([str(root / "run"), "--rebuild"]) == 0
    _same(_pixels(crop_root, _rows(root)), pixels)


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py


def _done_path(crop_root):
    return class_dir(crop_root, fixture.PLATE, "A1", "cell") / "CROPS_DONE.json"


def _drop_one_link(root):
    """ops_merge loses the link of one cropped cell, as a re-merge after a re-placement does."""
    from spacr.ops_store import read_table, write_table

    db = str(root / "run" / "measurements.db")
    merge = read_table(db, "ops_merge")
    linked = merge[merge["object_id"].notna()]
    write_table(db, "ops_merge", merge.drop(index=linked.index[0]), if_exists="replace")


@pytest.mark.parametrize("record", ["selection_sha256", "older_record"])
def test_a_resume_cuts_again_when_the_links_changed_since_the_cut(built, record):
    """Item 1239: the done record is tied to the cells, ownership and links it was cut from."""
    import json

    root, settings, crop_root, rows, pixels = built
    done = json.loads(_done_path(crop_root).read_text())
    if record == "older_record":
        done.pop("selection_sha256", None)
        _done_path(crop_root).write_text(json.dumps(done))
    report = ops_engine.run_ops(settings, phases=("ph_crops",))
    assert report["ph_crops"]["wells"]["A1"].get("resumed")
    _drop_one_link(root)
    report = ops_engine.run_ops(settings, phases=("ph_crops",))
    assert not report["ph_crops"]["wells"]["A1"].get("resumed")
    assert len(_rows(root)) == 7
    if record == "selection_sha256":
        assert "selection_sha256" in json.loads(_done_path(crop_root).read_text())
