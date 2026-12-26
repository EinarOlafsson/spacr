"""Moved wells, killed writes and uncut fields of an OPS run lose no result silently.

Release 1.6.0.2 review: the cell-cycle phase deleted the rows of a moved
well, a ``v2`` run deleted the decode cache its settings had asked for, a kill
while the SBS pixels were added lost the SBS masks, ``spacr crops`` returned 0
with crops missing and never cut them later, a ``cpg_sites`` subset changed the
crop grid, and the plate tables left out a well without naming it.
"""
from __future__ import annotations

import filecmp
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("zarr")
pytest.importorskip("pyarrow")
pytest.importorskip("tifffile")

from spacr import crops as crops_module
from spacr import image_store, ops_cell_cycle, ops_engine
from spacr.crop_store import read_crops
from spacr.ops_store import read_table
from spacr.well_relocation import write_record
from tests import test_ops_phenotype_run_v2 as fixture
from tests.test_a_nucleus_is_assigned_from_its_library_matched_reads import (  # noqa: F401
    _decode, well)
from tests.test_crops_resume_rebuild_p0 import (_build, _crop_root, _pixels, _rows, _same)
from tests.test_ops_cell_cycle_990 import PLATE, _base, _write_cells

models = fixture.models

SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py


def _counts(db, table):
    return read_table(db, table).groupby("well").size().to_dict()


@pytest.mark.parametrize("record", [True, False], ids=["recorded", "no-record"])
def test_the_cell_cycle_rows_of_a_moved_well_stay(tmp_path, record):
    settings = {"ops_cell_cycle": "DNA", "ops_cell_cycle_base_model": _base(tmp_path),
                "nucleus_channel": "dapi"}
    run = tmp_path / "run"
    db = _write_cells(run)
    ops_cell_cycle.run_cell_cycle_phase(db, PLATE, ["A1", "A2"], settings, str(run),
                                        permutations=3)
    rows, checks = _counts(db, "ops_cell_cycle"), read_table(db, "ops_cell_cycle_checks")
    assert set(rows) == {"A1", "A2"}
    nas = tmp_path / "nas"
    nas.mkdir()
    shutil.move(ops_engine._ph_cells_path(str(run), "A1"), str(nas))
    if record:
        write_record(str(run), "A1", str(nas), "plate", plate=PLATE)
    report = ops_cell_cycle.run_cell_cycle_phase(db, PLATE, ["A2"], settings, str(run),
                                                 permutations=3)
    assert _counts(db, "ops_cell_cycle") == rows
    if record:
        assert set(read_table(db, "ops_cell_cycle_checks")["well"]) == set(checks["well"])
        assert report["cells"] == sum(rows.values())
    else:
        assert any("A1" in note for note in report["notes"])


@pytest.mark.parametrize("extra", [{"ops_decode_qc_depth_curve": True, "ops_decode_runner_up": True},
                                   {"ops_store_field_cache": True}],
                         ids=["qc-panel", "store-cache"])
def test_a_v2_run_keeps_the_decode_cache(well, monkeypatch, extra):  # noqa: F811
    from spacr import ops_decode_qc_panels

    monkeypatch.setattr(ops_decode_qc_panels, "run_qc_panels", lambda *a, **k: {})
    settings, db = well
    _decode(settings, db, output_layout="v2", **extra)
    cache = os.path.join(settings["dst_root"], "cache", "decode.zarr")
    assert os.path.isdir(cache)
    _decode(settings, db, output_layout="v2", ops_decode_qc=False, ops_store_field_cache=False)
    assert os.path.isdir(cache)


def _masked_sbs_store(settings, db):
    """An SBS store holding only the masks of A1 site 0, as an earlier process left it."""
    project = ops_engine._sbs_cells_folder(db)
    files = ops_engine._index_tiles(settings["genotype_source"], "cycled")["A1"]
    shape = ops_engine._sbs_field_frame({"site": 0, "files": [
        (c, n, ops_engine._plane_sources(files[c][0])[n])
        for c, n in ops_engine._sbs_channel_names(files, 0)]})["frame"].shape[1:]
    labels = {"sbs_cell": np.zeros(shape, np.uint32), "sbs_nucleus": np.zeros(shape, np.uint32)}
    labels["sbs_cell"][4:20, 4:20] = 1
    labels["sbs_nucleus"][8:14, 8:14] = 1
    writer = image_store._stack_writer(project, "plate")
    writer.write_field("A1", 0, None, labels,
                       record={"name": ops_engine._ph_field_name("plate", "A1", 0)})
    return project, files, labels


class _Killed(BaseException):
    """Stands for the process being killed."""


def _check_labels(project, labels):
    store = image_store._merged_store_path(project)
    for name, wanted in labels.items():
        got = image_store.read_labels(store, name, key=image_store.field_key("A1", 0))
        assert np.array_equal(np.asarray(got), wanted), name


@pytest.mark.parametrize("step", ["write", 0, 1, 2])
def test_a_kill_while_the_sbs_pixels_are_added_keeps_the_masks(well, monkeypatch, step):  # noqa: F811
    from spacr import ome_zarr

    settings, db = well
    project, files, labels = _masked_sbs_store(settings, db)
    seen = []
    real = os.replace

    def write(*args, **kwargs):
        """The array writer, killed."""
        raise _Killed

    def replace(source, target, **kwargs):
        """``os.replace``, killed at the given step."""
        if len(seen) == step:
            raise _Killed
        seen.append(target)
        return real(source, target, **kwargs)

    if step == "write":
        monkeypatch.setattr(ome_zarr, "write_ome_zarr", write)
    else:
        monkeypatch.setattr(image_store.os, "replace", replace)
    try:
        ops_engine._sbs_store_fields(db, "plate", "A1", files, settings)
    except _Killed:
        pass
    monkeypatch.undo()
    _check_labels(project, labels)
    ops_engine._sbs_store_fields(db, "plate", "A1", files, settings)
    _check_labels(project, labels)
    again = ops_engine._sbs_store_fields(db, "plate", "A1", files, settings)
    assert again["skipped"] == 1 and again["written"] == 0
    leftovers = [p for p in os.listdir(os.path.dirname(os.path.join(
        str(image_store._merged_store_path(project)), image_store.field_key("A1", 0))))
        if p.startswith(".")]
    assert not leftovers


def _tree(folder):
    return sorted(os.path.relpath(os.path.join(r, f), folder)
                  for r, _d, fs in os.walk(folder) for f in fs)


def test_adding_the_sbs_pixels_gives_the_store_a_whole_write_gives(well, tmp_path):  # noqa: F811
    settings, db = well
    project, files, labels = _masked_sbs_store(settings, db)
    whole = tmp_path / "whole"
    shutil.copytree(project, whole)
    ops_engine._sbs_store_fields(db, "plate", "A1", files, settings)
    order = ops_engine._sbs_channel_names(files, 0)
    frame = ops_engine._sbs_field_frame({"site": 0, "files": [
        (c, n, ops_engine._plane_sources(files[c][0])[n]) for c, n in order]})["frame"]
    image_store._write_stack_field(
        image_store._stack_writer(str(whole), "plate"),
        ops_engine._ph_field_name("plate", "A1", 0), np.moveaxis(frame, 0, -1),
        [f"c{c}_{n}" for c, n in order], labels=labels)
    names = _tree(project)
    assert names == _tree(whole)
    same, different, errors = filecmp.cmpfiles(project, whole, names, shallow=False)
    assert not different and not errors and len(same) == len(names)


@pytest.fixture()
def saved(tmp_path, models):  # noqa: F811
    root = tmp_path / "p"
    settings = _build(root, True, True)
    rows = _rows(root)
    return root, settings, rows, _pixels(_crop_root(root, settings), rows)


@pytest.mark.parametrize("missing", ["image", "mask"])
def test_spacr_crops_fails_while_a_field_is_uncut_and_cuts_it_later(saved, monkeypatch, capsys,
                                                                   missing):
    root, settings, rows, pixels = saved
    run = str(root / "run")
    stack, masks = ops_engine._ph_crop_stack, ops_engine._ph_mask_paths

    def unreadable_stack(task, unreadable):
        """The crop stack, with the image of field 1 not readable."""
        if int(task["site"]) == 1:
            unreadable.append(("field 1", "cannot be read"))
            return None
        return stack(task, unreadable)

    def no_mask(*args, **kwargs):
        """The mask paths without field 1."""
        return {s: p for s, p in masks(*args, **kwargs).items() if int(s) != 1}

    if missing == "image":
        monkeypatch.setattr(ops_engine, "_ph_crop_stack", unreadable_stack)
    else:
        monkeypatch.setattr(ops_engine, "_ph_mask_paths", no_mask)
    assert crops_module.crops_main([run, "--rebuild"]) == 1
    err = capsys.readouterr().err
    assert "got no crop" in err and "[1]" in err
    assert len(_rows(root)) < len(rows)
    assert crops_module.crops_main([run]) == 1
    monkeypatch.undo()
    assert crops_module.crops_main([run]) == 0
    again = _rows(root)
    assert len(again) == len(rows)
    _same([(p.copy(), m.copy()) for p, m in read_crops(
        str(_crop_root(root, settings)), again)], pixels)
    assert "already cut" not in capsys.readouterr().out
    assert crops_module.crops_main([run]) == 0
    assert "already cut" in capsys.readouterr().out


def test_an_uncut_well_whose_cell_table_is_gone_still_fails(saved, monkeypatch, capsys):
    root, settings, rows, pixels = saved
    run = str(root / "run")
    masks = ops_engine._ph_mask_paths
    monkeypatch.setattr(ops_engine, "_ph_mask_paths", lambda *a, **k: {
        s: p for s, p in masks(*a, **k).items() if int(s) != 1})
    assert crops_module.crops_main([run, "--rebuild"]) == 1
    os.remove(ops_engine._ph_cells_path(run, "A1"))
    kept = len(_rows(root))
    assert crops_module.crops_main([run]) == 1
    assert len(_rows(root)) == kept


@pytest.mark.parametrize("reason", ["cpg_sites", "skip_site"])
def test_a_site_subset_keeps_the_crop_grid_of_the_well(tmp_path, reason):
    import tifffile

    from spacr.cpg_cropped import crop_origin
    from spacr.cpg_full import Prepared

    root = tmp_path / "images_corrected_cropped"
    names = ["CorrDNA", "Cycle01_DAPI"] + [f"Cycle01_{b}" for b in "GTAC"]
    for name in names:
        folder = root / "CP9_Well1" / name
        folder.mkdir(parents=True)
        for site in range(1, 17):
            if reason == "skip_site" and site > 9 and name == "CorrDNA":
                continue
            tifffile.imwrite(folder / f"{name}_Site_{site}.tiff", np.ones((8, 8), np.uint16))
    settings = {"ops_layout": "cpg_cropped", "plate": "CP9", "cpg_root": str(root),
                "cpg_phenotype_channels": ["CorrDNA"], "cpg_sbs_dapi": "Cycle01_DAPI",
                "cpg_sbs_cycles": 1}
    settings.update({"cpg_sites": "1-6"} if reason == "cpg_sites"
                    else {"cpg_missing": "skip_site"})
    grid = Prepared(settings).grid("W1")
    assert (grid["rows"], grid["columns"]) == (4, 4)
    assert grid["sites"] == list(range(1, 7 if reason == "cpg_sites" else 10))
    assert crop_origin(grid, 5) == (0, 8)


def test_the_plate_tables_name_a_merged_well_without_a_cell_table(tmp_path, models, capsys):  # noqa: F811
    root = tmp_path / "p"
    settings = _build(root, True, True)
    run = str(root / "run")
    db = os.path.join(run, "measurements.db")
    merged = ops_engine._well_rows(db, "ops_merge", fixture.PLATE, "A1")
    ops_engine._replace_well_rows(db, "ops_merge", merged.assign(well="A2"), fixture.PLATE, "A2")
    capsys.readouterr()
    ops_engine.run_ops(settings, phases=("aggregate",))
    said = [line for line in capsys.readouterr().out.splitlines() if "no phenotype cell table" in line]
    assert said and "A2" in said[0]
    with open(ops_engine._run_file(run, f"ops_aggregate_{fixture.PLATE}.json"),
              encoding="utf-8") as handle:
        report = json.load(handle)
    assert report["wells"] == ["A1"] and report["wells_without_cell_table"] == ["A2"]
