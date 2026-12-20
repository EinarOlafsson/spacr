"""Item 1187: one public crop cutter, ``spacr.crops.cut_project_crops``.

The OPS ``ph_crops`` phase is that function with the run's database, tiles
and ``ph_tables`` report; a call on the finished project (or ``spacr crops``)
writes the same crop pools and the same ``crop_index`` rows, for the wells
and fields asked for, and a second call adds no row.
"""
from __future__ import annotations

import hashlib
import json
import shutil

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("zarr")

from spacr import crops as crops_module
from spacr import ops_engine
from spacr.crop_store import _index_rows, class_dir, read_crops
from tests import test_ops_ome_zarr_defaults_986 as defaults
from tests import test_ops_phenotype_run_v2 as fixture

models = fixture.models


def _build(root, save):
    """A real two-field OPS run (threshold segmentation) through ph_crops."""
    root.mkdir()
    settings = {**defaults._settings(root, False, True), "save_png": save}
    sites = (0, 1)
    fixture._write_tiles(root / "tiles", sites=sites)
    run = root / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    fixture._placed(db, sites=sites)
    ops_engine.run_ops(settings, phases=("ph_segment", "ph_measure"))
    from spacr.tabular import read_table

    cells = read_table(ops_engine._ph_cells_path(str(run), "A1"), canonicalise=False,
                       report=None)
    fixture._sequencing(db, root, cells)
    report = ops_engine.run_ops(settings, phases=fixture.FULL)
    return settings, report


def _crop_files(root):
    """sha256 of every file of the well's crop class folder."""
    base = class_dir(root / "nas", fixture.PLATE, "A1", "cell")
    return {str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(base.rglob("*")) if p.is_file()}


def _rows(root):
    """The well's crop_index rows in the run's store."""
    return _index_rows(root / "run" / "measurements", fixture.PLATE, "A1", "cell")


#: Where a saved crop sits in the pools: a subset of the fields fills them differently.
POOL_PLACE = {"offset", "mask_offset", "pool_index", "crop_array", "pool_store", "crop_index"}


def _identity(rows):
    """The rows without their pool place."""
    return [{k: v for k, v in row.items() if k not in POOL_PLACE} for row in rows]


def _forget(root):
    """Remove the well's crops (pools, rows and CROPS_DONE) as a fresh project has none."""
    shutil.rmtree(class_dir(root / "nas", fixture.PLATE, "A1", "cell"))


@pytest.fixture(params=[False, True], ids=["streamed", "saved"])
def built(request, tmp_path, models):
    """The run, its ph_crops report and the crops and rows the phase wrote."""
    root = tmp_path / "p"
    settings, report = _build(root, request.param)
    assert report["ph_crops"]["wells"]["A1"]["crops"] == 8
    return root, settings, report, _crop_files(root), _rows(root)


def test_the_phase_calls_the_public_cutter(monkeypatch):
    """ph_crops hands its run's arguments to cut_project_crops and returns its report."""
    seen = {}

    def fake(project, **kwargs):
        seen.update(kwargs, project=project)
        return {"wells": {}}

    monkeypatch.setattr(crops_module, "cut_project_crops", fake)
    out = ops_engine._ph_crops("db", "P", ["A1"], {"A1": {}}, {"x": 1}, "/run",
                               tables={"store": "s"})
    assert out == {"wells": {}}
    assert seen == {"project": "/run", "wells": ["A1"], "plate": "P", "settings": {"x": 1},
                    "db": "db", "phenotype_index": {"A1": {}}, "tables": {"store": "s"}}


def test_the_project_call_writes_the_phase_bytes_and_rows(built):
    """On the finished project, with the settings of its run record, every byte and row agree."""
    root, _settings, report, files, rows = built
    keys = {"crop_key", "object_key", "prcfo", "site", "label", "object_id", "reason"}
    assert rows and keys <= set(rows[0])
    _forget(root)
    again = crops_module.cut_project_crops(root / "run")
    assert again["options"] == report["ph_crops"]["options"]
    assert again["wells"]["A1"]["crops"] == 8
    assert again["wells"]["A1"]["reasons"] == report["ph_crops"]["wells"]["A1"]["reasons"]
    assert _crop_files(root) == files
    assert _rows(root) == rows
    pixels = list(read_crops(str(root / "nas"), rows))
    assert len(pixels) == 8 and all(image.dtype == np.uint16 for image, _mask in pixels)


def test_a_second_call_adds_no_row(built):
    """A repeated call resumes; one after the well's done record is lost replaces its rows."""
    root, _settings, _report, files, rows = built
    first = crops_module.cut_project_crops(root / "run")
    assert first["wells"]["A1"] == {"resumed": True, "crops": 8}
    (class_dir(root / "nas", fixture.PLATE, "A1", "cell") / "CROPS_DONE.json").unlink()
    crops_module.cut_project_crops(root / "run")
    crops_module.cut_project_crops(root / "run", fields=[0, 1])
    again = _rows(root)
    assert len(again) == len(rows) == 8
    assert len({row["crop_key"] for row in again}) == 8


def test_the_fields_and_wells_filters(built):
    """fields cuts only those sites of the well; wells leaves other wells alone."""
    root, _settings, report, _files, rows = built
    one = crops_module.cut_project_crops(root / "run", fields=[1])
    assert one["options"]["fields"] == [1]
    assert one["wells"]["A1"]["crops"] == 4
    kept = _rows(root)
    assert {int(row["site"]) for row in kept} == {1}
    assert _identity(kept) == _identity([row for row in rows if int(row["site"]) == 1])
    assert crops_module.cut_project_crops(root / "run", wells=[])["wells"] == {}
    assert crops_module.cut_project_crops(root / "run", wells=["B2"])["wells"] == {
        "B2": {"skipped": "no cell table or no tiles"}}
    assert _rows(root) == kept
    crops_module.cut_project_crops(root / "run")
    assert _rows(root) == rows
    assert report["ph_crops"]["options"].get("fields") is None


def test_the_cli_cuts_and_reports(built, capsys):
    """``spacr crops <project> --wells A1 --fields 0`` cuts field 0 of A1 and prints a line."""
    from spacr.__main__ import main

    root, _settings, _report, _files, rows = built
    assert main(["crops", str(root / "run"), "--wells", "A1", "--fields", "0"]) == 0
    assert "A1: 4 crops" in capsys.readouterr().out
    assert _identity(_rows(root)) == _identity([row for row in rows if int(row["site"]) == 0])
    assert main(["crops", str(root / "missing")]) == 2


def test_the_overrides_set_their_settings(tmp_path):
    """Each keyword argument sets its OPS setting over the given settings."""
    assert crops_module.PROJECT_CROP_SETTINGS == {
        "channels": "ops_crop_channels", "crop_size": "ops_crop_size",
        "margin": "crop_margin_px", "masks": "ops_crop_masks", "save": "save_png",
        "out": "ops_merged_root"}
    with pytest.raises(ValueError, match="ops_run_record.json"):
        crops_module.cut_project_crops(tmp_path)
    with pytest.raises(ValueError, match="does not hold"):
        crops_module.cut_project_crops(tmp_path, plate="P", wells=[], channels=["CY5"],
                                       settings={"ops_ph_channels": "DAPI,GFP"})
    with pytest.raises(ValueError, match="crop_margin_px"):
        crops_module.cut_project_crops(tmp_path, plate="P", wells=[], margin=-1,
                                       settings={"ops_ph_channels": "DAPI"})


def test_the_run_record_settings_are_those_of_the_latest_crop_run(tmp_path):
    """Without settings the latest run that cut crops gives them."""
    (tmp_path / "ops_run_record.json").write_text(json.dumps({"runs": [
        {"phases": ["ph_crops"], "settings": {"a": 1}},
        {"phases": ["decode"], "settings": {"a": 2}}]}))
    assert crops_module._project_crop_settings(str(tmp_path), None) == {"a": 1}
    assert crops_module._project_crop_settings(str(tmp_path), {"b": 3}) == {"b": 3}


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
