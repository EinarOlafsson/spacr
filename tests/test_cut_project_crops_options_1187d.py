"""The options of the one crop cutter, each on a real finished run (items 1187, 1187d).

:func:`spacr.crops.cut_project_crops` on the finished two-field run with
the options its ``ph_crops`` phase did not use: a bounding-box margin with
flat-field maps, the TIFF shard format with a small folder cap, two crop
workers, per-guide sampling (from the run's barcodes and from a genotype
table) with a control fraction, the plate refusal, the stored-field
listing and the CLI's skipped and resumed lines. Every cut goes to a
scratch root, so the run's own crops are untouched.
"""
from __future__ import annotations

import json
import tarfile

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("zarr")

from spacr import crops as crops_module
from spacr import ops_engine
from tests.test_cut_project_crops_1187 import _build, models  # noqa: F401
from tests import test_ops_phenotype_run_v2 as fixture


@pytest.fixture
def run(tmp_path, models):
    """A finished run (saved crops) and the settings of its crop run."""
    root = tmp_path / "p"
    _build(root, True)
    run = root / "run"
    runs = json.loads((run / "ops_run_record.json").read_text())["runs"]
    settings = [r for r in runs if "ph_crops" in (r.get("phases") or [])][-1]["settings"]
    return run, settings


def test_a_margin_cut_with_flat_field_maps(run, tmp_path):
    from spacr import ops_flatfield

    run, settings = run
    flat = tmp_path / "flat"
    channels = ("DAPI", "GFP", "AF750")
    ops_flatfield.write_flat_maps(str(flat), fixture.PLATE,
                                  {c: np.ones((fixture.SIZE, fixture.SIZE), np.float32)
                                   for c in channels},
                                  {c: {"how": "zoom", "offset": 0.0} for c in channels},
                                  [("A1", 0)])
    report = crops_module.cut_project_crops(
        run, out=tmp_path / "scratch", margin=3,
        settings={**settings, "ops_flatfield_maps": str(flat), "crop_zero_outside": True})
    assert report["options"]["margin_px"] == 3 and report["options"]["size"] is None
    assert report["options"]["flatfield"] == str(flat)
    assert report["wells"]["A1"]["crops"] == 8


def test_tiff_shards_with_a_small_cap_and_two_workers(run, tmp_path):
    run, settings = run
    scratch = tmp_path / "scratch"
    report = crops_module.cut_project_crops(
        run, out=scratch, settings={**settings, "ops_crop_image_format": "tiff-tar",
                                    "ops_max_files_per_folder": 3, "n_workers": 2})
    well = report["wells"]["A1"]
    assert well["crops"] == 8 and well["shards"] == 3
    assert "cut_id" not in well
    shards = sorted((scratch / "data").rglob("shard-*.tar"))
    assert len(shards) == 3
    with tarfile.open(shards[0]) as archive:
        assert archive.getnames()
    again = crops_module.cut_project_crops(
        run, out=scratch, settings={**settings, "ops_crop_image_format": "tiff-tar",
                                    "ops_max_files_per_folder": 3, "n_workers": 2})
    assert again["wells"]["A1"] == {"resumed": True, "crops": 8}


def test_two_workers_cut_the_same_native_crops(run, tmp_path):
    run, settings = run
    one = crops_module.cut_project_crops(run, out=tmp_path / "one")
    two = crops_module.cut_project_crops(run, out=tmp_path / "two",
                                         settings={**settings, "n_workers": 2})
    assert two["wells"]["A1"]["crops"] == one["wells"]["A1"]["crops"] == 8
    assert two["wells"]["A1"]["index_sha256"] != ""


@pytest.mark.parametrize("source", ["barcodes", "genotype_table"])
def test_per_guide_sampling_with_a_control_fraction(run, tmp_path, source):
    run, settings = run
    chosen = {**settings, "ops_crop_per_guide": 1, "ops_crop_control_fraction": 1.0}
    if source == "genotype_table":
        called = ops_engine._well_rows(str(run / "measurements.db"), "ops_barcodes",
                                       fixture.PLATE, "A1")
        table = tmp_path / "genotypes.csv"
        called[["well", "object_id", "mapped_guide"]].to_csv(table, index=False)
        chosen["ops_genotype_table"] = str(table)
    report = crops_module.cut_project_crops(run, out=tmp_path / "scratch", settings=chosen)
    reasons = report["wells"]["A1"]["reasons"]
    assert sum(reasons.values()) == report["wells"]["A1"]["crops"] == 8
    assert reasons.get("random", 0) > 0


def test_a_cut_without_a_plate_refuses(tmp_path):
    with pytest.raises(ValueError, match="name the plate"):
        crops_module.cut_project_crops(tmp_path, wells=[],
                                       settings={"ops_ph_channels": "DAPI"})


def test_the_stored_fields_skip_other_wells_and_other_channels(tmp_path, monkeypatch):
    from spacr import image_store

    store = tmp_path / "fov.ome.zarr"
    store.mkdir()
    (store / "zarr.json").write_text("{}")
    name = ops_engine._ph_field_name("P", "A1", 2)
    prefix = image_store.field_key("A1", 0)[:-1]
    committed = {f"{prefix}2": {"image": True, "name": name, "source_channels": ["DAPI"]},
                 f"{prefix}3": {"image": True, "name": "other", "source_channels": ["DAPI"]},
                 f"{prefix}x": {"image": True, "name": name, "source_channels": ["DAPI"]},
                 image_store.field_key("B2", 2): {"image": True, "name": name,
                                                  "source_channels": ["DAPI"]}}
    monkeypatch.setattr(image_store, "_merged_store_path", lambda _project: store)
    monkeypatch.setattr(image_store, "_stack_writer",
                        lambda _project, _plate: type("W", (), {"_committed": committed})())
    assert crops_module._project_stored_fields(str(tmp_path), "P", "A1", ["DAPI"]) == {2: name}
    assert crops_module._project_stored_fields(str(tmp_path), "P", "A1", ["GFP"]) == {}


def test_the_cli_reports_skipped_and_resumed_wells(run, tmp_path, capsys):
    from spacr.__main__ import main

    run, _settings = run
    scratch = str(tmp_path / "scratch")
    assert main(["crops", str(run), "--wells", "B2", "--out", scratch]) == 2  # a named well: item 1283
    said = capsys.readouterr()
    assert "B2: skipped (no cell table or no tiles)" in said.out and "no crops of B2" in said.err
    assert main(["crops", str(run), "--out", scratch]) == 0
    assert main(["crops", str(run), "--out", scratch]) == 0
    assert "A1: 8 crops, already cut with these options" in capsys.readouterr().out


def test_an_unlinked_cell_is_cut_only_by_the_control_fraction(run, tmp_path, monkeypatch):
    run, settings = run
    linked = ops_engine._ph_merge_links

    def one_less(*args, **kwargs):
        """The run's links without the first cell's."""
        links = linked(*args, **kwargs)
        return links.iloc[1:].reset_index(drop=True)

    monkeypatch.setattr(ops_engine, "_ph_merge_links", one_less)
    report = crops_module.cut_project_crops(
        run, out=tmp_path / "scratch",
        settings={**settings, "ops_crop_control_fraction": 0.0, "ops_crop_flatfield": False})
    assert report["wells"]["A1"]["crops"] == 7
    assert report["wells"]["A1"]["reasons"] == {"linked": 7}
    assert report["options"]["flatfield"] is None


def test_a_project_without_a_field_store_has_no_stored_fields(tmp_path):
    assert crops_module._project_stored_fields(str(tmp_path), "P", "A1", ["DAPI"]) == {}


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
