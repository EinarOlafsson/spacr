"""Item 1187d: a well moved out of its run folder is read where its relocation record says.

A Home mover moved a well's cell table and masks to a NAS folder while
``fov.ome.zarr`` and ``measurements/`` stayed in the run folder, and the run
folder has no ``ops_run_record.json``. ``spacr crops`` skipped the well with
"no cell table or no tiles". Now ``<run>/<well>.relocated.json`` names the
folder the files moved to, :func:`spacr.well_relocation.resolve_well_path`
is the one resolver every reader of the cut asks, and the settings come from
``--settings FILE`` when there is no run record.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from spacr import well_relocation as wr

ROOT = Path(__file__).resolve().parent.parent


def _tool():
    """The backfill tool, imported from tools/."""
    spec = importlib.util.spec_from_file_location(
        "backfill_relocation_records", ROOT / "tools" / "backfill_relocation_records.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _layout(tmp_path, mode="plate"):
    """A run folder and a NAS root with a moved cell table and mask folder of A2."""
    run = tmp_path / "out" / "PLATE_B"
    nas = tmp_path / "nas"
    (run / "fov.ome.zarr").mkdir(parents=True)
    (run / "A2" / "phenotype_masks").mkdir(parents=True)
    (nas / "A2" / "phenotype_masks").mkdir(parents=True)
    (nas / "A2" / "phenotype_masks" / "site-0.npz").write_bytes(b"m")
    if mode == "plate":
        (nas / "ops_phenotype_cells_A2.parquet").write_bytes(b"c")
    return run, nas


def test_the_resolver_reads_the_run_folder_first_then_the_record(tmp_path):
    run, nas = _layout(tmp_path)
    cells = run / "ops_phenotype_cells_A2.parquet"
    masks = run / "A2" / "phenotype_masks"
    assert wr.resolve_well_path(run, "A2", cells) == str(cells)
    with pytest.raises(ValueError, match="no relocation record"):
        wr.resolve_well_path(run, "A2", cells, required=True)
    wr.write_record(run, "A2", nas, "plate", files=2, n_bytes=2,
                    verified_at="2026-12-05T13:13:32-05:00")
    assert wr.resolve_well_path(run, "A2", cells) == str(nas / "ops_phenotype_cells_A2.parquet")
    assert wr.resolve_well_path(run, "A2", "A2/phenotype_masks") == str(nas / "A2" / "phenotype_masks")
    assert wr.resolve_well_path(run, "A2", masks) == str(nas / "A2" / "phenotype_masks")
    with pytest.raises(ValueError, match="neither the run folder nor that root holds"):
        wr.resolve_well_path(run, "A2", run / "ops_cross_field_A2.parquet", required=True)
    assert wr.resolve_well_path(run, "A2", tmp_path / "elsewhere.txt") == str(tmp_path / "elsewhere.txt")
    with pytest.raises(ValueError, match="elsewhere.txt"):
        wr.resolve_well_path(run, "A2", tmp_path / "elsewhere.txt", required=True)
    (masks / "site-0.npz").write_bytes(b"here")
    assert wr.resolve_well_path(run, "A2", masks) == str(masks)
    record = json.loads((run / "A2.relocated.json").read_text())
    assert record == {"well": "A2", "plate": "PLATE_B", "root": str(nas), "mode": "plate",
                      "files": 2, "bytes": 2, "verified": True,
                      "verified_at": "2026-12-05T13:13:32-05:00"}


def test_per_well_mode_moves_only_the_well_folder(tmp_path):
    run, nas = _layout(tmp_path, mode="per_well")
    (nas / "ops_phenotype_cells_A2.parquet").write_bytes(b"c")
    wr.write_record(run, "A2", nas, "per_well")
    assert wr.resolve_well_path(run, "A2", run / "A2" / "phenotype_masks") == str(
        nas / "A2" / "phenotype_masks")
    cells = run / "ops_phenotype_cells_A2.parquet"
    assert wr.resolve_well_path(run, "A2", cells) == str(cells)
    assert wr.read_record(run, "A2")["verified"] is False


def test_a_bad_record_refuses_by_name(tmp_path):
    run, nas = _layout(tmp_path)
    path = run / "A2.relocated.json"
    for text, match in (("{", "cannot be read"), ("[1]", "not a JSON object"),
                        (json.dumps({"well": "B1", "mode": "plate", "root": "x"}), "names well"),
                        (json.dumps({"well": "A2", "mode": "plate_rest", "root": "x"}), "mode"),
                        (json.dumps({"well": "A2", "mode": "plate", "root": ""}), "no root")):
        path.write_text(text)
        with pytest.raises(ValueError, match=match):
            wr.resolve_well_path(run, "A2", "ops_phenotype_cells_A2.parquet")
    with pytest.raises(ValueError, match="not a folder"):
        wr.write_record(tmp_path / "missing", "A2", nas, "plate")
    with pytest.raises(ValueError, match="relocation root"):
        wr.write_record(run, "A2", tmp_path / "missing", "plate")
    with pytest.raises(ValueError, match="is not one of"):
        wr.write_record(run, "A2", nas, "plate_rest")


def test_a_failed_write_leaves_no_staged_file(tmp_path, monkeypatch):
    run, nas = _layout(tmp_path)

    def broken(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(wr.os, "replace", broken)
    with pytest.raises(OSError, match="disk full"):
        wr.write_record(run, "A2", nas, "plate")
    assert not [p for p in os.listdir(run) if "relocated" in p]


def test_the_relocate_record_command(tmp_path, capsys):
    from spacr.__main__ import main

    run, nas = _layout(tmp_path)
    assert main(["relocate-record", str(run), "--well", "A2", "--root", str(nas),
                 "--mode", "plate", "--files", "3", "--bytes", "9",
                 "--verified-at", "2026-12-05T13:13:32-05:00"]) == 0
    assert capsys.readouterr().out.strip() == str(run / "A2.relocated.json")
    assert wr.read_record(run, "A2")["files"] == 3
    assert main(["relocate-record", str(run), "--well", "A2", "--root",
                 str(tmp_path / "missing"), "--mode", "plate"]) == 2
    assert "relocation root" in capsys.readouterr().err


def _marker(folder, plate, well, mode, **extra):
    """Write a verified-move marker of the older mover."""
    body = {"plate": plate, "well": well, "mode": mode, "files": 4, "bytes": 40,
            "sha256_sample": 2, "verified_at": "2026-12-05T13:13:32-05:00", **extra}
    (folder / f"{wr.LEGACY_MARKER_PREFIX}{plate}_{well}").write_text(json.dumps(body) + "\n")


def test_the_backfill_dry_run_then_apply(tmp_path, capsys):
    run, nas = _layout(tmp_path)
    _marker(nas, "PLATE_B", "A2", "plate")
    _marker(nas, "PLATE_B", "", "plate_rest")
    _marker(nas, "OTHER", "B1", "plate")
    (nas / f"{wr.LEGACY_MARKER_PREFIX}PLATE_B_C3").write_text("not json\n")
    (nas / f"{wr.LEGACY_MARKER_PREFIX}PLATE_B_C4").write_text("[]\n")
    tool = _tool()
    assert tool.main([str(run), str(nas)]) == 0
    out = capsys.readouterr().out
    assert f"would write {run / 'A2.relocated.json'}" in out
    assert "not a well move" in out and "is not the run folder" in out
    assert "unreadable marker" in out and "not a JSON object" in out
    assert not (run / "A2.relocated.json").exists()
    assert tool.main([str(run), str(nas), "--apply"]) == 0
    assert "wrote" in capsys.readouterr().out
    record = wr.read_record(run, "A2")
    assert record["root"] == str(nas) and record["mode"] == "plate" and record["verified"]
    assert record["files"] == 4 and record["bytes"] == 40
    assert tool.main([str(run), str(nas), "--apply"]) == 0
    assert "unchanged" in capsys.readouterr().out
    wr.write_record(run, "A2", nas, "per_well")
    assert tool.main([str(run), str(nas), "--apply"]) == 1
    assert "conflict" in capsys.readouterr().out
    (run / "A2.relocated.json").write_text("{")
    assert [e["action"] for e in wr.backfill_records(run, nas)
            if e["well"] == "A2"] == ["conflict"]


def test_the_backfill_of_a_per_well_marker_inside_the_well_folder(tmp_path, capsys):
    run, nas = _layout(tmp_path, mode="per_well")
    _marker(nas / "A2", "PLATE_B", "A2", "per_well")
    found = wr.backfill_records(run, nas / "A2", apply=True)
    assert [e["action"] for e in found] == ["written"]
    assert wr.read_record(run, "A2")["root"] == str(nas)
    assert wr.resolve_well_path(run, "A2", "A2/phenotype_masks") == str(nas / "A2" / "phenotype_masks")
    tool = _tool()
    assert tool.main([str(run), str(tmp_path / "missing")]) == 2
    assert tool.main([str(run), str(run)]) == 0
    assert "no move markers" in capsys.readouterr().out


def test_the_split_mask_locator_follows_the_record(tmp_path):
    from spacr.ops_field_store import mask_paths

    run, nas = _layout(tmp_path)
    settings = {"ops_ph_image_format": "npz"}
    assert mask_paths(str(run), "PLATE_B", "A2", settings) == {}
    wr.write_record(run, "A2", nas, "plate")
    assert mask_paths(str(run), "PLATE_B", "A2", settings) == {
        0: str(nas / "A2" / "phenotype_masks" / "site-0.npz")}


def test_a_yaml_settings_file(tmp_path):
    from spacr.cli import SettingsError, load_settings_file

    good = tmp_path / "s.yaml"
    good.write_text("ops_crop_size: 64\nops_ph_channels: DAPI,GFP\n")
    assert load_settings_file(str(good)) == {"ops_crop_size": 64, "ops_ph_channels": "DAPI,GFP"}
    listed = tmp_path / "l.yml"
    listed.write_text("- 1\n")
    with pytest.raises(SettingsError, match="not a settings mapping"):
        load_settings_file(str(listed))
    broken = tmp_path / "b.yaml"
    broken.write_text("a: [1\n")
    with pytest.raises(SettingsError, match="could not parse"):
        load_settings_file(str(broken))


def test_a_yaml_file_without_pyyaml(tmp_path, monkeypatch):
    import builtins

    from spacr.cli import SettingsError, load_settings_file

    real = builtins.__import__

    def no_yaml(name, *args, **kwargs):
        if name == "yaml":
            raise ImportError("no yaml")
        return real(name, *args, **kwargs)

    path = tmp_path / "s.yaml"
    path.write_text("a: 1\n")
    monkeypatch.setattr(builtins, "__import__", no_yaml)
    with pytest.raises(SettingsError, match="PyYAML is not installed"):
        load_settings_file(str(path))


def test_a_settings_path_refuses_by_name(tmp_path):
    from spacr import crops as crops_module

    with pytest.raises(ValueError, match="settings file not found"):
        crops_module._project_crop_settings(str(tmp_path), str(tmp_path / "missing.json"))
    with pytest.raises(ValueError, match="--settings FILE"):
        crops_module._project_crop_settings(str(tmp_path), None)


pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("zarr")

from spacr import crops as crops_module  # noqa: E402
from spacr.crop_store import _index_rows, class_dir, read_crops  # noqa: E402
from tests.test_cut_project_crops_1187 import POOL_PLACE, _build, models  # noqa: E402,F401
from tests import test_ops_phenotype_run_v2 as fixture  # noqa: E402

#: The files of well A1 a Home-style move takes to the NAS (everything else stays).
MOVED = ("ops_phenotype_cells_A1.parquet", "ops_cross_field_A1.parquet",
         "ops_cross_field_edges_A1.parquet", "ops_maskpass_A1.parquet", "A1")


def _crop_bytes(out):
    """Every crop's pixels and mask, in crop_key order, from a cut's own index."""
    rows = sorted(_index_rows(out / "measurements", fixture.PLATE, "A1", "cell"),
                  key=lambda r: r["crop_key"])
    return rows, [(image.tobytes(), mask.tobytes()) for image, mask in read_crops(str(out), rows)]


@pytest.fixture
def moved(tmp_path, models):
    """A finished run (saved crops), its settings as a file, and a control cut before the move."""
    root = tmp_path / "p"
    _build(root, True)
    run = root / "run"
    runs = json.loads((run / "ops_run_record.json").read_text())["runs"]
    settings = [r for r in runs if "ph_crops" in (r.get("phases") or [])][-1]["settings"]
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(json.dumps(settings))
    control = tmp_path / "control"
    report = crops_module.cut_project_crops(run, out=control)
    assert report["wells"]["A1"]["crops"] == 8
    return root, run, settings_file, control


def _move(run, nas, mode):
    """Move the well's files as the Home mover does, leaving empty folders behind."""
    for name in MOVED if mode == "plate" else ("A1",):
        source = run / name
        if source.is_dir():
            shutil.copytree(source, nas / name)
            for folder, _dirs, names in os.walk(source):
                for file_name in names:
                    os.remove(os.path.join(folder, file_name))
        elif source.exists():
            (nas / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(nas / name))
    (run / "ops_run_record.json").unlink()


@pytest.mark.parametrize("mode", ["plate", "per_well"])
def test_the_cut_finds_a_moved_well_through_its_record(moved, tmp_path, mode, capsys):
    from spacr.__main__ import main

    root, run, settings_file, control = moved
    nas = tmp_path / "nas"
    nas.mkdir()
    _move(run, nas, mode)
    scratch = tmp_path / "scratch"
    assert main(["crops", str(run), "--out", str(scratch)]) == 2
    assert "ops_run_record.json" in capsys.readouterr().err
    if mode == "plate":
        before = crops_module.cut_project_crops(run, out=scratch, settings=str(settings_file))
        assert before["wells"]["A1"] == {"skipped": "no cell table or no tiles"}
    wr.write_record(run, "A1", nas, mode)
    assert main(["crops", str(run), "--out", str(scratch), "--settings", str(settings_file)]) == 0
    assert "A1: 8 crops" in capsys.readouterr().out
    want_rows, want_pixels = _crop_bytes(control)
    got_rows, got_pixels = _crop_bytes(scratch)
    strip = POOL_PLACE | {"pool_store"}
    assert [{k: v for k, v in r.items() if k not in strip} for r in got_rows] == [
        {k: v for k, v in r.items() if k not in strip} for r in want_rows]
    assert got_pixels == want_pixels
    done = json.loads((class_dir(scratch, fixture.PLATE, "A1", "cell") / "CROPS_DONE.json").read_text())
    want = json.loads((class_dir(control, fixture.PLATE, "A1", "cell") / "CROPS_DONE.json").read_text())
    assert done["crops"] == want["crops"] == 8
    assert done["index_sha256"] and done["cut_id"]


def test_a_moved_well_without_its_cell_table_is_skipped_by_name(moved, tmp_path):
    _root, run, settings_file, _control = moved
    nas = tmp_path / "nas"
    nas.mkdir()
    _move(run, nas, "plate")
    (nas / "ops_phenotype_cells_A1.parquet").unlink()
    wr.write_record(run, "A1", nas, "plate")
    report = crops_module.cut_project_crops(run, out=tmp_path / "scratch",
                                            settings=str(settings_file))
    reason = report["wells"]["A1"]["skipped"]
    assert "was moved to" in reason and "ops_phenotype_cells_A1.parquet" in reason


def test_a_failed_write_without_a_staged_file_still_raises(tmp_path, monkeypatch):
    run, nas = _layout(tmp_path)

    def gone(source, _target):
        os.remove(source)
        raise OSError("vanished")

    monkeypatch.setattr(wr.os, "replace", gone)
    with pytest.raises(OSError, match="vanished"):
        wr.write_record(run, "A2", nas, "plate")


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
