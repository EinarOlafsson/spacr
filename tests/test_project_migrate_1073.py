"""Item 1073: in-place migration of an old-format project to fov.ome.zarr and the store."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("zarr")
tifffile = pytest.importorskip("tifffile")

from spacr import image_store, project_migrate  # noqa: E402
from spacr.crops import MERGED_LAYOUT_SIDECAR  # noqa: E402

FIELDS = [("E01", 1), ("E01", 2), ("E02", 1), ("E02", 2)]
SETTINGS = {"metadata_type": "cellvoyager", "custom_regex": None, "channels": [1, 2, 3]}


def _old_project(root: Path, *, originals=True, stack=True, merged=True, bad_mask=False,
                 tables=True):
    """1 plate x 2 wells x 2 fields x 3 channels, 64x64 uint16; masks, merged, a 2-table db."""
    rng = np.random.default_rng(7)
    root.mkdir(parents=True)
    (root / "settings").mkdir()
    (root / "settings" / "gen_mask_settings.json").write_text(json.dumps(SETTINGS))
    layout = {"version": 1, "intensity_channels": [0, 1, 2],
              "mask_plane_order": ["cell", "nucleus"], "mask_dims": {"cell": 3, "nucleus": 4}}
    truth = {}
    for index, (well, field) in enumerate(FIELDS):
        planes = [rng.integers(0, 60000, (64, 64), dtype=np.uint16) for _ in range(3)]
        name = f"plate1_{well}_{field}_1.npy"
        if originals:
            for c, plane in enumerate(planes, 1):
                tifffile.imwrite(root / f"plate1_{well}_T0001F{field:03d}L01A01Z01C{c:02d}.tif",
                                 plane)
        cell = np.zeros((64, 64), np.int32)
        cell[5:20, 5:20] = 1
        cell[30:40, 30:40] = 70000 if index == 0 else 2
        nucleus = np.zeros((64, 64), np.int32)
        nucleus[8:15, 8:15] = 1
        if stack:
            (root / "stack").mkdir(exist_ok=True)
            np.save(root / "stack" / name, np.stack(planes, -1))
        for cls, mask in (("cell", cell), ("nucleus", nucleus)):
            (root / "masks" / f"{cls}_mask_stack").mkdir(parents=True, exist_ok=True)
            np.save(root / "masks" / f"{cls}_mask_stack" / name, mask)
        if merged:
            (root / "merged").mkdir(exist_ok=True)
            big = np.concatenate([np.stack(planes, -1).astype(np.float32),
                                  cell[..., None].astype(np.float32),
                                  nucleus[..., None].astype(np.float32)], -1)
            if bad_mask and index == 1:
                changed = cell.copy()
                changed[0, 0] = 9
                big[..., 3] = changed
            np.save(root / "merged" / name, big)
        truth[name] = (planes, cell, nucleus)
    if merged:
        (root / "merged" / MERGED_LAYOUT_SIDECAR).write_text(json.dumps(layout))
    if tables:
        (root / "measurements").mkdir()
        con = sqlite3.connect(root / "measurements" / "measurements.db")
        for table in ("cell", "nucleus"):
            pd.DataFrame({"prcfo": [f"plate1_E01_1_{i}" for i in range(1, 4)],
                          "area": [1.0, 2.0, 3.0]}).to_sql(table, con, index=False)
        con.close()
    return truth


def _tree(root: Path):
    return {str(p.relative_to(root)): (None if p.is_dir() else hashlib.sha1(p.read_bytes()).hexdigest())
            for p in sorted(root.rglob("*"))}


def _run(project, **kw):
    return project_migrate.migrate_project(project, printer=lambda *_a: None, tables=False, **kw)


def test_dry_run_touches_nothing_and_counts_right(tmp_path):
    project = tmp_path / "plate1"
    _old_project(project)
    before = _tree(project)
    report = project_migrate.migrate_project(project, dry_run=True)
    assert _tree(project) == before
    assert report["status"] == "planned" and report["counts"]["fields"] == 4
    assert report["counts"]["from_originals"] == 4
    assert report["labels"] == {"cell": 4, "nucleus": 4}
    assert report["tables"] == {"cell": 3, "nucleus": 3}
    assert report["disk"]["needed_bytes"] > 0
    assert "Provisional" in project_migrate.format_report(report)
    json.dumps(report)


def test_round_trip_keep_originals(tmp_path):
    project = tmp_path / "plate1"
    truth = _old_project(project)
    old_merged = {n: np.load(project / "merged" / n) for n in truth}
    report = project_migrate.migrate_project(project, printer=lambda *_a: None)
    assert report["status"] == "migrated", report["problems"]
    assert len(report["converted"]) == 4
    store = project / "fov.ome.zarr"
    for name, (planes, cell, nucleus) in truth.items():
        _p, well, field = image_store.split_field_name(name)
        image = image_store.read_image(store, key=(well, field))
        for c in range(3):
            assert image[c].tobytes() == planes[c].tobytes()
        assert image_store.read_labels(store, "cell", key=(well, field)).tolist() == cell.tolist()
        assert np.array_equal(image_store.read_labels(store, "nucleus", key=(well, field)), nucleus)
        rebuilt = image_store._read_field(store / name)
        assert rebuilt.dtype == old_merged[name].dtype and np.array_equal(rebuilt, old_merged[name])
    assert len(list((project / "orig").glob("*.tif"))) == 12
    assert not list(project.glob("*.tif"))
    assert (project / "legacy_npy" / "stack").is_dir() and not (project / "stack").exists()
    assert not (project / "masks" / "cell_mask_stack").exists()
    assert report["tables"] == {"cell": 3, "nucleus": 3}
    assert image_store.verify_store(store)["mismatches"] == []


def test_tables_round_trip(tmp_path):
    from spacr import store as spstore

    project = tmp_path / "plate1"
    _old_project(project)
    report = project_migrate.migrate_project(project, printer=lambda *_a: None)
    assert report["table_counts"] == {"cell": {"source": 3, "store": 3},
                                      "nucleus": {"source": 3, "store": 3}}
    held = spstore.Store(spstore.locate(str(project / "measurements")), verify="none")
    try:
        assert held.count("cell") == 3
    finally:
        held.close()


def test_dont_keep_deletes_only_verified_originals(tmp_path):
    project = tmp_path / "plate1"
    _old_project(project)
    report = _run(project, delete_originals=True)
    assert report["status"] == "migrated", report["problems"]
    assert len(report["originals"]["deleted"]) == 12
    assert not list(project.glob("*.tif")) and not list((project / "orig").glob("*.tif"))


def test_originals_stay_without_the_flag_and_a_changed_one_blocks_deletion(tmp_path):
    project = tmp_path / "plate1"
    _old_project(project)
    victim = sorted(project.glob("*.tif"))[0]
    report = project_migrate.migrate_project(project, tables=False, printer=lambda *_a: None)
    assert report["originals"]["deleted"] == []
    assert len(list((project / "orig").glob("*.tif"))) == 12
    # a second project: an original altered after the store was written is never deleted
    other = tmp_path / "other" / "plate1"
    _old_project(other)
    from spacr.image_store import _settle_originals
    _run(other)  # keep: moves to orig/
    changed = sorted((other / "orig").glob("*.tif"))[0]
    tifffile.imwrite(changed, np.zeros((64, 64), np.uint16))
    outcome = _settle_originals(other, keep=False, settings=SETTINGS, printer=lambda *_a: None)
    assert outcome["problems"] and changed.exists()
    assert victim.name  # silence linters


def test_stack_only_and_merged_only_sources_give_the_same_pixels(tmp_path):
    truth = None
    for label, kw in (("stack", dict(originals=False, merged=False)),
                      ("merged", dict(originals=False, stack=False))):
        project = tmp_path / label / "plate1"
        truth = _old_project(project, **kw)
        plan = project_migrate.plan_migration(project)
        assert plan["unverified_fields"] and plan["counts"]["from_" + (
            "stack" if label == "stack" else "merged_only")] == 4
        report = _run(project)
        assert report["status"] == "migrated", report["problems"]
        store = project / "fov.ome.zarr"
        for name, (planes, cell, _n) in truth.items():
            _p, well, field = image_store.split_field_name(name)
            image = image_store.read_image(store, key=(well, field))
            for c in range(3):
                assert np.array_equal(image[c], planes[c])
            assert np.array_equal(image_store.read_labels(store, "cell", key=(well, field)), cell)


def test_merged_plane_wins_and_the_mask_file_is_kept_as_legacy(tmp_path):
    project = tmp_path / "plate1"
    truth = _old_project(project, originals=False, stack=False, bad_mask=True)
    report = _run(project)
    assert report["status"] == "migrated", report["problems"]
    store = project / "fov.ome.zarr"
    _p, well, field = image_store.split_field_name("plate1_E01_2_1.npy")
    cell = truth["plate1_E01_2_1.npy"][1]
    merged_plane = image_store.read_labels(store, "cell", key=(well, field))
    legacy = image_store.read_labels(store, "legacy_cell", key=(well, field))
    assert merged_plane[0, 0] == 9 and np.array_equal(legacy, cell)


def test_resume_after_a_crash_mid_field(tmp_path, monkeypatch):
    clean = tmp_path / "clean" / "plate1"
    _old_project(clean)
    _run(clean)
    project = tmp_path / "plate1"
    _old_project(project)
    real = image_store.PlateWriter.write_labels
    calls = []

    def boom(self, *a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("simulated crash")
        return real(self, *a, **k)

    monkeypatch.setattr(image_store.PlateWriter, "write_labels", boom)
    with pytest.raises(RuntimeError, match="simulated"):
        _run(project)
    ledger = json.loads((project / ".spacr_migrate" / "migration.json").read_text())
    assert len(ledger["fields"]) == 2  # the two fields before the crash are done
    assert (project / "stack").is_dir()  # nothing moved yet
    done = next(iter(ledger["fields"]))
    _p, well, field = done.split("/")
    marker = project / "fov.ome.zarr" / image_store.field_key(well, int(field))
    stamp = {p: p.stat().st_mtime_ns for p in marker.rglob("*") if p.is_file()}
    monkeypatch.setattr(image_store.PlateWriter, "write_labels", real)
    report = _run(project)
    assert report["status"] == "migrated", report["problems"]
    assert stamp == {p: p.stat().st_mtime_ns for p in marker.rglob("*") if p.is_file()}
    for name in ("plate1_E01_1_1.npy", "plate1_E02_2_1.npy"):
        _p, w, f = image_store.split_field_name(name)
        a = image_store.read_image(project / "fov.ome.zarr", key=(w, f))
        b = image_store.read_image(clean / "fov.ome.zarr", key=(w, f))
        assert np.array_equal(a, b)


def test_legacy_folders_move_and_are_deleted_only_with_the_flag(tmp_path):
    project = tmp_path / "plate1"
    _old_project(project)
    _run(project)
    assert (project / "legacy_npy" / "merged" / "plate1_E01_1_1.npy").is_file()
    assert (project / "legacy_npy" / "masks" / "cell_mask_stack").is_dir()
    other = tmp_path / "o" / "plate1"
    _old_project(other)
    report = _run(other, delete_legacy=True)
    assert report["legacy_deleted"] and not (other / "legacy_npy").exists()


def test_skip_and_block_reasons(tmp_path):
    project = tmp_path / "plate1"
    _old_project(project, originals=False, merged=False)
    shutil_src = project / "stack" / "plate1_E01_1_1.npy"
    np.save(project / "stack" / "plate1_E01_1_2.npy", np.load(shutil_src))
    plan = project_migrate.plan_migration(project)
    skipped = [r for r in plan["fields"] if r["skip"]]
    assert [r["name"] for r in skipped] == ["plate1_E01_1_1.npy", "plate1_E01_1_2.npy"]
    assert "time-lapse" in skipped[0]["skip"]
    report = _run(project)
    assert len(report["converted"]) == 3 and len(report["kept"]) == 2
    assert (project / "stack").is_dir()  # skipped fields keep their sources: nothing moved
    two = tmp_path / "two" / "plateA"
    _old_project(two, originals=False, merged=False)
    np.save(two / "stack" / "plateB_E01_1_1.npy", np.zeros((64, 64, 3), np.uint16))
    blocked = project_migrate.migrate_project(two, printer=lambda *_a: None)
    assert blocked["status"] == "blocked" and "plate1" in " ".join(blocked["blocked"])
    assert "plateB" in " ".join(blocked["blocked"])


def test_cli_exit_codes_and_json(tmp_path, capsys):
    from spacr import cli_migrate

    project = tmp_path / "plate1"
    _old_project(project)
    assert cli_migrate.main([str(project), "--dry-run", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "planned"
    assert cli_migrate.main([str(project), "--images-only"]) == 0
    capsys.readouterr()
    assert cli_migrate.main([str(tmp_path / "missing")]) == 1
    from spacr.qt import run
    assert callable(run)


def test_dispatch_registers_migrate_and_keeps_store_migrate():
    import inspect
    from spacr.qt import run
    source = inspect.getsource(run)
    assert '"migrate"' in source and '"store"' in source


def test_convert_screen_has_the_migrate_row(qapp=None):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from spacr.qt.screens.convert import ConvertScreen
    screen = ConvertScreen()
    assert screen._btn_migrate_check is not None and screen._btn_migrate is not None
    assert not screen._migrate_delete_originals.isChecked()
    assert not screen._migrate_delete_legacy.isChecked()
    assert app is not None
