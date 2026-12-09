"""Item 1191: ``spacr migrate`` and ``project_migrate`` on the edges the round-trip tests leave out.

Every test builds a tiny project folder (a few file names, one small table) and calls the real
planner, report writer or command; nothing is mocked.
"""
from __future__ import annotations

import json
import runpy
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

from spacr import cli_migrate, project_migrate

SETTINGS = {"metadata_type": "cellvoyager", "custom_regex": None, "channels": [1, 2, 3]}


def _stack(folder: Path, name: str, channels: int = 3) -> Path:
    """Write one small stack file called ``name`` under ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    np.save(path, np.zeros((8, 8, channels), np.uint16))
    return path


def _plan(project: Path, settings=None) -> dict:
    """Plan a migration with the given Mask settings (none recorded)."""
    return project_migrate.plan_migration(project, settings=SETTINGS if settings is None else settings)


def test_an_empty_folder_has_nothing_to_migrate(tmp_path):
    report = _plan(tmp_path)
    assert report["status"] == "blocked"
    assert report["blocked"] == ["no fields found: nothing to migrate"]


def test_names_that_are_not_fields_or_wells_block_the_plan(tmp_path):
    _stack(tmp_path / "stack", "junk.npy")
    _stack(tmp_path / "stack", "plate1_12_1_1.npy")
    report = _plan(tmp_path)
    assert report["status"] == "blocked"
    text = " ".join(report["blocked"])
    assert "junk.npy: not a field name" in text
    assert "plate1_12_1_1.npy: well '12' is not a row letter and a column number" in text
    assert report["fields"] == []


def test_merged_fields_need_the_plane_layout_file(tmp_path):
    _stack(tmp_path / "merged", "plate1_E01_1_1.npy", channels=5)
    report = _plan(tmp_path)
    assert "merged/ holds fields but no .spacr_plane_layout.json" in report["blocked"]
    assert report["fields"][0]["source"] == "merged"


def test_a_mask_only_field_is_skipped_and_the_report_says_so(tmp_path):
    for index in range(1, 8):
        folder = tmp_path / "masks" / "cell_mask_stack"
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / f"plate1_E01_{index}_1.npy", np.zeros((8, 8), np.int32))
    (tmp_path / "masks" / "notes").mkdir()
    (tmp_path / "masks" / "readme.txt").write_text("not a class folder")
    report = _plan(tmp_path)
    assert report["counts"]["skipped"] == 7
    assert all("no channels" in row["skip"] for row in report["fields"])
    assert report["move"] == {"masks": 7}
    text = project_migrate.format_report(report)
    assert "Skip     7 field(s)" in text and text.count("no channels") == 5 and " ..." in text
    assert "Move     masks 7" in text


def test_the_report_lists_notes_and_blocking_reasons(tmp_path):
    tifffile.imwrite(tmp_path / "plate1_E01_T0001F001L01A01Z01C01.tif", np.zeros((8, 8), np.uint16))
    report = _plan(tmp_path, settings={})
    assert any("no recorded Mask settings" in note for note in report["notes"])
    assert report["status"] == "blocked"
    text = project_migrate.format_report(report)
    assert "Notes    raw images found but no recorded Mask settings" in text
    assert "Blocked  no fields found: nothing to migrate" in text


def test_only_tables_with_a_prcfo_column_are_counted(tmp_path):
    (tmp_path / "measurements").mkdir()
    con = sqlite3.connect(tmp_path / "measurements" / "measurements.db")
    con.execute("CREATE TABLE cell (prcfo TEXT, area REAL)")
    con.execute("INSERT INTO cell VALUES ('plate1_E01_1_1', 2.0)")
    con.execute("CREATE TABLE cell_other (name TEXT)")
    con.commit()
    con.close()
    _stack(tmp_path / "stack", "plate1_E01_1_1.npy")
    report = _plan(tmp_path)
    assert report["tables"] == {"cell": 1}
    assert "Tables   cell 1 rows" in project_migrate.format_report(report)


def test_narrow_keeps_the_dtype_of_values_that_do_not_fit_an_unsigned_integer():
    negative = np.array([[-1.0, 2.0]], np.float32)
    assert project_migrate._narrow(negative) == np.float32
    huge = np.array([[2.0 ** 40]], np.float64)
    assert project_migrate._narrow(huge) == np.float64
    assert project_migrate._narrow(np.array([[3.0, 200.0]])) == np.uint8
    assert project_migrate._narrow(np.array([[3.0, 300.0]])) == np.uint16


def test_stack_channel_names_fall_back_to_indices():
    assert project_migrate._stack_channels({"channels": [1, 2]}, 2) == ["1", "2"]
    assert project_migrate._stack_channels({"channels": [1, 2]}, 3) == ["0", "1", "2"]
    assert project_migrate._stack_channels({}, 2) == ["0", "1"]


def test_the_command_reports_a_blocked_project_with_status_2(tmp_path, capsys):
    assert cli_migrate.main([str(tmp_path)]) == 2
    assert "no fields found" in capsys.readouterr().out


def test_the_command_reports_a_failure_as_json_or_text(tmp_path, capsys):
    missing = str(tmp_path / "missing")
    assert cli_migrate.main([missing, "--json"]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out)["ok"] is False
    assert cli_migrate.main([missing]) == 1
    assert "migrate FAILED" in capsys.readouterr().err


def test_an_incomplete_run_exits_1(tmp_path, monkeypatch, capsys):
    def fake_migrate(project, *, dry_run, images, tables, delete_originals, delete_legacy,
                     ngff_version, printer):
        """A migration that left a field failed."""
        return {"status": "incomplete", "project": str(project), "counts": {}}

    monkeypatch.setattr(project_migrate, "migrate_project", fake_migrate)
    assert cli_migrate.main([str(tmp_path), "--ngff-version", "0.5"]) == 1
    assert "status: incomplete" in capsys.readouterr().out


def test_running_the_module_as_a_script_exits_with_the_command_status(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["spacr migrate", str(tmp_path)])
    sys.modules.pop("spacr.cli_migrate", None)
    try:
        with pytest.raises(SystemExit) as stop:
            runpy.run_module("spacr.cli_migrate", run_name="__main__")
    finally:
        sys.modules["spacr.cli_migrate"] = cli_migrate
    assert stop.value.code == 2
