"""Item 1191: what ``spacr store`` and ``spacr ops`` print for each result, and how they fail."""

import json

import numpy as np
import pandas as pd
import pytest

from spacr import cli_store, store
from spacr.cli_store import main, ops_main


def _project(path, rows=4, extra=None):
    """A one-table store project."""
    path.mkdir()
    frame = pd.DataFrame({"prcfo": [f"p_r1_c1_f1_o{i}" for i in range(rows)],
                          "object_key": np.arange(rows, dtype=np.int64),
                          "area": np.arange(rows, dtype="float64")})
    if extra:
        frame[extra] = 1.0
    store.write_table(str(path), "cell", frame, plate="p", well="r1c1", run_id="r")
    store.register(str(path))
    return str(path)


def test_compare_names_a_table_a_column_and_a_row_count_that_differ(tmp_path, capsys):
    """A project with an extra column and fewer rows reports each difference in words."""
    one = _project(tmp_path / "a", rows=4, extra="intensity")
    two = _project(tmp_path / "b", rows=3)
    other = tmp_path / "c"
    other.mkdir()
    store.write_table(str(other), "nuc", pd.DataFrame({"prcfo": ["x"], "object_key": [1]}),
                      plate="p", well="r1c1", run_id="r")
    store.register(str(other))
    assert main(["compare", one, two]) == 1
    out = capsys.readouterr().out
    assert "rows 4 / 3 DIFFERS" in out and "column in one project only: intensity" in out
    assert "FAILED: the projects differ." in out
    assert main(["compare", one, str(other)]) == 1
    out = capsys.readouterr().out
    assert "only in the first project: cell" in out and "only in the second project: nuc" in out


def test_a_numeric_difference_prints_its_size_and_tolerance(tmp_path, capsys):
    """The per-column line carries the largest difference and how many values differ."""
    one = _project(tmp_path / "a")
    two = tmp_path / "b"
    two.mkdir()
    frame = pd.DataFrame({"prcfo": [f"p_r1_c1_f1_o{i}" for i in range(4)],
                          "object_key": np.arange(4, dtype=np.int64),
                          "area": np.arange(4, dtype="float64") + 5})
    store.write_table(str(two), "cell", frame, plate="p", well="r1c1", run_id="r")
    store.register(str(two))
    assert main(["compare", one, str(two)]) == 1
    assert "area: max diff 5.0" in capsys.readouterr().out


def test_ui_launches_duckdb_when_it_is_installed(tmp_path, monkeypatch):
    """Without --print the duckdb shell is started with the catalog, and its exit code returned."""
    import shutil
    import subprocess

    project = _project(tmp_path / "a")
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/duckdb")
    seen = []
    monkeypatch.setattr(subprocess, "call", lambda command: seen.append(command) or 7)
    assert main(["ui", project]) == 7
    assert seen[0][:2] == ["duckdb", "-readonly"]


def test_ui_only_prints_when_duckdb_is_missing(tmp_path, monkeypatch, capsys):
    """No duckdb on the path means the command is printed instead."""
    import shutil

    project = _project(tmp_path / "a")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert main(["ui", project]) == 0
    assert capsys.readouterr().out.startswith("duckdb -readonly")


def test_a_failed_command_says_so_in_text_and_in_json(tmp_path, capsys):
    """The failure is a sentence on stderr, or an error document with --json."""
    assert main(["compact", str(tmp_path / "missing")]) == 1
    assert "store compact FAILED" in capsys.readouterr().err
    assert main(["compact", str(tmp_path / "missing"), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_verify_of_a_catalog_alone_prints_json_or_a_sentence(tmp_path, capsys):
    """A project with tables and no images is checked through its catalog only."""
    project = _project(tmp_path / "a")
    assert main(["verify", project, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert main(["verify", project]) == 0
    assert "OK: every catalogued file matches." in capsys.readouterr().out


def test_verify_stops_when_the_catalog_cannot_be_read(tmp_path, capsys):
    """A broken catalog is a failed verify, not a traceback."""
    project = _project(tmp_path / "a")
    (tmp_path / "a" / store.CATALOG).write_bytes(b"not a catalog")
    assert main(["verify", project]) == 1
    assert "FAILED" in capsys.readouterr().err


def _report(**changes):
    """A verify report for a project, as :func:`spacr.image_store.verify_project` returns."""
    report = {"fields": 2, "planes": 8, "originals_compared": 8, "unrecorded": [],
              "notes": [], "mismatches": []}
    report.update(changes)
    return report


def test_verify_prints_every_line_of_the_image_report(tmp_path, monkeypatch, capsys):
    """Unrecorded planes, notes and mismatches each get a line and fail the check."""
    from spacr import image_store

    monkeypatch.setattr(image_store, "verify_project", lambda *a, **k: _report(
        unrecorded=["old.zarr"], notes=["two fields skipped"], mismatches=["plane 3 differs"]))
    assert main(["verify", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "no checksum recorded (written before checksums): old.zarr" in out
    assert "note: two fields skipped" in out and "MISMATCH: plane 3 differs" in out
    assert "FAILED: 1 mismatched plane(s)." in out
    assert main(["verify", str(tmp_path), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False
    monkeypatch.setattr(image_store, "verify_project", lambda *a, **k: _report())
    assert main(["verify", str(tmp_path)]) == 0
    assert "OK: every stored channel plane matches." in capsys.readouterr().out
    assert main(["verify", str(tmp_path), "--json"]) == 0


def test_verify_reports_an_unreadable_image_store(tmp_path, capsys):
    """A folder with no store at all is a failure in both output forms."""
    assert main(["verify", str(tmp_path / "nothing")]) == 1
    assert "store verify FAILED" in capsys.readouterr().err
    assert main(["verify", str(tmp_path / "nothing"), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_backfill_mitotic_prints_each_part_and_a_total(tmp_path, monkeypatch, capsys):
    """Each plate and well says how many null rows were (or would be) filled."""
    from spacr import ops_engine

    seen = {}

    def fake(project, dry_run, destination, db):
        """Return a result of the shape the engine reports."""
        seen.update(project=project, dry_run=dry_run, destination=destination, db=db)
        return {"dry_run": dry_run, "filled": 5, "still_null": 1, "parts": [
            {"table": "phenotype", "plate": "P1", "well": "A1", "filled": 5, "null_before": 6,
             "rows": 20, "disagree": 0, "fraction_after": 0.1},
            {"table": "phenotype", "plate": "P1", "well": "A2", "filled": 0, "null_before": 0,
             "rows": 9, "disagree": 2, "fraction_after": None}]}

    monkeypatch.setattr(ops_engine, "backfill_mitotic", fake)
    assert main(["backfill-mitotic", str(tmp_path), "--dry-run", "--run-folder", "r", "--db", "d"]) == 0
    out = capsys.readouterr().out
    assert seen == {"project": str(tmp_path), "dry_run": True, "destination": "r", "db": "d"}
    assert "would fill 5 of 6 null rows of 20" in out and "mitotic fraction 0.1000" in out
    assert "mitotic fraction n/a" in out and "would fill 5 rows; 1 still null" in out


def test_reown_fields_reads_settings_and_prints_each_well(tmp_path, monkeypatch, capsys):
    """Settings from a file and the flags are merged, and each well gets a summary and store line."""
    from spacr import ops_engine

    settings = tmp_path / "s.json"
    settings.write_text(json.dumps({"channels": [1, 2]}))
    got = {}

    def fake(run_folder, wells, db, settings, dry_run, n_workers):
        """Record the arguments and return one result per case."""
        got.update(settings=settings, wells=wells, dry_run=dry_run, workers=n_workers)
        base = {"plate": "P1", "owners_changed": 3, "physical_cells": 10,
                "cells_without_owner": 1, "summary": "3 changed"}
        return {"dry_run": dry_run, "owners_changed": 9, "rule": "nearest",
                "owner_centroid": "per_copy", "wells": [
                    dict(base, well="A1", store={"skipped": "no store here"}),
                    dict(base, well="A2", store={"rows": 7, "tables": ["cell", "nuc"], "store": "S"}),
                    dict(base, well="A3")]}

    monkeypatch.setattr(ops_engine, "reown_cross_field", fake)
    assert main(["reown-fields", str(tmp_path), "--well", "A1", "--centroid", "per_copy",
                 "--settings", str(settings), "--phenotype-source", "ph", "--workers", "2"]) == 0
    out = capsys.readouterr().out
    assert got["settings"] == {"channels": [1, 2], "ops_cross_field_owner_centroid": "per_copy",
                               "phenotype_source": "ph"}
    assert got["wells"] == ["A1"] and got["workers"] == 2
    assert "store not written: no store here" in out
    assert "7 owned cells written to cell, nuc in S" in out
    assert "changed 9 owners (rule nearest, centroid per_copy)" in out
    assert main(["reown-fields", str(tmp_path), "--dry-run", "--json"]) == 0
    captured = capsys.readouterr()
    assert got["settings"] is None and "3 changed" in captured.err
    assert json.loads(captured.out)["dry_run"] is True


def _refill_result(**changes):
    """A refill result of the shape :func:`spacr.ops_run_infra.refill_fields` returns."""
    result = {"well": "A1", "dry_run": False, "code_mismatch": True,
              "record": {"reconstructed": True, "settings": "s.json", "code_stamp": "abc"},
              "inspect": {
                  "phenotype": [
                      {"field": 1, "intact": True, "absent": [], "problems": [],
                       "rows_to_add": None, "rows_to_replace": 4, "complete": True},
                      {"field": 2, "intact": False, "absent": ["f.tif"],
                       "problems": [{"path": "g.tif"}], "rows_to_add": 3,
                       "rows_to_replace": 0, "complete": False}],
                  "sbs": [], "seams": [(1, 2)]},
              "rows": {"cell": {"added": 3, "replaced": 4, "removed": 0}}}
    result.update(changes)
    return result


def test_ops_refill_fields_prints_its_report_or_json(tmp_path, monkeypatch, capsys):
    """The report names each field, the seams and the row counts; --json gives one document."""
    from spacr import ops_run_infra

    monkeypatch.setattr(ops_run_infra, "refill_fields", lambda *a, **k: _refill_result())
    assert ops_main(["refill-fields", str(tmp_path), "--well", "A1"]) == 0
    out = capsys.readouterr().out
    assert "well A1: refilled (code differs from the run's; allowed)" in out
    assert "run record reconstructed: settings from s.json, code stamp from abc" in out
    assert "rows to add unknown until measured, to replace 4; complete" in out
    assert "raw files absent ['f.tif'] or damaged ['g.tif']" in out
    assert "seams to own again: 1-2" in out and "cell: 3 added, 4 replaced, 0 removed" in out
    assert ops_main(["refill-fields", str(tmp_path), "--well", "A1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_ops_refill_fields_failure_is_reported(tmp_path, monkeypatch, capsys):
    """An error from the refill is a sentence, or an error document with --json."""
    from spacr import ops_run_infra

    def refuse(*args, **kwargs):
        """Stand in for a run folder with no record."""
        raise FileNotFoundError("no ops_run_record.json")

    monkeypatch.setattr(ops_run_infra, "refill_fields", refuse)
    assert ops_main(["refill-fields", str(tmp_path), "--well", "A1"]) == 1
    assert "ops refill-fields FAILED" in capsys.readouterr().err
    assert ops_main(["refill-fields", str(tmp_path), "--well", "A1", "--json"]) == 1
    assert "FileNotFoundError" in json.loads(capsys.readouterr().out)["error"]


def test_a_dry_run_refill_says_nothing_was_written():
    """The dry-run heading is distinct from the written one."""
    lines = cli_store._refill_lines(_refill_result(dry_run=True, code_mismatch=False,
                                                   record={"reconstructed": False},
                                                   inspect={"phenotype": [], "sbs": [], "seams": []},
                                                   rows=None))
    assert lines == ["well A1: dry run, nothing written"]
