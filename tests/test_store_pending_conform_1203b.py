"""Item 1203b: a ``--well`` widening that leaves other wells narrower is recorded and blocks ``check-store``.

RATCHET: ``repair-inf --well`` that widens a column while another well of
the table holds it narrower prints a warning naming the table, the column,
the widened wells and the still-narrow wells, and records a pending
conform in the catalog table ``spacr_pending_conform``; ``check-store``
exits non-zero while one exists; ``check-store --dtype-drift
--conform-others --apply`` clears it; a widening of every well records
none; a store without the table reads as having none.
"""
from __future__ import annotations

import os
import shutil

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")

from spacr import store
from spacr.cli_store import main as store_main

WELLS = ("A1", "B3")


def _wells_store(tmp_path):
    project = str(tmp_path / "s")
    for well in WELLS:
        store.write_table(project, "cell", pa.table({
            "object_key": pa.array([1, 2], pa.int64()),
            "field": pa.array([0, 0], pa.int32()),
            "object_label": pa.array([1, 2], pa.int64()),
            "x": pa.array(np.asarray([np.inf, 1.0], dtype="float32")),
            "y": pa.array(np.asarray([5.0, 6.0], dtype="float32"))}),
            plate="P", well=well, sort_by=())
    store.register(project)
    return project


def _part(project, well):
    return next(rel for rel, (table, _p, w) in store._part_index(project).items()
                if w == well and table == "cell")


def _widen(project, wells):
    rel = _part(project, "A1")
    return store.patch_values(project, {rel: {"x": ([0], [1e40])}},
                              widen={"cell": {"x": "float64"}},
                              wells=wells)


def _kinds(project):
    return {w: str(pq.read_schema(os.path.join(project, _part(project, w))
                                  ).field("x").type) for w in WELLS}


def test_a_well_widening_records_the_entry_and_warns(tmp_path, capsys):
    project = _wells_store(tmp_path)
    done = _widen(project, ["A1"])
    assert done["pending_conform"] == [{
        "table": "cell", "column": "x", "dtype": "float64",
        "wells": ["A1"], "narrow": ["B3"]}]
    assert store.pending_conform(project) == done["pending_conform"]
    from spacr.cli_store import _repair_inf_report
    import argparse

    result = {"inf_before": {}, "inf_after": {}, "code_sha": None,
              "notes": [], "widened": {}, "unreproduced": [], "still_inf": [],
              "refused": [], "diff": None, "dry_run": False, "cells": 0,
              "fields": 0, "patched": [],
              "pending_conform": done["pending_conform"]}
    _repair_inf_report(argparse.Namespace(json=False), result)
    out = capsys.readouterr().out
    assert "WARNING" in out and "cell.x" in out and "A1" in out and "B3" in out
    assert "--conform-others" in out


def test_check_store_fails_while_the_entry_exists(tmp_path, capsys):
    project = _wells_store(tmp_path)
    _widen(project, ["A1"])
    assert store.check_store_main([project, "--null-types"]) == 1
    err = capsys.readouterr().err
    assert "pending conform" in err and "cell.x" in err
    assert "--dtype-drift" in err and "--conform-others" in err


def test_conform_others_clears_it_and_check_store_passes(tmp_path, capsys):
    project = _wells_store(tmp_path)
    reference = str(tmp_path / "ref")
    shutil.copytree(project, reference)
    _widen(project, ["A1"])
    assert store.check_store_main([project, "--null-types"]) == 1
    code = store.check_store_main([
        project, "--dtype-drift", "--reference", reference,
        "--well", "A1", "--conform-others", "--apply"])
    assert code == 0, capsys.readouterr()
    assert store.pending_conform(project) == []
    assert len(set(_kinds(project).values())) == 1
    assert store.check_store_main([project, "--null-types"]) == 0


def test_a_widening_of_every_well_records_nothing(tmp_path):
    project = _wells_store(tmp_path)
    done = _widen(project, [])
    assert done["pending_conform"] == []
    assert set(_kinds(project).values()) == {"double"}
    assert store.pending_conform(project) == []
    assert store.check_store_main([project, "--null-types"]) == 0


def test_a_later_full_widening_clears_the_entry(tmp_path):
    project = _wells_store(tmp_path)
    _widen(project, ["A1"])
    assert store.pending_conform(project)
    store.patch_values(project, {}, widen={"cell": {"x": "float64"}})
    assert store.pending_conform(project) == []


def test_an_old_store_with_no_entries_reads_fine(tmp_path):
    project = _wells_store(tmp_path)
    assert store.pending_conform(project) == []
    conn = store._connect(os.path.join(project, store.CATALOG))
    tables = {r[0] for r in conn.execute(
        "SELECT table_name FROM information_schema.tables").fetchall()}
    conn.close()
    assert "spacr_pending_conform" not in tables
    assert store.check_store_main([project, "--null-types"]) == 0
