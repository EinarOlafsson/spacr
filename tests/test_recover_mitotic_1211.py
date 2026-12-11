"""Item 1211 recovery: ``spacr store recover-mitotic`` puts back the calls a rebuild nulled.

A toy plate is written with real mitotic calls and copied as the pre-refill
backup; a rebuild then changes some cells, adds others (cells the backup
lacks) and nulls ``mitotic``. The recovery restores the stored call of every
unchanged cell, computes the others against the backup well's scale, writes
nothing on a dry run, fills only the null rows on apply, records its rule,
and refuses a second rule on the same plate unless asked.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")

from spacr import ops_engine, store                                  # noqa: E402
from spacr.cli_store import main                                    # noqa: E402
from tests.test_mitotic_in_store_1136 import _keys                  # noqa: E402
from tests.test_ops_phtables_store import (                         # noqa: E402,F401
    PLATE, _build, _tables, shipped_dtype_map)

DNA_Z = 0.5
TABLES = ("cell", "nucleus", "cytoplasm")


def _hashes(folder):
    out = {}
    for here, _dirs, files in os.walk(folder):
        for name in files:
            if name.endswith((".lock", ".wal")):
                continue
            path = os.path.join(here, name)
            with open(path, "rb") as handle:
                out[os.path.relpath(path, folder)] = hashlib.sha256(
                    handle.read()).hexdigest()
    return out


@pytest.fixture
def damaged(tmp_path, monkeypatch):
    """``(live, backup, calls, changed, added)``: a nulled well and its backup."""
    run, cells = _build(tmp_path)
    _tables(run, ops_mitotic_dna_z=DNA_Z)
    live = str(run / "measurements")
    first = _keys(live, "nucleus").set_index("object_key")["mitotic"]
    assert first.notna().all() and 0 < first.sum() < len(first)
    backup = str(tmp_path / "backup")
    shutil.copytree(live, backup)
    # The backup lacks four cells: the refill "added" them.
    part = next(os.path.join(here, n) for here, _d, names in os.walk(
        os.path.join(backup, "tables", "nucleus")) for n in names
        if n.endswith(".parquet"))
    held = pq.read_table(part)
    added = held.column("object_key").to_pylist()[:4]
    # The rebuild changed the nuclear area of three cells: the backup holds
    # them with another area than the live well.
    frame = held.slice(4).to_pandas()
    frame.loc[[10, 11, 12], "nucleus_area"] += 50.0
    pq.write_table(pa.Table.from_pandas(frame, schema=held.schema,
                                        preserve_index=False), part)
    # An older-stamp rebuild nulls mitotic (the guards are bypassed to make it).
    monkeypatch.setattr(ops_engine, "_ph_prior_values", lambda *a, **k: {})
    with monkeypatch.context() as patch:
        patch.setattr(ops_engine, "_ph_well_mitotic", lambda *a, **k: (
            np.full(len(a[7]), np.nan), {"called": False, "reason": "pre-1136"}))
        patch.setattr(store, "NULLABLE_COLUMNS", ("timeID", "mitotic"))
        with pytest.warns(UserWarning):
            _tables(run, ops_mitotic_dna_z=DNA_Z)
    assert _keys(live, "nucleus")["mitotic"].isna().all()
    return live, backup, first, added


def test_the_dry_run_counts_and_writes_nothing(damaged):
    live, backup, first, added = damaged
    before = _hashes(live)
    report = ops_engine.recover_mitotic(live, backup, wells=["A1"])
    assert _hashes(live) == before
    entry = report["wells"]["A1"]
    assert entry["added"] == len(added)
    assert entry["changed"] == 3 and entry["mismatched"] == 3
    assert "nucleus_area" in entry["mismatch_columns"]
    assert entry["restored"] == entry["live_rows"] - len(added) - 3
    assert entry["computed"] == len(added) + 3
    assert entry["scale_check"]["disagree"] == 0
    fills = {p["table"]: p for p in report["fill"]["parts"]
             if p["well"] == "A1"}
    for table in TABLES:
        assert fills[table]["filled"] == fills[table]["null_before"]
        assert fills[table]["null_after"] == 0
    assert not report["applied"]
    assert "dry run" in ops_engine.recover_mitotic_lines(report)[-1]


def test_apply_restores_unchanged_calls_and_records_the_rule(damaged):
    live, backup, first, added = damaged
    report = ops_engine.recover_mitotic(live, backup, wells=["A1"],
                                              apply=True)
    assert report["applied"]
    for table in TABLES:
        now = _keys(live, table).set_index("object_key")["mitotic"]
        assert now.notna().all(), table
    now = _keys(live, "nucleus").set_index("object_key")["mitotic"]
    unchanged = [k for k in first.index if k not in set(added)]
    restored = now.loc[unchanged].astype(int)
    agree = (restored == first.loc[unchanged].astype(int)).sum()
    assert agree >= len(unchanged) - 3
    conn = store._connect(os.path.join(live, store.CATALOG), read_only=True)
    try:
        rows = conn.execute("SELECT well, method, rule, code_sha, record "
                            "FROM spacr_backfills").fetchall()
    finally:
        conn.close()
    assert len(rows) == 1 and rows[0][0] == "A1" and rows[0][1] == "restore"
    assert json.loads(rows[0][2])["dna_z"] == DNA_Z
    assert json.loads(rows[0][4])["restored"] == report["wells"]["A1"]["restored"]


def test_a_second_rule_on_the_plate_is_refused(damaged):
    live, backup, _first, _added = damaged
    ops_engine.recover_mitotic(live, backup, wells=["A1"], apply=True)
    settings = json.loads(json.dumps({"plate": PLATE,
                                      "ops_ph_channels": "DAPI,GFP",
                                      "ops_mitotic_dna_z": 2.0}))
    report = ops_engine.recover_mitotic(
        live, backup, wells=["A1"], settings=settings)
    assert "mix rules" in report["refused"]
    with pytest.raises(ops_engine.MitoticRecoveryError, match="mix rules"):
        ops_engine.recover_mitotic(live, backup, wells=["A1"],
                                         settings=settings, apply=True)


def test_recompute_calls_every_cell_against_the_live_well(damaged):
    live, _backup, _first, _added = damaged
    report = ops_engine.recover_mitotic(live, wells=["A1"],
                                              mode="recompute")
    entry = report["wells"]["A1"]
    assert entry["computed"] == entry["live_rows"] and entry["restored"] == 0
    assert entry["reference"].startswith("live")


def test_restore_without_a_backup_is_refused(damaged):
    live, _backup, _first, _added = damaged
    with pytest.raises(ops_engine.MitoticRecoveryError, match="backup"):
        ops_engine.recover_mitotic(live, wells=["A1"])


def test_the_cli_dry_run(damaged, capsys):
    live, backup, _first, _added = damaged
    before = _hashes(live)
    code = main(["recover-mitotic", live, "--backup", backup,
                 "--wells", "A1", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["applied"] is False and payload["wells"]["A1"]["restored"]
    assert _hashes(live) == before
