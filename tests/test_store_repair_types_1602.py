"""1.6.0.2: ``spacr store repair-types`` brings a store written before to the writer's integer types.

A store written before 1.6.0.2 holds ``cytoplasm_euler_number`` as float16
(FLOAT once sealed) wherever a cell had no cytoplasm, and outside the key
table when the first part held a NaN (the PERISCOPE plates). The repair
casts it exactly to the type the current writer gives
(:mod:`tests.test_store_integer_measurements_1602`), refuses a value that
is not whole, writes nothing on a dry run and seals a sealed store again.
"""
import os

import duckdb
import pandas as pd
import pytest

from spacr import store, store_seal
from spacr.cli_store import main
from tests.test_store_integer_measurements_1602 import (
    CASES, _described, _hashes, _old_writer, _part_types, _read, _write)


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("sealed", [False, True])
def test_repair_gives_what_the_current_writer_gives(tmp_path, monkeypatch,
                                                    case, sealed):
    current = _write(tmp_path / "current", CASES[case])
    with monkeypatch.context() as patch:
        _old_writer(patch)
        old = _write(tmp_path / "old", CASES[case])
    if sealed:
        store_seal.seal(old)
        store_seal.seal(current)
    result = store.repair_integer_types(old, apply=True)
    changed = case != "no_null"
    assert result["applied"] is changed and not result["refused"]
    assert store_seal.is_sealed(old) is sealed
    assert result["sealed_again"] == (
        ["cytoplasm", "cytoplasm__keys"] if sealed and changed else [])
    for table in ("cytoplasm", "cytoplasm__keys"):
        assert _described(old, table) == _described(current, table)
        pd.testing.assert_frame_equal(_read(old, table), _read(current, table))
    if not sealed:
        for table in ("cytoplasm", "cytoplasm__keys"):
            assert _part_types(old, table) == _part_types(current, table)
    again = store.repair_integer_types(old)
    assert not again["changes"] and len(again["unchanged"]) == 1
    if changed:
        conn = duckdb.connect(os.path.join(old, store.CATALOG), read_only=True)
        try:
            runs = conn.execute(
                "SELECT run_id, settings FROM spacr_runs WHERE run_id LIKE "
                "'repair-integer-types-%'").fetchall()
            stored = conn.execute(
                "SELECT stored_type FROM spacr_columns WHERE table_name = "
                "'cytoplasm' AND column_name = 'cytoplasm_euler_number'"
            ).fetchall()
        finally:
            conn.close()
        assert len(runs) == 1 and "cytoplasm_euler_number" in runs[0][1]
        assert stored in ([], [("int8",)])


def test_repair_refuses_a_value_that_is_not_whole_and_changes_nothing(
        tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        _old_writer(patch)
        old = _write(tmp_path / "old", CASES["null_in_second_well"],
                     fractional_well=1)
    store_seal.seal(old)
    before = _hashes(old)
    result = store.repair_integer_types(old, apply=True)
    assert not result["applied"] and not result["changes"]
    assert result["refused"][0]["why"] == "1 value(s) not whole"
    assert _hashes(old) == before
    assert main(["repair-types", old]) == 1


@pytest.mark.parametrize("sealed", [False, True])
def test_the_dry_run_lists_the_change_and_writes_nothing(
        tmp_path, monkeypatch, capsys, sealed):
    with monkeypatch.context() as patch:
        _old_writer(patch)
        old = _write(tmp_path / "old", CASES["null_in_second_well"])
    if sealed:
        store_seal.seal(old)
    before = _hashes(old)
    assert main(["repair-types", old, "--dry-run"]) == 0
    out = capsys.readouterr().out
    # DuckDB reads a float16 part as FLOAT, so both report float32.
    assert ("CHANGE cytoplasm.cytoplasm_euler_number: float32 -> int8, "
            "key table float32 -> int8") in out
    assert "24 rows, 1 null, 2 well(s), values -1.0..2.0" in out
    assert "would change (dry run; nothing written)" in out
    assert _hashes(old) == before
    assert store_seal.is_sealed(old) is sealed


def test_the_command_applies_and_reports_the_run(tmp_path, monkeypatch, capsys):
    with monkeypatch.context() as patch:
        _old_writer(patch)
        old = _write(tmp_path / "old", CASES["null_in_only_well"])
    store_seal.seal(old)
    assert main(["repair-types", old]) == 0
    out = capsys.readouterr().out
    assert "key table absent -> int8" in out
    assert "changed (recorded as run repair-integer-types-" in out
    assert "sealed again: cytoplasm, cytoplasm__keys" in out
    assert main(["repair-types", old, "--json"]) == 0
    assert '"applied": false' in capsys.readouterr().out
    assert main(["repair-types", str(tmp_path / "none")]) == 1


def test_a_failed_repair_puts_the_parts_back_and_seals_again(
        tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        _old_writer(patch)
        old = _write(tmp_path / "old", CASES["null_in_second_well"])
    store_seal.seal(old)
    before = _read(old)

    def broken(*_args, **_kwargs):
        raise RuntimeError("disk gone")

    monkeypatch.setattr(store, "_rebuilt_keys", broken)
    with pytest.raises(RuntimeError, match="disk gone"):
        store.repair_integer_types(old, apply=True)
    assert store_seal.is_sealed(old)
    pd.testing.assert_frame_equal(_read(old), before)
    assert _described(old, "cytoplasm")["cytoplasm_euler_number"] == "FLOAT"
