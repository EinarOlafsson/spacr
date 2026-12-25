"""Item 1258: OPS result files that two processes write or remove at once."""
from __future__ import annotations

import multiprocessing
import os

import pandas as pd
import pytest

from spacr import ops_decode, ops_engine

ROUNDS = 12


def _stats(folder, well):
    pd.DataFrame({"well": [well] * 2, "nuclei": [10, 20], "assigned_real": [5, 9],
                  "assigned_decoy": [1, 0]}).to_csv(folder / f"field_stats_{well}.csv", index=False)


def test_a_stats_file_that_goes_away_is_left_out_and_named(tmp_path, monkeypatch):
    for well in ("A1", "A2"):
        _stats(tmp_path, well)
    options = dict(plate="P1", k=4, scale=1.0, reps=5)
    whole = ops_decode.plate_fdr_summary(str(tmp_path), **options)
    assert "field_stats_gone" not in whole and set(whole["per_well"]) == {"A1", "A2"}
    listed = os.listdir(tmp_path)
    os.remove(tmp_path / "field_stats_A2.csv")
    monkeypatch.setattr(ops_decode.os, "listdir", lambda _folder: listed)
    found = ops_decode.plate_fdr_summary(str(tmp_path), **options)
    assert found["field_stats_gone"] == ["field_stats_A2.csv"]
    assert set(found["per_well"]) == {"A1"} and found["assigned"] == 14
    os.remove(tmp_path / "field_stats_A1.csv")
    none = ops_decode.plate_fdr_summary(str(tmp_path), **options)
    assert none["wells"] == {} and len(none["field_stats_gone"]) == 2


def _record_runs(folder, lane, start):
    start.wait(60)
    for number in range(ROUNDS):
        ops_engine._write_run_record(folder, {"lane": lane, "number": number},
                                     ["ph_masks"], [f"{lane}{number}"], None)


def _record_wells(folder, lane, start):
    start.wait(60)
    for number in range(1, ROUNDS + 1):
        ops_engine._write_merge_report(folder, {"plate": "P1", "well": f"{lane}{number}",
                                                "strategy": "current"})


@pytest.mark.parametrize("target", [_record_runs, _record_wells])
def test_two_processes_lose_no_record_of_each_other(tmp_path, target):
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Barrier(2)
    lanes = [ctx.Process(target=target, args=(str(tmp_path), lane, start)) for lane in "AB"]
    for lane in lanes:
        lane.start()
    for lane in lanes:
        lane.join(100)
        assert lane.exitcode == 0
    if target is _record_runs:
        runs = ops_engine.read_run_record(str(tmp_path))["runs"]
        assert sorted(r["wells"][0] for r in runs) == sorted(
            f"{lane}{n}" for lane in "AB" for n in range(ROUNDS))
    else:
        found = pd.read_csv(ops_engine._merge_report_path(str(tmp_path)))
        assert sorted(found["well"]) == sorted(
            f"{lane}{n}" for lane in "AB" for n in range(1, ROUNDS + 1))
