"""Item 1231: per-plate files written once per well keep every well.

A plate run one well at a time wrote its ``ops_<phase>_<plate>.json`` again
for each well, so the file kept the last well only (Funk plate A, ``ph_crops``:
B3 only, with its ``resumed`` flag). The stress-test table had the same fault.
Both now merge per well under a lock.
"""
from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("tifffile")

from spacr import ops_engine
from tests.test_plate_phase_keeps_well_provenance_1228 import PLATE, SETTINGS, WELLS, _prepare

RECORDS = {
    "ph_crops": ("_ph_crops", "wells", lambda w, i: {"crops": 10 + i, "resumed": i == 0}),
    "ph_tables": ("_ph_tables", "wells", lambda w, i: {"cells": 5 + i, "mitotic": {}}),
    "report": ("_ph_report", "read_stage", lambda w, i: {"nuclei": 7 + i, "with_read": i}),
}


@pytest.mark.parametrize("phase", sorted(RECORDS))
def test_a_plate_run_one_well_at_a_time_keeps_the_earlier_wells(tmp_path, monkeypatch, phase):
    name, key, entry = RECORDS[phase]
    tiles = _prepare(tmp_path)

    def made(db, plate, wells, *args, **kwargs):
        return {key: {w: entry(w, WELLS.index(w)) for w in wells}, "seconds": 1.0}

    monkeypatch.setattr(ops_engine, name, made)
    for well in WELLS:
        ops_engine.run_ops({**SETTINGS, "ops_ph_register_files": "none",
                            "dst_root": str(tmp_path), "plate": PLATE,
                            "phenotype_source": str(tiles)}, wells=[well], phases=[phase])
    with open(ops_engine._run_file(str(tmp_path), f"ops_{phase}_{PLATE}.json")) as handle:
        written = json.load(handle)
    assert set(written[key]) == set(WELLS)
    assert written[key][WELLS[0]] == entry(WELLS[0], 0)
    assert written[key][WELLS[1]] == entry(WELLS[1], 1)


def test_a_well_run_again_replaces_only_its_own_entry(tmp_path):
    path = str(tmp_path / "ops_ph_crops_P1.json")
    ops_engine._write_plate_report(path, {"wells": {"A1": {"crops": 1}, "A2": {"crops": 2}}})
    ops_engine._write_plate_report(path, {"wells": {"A2": {"crops": 9, "resumed": True}}})
    assert json.load(open(path))["wells"] == {"A1": {"crops": 1},
                                              "A2": {"crops": 9, "resumed": True}}


def _stress(plate, well, wall):
    from spacr.ops_run_infra import STRESS_COLUMNS

    return {**dict.fromkeys(STRESS_COLUMNS), "level": "well", "plate": plate, "well": well,
            "wall_s": wall}


def test_the_stress_table_keeps_the_wells_of_earlier_runs(tmp_path):
    from spacr.ops_run_infra import write_stress_report
    from spacr.tabular import read_table

    plate_row = {"level": "plate", "plate": "P1", "well": None, "nas_plate_bytes": 5}
    path = write_stress_report(str(tmp_path), [_stress("P1", "A1", 1.0), plate_row])
    write_stress_report(str(tmp_path), [_stress("P1", "A2", 2.0), plate_row])
    write_stress_report(str(tmp_path), [_stress("P1", "A1", 3.0), plate_row])
    table = read_table(path, canonicalise=False, report=None)
    wells = table[table["level"] == "well"].set_index("well")["wall_s"].to_dict()
    assert wells == {"A1": 3.0, "A2": 2.0}
    assert int((table["level"] == "plate").sum()) == 1
    lines = [json.loads(t) for t in open(os.path.join(os.path.dirname(path),
                                                       "stress_rows.jsonl"))]
    assert sorted(r["well"] for r in lines if r["level"] == "well") == ["A1", "A2"]
