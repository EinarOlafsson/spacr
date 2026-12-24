"""Items 1231 and 1232: per-plate files keep every well; a cropped plate is not refused for objects it makes.

A plate run one well at a time wrote its ``ops_<phase>_<plate>.json`` again
for each well, so the file kept the last well only (Funk plate A, ``ph_crops``:
B3 only, with its ``resumed`` flag). The stress-test table had the same fault.
Both now merge per well under a lock. On ``ops_layout`` ``'cpg_cropped'`` there
is no ``objects`` phase and ``prefix_decode`` writes the ``sbs_nuclei`` rows,
so ``_check_objects_weights`` must not refuse them as stored masks.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("tifffile")

from spacr import ops_engine
from spacr.ops_store import write_table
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


def _objects_without_provenance(root):
    write_table(str(root / "measurements.db"), "ops_objects", pd.DataFrame(
        {"plate": PLATE, "well": "A1", "object_id": [1, 2], "centroid_x": [1.0, 2.0],
         "centroid_y": [1.0, 2.0], "area": [10, 11]}))
    (root / "A1").mkdir(exist_ok=True)
    (root / "A1" / "ops_report.json").write_text(json.dumps({"well": "A1"}))


CROPPED = {**SETTINGS, "ops_layout": "cpg_cropped"}
PHASES = ["phenotype", "prefix_decode", "ph_merged"]


def _check(root, settings, phases):
    return ops_engine._check_objects_weights(
        settings, str(root / "measurements.db"), PLATE, str(root), "A1", phases)


def test_prefix_decode_makes_the_sbs_nuclei_on_a_cropped_plate_and_it_is_recorded(tmp_path):
    _objects_without_provenance(tmp_path)
    waived = _check(tmp_path, CROPPED, PHASES)
    assert waived == {"sbs_nuclei": {"reason": "made_by_prefix_decode", "objects": 2,
                                     "checked_instead": ["ph_nuclei", "ph_cells"]}}


def test_the_waiver_is_only_for_the_cropped_layout(tmp_path):
    _objects_without_provenance(tmp_path)
    with pytest.raises(ValueError, match="sbs_nuclei masks"):
        _check(tmp_path, SETTINGS, PHASES)
    with pytest.raises(ValueError, match="sbs_nuclei masks"):
        _check(tmp_path, CROPPED, ["phenotype", "ph_merged"])


def test_a_cropped_decode_still_checks_the_phenotype_masks(tmp_path, monkeypatch):
    _objects_without_provenance(tmp_path)
    monkeypatch.setattr(ops_engine, "_stored_masks_exist",
                        lambda db, plate, destination, well, role, settings: role != "sbs_nuclei")
    monkeypatch.setattr(ops_engine, "_ph_mask_paths", lambda *a, **k: {0: "x", 1: "y"})
    with pytest.raises(ValueError, match="ph_nuclei masks"):
        _check(tmp_path, CROPPED, PHASES)
    waived = _check(tmp_path, {**CROPPED, "ops_reuse_unprovenanced_objects": True}, PHASES)
    assert waived["ph_nuclei"] == {"reason": "ops_reuse_unprovenanced_objects", "fields": 2}
    assert waived["ph_cells"]["fields"] == 2


def test_reusing_unprovenanced_objects_is_recorded_with_their_count(tmp_path):
    _objects_without_provenance(tmp_path)
    waived = _check(tmp_path, {**SETTINGS, "ops_reuse_unprovenanced_objects": True},
                    ["phenotype", "ph_merged"])
    assert waived == {"sbs_nuclei": {"reason": "ops_reuse_unprovenanced_objects",
                                     "objects": 2}}


def test_the_waiver_reaches_the_well_report_and_leaves_it_when_no_longer_made(
        tmp_path, monkeypatch):
    tiles = _prepare(tmp_path)
    waiver = {"sbs_nuclei": {"reason": "made_by_prefix_decode", "objects": 3,
                             "checked_instead": ["ph_nuclei", "ph_cells"]}}
    run = {**SETTINGS, "dst_root": str(tmp_path), "plate": PLATE, "phenotype_source": str(tiles)}
    monkeypatch.setattr(ops_engine, "_ph_masks", lambda *a, **k: {})
    monkeypatch.setattr(ops_engine, "_check_objects_weights", lambda *a: waiver)
    ops_engine.run_ops(run, wells=list(WELLS), phases=["ph_masks"])
    report = json.loads((Path(ops_engine._well_dir(str(tmp_path), "A1")) / "ops_report.json").read_text())
    assert report["mask_provenance_waived"] == waiver
    monkeypatch.setattr(ops_engine, "_check_objects_weights", lambda *a: {})
    ops_engine.run_ops(run, wells=list(WELLS), phases=["ph_masks"])
    assert "mask_provenance_waived" not in json.loads(
        (Path(ops_engine._well_dir(str(tmp_path), "A1")) / "ops_report.json").read_text())
