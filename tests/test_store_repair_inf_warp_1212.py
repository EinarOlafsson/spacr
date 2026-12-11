"""Item 1212 lane 1: repair-inf leaves a warped well to a commit that warps.

A well whose ``ops_phenotype_registration`` rows hold a linear part other
than the identity is listed in the job (``warped_wells``); a measuring
commit without ``ops_engine._ph_apply_transform`` leaves its fields with the
reason, and a commit with it measures them.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from spacr import store_inf_repair
from spacr.ops_store import read_table, write_table
from tests.test_ops_phenotype_warp_1212 import (NEW, PLATE, ROTATION, TABLE, _contract_row,
                                                _placed, registration_table)


def _engine_double(seen, warp):
    import types

    double = types.ModuleType("spacr.ops_engine")
    double._ph_channels = lambda settings: ("DAPI", "AF750")

    def _ph_measure_table(task):
        seen.append(dict(task))
        return pd.DataFrame({"label": [1, 2], "x": [1.0, 2.0]}), [], (8, 8)

    double._ph_measure_table = _ph_measure_table
    if warp:
        double._ph_apply_transform = lambda plane, transform, coverage=False: plane
    return double


@pytest.mark.parametrize("warp", [False, True])
def test_repair_inf_refuses_a_warped_well_on_an_engine_without_the_warp(
        tmp_path, monkeypatch, warp):
    import spacr

    seen = []
    monkeypatch.setattr(spacr, "ops_engine", _engine_double(seen, warp))
    run = tmp_path / "run"
    masks = run / "A1" / "phenotype_masks"
    masks.mkdir(parents=True)
    np.savez(masks / "site-3.npz", cells=np.zeros((8, 8), np.uint32))
    out = tmp_path / "out"
    job = tmp_path / "job.json"
    job.write_text(json.dumps({
        "run_folder": str(run), "out": str(out), "db": str(run / "measurements.db"),
        "plate_store": str(run / "fov.ome.zarr"), "settings": {},
        "warped_wells": ["P/A1"],
        "fields": [{"plate": "P", "well": "A1", "site": 3, "rescued": False, "labels": [2]}]}))
    store_inf_repair.remeasure_fields(str(job))
    left = out / "P" / "A1" / "site-3.parquet.left.json"
    if warp:
        assert len(seen) == 1 and not left.exists()
    else:
        assert seen == []
        why = json.loads(left.read_text())["why"]
        assert "_ph_apply_transform" in why and "identity" in why


def test_repair_inf_names_the_wells_whose_transforms_are_not_translations(
        tmp_path, registration_table):
    db = str(tmp_path / "measurements.db")
    _placed(db)
    rows = [_contract_row(0, "A594-AF750", 1.0, 2.0, ROTATION),
            _contract_row(0, "A594-AF750", 1.0, 2.0, well="B1")]
    frame = pd.DataFrame([{**r, "site": 0} for r in rows])
    write_table(db, TABLE, frame)
    placed = read_table(db, "ops_phenotype")
    write_table(db, "ops_phenotype", pd.concat([placed, placed.assign(well="B1")]))
    wells = {(PLATE, "A1"), (PLATE, "B1")}
    assert store_inf_repair._warped_wells(db, NEW, wells) == [f"{PLATE}/A1"]
    assert store_inf_repair._warped_wells(db, dict(NEW, ops_ph_register_files="none"),
                                          wells) == []
    assert store_inf_repair._warped_wells(str(tmp_path / "absent.db"), NEW, wells) == []
