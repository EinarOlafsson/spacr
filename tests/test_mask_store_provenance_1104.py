"""Item 1104: every mask store records the provenance of every role it holds."""
from __future__ import annotations

import hashlib
import multiprocessing
import os

import pytest

pytest.importorskip("zarr")

from spacr import ops_engine
from spacr.image_store import PlateWriter, _store_spacr_attrs
from tests.test_ops_provenance_975 import V2, weights  # noqa: F401  (fixture)

PLATE, WELL = "P1", "A1"
SETTINGS = {"ops_sbs_cell_method": "cellpose"}
MD5 = hashlib.md5(V2).hexdigest()


def _paths(tmp_path):
    return str(tmp_path / "measurements.db"), str(tmp_path)


def _write_roles(db, roles, settings, phases):
    """The sbs_masks writer of one lane, recording ``phases`` into the store."""
    ran = ops_engine._run_provenance(settings, phases)
    PlateWriter(ops_engine._objects_raw_folder(db), PLATE,
                attributes={"cellpose_models": ran})


def _sbs_store(db):
    return os.path.join(ops_engine._objects_raw_folder(db), f"{PLATE}.ome.zarr")


def _check(record, role):
    assert record["md5"] == MD5 and record["model"]
    assert record["settings_digest"] == ops_engine._mask_settings_digest(SETTINGS, role)


def test_sbs_cells_written_later_adds_its_own_entry(tmp_path, weights):
    db, dest = _paths(tmp_path)
    _write_roles(db, None, SETTINGS, ("objects",))
    assert set(_store_spacr_attrs(_sbs_store(db))["cellpose_models"]) == {"sbs_nuclei"}
    ops_engine._record_sbs_cells_provenance(SETTINGS, db, PLATE, "sbs_cells")
    models = _store_spacr_attrs(_sbs_store(db))["cellpose_models"]
    assert set(models) == {"sbs_nuclei", "sbs_cells"}
    _check(models["sbs_nuclei"], "sbs_nuclei")
    _check(models["sbs_cells"], "sbs_cells")
    assert models["sbs_cells"]["made_by"] == "sbs_cells"


def test_changed_role_replaces_entry_and_records_change(tmp_path, weights):
    db, dest = _paths(tmp_path)
    _write_roles(db, None, SETTINGS, ("objects",))
    _write_roles(db, None, {**SETTINGS, "ops_sbs_cellpose_diameter": 77}, ("objects",))
    attrs = _store_spacr_attrs(_sbs_store(db))
    assert attrs["cellpose_models"]["sbs_nuclei"]["settings_digest"] != \
        ops_engine._mask_settings_digest(SETTINGS, "sbs_nuclei")
    assert attrs["provenance_changes"][0]["role"] == "sbs_nuclei"


def test_stores_prove_every_role_without_ops_report(tmp_path, weights):
    db, dest = _paths(tmp_path)
    _write_roles(db, None, SETTINGS, ("objects",))
    ops_engine._record_sbs_cells_provenance(SETTINGS, db, PLATE, "sbs_cells")
    PlateWriter(os.path.join(dest, WELL, "phenotype_masks"), PLATE, attributes={
        "cellpose_models": ops_engine._run_provenance(SETTINGS, ("ph_segment",))})
    ph = _store_spacr_attrs(os.path.join(dest, WELL, "phenotype_masks",
                                         f"{PLATE}.ome.zarr"))["cellpose_models"]
    assert set(ph) == {"ph_nuclei", "ph_cells"}
    assert not os.path.exists(os.path.join(dest, WELL, "ops_report.json"))
    for role in ("sbs_nuclei", "sbs_cells", "ph_nuclei", "ph_cells"):
        record, source = ops_engine._recorded_mask_provenance(db, PLATE, dest, WELL, role)
        _check(record, role)
        assert source.endswith(".ome.zarr")


def _lane(db, phases, start):
    start.wait(30)
    PlateWriter(ops_engine._objects_raw_folder(db), PLATE, attributes={
        "cellpose_models": ops_engine._run_provenance(SETTINGS, phases)})


def test_two_processes_writing_different_roles_lose_nothing(tmp_path, weights):
    db, _dest = _paths(tmp_path)
    PlateWriter(ops_engine._objects_raw_folder(db), PLATE)
    ctx = multiprocessing.get_context("fork")
    start = ctx.Event()
    procs = [ctx.Process(target=_lane, args=(db, phases, start))
             for phases in (("objects",), ("sbs_cells",))]
    for proc in procs:
        proc.start()
    start.set()
    for proc in procs:
        proc.join(60)
        assert proc.exitcode == 0
    assert set(_store_spacr_attrs(_sbs_store(db))["cellpose_models"]) == {
        "sbs_nuclei", "sbs_cells"}
