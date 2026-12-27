"""Item 1242: the false-call model of the decode QC per well, and for the plate only when whole.

A plate run one well at a time used to leave the model of its last well under
plate-level names, in a cell table without a well column. These tests decode
nothing: they store field caches as a decode with ``ops_decode_qc`` on does
and run the QC over them.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pyarrow")
pytest.importorskip("shap")

from spacr import ops_decode, ops_engine, ops_sbs
from spacr.ops_store import read_table, write_table
from tests.test_ops_decode_qc_876_877 import _qc_field

WELLS = ("A1", "A2", "A3")
SITES = 4
SETTINGS = {"ops_decode_qc": True, "ops_decode_qc_model": "hist_gbm",
            "ops_decode_qc_max_calls": 50}


def _plate_fields():
    """Four fields per well, the same in every test."""
    rng = np.random.default_rng(11)
    out = {}
    for well in WELLS:
        for site in range(SITES):
            guides, decoys, z = _qc_field(rng)
            out[(well, site)] = z
    return guides, decoys, out


GUIDES, DECOYS, FIELDS = _plate_fields()


@pytest.fixture(autouse=True)
def _decoys(monkeypatch):
    monkeypatch.setattr(ops_sbs, "decoy_library", lambda library, k=4, seed=1: DECOYS)


def _decode(run, well, drop=()):
    """What a decode of ``well`` with ``ops_decode_qc`` on leaves: its field caches and calls."""
    for site in range(SITES):
        z = {k: v for k, v in FIELDS[(well, site)].items() if k not in drop}
        ops_decode.save_field_cache(str(run / well / "decode_cache"), site, z)
    db = str(run / "measurements.db")
    rows = pd.DataFrame({"plate": "P", "well": well, "site": list(range(SITES)),
                         "object_id": list(range(1, SITES + 1)), "barcode": GUIDES[0]})
    try:
        earlier = read_table(db, "ops_barcodes")
    except Exception:
        earlier = None
    if earlier is not None and len(earlier):
        rows = pd.concat([earlier[earlier["well"] != well], rows], ignore_index=True)
    write_table(db, "ops_barcodes", rows)
    return db


def _qc(run, wells, plate_wells=WELLS):
    token = ops_decode._PLATE_WELLS.set(plate_wells)
    try:
        return ops_decode.run_decode_qc(str(run / "measurements.db"), "P", list(wells),
                                        SETTINGS, GUIDES)["false_call_model"]
    finally:
        ops_decode._PLATE_WELLS.reset(token)


def _digest(folder):
    """sha256 of every file under ``folder``, by relative path, without lock files."""
    out = {}
    for root, _, names in os.walk(folder):
        for name in (n for n in names if not n.endswith(".lock")):
            path = os.path.join(root, name)
            with open(path, "rb") as handle:
                out[os.path.relpath(path, folder)] = hashlib.sha256(handle.read()).hexdigest()
    return out


def _qc_root(run):
    return run / "results" / "ops_decode_qc"


def _plate_dir(run):
    return _qc_root(run) / "false_call" / "P" / "plate"


def _tiles(folder):
    """A sequencing folder naming the plate's wells; the QC reads no pixel of it."""
    folder.mkdir(parents=True, exist_ok=True)
    for well in WELLS:
        for site in range(SITES):
            (folder / f"10X_c1_{well}_DAPI-CY3-A594-CY5-CY7_Site-{site}.tif").touch()
    return str(folder)


def _run_qc(run, tiles, wells):
    """A QC-only run of ``wells``, as :func:`spacr.ops_engine.run_ops` gets it."""
    settings = {"dst_root": str(run), "plate": "P", "genotype_source": tiles,
                "ops_genotype_confidence": False, **SETTINGS}
    return ops_engine.run_ops(settings, phases=["decode_qc"], wells=list(wells),
                              library=GUIDES)["decode_qc"]["false_call_model"]


def _plate_files(report):
    """sha256 of the plate-level false-call files the report points at."""
    out = {}
    for name in ("model_metrics.csv", "shap_mean_abs.csv", "permutation_importance.csv",
                 "model.json", "false_call_cells.parquet"):
        with open(report["paths"][name], "rb") as handle:
            out[name] = hashlib.sha256(handle.read()).hexdigest()
    return out


def test_one_well_at_a_time_in_any_order_ends_with_the_plate_model_of_all_wells(tmp_path):
    tiles = _tiles(tmp_path / "tiles")
    whole = tmp_path / "whole"
    for well in WELLS:
        _decode(whole, well)
    report = _run_qc(whole, tiles, WELLS)
    expected = _plate_files(report)
    wells_expected = {w: _digest(_qc_root(whole) / "false_call" / "P" / "wells" / w)
                      for w in WELLS}
    for order in (("A1", "A2", "A3"), ("A3", "A1", "A2")):
        run = tmp_path / "".join(order)
        steps = []
        for well in order:
            _decode(run, well)
            steps.append(_run_qc(run, tiles, [well]))
        assert _plate_files(steps[-1]) == expected, order
        assert steps[-1]["plate_wells"] == list(WELLS)
        assert steps[-1]["plate_wells_source"] == "genotype_source"
        assert steps[-1]["paths"]["model.json"] == str(_plate_dir(run) / "model.json")
        for step, done in enumerate(steps[:-1]):
            assert done["plate"] is None and "paths" not in done
            assert sorted(done["plate_wells_missing"]) == sorted(order[step + 1:])
        for well in WELLS:
            assert _digest(_qc_root(run) / "false_call" / "P" / "wells" / well) \
                == wells_expected[well]
    assert _digest(_plate_dir(whole)).keys() == {
        "false_call_cells.parquet", "model.json", "model_metrics.csv",
        "shap_mean_abs.csv", "permutation_importance.csv", "fitted_on.json"}
    with open(_plate_dir(whole) / "fitted_on.json", encoding="utf-8") as handle:
        assert json.load(handle) == {"plate": "P", "wells": list(WELLS),
                                     "fields": len(WELLS) * SITES,
                                     "cells": report["plate"]["fitted_on"]["cells"]}


def test_the_cell_tables_name_plate_well_and_site(tmp_path):
    for well in WELLS:
        _decode(tmp_path, well)
    report = _qc(tmp_path, WELLS)
    plate = pd.read_parquet(report["plate"]["paths"]["false_call_cells.parquet"])
    assert list(plate.columns[:3]) == ["plate", "well", "site"]
    assert set(plate["well"]) == set(WELLS)
    assert (plate["plate"] == "P").all()
    for well in WELLS:
        cells = pd.read_parquet(report["wells"][well]["paths"]["false_call_cells.parquet"])
        assert set(cells["well"]) == {well}
        assert set(cells["site"]) <= set(range(SITES))
        assert report["wells"][well]["fitted_on"]["wells"] == [well]


def test_a_plate_model_of_other_wells_and_the_old_fixed_names_are_set_aside(tmp_path):
    _decode(tmp_path, "A1")
    _qc(tmp_path, ["A1"], plate_wells=("A1",))
    assert (_plate_dir(tmp_path) / "fitted_on.json").is_file()
    flat = _qc_root(tmp_path) / "model.json"
    flat.write_text("{}", encoding="utf-8")
    report = _qc(tmp_path, ["A1"], plate_wells=("A1", "A2"))
    assert report["plate"] is None and "paths" not in report
    assert sorted(report["plate_wells_missing"]) == ["A2"]
    assert "no decode_cache" in report["plate_wells_missing"]["A2"]
    assert not _plate_dir(tmp_path).exists() and not flat.exists()
    names = sorted(os.path.basename(p) for p in report["superseded"])
    assert len(names) == 2
    assert any(n.startswith("model.json.superseded-") for n in names)
    assert any(n.startswith("plate.superseded-") for n in names)


def test_a_missing_or_stale_cache_is_refused_by_well(tmp_path):
    _decode(tmp_path, "A1")
    _decode(tmp_path, "A2", drop=("f_raw",))
    with pytest.raises(ValueError, match=r"well A2: .*ops_decode_qc off") as caught:
        _qc(tmp_path, ["A1", "A2"])
    assert "well A1" not in str(caught.value)
    db = str(tmp_path / "measurements.db")
    rows = read_table(db, "ops_barcodes")
    rows = pd.concat([rows, pd.DataFrame({"plate": ["P"], "well": ["A1"], "site": [9],
                                          "object_id": [99], "barcode": [GUIDES[0]]})],
                     ignore_index=True)
    write_table(db, "ops_barcodes", rows)
    with pytest.raises(ValueError, match=r"well A1: .*lacks decoded sites \[9\]"):
        _qc(tmp_path, ["A1"])
    with pytest.raises(ValueError, match=r"well A3: no decode_cache"):
        _qc(tmp_path, ["A3"])
    assert not (_qc_root(tmp_path) / "false_call").exists()


def test_a_qc_only_run_of_a_finished_plate_leaves_calls_and_cells_untouched(tmp_path):
    for well in WELLS:
        db = _decode(tmp_path, well)
    write_table(db, "ops_merge", pd.DataFrame({
        "plate": "P", "well": np.repeat(WELLS, 2), "object_id": [1, 2] * len(WELLS),
        "area": np.arange(2 * len(WELLS), dtype=np.float32)}))
    store = tmp_path / "measurements"
    before = _digest(store)
    tables = {t: read_table(db, t) for t in ("ops_barcodes", "ops_merge")}
    out = ops_engine.run_ops({"dst_root": str(tmp_path), "plate": "P",
                              "ops_genotype_confidence": False, **SETTINGS},
                             phases=["decode_qc"], library=GUIDES)
    report = out["decode_qc"]["false_call_model"]
    assert report["plate_wells"] == list(WELLS)
    assert report["plate_wells_source"] == "ops_barcodes"
    assert sorted(report["wells"]) == list(WELLS)
    assert (_plate_dir(tmp_path) / "model.json").is_file()
    assert _digest(store) == before
    for table, frame in tables.items():
        pd.testing.assert_frame_equal(read_table(db, table), frame)


def test_the_run_names_the_plate_wells_from_the_tiles():
    assert ops_engine._decode_qc_plate_wells({"b2": {}, "A1": {}}, None, "", "") == ["A1", "B2"]
    assert ops_engine._decode_qc_plate_wells(None, None, "", "") is None
