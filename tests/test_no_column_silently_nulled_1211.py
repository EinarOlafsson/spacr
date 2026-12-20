"""Item 1211: a write never replaces a column's values with nulls without an error.

Production failure (plate A, 2026-12-04/05): the whole-well rebuild of wells
A1 and A2 ran code older than item 1136 (84b6eb010b), whose ph_tables never
called ``mitotic`` and wrote it as an int8 column of nulls. The register put
those parts in place of the backfilled calls (75,321 and 96,665 mitotic
cells), and nothing failed. Separately, ``_ph_well_mitotic`` turned any
ValueError, KeyError or OSError of its inputs into all-NaN calls, which the
writer stores as an all-null ``mitotic``.

RATCHET:
- register refuses a part that holds a column all-null where the part it
  replaces held values (any column; ``timeID`` and named columns exempt),
  names table, well, column and counts, and leaves the old part registered;
- a share of nulls that grows without reaching all-null is reported;
- the mitotic call raises a clear error for a missing flat-field folder, a
  missing mask pass, a mask pass lacking the gains, duplicate mask pass
  cells and a missing cell-cycle table, and writes nothing;
- rebuilding a toy well gives the same non-null mitotic as the first run;
- a rebuild whose calls come back empty is refused where the well had calls.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")

from spacr import ops_engine, store                                # noqa: E402
from spacr.store import NulledColumnError                          # noqa: E402
from tests.test_mitotic_in_store_1136 import _keys, models         # noqa: E402,F401
from tests.test_ops_phtables_store import (                        # noqa: E402,F401
    PLATE, _build, _tables, shipped_dtype_map)

N = 8
CALLS = np.array([0, 1, 0, 0, 1, 0, 1, 0], np.int8)


def _rows(mitotic, time=None):
    data = {"object_key": pa.array(np.arange(1, N + 1), pa.int64()),
            "mitotic": mitotic,
            "area": pa.array(np.linspace(1, 2, N).astype("float32"))}
    if time is not None:
        data["timeID"] = time
    return pa.table(data)


def _well(project, table, well="A1", **register):
    store.write_table(project, "cell", table, plate="P", well=well,
                      sort_by=())
    return store.register(project, **register)


def _stored(project, well="A1"):
    with store.open(project) as handle:
        return handle.query(
            f"SELECT mitotic FROM cell WHERE well = '{well}'")["mitotic"]


def test_register_refuses_an_older_stamp_all_null_part(tmp_path):
    """The A1/A2 failure: a backfilled well replaced by an all-null rebuild."""
    project = str(tmp_path / "store")
    _well(project, _rows(pa.array(CALLS, pa.int8())))
    _well(project, _rows(pa.array(CALLS, pa.int8())), well="B1")
    before = _stored(project)
    assert before.notna().all()
    with pytest.raises(NulledColumnError) as caught:
        _well(project, _rows(pa.nulls(N, pa.int8())))
    text = str(caught.value)
    assert "cell P/A1 column mitotic" in text and f"{N} of {N}" in text
    assert "0 of 8" in text
    after = _stored(project)
    assert after.tolist() == before.tolist()
    parts = glob.glob(os.path.join(project, "tables", "cell", "plate=P",
                                   "well=A1", "*.parquet"))
    assert len(parts) == 1
    assert not glob.glob(os.path.join(project, "_pending", "*.json"))


def test_a_column_left_out_is_reported_not_refused(tmp_path):
    """A rerun that writes other columns changes the schema on purpose."""
    project = str(tmp_path / "store")
    _well(project, _rows(pa.array(CALLS, pa.int8())))
    result = _well(project, _rows(pa.array(CALLS, pa.int8())).drop(["area"]))
    assert any(g["column"] == "area" and g["after"] is None
               for g in result["nulls_grew"])


def test_timeid_and_named_columns_may_be_nulled(tmp_path):
    project = str(tmp_path / "store")
    _well(project, _rows(pa.array(CALLS, pa.int8()),
                         time=pa.array(np.ones(N), pa.float64())))
    _well(project, _rows(pa.array(CALLS, pa.int8()),
                         time=pa.nulls(N, pa.float64())))
    _well(project, _rows(pa.nulls(N, pa.int8()),
                         time=pa.nulls(N, pa.float64())),
          allow_nulled=["mitotic"])
    assert _stored(project).isna().all()


def test_an_all_null_column_may_stay_all_null(tmp_path):
    project = str(tmp_path / "store")
    _well(project, _rows(pa.nulls(N, pa.int8())))
    result = _well(project, _rows(pa.nulls(N, pa.int8())))
    stored = _stored(project)
    assert len(stored) == N and stored.isna().all()
    assert not [g for g in result.get("nulls_grew", ())
                if g["column"] == "mitotic"]


def test_a_growing_share_of_nulls_is_reported_not_refused(tmp_path):
    project = str(tmp_path / "store")
    _well(project, _rows(pa.array(CALLS, pa.int8())))
    partly = pa.array([None, None, 0, 0, 1, 0, 1, 0], pa.int8())
    result = _well(project, _rows(partly))
    grew = [g for g in result["nulls_grew"] if g["column"] == "mitotic"]
    assert grew and grew[0]["before"] == [N, N] and grew[0]["after"] == [N, 6]


def test_column_values_counts_without_statistics(tmp_path):
    path = str(tmp_path / "p.parquet")
    pq.write_table(_rows(pa.array([None, 1, 0, 0, 1, 0, 1, 0], pa.int8())),
                   path, write_statistics=False)
    assert store.column_values(path)["mitotic"] == (N, N - 1)


# -- the mitotic call (engine) ------------------------------------------------


def test_a_rebuilt_well_has_the_same_non_null_mitotic(tmp_path):
    run, _cells = _build(tmp_path)
    first = _tables(run)
    assert first["wells"]["A1"]["mitotic"]["called"] is True
    calls = {t: _keys(first["store"], t).set_index("object_key")["mitotic"]
             for t in ("cell", "nucleus", "cytoplasm")}
    again = _tables(run)
    for table, was in calls.items():
        now = _keys(again["store"], table).set_index("object_key")["mitotic"]
        assert was.notna().all() and now.notna().all(), table
        assert now.sort_index().tolist() == was.sort_index().tolist(), table


def test_a_rebuild_with_empty_calls_is_refused_where_the_well_had_calls(
        tmp_path, monkeypatch):
    run, _cells = _build(tmp_path)
    _tables(run)
    monkeypatch.setattr(ops_engine, "_ph_well_mitotic", lambda *a, **k: (
        np.full(len(a[7]), np.nan), {"called": False, "reason": "old code"}))
    with pytest.raises(NulledColumnError, match="mitotic.*old code"):
        _tables(run)


def test_the_cell_cycle_source_without_its_table_raises(tmp_path):
    run, _cells = _build(tmp_path)
    with pytest.raises(ops_engine.MitoticCallError,
                       match="A1.*ops_cell_cycle"):
        _tables(run, ops_mitotic_source="cell_cycle")


def test_a_missing_flat_field_folder_raises(tmp_path):
    run, _cells = _build(tmp_path)
    with pytest.raises(ops_engine.MitoticCallError,
                       match="A1.*flat-field maps folder"):
        _tables(run, ops_flatfield="analytic")


GAINS = ["cell_DAPI_g", "cell_px"]


def test_a_missing_mask_pass_raises(tmp_path):
    with pytest.raises(ops_engine.MitoticCallError,
                       match="P_1/A1.*mask pass .* is missing"):
        ops_engine._ph_mitotic_gains(str(tmp_path), PLATE, "A1", GAINS)


def test_a_mask_pass_without_the_gains_raises(tmp_path):
    pd.DataFrame({"site": [1], "label": [1]}).to_parquet(
        ops_engine._ph_maskpass_path(str(tmp_path), "A1"))
    with pytest.raises(ops_engine.MitoticCallError, match="lacks cell_DAPI_g"):
        ops_engine._ph_mitotic_gains(str(tmp_path), PLATE, "A1", GAINS)


def test_duplicate_mask_pass_cells_raise(tmp_path):
    pd.DataFrame({"site": [1, 1, 2], "label": [5, 5, 5],
                  "cell_DAPI_g": [1.0, 1.0, 1.0],
                  "cell_px": [9, 9, 9]}).to_parquet(
        ops_engine._ph_maskpass_path(str(tmp_path), "A1"))
    with pytest.raises(ops_engine.MitoticCallError, match="1/5"):
        ops_engine._ph_mitotic_gains(str(tmp_path), PLATE, "A1", GAINS)


def test_the_mask_pass_of_a_moved_well_is_found(tmp_path, monkeypatch):
    from spacr import well_relocation

    moved = tmp_path / "moved"
    moved.mkdir()
    pd.DataFrame({"site": [1], "label": [5], "cell_DAPI_g": [1.0],
                  "cell_px": [9]}).to_parquet(
        ops_engine._ph_maskpass_path(str(moved), "A1"))
    monkeypatch.setattr(well_relocation, "read_record", lambda d, w: {
        "mode": "whole", "root": str(moved)})
    gains = ops_engine._ph_mitotic_gains(str(tmp_path / "run"), PLATE, "A1",
                                         GAINS)
    assert len(gains) == 1


def test_a_fill_of_null_rows_is_never_refused(tmp_path):
    """backfill-mitotic's path: null -> value through fill_key_column and register."""
    project = str(tmp_path / "store")
    _well(project, _rows(pa.nulls(N, pa.int8())))
    report = store.fill_key_column(
        project, "mitotic", lambda part, keys: CALLS.astype(float)[:len(keys)],
        tables=["cell"])
    assert report["filled"] == N
    assert _stored(project).astype(int).tolist() == CALLS.tolist()


def test_a_crop_index_part_with_alias_read_keys_may_replace_its_like(tmp_path):
    """Pre-1154 crop rows: crop_key and object_key null on disk, read through the alias."""
    project = str(tmp_path / "store")

    def crops():
        return pa.table({
            "object_id": pa.array([f"P_rA_c1_f{i}_o1" for i in range(N)]),
            "crop_key": pa.nulls(N, pa.string()),
            "object_key": pa.nulls(N, pa.int64()),
            "well": pa.array(["A1"] * N), "field": pa.array(np.arange(N), pa.int32()),
            "object_label": pa.array(np.ones(N, np.int64))})

    for _ in range(2):
        store.write_table(project, "crop_index", crops(), plate="P", well="A1",
                          sort_by=())
        store.register(project)
    with store.open(project) as handle:
        keys = handle.query("SELECT crop_key, object_key FROM crop_index")
    assert keys["crop_key"].notna().all() and keys["object_key"].notna().all()


def test_the_store_pass_keeps_the_genotype_of_a_run_without_aggregate(
        tmp_path, models):
    """ph_crops' store pass rewrote sgRNA and gene null after ph_tables (found by the guard)."""
    from tests.test_mitotic_in_store_1136 import NO_AGGREGATE, _run_plate

    report, _db, _run = _run_plate(tmp_path / "plate", "plate", NO_AGGREGATE)
    folder = report["ph_tables"]["store"]
    keys = _keys(folder, "cell")
    assert keys["gene"].notna().any() and keys["sgRNA"].notna().any()
    assert keys["mitotic"].notna().all()


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
