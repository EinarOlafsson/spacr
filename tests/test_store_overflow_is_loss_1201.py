"""Item 1201: the store never turns a large finite value into inf.

Production failure: the smallest-dtype choice of the store writer kept DAPI
intensity statistics (percentile_95, periphery_percentile_95, max,
rad_dist) as float16, whose largest value is 65,504. Corrected intensities
up to 74,187 were written as +inf without a warning: 334 values on paper
plate A, 52 on plate B, all in the brightest (mitotic) nuclei.

RATCHET: (a) a finite value beyond a float's range makes the column wider
wherever a column type is chosen or kept -- the first write, a streamed
append after rows are written, and a register against a stored float16
column -- and a real +inf or -inf stays inf; (b) intensity statistics are
stored as float32 at least, whatever the recorded dtype map says; (d)
``spacr check-store --dtype-drift --apply`` keeps an overflowing column
wide for the whole table instead of refusing. The repair of stores already
holding inf, (c), is ``tests/test_store_repair_inf_1201.py``.
"""
from __future__ import annotations

import glob
import os
import shutil

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")

from spacr import store, store_columns
from spacr.__main__ import main
from tests.test_store_keeps_stored_types_1195 import (  # noqa: F401  (fixture)
    DECLARED, PLATE, REFILLED, _declared_column, _parts, _store)

#: A column the shipped dtype map stores as float16 that is not an
#: intensity statistic, so only the overflow guard (a) widens it.
HALF = "cell_dapi_gini_intensity"
#: An intensity statistic the shipped map stores as float16 (b).
INTENSITY = "cell_dapi_percentile_95"


def _frame(values, column=HALF):
    return pa.table({"object_key": pa.array(np.arange(len(values)), pa.int64()),
                     column: pa.array(np.asarray(values, dtype="float32"))})


def _stored(project, column, well="A1", table="cell"):
    path = glob.glob(os.path.join(project, "tables", table, "plate=P",
                                  f"well={well}", "*.parquet"))[0]
    return pq.read_table(path).column(column)


def test_the_map_still_narrows_the_guarded_columns():
    recorded = store._dtype_map()["columns"]
    assert recorded[HALF]["dtype"] == "float16"
    assert recorded[INTENSITY]["dtype"] == "float16"
    assert store_columns.least_float(HALF) is None
    assert store_columns.least_float(INTENSITY) == "float32"
    assert store_columns.least_float("nucleus_rad_dist_dapi_bin_3") == "float32"
    assert store_columns.least_float("cell_area") is None


def test_one_value_of_70000_keeps_the_column_float32_and_exact(tmp_path):
    values = np.full(40, 0.25, dtype="float32")
    values[7] = 70000.0
    project = str(tmp_path / "s")
    manifest = store.write_table(project, "cell", _frame(values), plate="P",
                                 well="A1", narrow=True,
                                 key_columns=["object_key"])
    store.register(project)
    column = _stored(project, HALF)
    assert column.type == pa.float32()
    assert np.array_equal(column.to_numpy(), values)
    assert manifest["promoted"][0]["stored"] == "float32"
    with store.open(project) as opened:
        found = opened.query(table="cell")[HALF].to_numpy()
    assert found.max() == 70000.0 and np.isfinite(found).all()


def test_real_inf_stays_inf_and_does_not_widen_to_float64(tmp_path):
    values = np.array([0.25, 0.5, np.inf, -np.inf, 0.75] * 4, dtype="float32")
    project = str(tmp_path / "s")
    store.write_table(project, "cell", _frame(values), plate="P", well="A1",
                      narrow=True, key_columns=["object_key"])
    store.register(project)
    column = _stored(project, HALF)
    assert column.type in (pa.float16(), pa.float32())
    assert np.array_equal(column.to_numpy().astype("float32"), values)


def test_an_intensity_statistic_is_float32_even_when_it_fits_float16(tmp_path):
    project = str(tmp_path / "s")
    manifest = store.write_table(
        project, "cell", _frame(np.linspace(100, 200, 30), INTENSITY),
        plate="P", well="A1", narrow=True, key_columns=["object_key"])
    store.register(project)
    assert _stored(project, INTENSITY).type == pa.float32()
    assert not manifest["promoted"]


def test_a_streamed_part_widens_after_rows_are_written(tmp_path, caplog):
    project = str(tmp_path / "s")
    schema = _frame([0.0]).schema
    small = np.linspace(0, 1, 2100).astype("float32")
    evidence = store._float_evidence(small.astype("float64"))
    writer = store.writer(project, "cell", plate="P", well="A1",
                          schema=schema, narrow=True, row_group_rows=4,
                          ranges={HALF: (0.0, 1.0, evidence)},
                          key_columns=["object_key"])
    assert writer._schema.field(HALF).type == pa.float16()
    writer.append(_frame(small))
    big = np.array([2.0, 70000.0, 3.0], dtype="float32")
    with caplog.at_level("WARNING", logger="spacr.store"):
        writer.append(pa.table({
            "object_key": pa.array(np.arange(2100, 2103), pa.int64()),
            HALF: pa.array(big)}))
    writer.finish()
    assert "beyond the range of halffloat" in caplog.text
    store.register(project)
    column = _stored(project, HALF)
    assert column.type == pa.float32()
    expected = np.concatenate([small.astype("float16").astype("float32"), big])
    assert np.array_equal(column.to_numpy(), expected)
    assert writer.promoted[-1] == {"column": HALF, "recorded": "float16",
                                   "stored": "float32", "reason": "range"}
    leftovers = glob.glob(os.path.join(project, "tables", "**", "*.tmp-*"),
                          recursive=True)
    assert not leftovers


def test_an_unnarrowed_float64_column_keeps_a_huge_value(tmp_path):
    project = str(tmp_path / "s")
    part = store.writer(project, "cell", plate="P", well="A1",
                        schema=pa.schema([("object_key", pa.int64()),
                                          (HALF, pa.float64())]))
    part.append(pa.table({"object_key": pa.array([1], pa.int64()),
                          HALF: pa.array([1e300], pa.float64())}))
    part.finish()
    store.register(project)
    assert _stored(project, HALF).to_pylist() == [1e300]


def test_a_register_widens_a_stored_float16_column_a_new_part_overflows(
        tmp_path, caplog):
    project = _store(tmp_path)
    before = {p: pq.read_table(p) for p in _parts(project)}
    values = np.full(6, 90.0, dtype="float32")
    values[2] = 70000.0
    new = pa.table({"object_key": pa.array(np.arange(1, 7), pa.int64()),
                    "cell_dapi_median_intensity": pa.array(values),
                    "pftas_0": pa.array(np.linspace(0, 1, 6).astype("float32"))})
    store.write_table(project, "cell", new, plate=PLATE, well=REFILLED,
                      sort_by=())
    with caplog.at_level("WARNING", logger="spacr.store"):
        store.register(project)
    assert "cannot keep (range)" in caplog.text
    for path in _parts(project):
        table = pq.read_table(path)
        assert table.schema.field("cell_dapi_median_intensity").type == pa.float32()
        assert pa.types.is_float16(table.schema.field("pftas_0").type)
        if path in before:
            old = before[path].column("cell_dapi_median_intensity")
            assert np.array_equal(
                table.column("cell_dapi_median_intensity").to_numpy(),
                old.to_numpy().astype("float32"))
    with store.open(project) as opened:
        found = opened.query(table="cell")["cell_dapi_median_intensity"]
        kinds = opened.columns("cell")
    assert found.max() == 70000.0
    assert str(kinds.set_index("name").loc[
        "cell_dapi_median_intensity", "stored_type"]) == "float"


def test_the_dtype_drift_repair_keeps_an_overflowing_column_wide(tmp_path,
                                                                 capsys):
    project = _store(tmp_path)
    reference = str(tmp_path / "backup")
    for path in _parts(project):
        rel = os.path.relpath(path, project)
        os.makedirs(os.path.dirname(os.path.join(reference, rel)),
                    exist_ok=True)
        shutil.copy2(path, os.path.join(reference, rel))
    values = np.full(6, 90.0, dtype="float32")
    values[4] = 70000.0
    new = pa.table({"object_key": pa.array(np.arange(1, 7), pa.int64()),
                    "cell_dapi_median_intensity": pa.array(values),
                    "pftas_0": pa.array(np.linspace(0, 1, 6).astype("float32")),
                    DECLARED: pa.array(["x.png"] * 6)})
    store.write_table(project, "cell", new, plate=PLATE, well=REFILLED,
                      sort_by=(), adds_columns=[DECLARED],
                      retypes_columns=["cell_dapi_median_intensity",
                                       "pftas_0"])
    store.register(project)
    assert main(["check-store", project, "--dtype-drift", "--reference",
                 reference, "--well", REFILLED, "--apply",
                 "--conform-others"]) == 0
    out = capsys.readouterr().out
    assert "KEEP cell cell_dapi_median_intensity float32" in out
    assert "1 column(s) kept wide" in out
    for path in _parts(project):
        schema = pq.read_schema(path)
        assert schema.field("cell_dapi_median_intensity").type == pa.float32()
        assert pa.types.is_float16(schema.field("pftas_0").type)
    refilled = pq.read_table(_parts(project, REFILLED)[0])
    assert refilled.column("cell_dapi_median_intensity").to_numpy().max() == 70000.0
    assert np.isfinite(refilled.column("cell_dapi_median_intensity")
                       .to_numpy()).all()


def test_kept_wide_widens_a_part_still_holding_float16(tmp_path):
    project = _store(tmp_path)
    first = _parts(project, "A1")[0]
    schema = pq.read_schema(first).remove_metadata()
    wider = pa.schema([f.with_type(pa.float32())
                       if f.name == "cell_dapi_median_intensity" else f
                       for f in schema])
    store._conformed_part(first, wider, "cell", retypes=[
        "cell_dapi_median_intensity"],
        patches={"cell_dapi_median_intensity": ([0], [80000.0])})
    live = store._part_index(project)
    kept, widen = store._kept_wide(
        project, live, {"cell": {"cell_dapi_median_intensity": pa.float16()}})
    assert kept[0]["column"] == "cell_dapi_median_intensity"
    assert kept[0]["type"] == "float32" and kept[0]["reason"] == "range"
    assert sorted(w["path"] for w in widen) == sorted(
        os.path.relpath(p, project).replace(os.sep, "/")
        for p in _parts(project) if p != first)


def test_a_patch_beyond_the_column_type_is_refused(tmp_path):
    project = _store(tmp_path)
    path = _parts(project, "A1")[0]
    schema = pq.read_schema(path).remove_metadata()
    with pytest.raises(store.StoreError, match="widen the column first"):
        store._conformed_part(path, schema, "cell", patches={
            "cell_dapi_median_intensity": ([1], [70000.0])})
    with pytest.raises(store.StoreError, match="not a float column"):
        store._conformed_part(path, schema, "cell", patches={
            "object_key": ([1], [5.0])})


def test_the_ladder_helpers():
    assert store._float_holding("float16", 70000.0) == "float32"
    assert store._float_holding("float16", 1e300) == "float64"
    assert store._float_holding("float32", 1e39) == "float64"
    assert store._fitted_dtype("float16", "float", 0.0, np.inf) == "float32"
    assert store._fitted_dtype("float32", "float", 0.0, 1e39) == "float64"
    assert store._fitted_dtype("float32", "float", None, None) == "float32"
    assert store._fitted_dtype("float64", "float", 0.0, 1.0) == "float64"
    assert store._arrow_float("halffloat") == pa.float16()
    assert store._arrow_float("double") == pa.float64()
    evidence = store._float_evidence(np.array([1.0, np.inf, 70000.0]))
    assert evidence["abs_max"] == 70000.0
    assert store._float_fits("float32", 1.0, np.inf, evidence) is None
    assert store._float_fits("float16", 1.0, np.inf, evidence) == "range"


def test_a_first_batch_that_overflows_widens_before_anything_is_written(
        tmp_path):
    project = str(tmp_path / "s")
    evidence = store._float_evidence(np.array([0.0, 1.0]))
    writer = store.writer(project, "cell", plate="P", well="A1",
                          schema=_frame([0.0]).schema, narrow=True,
                          ranges={HALF: (0.0, 1.0, evidence)},
                          key_columns=["object_key"])
    writer.append(pa.table({
        "object_key": pa.array([1, 2], pa.int64()),
        HALF: pa.array([1, 90000], pa.int64())}))
    writer.finish()
    store.register(project)
    assert _stored(project, HALF).to_pylist() == [1.0, 90000.0]
    assert store._overflowing_columns(
        pa.table({HALF: pa.array(["a"])}), pa.schema([(HALF, pa.float16())])) == {}


def test_the_drift_repair_widens_a_part_still_float16(tmp_path, capsys):
    project = _store(tmp_path)
    reference = str(tmp_path / "backup")
    shutil.copytree(project, reference)
    conn = store._connect(os.path.join(project, store.CATALOG))
    try:
        conn.execute("BEGIN TRANSACTION")
        for well, patches in (("A1", {"cell_dapi_median_intensity":
                                      ([0], [80000.0])}), ("A2", None)):
            first = _parts(project, well)[0]
            rel = os.path.relpath(first, project).replace(os.sep, "/")
            wider = pa.schema([
                f.with_type(pa.float32())
                if f.name == "cell_dapi_median_intensity" else f
                for f in pq.read_schema(first).remove_metadata()])
            store._widen_registered(conn, project, rel, wider, "cell", [],
                                    retypes=["cell_dapi_median_intensity"],
                                    patches=patches)
        conn.execute("COMMIT")
    finally:
        conn.close()
    assert main(["check-store", project, "--dtype-drift", "--reference",
                 reference, "--well", "A1", "--apply"]) == 0
    out = capsys.readouterr().out
    assert "KEEP cell cell_dapi_median_intensity float32" in out
    assert "WIDEN cell" in out
    for path in _parts(project):
        assert pq.read_schema(path).field(
            "cell_dapi_median_intensity").type == pa.float32()


def test_a_patch_rewrites_the_row_copy_and_a_failed_one_changes_nothing(
        tmp_path):
    project = str(tmp_path / "s")
    store.write_table(project, "cell", pa.table({
        "object_key": pa.array([1, 2], pa.int64()),
        HALF: pa.array([np.inf, 2.0], pa.float16())}), plate="P", well="A1",
        sort_by=(), row_copy=True, key_columns=["object_key"])
    store.register(project)
    rel = next(iter(store._part_index(project)))
    before = {p: open(p, "rb").read() for p in glob.glob(
        os.path.join(project, "**", "*"), recursive=True) if os.path.isfile(p)}
    with pytest.raises(store.StoreError, match="widen the column first"):
        store.patch_values(project, {rel: {HALF: ([0], [70000.0])}})
    after = {p: open(p, "rb").read() for p in before if os.path.isfile(p)
             and not p.endswith(".duckdb") and not p.endswith(".wal")}
    assert all(after[p] == before[p] for p in after)
    done = store.patch_values(project, {rel: {HALF: ([0], [70000.0])}},
                              widen={"cell": {HALF: "float32"}})
    assert done["row_copies"] and done["patched"] == [rel]
    with store.open(project) as opened:
        assert opened.query(table="cell")[HALF].tolist() == [70000.0, 2.0]
        assert opened.verify(full=True) > 0
    assert main(["store-diff", project, project, "--patched",
                 str(tmp_path / "missing.json")]) == 2
