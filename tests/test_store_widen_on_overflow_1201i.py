"""Item 1201i: a register widens a stored column a new well's values do not fit.

Production report (Funk plate A, well A3, H 230180a702): the compact dtype
of many nucleus and cell columns was float16, chosen on wells A1 and A2,
and A3 held values float16 cannot keep (rounding error over 1 % of SD).
The store's own message says every registered part of the table stores
the column wider from now on.

RATCHET: on a 2-well store whose well 2 overflows the types chosen on well
1 (float16 by rounding error, float32 by rounding error, an integer by
range), the register accepts well 2; every part of every table holds the
widened column in one type; the well-1 values are bit-identical after the
upcast; a column that still fits keeps its compact type; the run record
(``spacr_runs.widened``) names each widened column with its old and new
type; and reads return one consistent dtype.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")

from spacr import store

PLATE = "P"
HALF = "nucleus_a594_lbp_r2_16"
SINGLE = "nucleus_dapi_granularity_12"
FITS = "nucleus_dapi_pftas_0"
COUNT = "nucleus_euler_number"
CELL = "cell_dapi_a594_raw_overlap"


def _nucleus(values_half, values_single, values_fit, counts, kind_half,
             kind_single, kind_count):
    n = len(values_half)
    return pa.table({
        "object_key": pa.array(np.arange(1, n + 1), pa.int64()),
        HALF: pa.array(np.asarray(values_half).astype(kind_half)),
        SINGLE: pa.array(np.asarray(values_single).astype(kind_single)),
        FITS: pa.array(np.asarray(values_fit).astype("float16")),
        COUNT: pa.array(np.asarray(counts).astype(kind_count))})


def _cell(values, kind):
    return pa.table({
        "object_key": pa.array(np.arange(1, len(values) + 1), pa.int64()),
        CELL: pa.array(np.asarray(values).astype(kind))})


def _parts(project, table):
    return sorted(glob.glob(os.path.join(project, "tables", table,
                                         f"plate={PLATE}", "well=*",
                                         "*.parquet")))


@pytest.fixture
def widened(tmp_path):
    """Well A1 in compact types, then well A2 whose values do not fit them."""
    project = str(tmp_path / "store")
    rng = np.random.default_rng(0)
    n = 300
    store.write_table(project, "nucleus", _nucleus(
        rng.normal(1.0, 0.3, n), rng.normal(5.0, 1.0, n),
        rng.uniform(0, 1, n), rng.integers(0, 3, n), "float16", "float32",
        "uint8"), plate=PLATE, well="A1", sort_by=())
    store.write_table(project, "cell", _cell(rng.normal(0.5, 0.2, n),
                                             "float16"),
                      plate=PLATE, well="A1", sort_by=())
    store.register(project, run={"run_id": "run-a1", "settings": {}})
    before = {path: pq.read_table(path) for table in (
        "nucleus", "nucleus__keys", "cell", "cell__keys")
              for path in _parts(project, table)}
    store.write_table(project, "nucleus", _nucleus(
        rng.normal(1000.0, 0.5, n), rng.normal(1.0e7, 0.05, n),
        rng.uniform(0, 1, n), rng.integers(-2, 400, n), "float32",
        "float64", "int16"), plate=PLATE, well="A2", sort_by=())
    store.write_table(project, "cell", _cell(rng.normal(2000.0, 0.4, n),
                                             "float32"),
                      plate=PLATE, well="A2", sort_by=())
    result = store.register(project, run={"run_id": "run-a2",
                                          "settings": {}})
    return project, before, result


def test_the_part_is_accepted_and_every_part_holds_the_wider_type(widened):
    project, _before, result = widened
    assert result["registered"] == 2
    expected = {HALF: pa.float32(), SINGLE: pa.float64(), FITS: pa.float16(),
                COUNT: pa.int16()}
    parts = _parts(project, "nucleus")
    assert [os.path.basename(os.path.dirname(p)) for p in parts] == [
        "well=A1", "well=A2"]
    for path in parts:
        schema = pq.read_schema(path)
        for name, kind in expected.items():
            found = (schema.field(name).type if name in schema.names
                     else pq.read_schema(path.replace(
                         os.sep + "nucleus" + os.sep,
                         os.sep + "nucleus__keys" + os.sep)).field(name).type)
            assert found == kind, (path, name, found)
    for path in _parts(project, "cell"):
        assert pq.read_schema(path).field(CELL).type == pa.float32()


def test_the_well_1_values_are_bit_identical_after_the_upcast(widened):
    project, before, _result = widened
    for path, old in before.items():
        new = pq.read_table(path)
        assert new.num_rows == old.num_rows
        for name in old.column_names:
            was = old.column(name).to_numpy()
            now = new.column(name).to_numpy()
            if was.dtype.kind == "f":
                assert np.array_equal(now, was.astype(now.dtype),
                                      equal_nan=True), name
                assert np.array_equal(now.astype(was.dtype).view(
                    f"u{was.dtype.itemsize}"), was.view(
                    f"u{was.dtype.itemsize}")), name
            else:
                assert np.array_equal(now.astype(was.dtype), was), name
                assert np.array_equal(now, was.astype(now.dtype)), name


def test_the_run_record_lists_the_widened_columns(widened):
    project, _before, _result = widened
    conn = store._connect(os.path.join(project, store.CATALOG),
                          read_only=True)
    try:
        rows = dict(conn.execute(
            "SELECT run_id, widened FROM spacr_runs").fetchall())
    finally:
        conn.close()
    assert rows["run-a1"] is None
    record = json.loads(rows["run-a2"])
    assert record["nucleus"][HALF] == {
        "from": "float16", "to": "float32",
        "reason": "rounding error over 1 % of SD"}
    assert record["nucleus"][SINGLE]["from"] == "float32"
    assert record["nucleus"][SINGLE]["to"] == "float64"
    assert FITS not in record["nucleus"]
    assert record["cell"][CELL]["to"] == "float32"
    assert record["nucleus__keys"][COUNT] == {
        "from": "uint8", "to": "int16", "reason": "range"}


def test_reads_return_one_consistent_dtype(widened):
    project, before, _result = widened
    with store.open(project) as opened:
        frame = opened.query(table="nucleus")
        cells = opened.query(table="cell")
        kinds = opened.columns("nucleus").set_index("name")["stored_type"]
    assert len(frame) == 600 and len(cells) == 600
    assert str(frame[HALF].dtype) == "float32"
    assert str(frame[SINGLE].dtype) == "float64"
    assert str(cells[CELL].dtype) == "float32"
    assert str(kinds.loc[HALF]) == "float"
    assert str(kinds.loc[SINGLE]) == "double"
    a1 = frame[frame["well"] == "A1"].sort_values("object_key")
    old = next(t for p, t in before.items()
               if os.sep + "nucleus" + os.sep in p).column(HALF).to_numpy()
    assert np.array_equal(a1[HALF].to_numpy(), old.astype("float32"))
    a2 = frame[frame["well"] == "A2"][HALF]
    assert a2.min() > 990.0
