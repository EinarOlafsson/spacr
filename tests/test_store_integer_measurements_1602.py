"""1.6.0.2: integer measurements are nullable integers whatever the data, and old stores are repaired.

PERISCOPE plates converted from 8679dce514 held ``cytoplasm_euler_number`` as
FLOAT and outside ``cytoplasm__keys``, while a plain run of four sites held
it as TINYINT and in the key table. Both came from the same writer: a cell
without cytoplasm has NaN for every cytoplasm feature, so the measurement
step handed the column over as floats, and one such cell in a plate turned
the whole table float. The writer now stores every integer measurement
(:data:`spacr.store_columns.INTEGER_MEASUREMENTS`) as a nullable integer
with NULL for the missing objects; ``spacr store repair-types`` brings a
store written before to the same types.
"""
import glob
import hashlib
import os

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from spacr import store, store_columns, store_seal

KEYS = ["object_key", "timeID"]


def _frame(well, missing=False, fractional=False, n=12):
    euler = np.array([1, 0, -1, 2] * (n // 4))
    frame = pd.DataFrame({
        "object_key": np.arange(n, dtype=np.int64) + 1000 * well,
        "timeID": np.zeros(n, dtype=np.int64),
        "cytoplasm_area": np.linspace(10.0, 99.0, n)})
    if missing or fractional:
        euler = euler.astype("float64")
    if missing:
        euler[0] = np.nan
        frame.loc[0, "cytoplasm_area"] = np.nan
    if fractional:
        euler[1] = 0.5
    frame["cytoplasm_euler_number"] = euler
    return frame


CASES = {
    "no_null": [(1, False), (2, False)],
    "null_in_second_well": [(1, False), (2, True)],
    "null_in_only_well": [(1, True)],
}


def _write(root, wells, fractional_well=None):
    for number, missing in wells:
        store.write_table(str(root), "cytoplasm",
                          _frame(number, missing, number == fractional_well),
                          plate="P", well=f"W{number}", narrow=True,
                          key_columns=KEYS)
    store.register(str(root), run={"run_id": "r1", "settings": {}})
    return str(root)


def _old_writer(monkeypatch):
    """Write as before 1.6.0.2: no integer measurement is declared."""
    monkeypatch.setattr(store_columns, "INTEGER_MEASUREMENTS", {})


def _part_types(root, table):
    found = {}
    for path in sorted(glob.glob(os.path.join(
            root, "tables", table, "*", "*", "*.parquet"))):
        schema = pq.read_schema(path)
        found[os.path.relpath(path, root)] = (
            str(schema.field("cytoplasm_euler_number").type)
            if "cytoplasm_euler_number" in schema.names else None)
    return found


def _described(root, table):
    conn = duckdb.connect(os.path.join(root, store.CATALOG), read_only=True)
    try:
        conn.execute(f"SET file_search_path = '{root}'")
        return {r[0]: r[1] for r in conn.execute(
            f'DESCRIBE "{table}"').fetchall()}
    finally:
        conn.close()


def _read(root, table="cytoplasm"):
    with store.open(root) as handle:
        return handle.sql(f'SELECT * FROM "{table}" ORDER BY object_key')


def _hashes(root):
    found = {}
    for path in sorted(glob.glob(os.path.join(root, "**", "*"),
                                 recursive=True)):
        if os.path.isfile(path):
            with open(path, "rb") as handle:
                found[os.path.relpath(path, root)] = hashlib.sha256(
                    handle.read()).hexdigest()
    return found


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_writer_stores_the_euler_number_as_int8_in_the_key_table_too(
        tmp_path, case):
    root = _write(tmp_path / case, CASES[case])
    assert set(_part_types(root, "cytoplasm").values()) == {"int8"}
    assert set(_part_types(root, "cytoplasm__keys").values()) == {"int8"}
    assert _described(root, "cytoplasm")["cytoplasm_euler_number"] == "TINYINT"
    assert _described(root, "cytoplasm__keys")[
        "cytoplasm_euler_number"] == "TINYINT"
    store_seal.seal(root)
    assert _described(root, "cytoplasm")["cytoplasm_euler_number"] == "TINYINT"


def test_a_reader_gets_the_values_back_with_null_for_the_missing_object(
        tmp_path):
    root = _write(tmp_path / "s", CASES["null_in_second_well"])
    frame = _read(root)
    written = pd.concat([_frame(1), _frame(2, True)], ignore_index=True)
    got = frame.set_index("object_key")["cytoplasm_euler_number"]
    want = written.set_index("object_key")["cytoplasm_euler_number"]
    assert got.isna().sum() == 1 and np.isnan(got.loc[2000])
    pd.testing.assert_series_equal(got.astype("float64"), want.astype("float64"),
                                   check_names=False)


def test_the_old_writer_gave_the_three_states_the_plates_show(
        tmp_path, monkeypatch):
    _old_writer(monkeypatch)
    plain = _write(tmp_path / "a", CASES["no_null"])
    second = _write(tmp_path / "b", CASES["null_in_second_well"])
    only = _write(tmp_path / "c", CASES["null_in_only_well"])
    assert set(_part_types(plain, "cytoplasm__keys").values()) == {"int8"}
    assert set(_part_types(second, "cytoplasm").values()) == {"halffloat"}
    assert set(_part_types(second, "cytoplasm__keys").values()) == {"halffloat"}
    assert set(_part_types(only, "cytoplasm__keys").values()) == {None}


def test_a_fractional_value_keeps_the_float_path(tmp_path):
    root = _write(tmp_path / "f", [(1, False)], fractional_well=1)
    assert set(_part_types(root, "cytoplasm").values()) == {"halffloat"}


def test_the_streamed_writer_reads_the_evidence_and_stores_int8(tmp_path):
    source = tmp_path / "source.parquet"
    _frame(1, missing=True).to_parquet(source, index=False)
    ranges = store._file_ranges(str(source))
    assert ranges["cytoplasm_euler_number"][2]["integral"]
    data = pq.read_table(source)
    root = str(tmp_path / "stream")
    with store.writer(root, "cytoplasm", plate="P", well="W1",
                      schema=data.schema, ranges=ranges, narrow=True,
                      key_columns=KEYS) as part:
        part.append(data)
    store.register(root)
    assert set(_part_types(root, "cytoplasm").values()) == {"int8"}


@pytest.mark.parametrize("value, start", [
    (np.nan, "int8"), (np.inf, None)])
def test_integer_start_on_all_null_and_infinite_columns(value, start):
    assert store._integer_start("cytoplasm_euler_number", "float",
                                value, value, None) == start
    assert store._integer_start("cytoplasm_euler_number", "float",
                                None, None, None) is None
    assert store._integer_start("cytoplasm_area", "float", 1.0, 2.0,
                                None) is None
    assert store._integer_start("cell_touching_neighbors", "int", 0, 3,
                                None) == "uint8"
