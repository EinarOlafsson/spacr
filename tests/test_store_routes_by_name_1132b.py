"""Item 1132b: the store routes columns by name and one declared schema, never by dtype.

A column that is int64 in one well part and float64 (with NaN) in another
must land in one table with one schema, whichever part comes first and
whether the parts register together or one after the other. Integer
identifiers stay integer.
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from spacr import store


def _int_part():
    return pd.DataFrame({"object_id": np.array([1, 2, 3], dtype=np.int64),
                         "parent_id": np.array([10, 20, 30], dtype=np.int64),
                         "refined": np.array([1, 2, 3], dtype=np.int64),
                         "area": np.array([1.5, 2.5, 3.5])})


def _float_part():
    return pd.DataFrame({"object_id": np.array([4, 5, 6], dtype=np.int64),
                         "parent_id": np.array([40.0, np.nan, 60.0]),
                         "refined": np.array([1.0, np.nan, 3.5]),
                         "area": np.array([4.5, 5.5, 6.5])})


def _write(project, parts, *, together, narrow, row_copy=False):
    for index, frame in enumerate(parts):
        store.write_table(project, "cells", frame, plate="p1",
                          well=f"A{index + 1}", key_columns=["object_id"],
                          sort_by=(), narrow=narrow, row_copy=row_copy)
        if not together:
            store.register(project)
    if together:
        store.register(project)


def _part_schemas(project, table):
    with store.open(project) as opened:
        paths = [f["path"] for f in opened._files
                 if f["table_name"] == table and f["kind"] == "parquet"]
    return [pq.read_schema(f"{project}/{p}").remove_metadata() for p in paths]


@pytest.mark.parametrize("narrow", [False, True])
@pytest.mark.parametrize("together", [False, True])
@pytest.mark.parametrize("int_first", [True, False])
def test_int_and_float_parts_land_in_one_table_with_one_schema(
        tmp_path, int_first, together, narrow):
    project = str(tmp_path / "store")
    parts = [_int_part(), _float_part()]
    if not int_first:
        parts.reverse()
    _write(project, parts, together=together, narrow=narrow)

    with store.open(project) as opened:
        tables = opened.tables()
        frame = opened.query(table="cells").sort_values("object_id")
    assert "cells" in tables
    assert not [t for t in tables if t.startswith("cells") and t != "cells"]

    for table in ("cells", "cells__keys"):
        schemas = _part_schemas(project, table)
        assert len(schemas) == 2
        assert schemas[0] == schemas[1], table

    main = _part_schemas(project, "cells")[0]
    assert main.field("refined").type == "double"
    assert str(main.field("object_id").type).startswith(("int", "uint"))
    assert str(main.field("parent_id").type).startswith(("int", "uint"))

    assert frame["object_id"].tolist() == [1, 2, 3, 4, 5, 6]
    assert pd.api.types.is_integer_dtype(frame["object_id"])
    refined = frame["refined"].tolist()
    assert refined[:3] == [1.0, 2.0, 3.0]
    assert refined[3] == 1.0 and np.isnan(refined[4]) and refined[5] == 3.5
    parent = frame["parent_id"].tolist()
    assert parent[:4] == [10, 20, 30, 40] and parent[5] == 60
    assert pd.isna(parent[4])
    assert frame["area"].tolist() == [1.5, 2.5, 3.5, 4.5, 5.5, 6.5]


@pytest.mark.parametrize("int_first", [True, False])
def test_rows_read_through_the_key_table_and_row_copies(tmp_path, int_first):
    project = str(tmp_path / "store")
    parts = [_int_part(), _float_part()]
    if not int_first:
        parts.reverse()
    _write(project, parts, together=False, narrow=False, row_copy=True)
    with store.open(project) as opened:
        picked = opened.query({"object_id": [2, 6]}, table="cells")
        checked = opened.verify(full=True)
    picked = picked.sort_values("object_id")
    assert picked["refined"].tolist() == [2.0, 3.5]
    assert picked["area"].tolist() == [2.5, 6.5]
    assert checked >= 4


def test_a_fractional_identifier_still_refuses(tmp_path):
    project = str(tmp_path / "store")
    _write(project, [_int_part()], together=False, narrow=False)
    bad = _float_part()
    bad["parent_id"] = [40.5, 50.0, 60.0]
    store.write_table(project, "cells", bad, plate="p1", well="A2",
                      key_columns=["object_id"], sort_by=())
    with pytest.raises(store.StoreError):
        store.register(project)
    with store.open(project) as opened:
        kept = opened.query(table="cells")
    assert kept["object_id"].tolist() == [1, 2, 3]
    assert pd.api.types.is_integer_dtype(kept["refined"])
