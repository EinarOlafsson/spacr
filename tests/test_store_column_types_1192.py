"""Item 1192: a declared added column is stored in its TYPE, never the null type.

A strict compare of the 1190 store backfill found a B1 refill of
``ops_merge`` whose ``owner_status`` held only nulls: the B1 part and every
part the backfill gave the column to stored it in the Parquet/DuckDB NULL
type, because :data:`spacr.store_columns.ADDED_COLUMNS` named the columns
without their types. The registry now carries a type per column, the
register casts an all-null declared column to it, a null-typed added column
the registry does not type is refused, the OPS root table
``ops_cross_field`` is covered too, and ``spacr check-store --null-types``
finds (read-only) and, with ``--apply``, repairs stores written before.

RATCHET: every registry column has a registry type; an all-null declared
column backfills in its declared type in the new and the old parts (Parquet
schema and DuckDB catalog); a later write of values fits; an undeclared or
a null-typed added column is refused; an undeclared root column is refused;
the check never writes without ``--apply``.
"""
from __future__ import annotations

import glob
import hashlib
import os

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")

from spacr import store, store_columns
from spacr.store import StoreError
from spacr.store_columns import (ADDED_COLUMNS, ROOT_COLUMNS, arrow_type,
                                 conform_root, declared)

PLATE = "plate1"
WELLS = ("A1", "A2")


def _base(n=3):
    return pd.DataFrame({"object_id": np.arange(1, n + 1, dtype=np.int64),
                         "value": np.linspace(0.0, 1.0, n)})


def _store(tmp_path, table="merge"):
    project = str(tmp_path / "store")
    for well in WELLS:
        store.write_table(project, table, _base(), plate=PLATE, well=well,
                          sort_by=())
    store.register(project)
    return project


def _part_types(project, table, column):
    """``{(table, well): Arrow type}`` of ``column`` in every registered part."""
    out = {}
    for path in glob.glob(os.path.join(project, "tables", "*", "plate=*",
                                       "well=*", "*.parquet")):
        name = path.split(os.sep)[-4]
        if name not in (table, f"{table}__keys"):
            continue
        schema = pq.read_schema(path)
        if column in schema.names:
            well = path.split(os.sep)[-2].split("=", 1)[1]
            out[(name, well)] = schema.field(column).type
    return out


def _catalog_type(project, table, column):
    with store.open(project) as opened:
        columns = opened.columns(table)
        stored = dict(zip(columns["name"], columns["stored_type"].astype(str)))
        view = opened.sql(f'DESCRIBE "{table}"')
    return stored[column], dict(zip(view["column_name"], view["column_type"]))[column]


def _checksums(project):
    out = {}
    for folder, _dirs, files in os.walk(project):
        for name in files:
            path = os.path.join(folder, name)
            with open(path, "rb") as handle:
                out[path] = hashlib.sha256(handle.read()).hexdigest()
    return out


def test_every_registry_column_has_a_registry_type():
    for table, columns in {**ADDED_COLUMNS, **ROOT_COLUMNS}.items():
        assert isinstance(columns, dict) and columns, table
        for column, kind in columns.items():
            assert not pa.types.is_null(arrow_type(kind)), (table, column)


def test_declared_returns_the_types():
    assert declared("merge")["owner_status"] == "string"
    assert declared("merge")["rescue_source_field"] == "int32"
    assert declared("merge")["rescue_source_label"] == "uint32"
    assert declared("merge")["rescue_clipped_fraction"] == "float"
    assert declared("cells_" + PLATE)["rescue_biased"] == "bool"
    assert declared("crop_index") == {"crop_key": "string",
                                      "object_key": "int64"}
    assert declared("ops_cross_field")["nucleus_touches_field_edge"] == "bool"
    assert declared("geometry") == {}
    held = declared("merge")
    held["owner_status"] = "int64"
    assert declared("merge")["owner_status"] == "string"


@pytest.mark.parametrize("column", sorted(ADDED_COLUMNS["merge"]))
def test_an_all_null_added_column_backfills_in_its_declared_type(tmp_path,
                                                                  column):
    project = _store(tmp_path)
    store.write_table(project, "merge", _base().assign(**{column: [None] * 3}),
                      plate=PLATE, well="B1", sort_by=())
    store.register(project)
    want = arrow_type(ADDED_COLUMNS["merge"][column])
    types = _part_types(project, "merge", column)
    assert {w for (t, w) in types if t == "merge"} == {"A1", "A2", "B1"}
    assert all(t == want for t in types.values()), types
    stored, view = _catalog_type(project, "merge", column)
    assert stored == str(want)
    assert view != '"NULL"' and view.upper() != "NULL"


def test_a_later_write_of_values_fits_the_backfilled_column(tmp_path):
    project = _store(tmp_path)
    store.write_table(project, "merge", _base().assign(
        owner_status=[None] * 3, rescue_source_field=[None] * 3),
        plate=PLATE, well="B1", sort_by=())
    store.register(project)
    store.write_table(project, "merge", _base().assign(
        owner_status=["owned", "rescued", None],
        rescue_source_field=pd.array([4, None, 2], dtype="Int32")),
        plate=PLATE, well="A1", sort_by=())
    store.register(project)
    with store.open(project) as opened:
        rows = opened.sql('SELECT * FROM "merge" ORDER BY well, object_id')
    assert rows.loc[rows["well"] == "A1", "owner_status"].tolist()[:2] == [
        "owned", "rescued"]
    assert rows.loc[rows["well"] != "A1", "owner_status"].isna().all()
    assert _catalog_type(project, "merge", "owner_status")[0] == "string"


def test_an_undeclared_column_is_refused(tmp_path):
    project = _store(tmp_path)
    store.write_table(project, "merge", _base().assign(stray=1.0),
                      plate=PLATE, well="B1", sort_by=())
    with pytest.raises(StoreError, match="store_columns"):
        store.register(project)


def test_a_null_typed_added_column_is_refused(tmp_path):
    project = _store(tmp_path)
    store.write_table(project, "merge", _base().assign(note=[None] * 3),
                      plate=PLATE, well="B1", sort_by=(),
                      adds_columns=["note"])
    with pytest.raises(StoreError, match="null type"):
        store.register(project)
    with store.open(project) as opened:
        assert "note" not in set(opened.columns("merge")["name"])


def test_an_undeclared_root_column_is_refused():
    frame = pd.DataFrame({"site": [1], "label": [2], "stray": [0.5]})
    with pytest.raises(ValueError, match="ROOT_COLUMNS"):
        conform_root("ops_cross_field", frame, ["site", "label"])


def test_a_root_table_writes_all_null_declared_columns_in_their_types(tmp_path):
    frame = pd.DataFrame({
        "site": [1, 2], "label": [3, 4],
        "owner_status": pd.Series([None, None], dtype=object),
        "nucleus_touches_field_edge": pd.Series([None, None], dtype=object),
        "rescue_clipped_fraction": [np.nan, np.nan]})
    out = conform_root("ops_cross_field", frame, ["site", "label"])
    path = tmp_path / "ops_cross_field_B1.parquet"
    out.to_parquet(path, index=False)
    schema = pq.read_schema(path)
    for column in ("owner_status", "nucleus_touches_field_edge",
                   "rescue_clipped_fraction"):
        assert schema.field(column).type == arrow_type(
            ROOT_COLUMNS["ops_cross_field"][column]), column


def _plant_null_part(project):
    """Rewrite A1's part with an all-null ``owner_status`` and ``junk`` in the null type, as before item 1192."""
    path = glob.glob(os.path.join(project, "tables", "merge", "plate=*",
                                  "well=A1", "*.parquet"))[0]
    table = pq.read_table(path)
    table = table.append_column("owner_status", pa.nulls(table.num_rows))
    table = table.append_column("junk", pa.nulls(table.num_rows))
    pq.write_table(table, path)
    import duckdb

    from spacr.store import _fingerprint

    found = _fingerprint(path)
    rel = os.path.relpath(path, project)
    conn = duckdb.connect(os.path.join(project, store.CATALOG))
    conn.execute("UPDATE spacr_files SET sha256 = ?, bytes = ?, mtime_ns = ? "
                 "WHERE path = ?", [found["sha256"], int(found["bytes"]),
                                    int(found["mtime_ns"]), rel])
    conn.close()
    return rel


def test_check_store_finds_null_columns_read_only(tmp_path, capsys):
    project = _store(tmp_path)
    rel = _plant_null_part(project)
    before = _checksums(project)
    assert store.check_store_main([project, "--null-types"]) == 1
    printed = capsys.readouterr().out
    assert f"NULL merge {rel} owner_status -> string" in printed
    assert "junk -> UNDECLARED" in printed
    assert _checksums(project) == before


def test_check_store_apply_repairs_declared_and_leaves_undeclared(tmp_path,
                                                                  capsys):
    project = _store(tmp_path)
    rel = _plant_null_part(project)
    assert store.check_store_main([project, "--null-types", "--apply"]) == 1
    schema = pq.read_schema(os.path.join(project, rel))
    assert schema.field("owner_status").type == pa.string()
    assert pa.types.is_null(schema.field("junk").type)
    left = store.null_type_columns(project)
    assert [(r["column"], r["declared"]) for r in left] == [("junk", None)]
    with store.open(project) as opened:
        assert len(opened.sql('SELECT * FROM "merge"')) == 6


def test_the_module_exports_the_lookup():
    assert "declared" in store_columns.__all__
    assert "check_store_main" in store.__all__
