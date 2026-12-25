"""Native tables of a measurement store: sealed at run end, unsealed before a write.

A store keeps each table as Parquet parts under ``tables/<table>/plate=<P>/well=<W>/``
and a catalog, ``spacr.duckdb``, whose views read them. :func:`seal` copies
every table into a native DuckDB table inside the catalog, in the order its
view reads the parts, checks that the native table holds exactly the rows of
the view, and removes the parts: the store is then one ``spacr.duckdb``. A
table's catalog view reads its native table, so a reader sees the same rows
in the same order before and after.

Readers hold the catalog only while a read runs (:class:`spacr.store.Store`
attaches it read-only per read), so an open reader between reads never stops
a writer. A write to a sealed table first puts the table back as Parquet
parts (:func:`unseal`, with each part's own schema, so a float16 column is
float16 again); the run that wrote it seals it again at its end.

Catalog records:

* ``spacr_files`` holds one row of kind ``sealed`` per table, plate and well,
  with its row count, in place of the part rows;
* ``spacr_sealed_files`` keeps each sealed part's ``spacr_files`` row, its
  number and its Arrow schema, so :func:`unseal` writes the same parts back.
"""
from __future__ import annotations

import base64
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence

#: Prefix of the native table that holds a sealed table's rows.
NATIVE_PREFIX = "spacr_sealed__"

#: ``spacr_files.kind`` of a sealed table's rows.
SEALED_KIND = "sealed"

#: Catalog table of the sealed parts' records.
SEALED_FILES = "spacr_sealed_files"

#: Columns of a native table that name the part and row each row came from.
PART_COLUMN = "_spacr_part"
ROW_COLUMN = "_spacr_row"

#: The alias a reader attaches the catalog under for one read.
ATTACHED = "spacr_sealed"


def native_name(table: str) -> str:
    """The native table holding the rows of sealed ``table``.

    :param table: the store table name.
    """
    return f"{NATIVE_PREFIX}{table}"


def native_select(table: str, schema: Optional[str] = None) -> str:
    """The SELECT reading sealed ``table`` without the bookkeeping columns.

    The native table was filled in the order its view read the parts, and a
    DuckDB scan keeps insertion order, so the rows come in that order.

    :param table: the store table.
    :param schema: the attached catalog's alias, or None inside the catalog.
    """
    from .store import _ident

    name = _ident(native_name(table))
    where = f"{_ident(schema)}.{name}" if schema else name
    return f"SELECT * EXCLUDE ({PART_COLUMN}, {ROW_COLUMN}) FROM {where}"


def sealed_tables(conn) -> List[str]:
    """The sealed tables a catalog connection holds.

    :param conn: an open DuckDB connection to the catalog.
    """
    try:
        return [r[0] for r in conn.execute(
            "SELECT DISTINCT table_name FROM spacr_files WHERE kind = ? "
            "ORDER BY table_name", [SEALED_KIND]).fetchall()]
    except Exception:
        return []


def is_sealed(project: Any) -> bool:
    """True when the store holds a sealed table.

    :param project: the store folder.
    """
    from . import store

    catalog = os.path.join(store._store_root(project), store.CATALOG)
    if not os.path.isfile(catalog):
        return False
    conn = store._connect(catalog, read_only=True)
    try:
        return bool(sealed_tables(conn))
    finally:
        conn.close()


def _was_sealed(root: str) -> bool:
    """True when the store was sealed before and not unsealed with :func:`_unseal_for_good`.

    Sealing makes :data:`SEALED_FILES`; a write that unseals tables empties
    it and leaves it, so a run knows at its end to seal the store again.
    """
    from . import store

    conn = store._connect(os.path.join(root, store.CATALOG), read_only=True)
    try:
        return bool(conn.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = ?",
            [SEALED_FILES]).fetchone()[0])
    finally:
        conn.close()


_SEALED_DDL = (f"CREATE TABLE IF NOT EXISTS {SEALED_FILES} (part INTEGER, "
               "schema_b64 VARCHAR, record VARCHAR)")


def _file_rows(conn, table: str) -> List[Dict[str, Any]]:
    """The ``spacr_files`` part rows of ``table``, in view order."""
    cursor = conn.execute(
        "SELECT * FROM spacr_files WHERE table_name = ? AND kind = 'parquet' "
        "ORDER BY plate, well, path", [table])
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def _row_copied(conn) -> set:
    """Tables with a row-major copy (``kind = 'zarr'``), which stay as parts."""
    from .store import _ROWS

    return {str(r[0])[:-len(_ROWS)] for r in conn.execute(
        "SELECT DISTINCT table_name FROM spacr_files WHERE kind = 'zarr'").fetchall()
        if str(r[0]).endswith(_ROWS)}


def seal(project: Any, tables: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Copy each table of a store into a native table of its catalog and remove its parts.

    Under the register lock, in one catalog transaction per call: each
    table's rows are copied in the order its view reads them, the copy is
    checked row for row against the view (``EXCEPT ALL`` both ways, and the
    row count), the part records are kept in :data:`SEALED_FILES` and the
    view is pointed at the native table. The parts are removed after the
    commit. A table with a row-major copy stays as parts.

    :param project: the store folder (``<run>/measurements``).
    :param tables: the tables to seal; every table held as parts when None.
    :returns: ``{"sealed": [tables], "rows": n, "parts": n, "kept": [tables]}``.
    :raises spacr.store.StoreError: when a copy differs from its view;
        nothing is then changed.
    """
    import pyarrow.parquet as pq

    from . import store

    root = store._store_root(project)
    done: Dict[str, Any] = {"sealed": [], "rows": 0, "parts": 0, "kept": []}
    removed: List[str] = []
    with store._register_lock(root):
        conn = store._connect(os.path.join(root, store.CATALOG))
        try:
            conn.execute("BEGIN TRANSACTION")
            conn.execute(_SEALED_DDL)
            conn.execute(f"SET file_search_path = {store._literal(root)}")
            copied = _row_copied(conn)
            names = sorted({r[0] for r in conn.execute(
                "SELECT DISTINCT table_name FROM spacr_files WHERE kind = 'parquet'"
            ).fetchall()})
            if tables is not None:
                names = [n for n in names if n in set(tables)]
            for name in names:
                if name in copied:
                    done["kept"].append(name)
                    continue
                rows = _file_rows(conn, name)
                paths = [os.path.join(root, r["path"]) for r in rows]
                total = _seal_table(conn, store, name, rows, paths)
                for number, (row, path) in enumerate(zip(rows, paths)):
                    schema = pq.read_schema(path)
                    conn.execute(f"INSERT INTO {SEALED_FILES} VALUES (?, ?, ?)", [
                        number, base64.b64encode(schema.serialize().to_pybytes()).decode(),
                        _record_text(row)])
                conn.execute("DELETE FROM spacr_files WHERE table_name = ? AND "
                             "kind = 'parquet'", [name])
                _insert_sealed_rows(conn, name, rows)
                _point_view(conn, name)
                removed.extend(paths)
                done["sealed"].append(name)
                done["rows"] += total
                done["parts"] += len(rows)
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
    for path in removed:
        store._remove(path)
        _prune_empty(os.path.dirname(path), os.path.join(root, "tables"))
    return done


def _record_text(row: Dict[str, Any]) -> str:
    """One ``spacr_files`` row as JSON text."""
    import json

    return json.dumps(row, default=str, sort_keys=True)


def _part_source(path: str) -> str:
    """The ``read_parquet`` expression over one part, with its row number."""
    from .store import _literal

    return (f"read_parquet([{_literal(path)}], hive_partitioning = true, "
            f"hive_types = {{'plate': VARCHAR, 'well': VARCHAR}}, "
            f"filename = true, file_row_number = true)")


def _seal_table(conn, store, name: str, rows, paths) -> int:
    """Create the native table of ``name`` one part at a time and check it; returns its rows.

    The table is created from the first part, read with the columns of
    all parts united, then each later part is inserted by column name in
    part order (not created empty and filled in the same transaction: DuckDB
    2.0.0 then loses the inserted rows). Each part is checked against
    its own rows (``EXCEPT ALL`` both ways, and the row count) before the
    next part is read, so the memory peak is that of one part and not of
    the whole table. The rows and their order are those of reading every
    part through the view, each row keeping its part number and row number.
    """
    from .store import StoreError

    native = store._ident(native_name(name))
    same = store._uniform([r.get("schema_digest") for r in rows])
    listed = ", ".join(store._literal(p) for p in paths)
    united = (f"read_parquet([{listed}], hive_partitioning = true, "
              f"hive_types = {{'plate': VARCHAR, 'well': VARCHAR}}, "
              f"union_by_name = {'false' if same else 'true'}, "
              f"filename = true, file_row_number = true)")
    conn.execute(f"DROP TABLE IF EXISTS {native}")
    columns: List[str] = []
    total = 0
    for number, path in enumerate(paths):
        if number == 0:
            conn.execute(
                f"CREATE TABLE {native} AS SELECT * EXCLUDE (filename, file_row_number), "
                f"CAST(0 AS INTEGER) AS {PART_COLUMN}, "
                f"file_row_number AS {ROW_COLUMN} FROM {united} "
                f"WHERE filename = {store._literal(path)}")
            columns = [d[0] for d in conn.execute(
                f"SELECT * EXCLUDE ({PART_COLUMN}, {ROW_COLUMN}) FROM {native} LIMIT 0"
            ).description]
        else:
            conn.execute(
                f"INSERT INTO {native} BY NAME SELECT * EXCLUDE (filename, file_row_number), "
                f"CAST({number} AS INTEGER) AS {PART_COLUMN}, "
                f"file_row_number AS {ROW_COLUMN} FROM {_part_source(path)}")
        view = f"SELECT * FROM {store._source([path], uniform=True)}"
        own = [d[0] for d in conn.execute(f"{view} LIMIT 0").description]
        ident = ", ".join(store._ident(c) for c in own)
        sealed = f"SELECT {ident} FROM {native} WHERE {PART_COLUMN} = {number}"
        expected = conn.execute(f"SELECT count(*) FROM ({view})").fetchone()[0]
        found = conn.execute(
            f"SELECT count(*) FROM {native} WHERE {PART_COLUMN} = {number}").fetchone()[0]
        extra = conn.execute(f"SELECT count(*) FROM ({sealed} EXCEPT ALL {view})").fetchone()[0]
        lost = conn.execute(f"SELECT count(*) FROM ({view} EXCEPT ALL {sealed})").fetchone()[0]
        other = [c for c in columns if c not in own]
        stray = 0
        if other:
            filled = " OR ".join(f"{store._ident(c)} IS NOT NULL" for c in other)
            stray = conn.execute(
                f"SELECT count(*) FROM {native} WHERE {PART_COLUMN} = {number} "
                f"AND ({filled})").fetchone()[0]
        if expected != found or extra or lost or stray:
            raise StoreError(f"sealing {name}: the native table holds {found} rows "
                             f"({extra + stray} not in the parts, {lost} missing) for the "
                             f"{expected} rows of part {path}; nothing was changed")
        total += int(found)
    return total


def _insert_sealed_rows(conn, name: str, parts: Sequence[Dict[str, Any]] = ()) -> None:
    """One ``spacr_files`` row of kind ``sealed`` per plate and well of ``name``.

    A plate and well whose parts hold no rows gets a row too, with 0 rows,
    so a table written empty (a well whose earlier rows were all cleared)
    is still a table of the store after sealing, as it was before.

    :param parts: the ``spacr_files`` part rows the table was sealed from.
    """
    from .store import CATALOG, _ident

    native = native_name(name)
    counts = {(str(r["plate"]), str(r["well"])): 0 for r in parts
              if r.get("plate") is not None and r.get("well") is not None}
    counts.update({(str(plate), str(well)): int(count) for plate, well, count in conn.execute(
        f"SELECT plate, well, count(*) FROM {_ident(native)} GROUP BY plate, well").fetchall()})
    for (plate, well), count in sorted(counts.items()):
        conn.execute(
            "INSERT INTO spacr_files (path, table_name, kind, plate, well, rows) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [f"{CATALOG}#{native}#{plate}/{well}", name, SEALED_KIND, str(plate),
             str(well), int(count)])


def _point_view(conn, name: str) -> None:
    """Point the catalog view of ``name`` at its native table."""
    from .store import _ident

    conn.execute(f"CREATE OR REPLACE VIEW {_ident(name)} AS {native_select(name)}")


def _prune_empty(folder: str, stop: str) -> None:
    """Remove ``folder`` and its empty parents up to ``stop``."""
    while folder.startswith(stop) and folder != stop and os.path.isdir(folder):
        if os.listdir(folder):
            return
        os.rmdir(folder)
        folder = os.path.dirname(folder)


def unseal(project: Any, tables: Optional[Iterable[str]] = None) -> List[str]:
    """Put sealed tables back as Parquet parts, under the register lock.

    :param project: the store folder.
    :param tables: the tables to unseal; every sealed table when None.
    :returns: the tables unsealed.
    """
    from . import store

    root = store._store_root(project)
    if not is_sealed(root):
        return []
    with store._register_lock(root):
        return unseal_locked(root, tables)


def unseal_locked(root: str, tables: Optional[Iterable[str]] = None) -> List[str]:
    """:func:`unseal` for a caller that holds the register lock.

    Each part is written again from its native rows, in their order, with
    the part's own Arrow schema, under a temporary name; the catalog then
    gets the part rows back (with the new files' fingerprints), loses the
    sealed rows and the native table, and its view reads the parts. A
    failure removes the written files and changes nothing.

    :param root: the store folder.
    :param tables: the tables to unseal; every sealed table when None.
    :returns: the tables unsealed.
    """
    import json

    import pyarrow as pa

    from . import store

    catalog = os.path.join(root, store.CATALOG)
    if not is_sealed(root):
        return []
    conn = store._connect(catalog)
    written: List[str] = []
    done: List[str] = []
    try:
        names = sealed_tables(conn)
        if tables is not None:
            wanted = set(tables)
            names = [n for n in names if n in wanted]
        if not names:
            return []
        records = [(int(p), s, json.loads(r)) for p, s, r in conn.execute(
            f"SELECT part, schema_b64, record FROM {SEALED_FILES}").fetchall()]
        plans = []
        for name in names:
            mine = sorted(((p, s, r) for p, s, r in records if r["table_name"] == name),
                          key=lambda item: item[0])
            native = store._ident(native_name(name))
            for part, schema_b64, record in mine:
                schema = pa.ipc.read_schema(pa.py_buffer(base64.b64decode(schema_b64)))
                data = store._arrow_of(
                    conn, f"SELECT * EXCLUDE ({PART_COLUMN}, {ROW_COLUMN}) FROM {native} "
                    f"WHERE {PART_COLUMN} = ? ORDER BY {ROW_COLUMN}", [part])
                data = pa.Table.from_arrays(
                    [_restored_column(data, f) for f in schema], schema=schema)
                path = os.path.join(root, record["path"])
                if os.path.exists(path):
                    stem = os.path.splitext(record["path"])[0]
                    record = dict(record, path=f"{stem}.sealed-{part}.parquet")
                    path = os.path.join(root, record["path"])
                os.makedirs(os.path.dirname(path), exist_ok=True)
                temporary = f"{path}.unseal-tmp"
                store._write_parquet_file(temporary, data)
                written.append(temporary)
                plans.append((name, record, path, temporary))
        conn.execute("BEGIN TRANSACTION")
        for name, record, path, temporary in plans:
            os.replace(temporary, path)
            written[written.index(temporary)] = path
            found = store._fingerprint(path)
            record = dict(record, **found, content_digest=found["sha256"])
            columns = [c for c in record if c in _file_columns(conn)]
            conn.execute(
                f"INSERT INTO spacr_files ({', '.join(store._ident(c) for c in columns)}) "
                f"VALUES ({', '.join('?' for _ in columns)})",
                [record[c] for c in columns])
        for name in names:
            conn.execute("DELETE FROM spacr_files WHERE table_name = ? AND kind = ?",
                         [name, SEALED_KIND])
            conn.execute(f"DELETE FROM {SEALED_FILES} WHERE "
                         "json_extract_string(record, '$.table_name') = ?", [name])
            conn.execute(f"DROP TABLE IF EXISTS {store._ident(native_name(name))}")
        store._rebuild_views(conn, root, names)
        conn.execute("COMMIT")
        done = names
    except BaseException:
        try:
            conn.execute("ROLLBACK")
        except Exception:
            pass
        for path in written:
            if path.endswith(".unseal-tmp"):
                store._remove(path)
        raise
    finally:
        conn.close()
    return done


def _rewrite_catalog(root: str) -> None:
    """Write the catalog again as a file without the space its dropped tables held.

    DuckDB keeps that space inside the file. The new file is made beside the
    old one, its tables and views are compared with it, and it takes the old
    one's name in one step; a difference or an error leaves the old file.

    :param root: the store folder, whose register lock the caller holds.
    :raises spacr.store.StoreError: when the copy differs.
    """
    from . import store

    catalog = os.path.join(root, store.CATALOG)
    temporary = f"{catalog}.rewrite-tmp"
    store._remove(temporary)
    conn = store._connect()
    try:
        conn.execute(f"SET file_search_path = {store._literal(root)}")
        conn.execute(f"ATTACH {store._literal(catalog)} AS old (READ_ONLY)")
        conn.execute(f"ATTACH {store._literal(temporary)} AS new")
        conn.execute("COPY FROM DATABASE old TO new")
        listed = ("SELECT {kind}_name, sql FROM duckdb_{kind}s() WHERE database_name = '{base}' "
                  "AND NOT internal ORDER BY ALL")
        same = all(
            conn.execute(listed.format(kind=kind, base="old")).fetchall()
            == conn.execute(listed.format(kind=kind, base="new")).fetchall()
            for kind in ("table", "view"))
        for (name, _sql) in conn.execute(listed.format(kind="table", base="old")).fetchall():
            table = store._ident(name)
            for first, second in (("old", "new"), ("new", "old")):
                same = same and not conn.execute(
                    f"SELECT count(*) FROM (SELECT * FROM {first}.main.{table} EXCEPT ALL "
                    f"SELECT * FROM {second}.main.{table})").fetchone()[0]
        if not same:
            raise store.StoreError(f"{temporary} differs from {catalog}; the catalog was not "
                                   "replaced")
        conn.execute("DETACH new")
        conn.close()
        store._fsync(temporary)
        os.replace(temporary, catalog)
        store._fsync_dir(root)
    finally:
        conn.close()
        store._remove(temporary)
        store._remove(f"{temporary}.wal")


def _unseal_for_good(project: Any) -> Dict[str, Any]:
    """Put every sealed table back as Parquet parts and stop sealing the store.

    The parts are written beside the sealed tables before those are dropped,
    so the disk needs room for both; it is checked first, against the size of
    the catalog file. The record that the store was sealed is dropped too, so
    a later run leaves it unsealed, and the catalog file is made small again.

    :param project: the run folder or its store folder.
    :returns: ``{"store", "unsealed": [tables], "bytes_before", "bytes_after"}``,
        the sizes being those of the catalog file.
    :raises spacr.store.StoreError: when the disk has too little free space;
        nothing is then changed.
    """
    import shutil

    from . import store

    root = os.path.abspath(os.fspath(project))
    inside = os.path.join(root, "measurements")
    if not os.path.isfile(os.path.join(root, store.CATALOG)) and os.path.isdir(inside):
        root = inside
    root = store._store_root(root)
    catalog = os.path.join(root, store.CATALOG)
    before = os.path.getsize(catalog)
    done: List[str] = []
    if is_sealed(root):
        free = shutil.disk_usage(root).free
        if free < before:
            raise store.StoreError(
                f"unsealing {root} needs {before / 1e9:.1f} GB of free disk space and "
                f"{free / 1e9:.1f} GB is free; nothing was changed")
        done = unseal(root)
    with store._register_lock(root):
        conn = store._connect(catalog)
        try:
            conn.execute(f"DROP TABLE IF EXISTS {SEALED_FILES}")
            conn.execute("FORCE CHECKPOINT")
            total, unused = conn.execute(
                "SELECT total_blocks, free_blocks FROM pragma_database_size()").fetchone()
        finally:
            conn.close()
        if unused * 2 > total:
            _rewrite_catalog(root)
    return {"store": root, "unsealed": done, "bytes_before": before,
            "bytes_after": os.path.getsize(catalog)}


def _restored_column(data, field):
    """The column ``field`` of an unsealed part, in the part's own Arrow type.

    The native table holds a column a part stored as Arrow ``null`` (every
    value missing) as INTEGER, and Arrow has no cast from an integer to
    ``null``; such a column, which holds only nulls, is rebuilt as nulls.

    :param data: the part's rows read from the native table.
    :param field: one field of the part's stored schema.
    :raises spacr.store.StoreError: when a ``null`` column holds a value.
    """
    import pyarrow as pa

    from .store import StoreError

    if field.name not in data.column_names:
        return pa.nulls(data.num_rows, field.type)
    column = data.column(field.name)
    if pa.types.is_null(field.type) and not pa.types.is_null(column.type):
        if column.null_count != len(column):
            raise StoreError(f"unsealing: column {field.name} was stored as null "
                             "but its native copy holds values")
        return pa.nulls(data.num_rows, field.type)
    return column.cast(field.type)


def _file_columns(conn) -> Sequence[str]:
    """The columns of ``spacr_files``."""
    return [r[0] for r in conn.execute("DESCRIBE spacr_files").fetchall()]
