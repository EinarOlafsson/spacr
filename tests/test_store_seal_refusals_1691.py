"""What sealing and unsealing do when a table, a part or the catalog is not the usual one."""
from __future__ import annotations

import glob
import os

import duckdb
import numpy as np
import pandas as pd
import pytest

from spacr import store, store_seal
from tests.test_store_seal import _build, _frame, _parts, _read


@pytest.fixture
def root(tmp_path):
    folder = str(tmp_path / "measurements")
    _build(folder)
    return folder


def _catalog(root):
    return os.path.join(root, store.CATALOG)


def test_a_table_with_a_row_major_copy_stays_as_parts(root, monkeypatch):
    monkeypatch.setattr(store_seal, "_row_copied", lambda conn: {"cells"})
    before = _read(root)
    done = store_seal.seal(root)
    assert done["kept"] == ["cells"] and "cells" not in done["sealed"]
    assert "nucleus" in done["sealed"]
    assert _parts(root) and all("cells" in path for path in _parts(root))
    pd.testing.assert_frame_equal(_read(root), before)


def test_a_part_without_a_column_of_the_others_is_sealed_and_comes_back(root):
    wider = _frame(20).assign(cell_extra=np.arange(50, dtype=np.float32))
    store.write_table(root, "cells", wider, plate="p1", well="C3", adds_columns=("cell_extra",))
    store.register(root, run={"run_id": "r2", "settings": {}})
    before = _read(root)
    store_seal.seal(root)
    pd.testing.assert_frame_equal(_read(root), before)
    assert before["cell_extra"].isna().sum() == 150
    store_seal.unseal(root)
    pd.testing.assert_frame_equal(_read(root), before)


def _older_store(root):
    """A store as an earlier version left it: the part of well A1 lacks a column that C3 has."""
    import pyarrow.parquet as pq

    wider = _frame(20).assign(cell_extra=np.arange(50, dtype=np.float32))
    store.write_table(root, "cells", wider, plate="p1", well="C3", adds_columns=("cell_extra",))
    store.register(root, run={"run_id": "r2", "settings": {}})
    conn = duckdb.connect(_catalog(root))
    ((name,),) = conn.execute("SELECT path FROM spacr_files WHERE table_name = 'cells' "
                              "AND kind = 'parquet' AND path LIKE '%well=A1/%'").fetchall()
    part = os.path.join(root, name)
    table = pq.read_table(part, partitioning=None)
    pq.write_table(table.drop_columns([c for c in ("cell_extra",) if c in table.column_names]), part)
    conn.execute("UPDATE spacr_files SET schema_digest = 'older' WHERE path = ?", [name])
    conn.close()


def test_a_part_of_an_older_store_that_lacks_a_column_is_sealed(root):
    _older_store(root)
    assert store_seal.seal(root, tables=["cells"])["rows"] == 200
    after = _read(root)
    assert after["cell_extra"].notna().sum() == 50 and set(after[after["cell_extra"].notna()]["well"]) == {"C3"}


def test_a_value_in_a_column_the_part_lacks_refuses_the_seal(root, monkeypatch):
    """The part has no such column, so comparing its own columns alone would not find the value."""
    _older_store(root)
    parts = _parts(root)
    connect, native = store._connect, store._ident(store_seal.native_name("cells"))

    class Stray:
        """A catalog connection that puts a value into ``cell_extra`` after the first part is copied."""

        def __init__(self, conn):
            self._conn = conn

        def execute(self, sql, *args):
            result = self._conn.execute(sql, *args)
            if sql.startswith(f"CREATE TABLE {native} "):
                self._conn.execute(f"UPDATE {native} SET cell_extra = 1")
            return result

        def __getattr__(self, name):
            return getattr(self._conn, name)

    monkeypatch.setattr(store, "_connect", lambda *a, **k: Stray(connect(*a, **k)))
    with pytest.raises(store.StoreError, match="nothing was changed"):
        store_seal.seal(root, tables=["cells"])
    monkeypatch.undo()
    assert _parts(root) == parts and not store_seal.is_sealed(root)


def test_an_unseal_that_cannot_write_a_part_leaves_no_temporary_file(root, monkeypatch):
    store_seal.seal(root)
    before = _read(root)
    real, calls = store._write_parquet_file, []

    def full_disk(path, data, *args, **kwargs):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("No space left on device")
        return real(path, data, *args, **kwargs)

    monkeypatch.setattr(store, "_write_parquet_file", full_disk)
    with pytest.raises(OSError, match="No space left"):
        store_seal.unseal(root)
    monkeypatch.undo()
    assert len(calls) == 2 and _parts(root) == []
    assert not glob.glob(os.path.join(root, "**", "*.unseal-tmp"), recursive=True)
    assert store_seal.is_sealed(root)
    pd.testing.assert_frame_equal(_read(root), before)


@pytest.mark.parametrize("seal", [False, True])
def test_the_rewritten_catalog_reads_the_same_and_is_not_larger(root, seal):
    if seal:
        store_seal.seal(root)
    before = {t: _read(root, t) for t in ("cells", "nucleus")}
    conn = duckdb.connect(_catalog(root))
    conn.execute("CREATE TABLE filler AS SELECT random() AS a, random() AS b FROM range(500000)")
    conn.execute("CHECKPOINT")
    conn.execute("DROP TABLE filler")
    conn.close()
    size = os.path.getsize(_catalog(root))
    store_seal._rewrite_catalog(root)
    assert os.path.getsize(_catalog(root)) <= size
    for table, frame in before.items():
        pd.testing.assert_frame_equal(_read(root, table), frame)
    store.write_table(root, "cells", _frame(7), plate="p1", well="D4")
    store.register(root, run={"run_id": "r2", "settings": {}})
    assert len(_read(root)) == 200
    assert not [name for name in os.listdir(root) if "tmp" in name]


def test_a_rewritten_catalog_that_differs_is_not_used(root, monkeypatch):
    with open(_catalog(root), "rb") as handle:
        before = handle.read()
    connect = store._connect

    class Loses:
        """A connection whose copy of the catalog loses the rows of ``spacr_files``."""

        def __init__(self, conn):
            self._conn = conn

        def execute(self, sql, *args):
            result = self._conn.execute(sql, *args)
            if sql.startswith("COPY FROM DATABASE"):
                self._conn.execute("DELETE FROM new.main.spacr_files")
            return result

        def __getattr__(self, name):
            return getattr(self._conn, name)

    monkeypatch.setattr(store, "_connect", lambda *a, **k: Loses(connect(*a, **k)))
    with pytest.raises(store.StoreError, match="was not replaced"):
        store_seal._rewrite_catalog(root)
    monkeypatch.undo()
    with open(_catalog(root), "rb") as handle:
        assert handle.read() == before
    assert not [name for name in os.listdir(root) if "tmp" in name]


def test_unsealing_for_good_rewrites_a_catalog_that_is_mostly_free_space(root, monkeypatch):
    store_seal.seal(root)
    before = _read(root)
    connect, rewritten = store._connect, []
    real = store_seal._rewrite_catalog

    class MostlyFree:
        """A connection to a catalog file that reports more than half of its blocks as free."""

        def __init__(self, conn):
            self._conn = conn

        def execute(self, sql, *args):
            if "pragma_database_size" in sql:
                return self._conn.execute("SELECT 10, 6")
            return self._conn.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._conn, name)

    monkeypatch.setattr(store, "_connect", lambda *a, **k: MostlyFree(connect(*a, **k)))
    monkeypatch.setattr(store_seal, "_rewrite_catalog",
                        lambda folder: (rewritten.append(folder), real(folder)))
    done = store_seal._unseal_for_good(root)
    monkeypatch.undo()
    assert rewritten == [root] and {"cells", "nucleus"} <= set(done["unsealed"])
    assert not store_seal.is_sealed(root)
    pd.testing.assert_frame_equal(_read(root), before)


def test_a_column_the_native_table_lacks_comes_back_as_nulls():
    import pyarrow as pa

    out = store_seal._restored_column(pa.table({"a": [1, 2, 3]}), pa.field("b", pa.float32()))
    assert out.type == pa.float32() and out.null_count == len(out) == 3
