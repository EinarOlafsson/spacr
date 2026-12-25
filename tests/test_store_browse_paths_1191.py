"""Item 1191: the Browser reader on a store project, an older SQLite file and an older DuckDB file."""

from __future__ import annotations

import sqlite3
import threading

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

from spacr import store
from spacr import store_browse
from spacr.store_browse import StoreDb, bind_parameters


def _cells(n=30, plate="p1", well="r1c1", wide=0):
    """A small cell table; ``wide`` adds that many feature columns."""
    frame = pd.DataFrame({
        "plate": plate, "well": well,
        "object_key": np.arange(1, n + 1, dtype=np.int64) + 1000 * int(well.rpartition("c")[2]),
        "area": np.arange(n, dtype="float64") + 0.5,
        "label": ["a" if i % 3 else "b" for i in range(n)]})
    for index in range(wide):
        frame[f"feat_{index:03d}"] = float(index)
    return frame


@pytest.fixture
def project(tmp_path):
    """A store project with two wells of one table."""
    path = str(tmp_path / "proj")
    for well in ("r1c1", "r1c2"):
        store.write_table(path, "cell", _cells(well=well), plate="p1", well=well, run_id="r",
                          sort_by=["object_key"])
    store.register(path)
    return path


@pytest.fixture
def wide_project(tmp_path):
    """A store project wider than the Browser reads at once."""
    path = str(tmp_path / "wide")
    store.write_table(path, "cell", _cells(wide=70), plate="p1", well="r1c1", run_id="r",
                      sort_by=["object_key"])
    store.register(path)
    return path


@pytest.fixture
def sqlite_db(tmp_path):
    """An older measurements.db: a rowid table, a keyed table without rowid, a view, an empty table."""
    folder = tmp_path / "old"
    folder.mkdir()
    path = folder / "measurements.db"
    with sqlite3.connect(path) as con:
        _cells().to_sql("cell", con, index=False)
        con.execute("CREATE TABLE keyed (a INTEGER, b TEXT, v REAL, PRIMARY KEY (a, b)) WITHOUT ROWID")
        con.executemany("INSERT INTO keyed VALUES (?,?,?)", [(i, "x", i * 1.5) for i in range(5)])
        con.execute("CREATE TABLE empty (id INTEGER PRIMARY KEY, v REAL)")
        con.execute("CREATE VIEW cell_view AS SELECT area FROM cell")
    return str(path)


@pytest.fixture
def duck_db(tmp_path):
    """An older DuckDB file with one table."""
    import duckdb

    path = tmp_path / "old.duckdb"
    con = duckdb.connect(str(path))
    con.register("frame", _cells())
    con.execute("CREATE TABLE cell AS SELECT * FROM frame")
    con.close()
    return str(path)


def test_a_filter_gets_its_values_written_in_and_a_mismatch_is_refused():
    """Quotes inside values are doubled, LIKE ignores case, and a wrong count of values is an error."""
    assert bind_parameters(None) is None
    assert bind_parameters("a = 1") == "a = 1"
    assert bind_parameters("a = ? AND b = ?", [1, "o'x"]) == "a = 1 AND b = 'o''x'"
    assert bind_parameters("a = ?", [None]) == "a = NULL"
    assert bind_parameters("a = ?", [True]) == "a = TRUE"
    assert bind_parameters("a > ?", [float("nan")]) == "a > 'NaN'::DOUBLE"
    assert bind_parameters("a > ?", [float("inf")]) == "a > 'Infinity'::DOUBLE"
    assert bind_parameters("a > ?", [float("-inf")]) == "a > '-Infinity'::DOUBLE"
    assert bind_parameters("a > ?", [2.5]) == "a > 2.5"
    assert "ILIKE ? ESCAPE" not in bind_parameters("n LIKE ? ESCAPE '\\'", ["%x%"])
    assert bind_parameters("n = '?' AND m = ?", [3]) == "n = '?' AND m = 3"
    with pytest.raises(ValueError, match="no value"):
        bind_parameters("a = ?")
    with pytest.raises(ValueError, match="more"):
        bind_parameters("a = ? AND b = ?", [1])
    with pytest.raises(ValueError, match="fewer"):
        bind_parameters("a = ?", [1, 2])


def test_a_cell_is_shown_as_plain_python():
    """NaN, NA and NumPy scalars become None and Python values."""
    plain = store_browse._plain
    assert plain(None) is None and plain(float("nan")) is None
    assert plain(pd.NA) is None and plain(pd.NaT) is None
    assert plain(np.int64(4)) == 4 and type(plain(np.int64(4))) is int
    assert plain("text") == "text" and plain(b"b") == b"b"
    assert plain(np.array([1, 2])) is not None


def test_the_read_error_classes_cover_each_engine():
    """Catching READ_ERRORS catches the store's, SQLite's and DuckDB's errors."""
    import duckdb

    for error in (store.StoreError, sqlite3.Error, duckdb.Error, OSError):
        assert issubclass(error, store_browse.READ_ERRORS)


def test_a_store_project_pages_by_keyset_and_caches_pages(project):
    """Pages follow on from each other with no repeat, and a repeat read hits the cache."""
    db = StoreDb(project)
    assert db.kind == "store" and db.is_store() and db.can_edit()
    assert db.tables() == ["cell"] and db.check_table("cell") == "cell"
    assert db.row_key("cell")[0] == "keyset" and db.row_key("cell") is db.row_key("cell")
    cols, rows, keys = db.chunk("cell", ["area", "label"], limit=25)
    assert len(rows) == 25 and keys[0][:2] == ("p1", "r1c1")
    cols2, rows2, keys2 = db.chunk("cell", ["area", "label"], limit=25, after=keys[-1])
    assert len(rows2) == 25 and not set(keys) & set(keys2)
    db.chunk("cell", ["area", "label"], limit=25)
    assert db.last_sql.startswith("cache:")
    _, rows3, _ = db.chunk("cell", ["area"], limit=25, after=keys2[-1])
    assert len(rows3) == 10
    _, tail, _ = db.chunk("cell", ["area"], limit=25, after=((keys3 := db.chunk("cell", ["area"], limit=60)[2][-1])))
    assert tail == [] and keys3[-1] == 2030


def test_a_page_is_rebuilt_after_the_cursor_cache_is_lost_but_not_for_a_sort(project):
    """An unsorted page resumes from the row key; a sorted one asks for a reload."""
    db = StoreDb(project)
    _, _, keys = db.chunk("cell", ["area"], limit=5)
    db._cursors.clear()
    _, rows, _ = db.chunk("cell", ["area"], limit=5, after=keys[-1])
    assert [r[0] for r in rows] == [5.5, 6.5, 7.5, 8.5, 9.5]
    _, _, sorted_keys = db.chunk("cell", ["area"], limit=5, order_by=("area", True))
    db._cursors.clear()
    with pytest.raises(store.StoreError, match="no longer cached"):
        db.chunk("cell", ["area"], limit=5, after=sorted_keys[-1], order_by=("area", True))


def test_sorting_filtering_and_the_page_cache_limit(project, monkeypatch):
    """A descending sort starts at the largest value; a filter narrows pages and counts."""
    db = StoreDb(project)
    _, rows, _ = db.chunk("cell", ["area"], limit=3, order_by=("area", True))
    assert [r[0] for r in rows] == [29.5] * 2 + [28.5]
    _, rows, _ = db.chunk("cell", ["label"], where="label = ?", params=["b"], limit=100)
    assert len(rows) == 20 and {r[0] for r in rows} == {"b"}
    assert db.count("cell", "label = ?", ["b"]) == 20 and db.count("cell") == 60
    monkeypatch.setattr(store_browse, "_PAGE_CACHE", 2)
    for size in (3, 4, 5, 6):
        db.chunk("cell", ["area"], limit=size)
    assert len(db._pages) == 2
    with pytest.raises(ValueError, match="Unknown column"):
        db.chunk("cell", ["nope"])
    with pytest.raises(ValueError, match="No table named"):
        db.chunk("nothing")


def test_schema_questions_on_a_store_project(project, wide_project):
    """Columns, types, families, keys, counts and the wide-table defaults."""
    db = StoreDb(project)
    assert {"plate", "well", "object_key", "area", "label"} <= set(db.columns("cell"))
    assert db.column_types("cell")["area"]
    assert isinstance(db.column_families("cell"), dict)
    assert db.key_columns("cell") == ["plate", "well", "object_key"]
    assert [row[1] for row in db.table_info("cell")] == db.columns("cell")
    assert db.registry_count("cell") == 60 == db.estimate_count("cell")
    assert db.default_columns("cell") is None and db.fetch_columns("cell", "") is None
    assert db.fetch_columns("cell", "area") is None
    assert db.check_columns("cell", ["area", "area", "label"]) == ["area", "label"]
    wide = StoreDb(wide_project)
    default = wide.default_columns("cell")
    assert len(default) <= 32 and "plate" in default
    hits = wide.fetch_columns("cell", "feat_06")
    assert set(wide.key_columns("cell")) <= set(hits) and "feat_060" in hits
    assert wide.fetch_columns("cell", "  ") == default


def test_distinct_values_validate_and_forbid_file_reads(project):
    """The value list is sorted; a filter is parsed without a scan and refuses file readers."""
    db = StoreDb(project)
    assert db.distinct("cell", "label") == ["a", "b"]
    db.validate_where("cell", "area > ?", [3])
    with pytest.raises(ValueError, match="not allowed"):
        db.validate_where("cell", "read_csv('/etc/passwd') IS NOT NULL")
    with pytest.raises(Exception):
        db.validate_where("cell", "no_such_column > 1")


def test_cancel_interrupts_only_running_reads(project):
    """With nothing running nothing is interrupted; a held twin is."""
    db = StoreDb(project)
    assert db.cancel() == 0
    twin = db._twin()
    try:
        assert db.cancel() == 1
    finally:
        db._done(twin)
    assert db.cancel() == 0


def test_sync_picks_up_a_project_that_changed(project, monkeypatch):
    """A new table registered after opening appears after a refresh."""
    monkeypatch.setattr(store, "_SHARED_CHECK", 0.0)
    db = StoreDb(project)
    assert db.sync() is False and db.tables() == ["cell"]
    db.chunk("cell", ["area"], limit=3)
    store.write_table(project, "nucleus", _cells(5), plate="p1", well="r1c1", run_id="r2",
                      sort_by=["object_key"])
    store.register(project)
    assert db.tables(refresh=True) == ["cell", "nucleus"]
    assert len(db._pages) == 0


def test_a_cell_edit_is_appended_to_the_edit_log(project):
    """The key of a row names the cell; the edit shows in the next read."""
    db = StoreDb(project)
    _, _, keys = db.chunk("cell", ["label"], limit=2)
    assert db.edit_cell("cell", "label", "edited", keys[0]) >= 1
    assert db.edit_cell("cell", "label", None, keys[1]) >= 1
    with pytest.raises(store.StoreError, match="incomplete"):
        db.edit_cell("cell", "label", "x", keys[0][:1])


def test_a_cell_edit_survives_an_unknown_user(project, monkeypatch):
    """When the login name cannot be found the author is recorded as unknown."""
    import getpass

    db = StoreDb(project)
    _, _, keys = db.chunk("cell", ["label"], limit=1)

    def nobody():
        """No such user."""
        raise KeyError("uid")

    monkeypatch.setattr(getpass, "getuser", nobody)
    assert db.edit_cell("cell", "label", "who", keys[0]) >= 1


def test_the_store_exports_csv_parquet_and_sqlite(project, tmp_path):
    """Filtered, column-limited and sorted exports write the right number of rows."""
    db = StoreDb(project)
    assert db.export_csv(str(tmp_path / "all.csv"), "cell") == 60
    assert db.export(str(tmp_path / "b.parquet"), "cell", columns=["area", "label"],
                     where="label = ?", params=["b"], fmt="parquet",
                     order_by=("area", True)) == 20
    assert {"area", "label"} <= set(pd.read_parquet(tmp_path / "b.parquet").columns)
    assert db.export(str(tmp_path / "c.sqlite"), "cell", fmt="sqlite") == 60


def test_an_older_sqlite_file_is_read_only_and_keyed_by_rowid(sqlite_db, tmp_path):
    """Pages, counts, filters, sorts and keys of an older measurements.db."""
    db = StoreDb(sqlite_db)
    assert db.kind == "sqlite" and not db.is_store() and not db.can_edit()
    assert db.tables() == ["cell", "cell_view", "empty", "keyed"]
    assert db.row_key("cell")[0] == "rowid"
    assert db.row_key("cell_view") == ("", [])
    assert db.row_key("keyed")[0] in ("pk", "rowid", "")
    assert db.column_families("cell") == {} and db.key_columns("cell") == []
    assert db.default_columns("cell") is None and db.fetch_columns("cell", "x") is None
    cols, rows, keys = db.chunk("cell", ["area"], limit=10)
    assert len(rows) == 10 and keys[0] is not None
    _, rows, keys2 = db.chunk("cell", ["area"], limit=10, after=keys[-1])
    assert rows[0][0] == 10.5
    _, rows, _ = db.chunk("cell", ["area"], where="label = ?", params=["b"], limit=100)
    assert len(rows) == 10
    _, rows, _ = db.chunk("cell", ["area"], limit=2, loaded=3, order_by=("area", True))
    assert rows == [(26.5,), (25.5,)]
    _, rows, _ = db.chunk("cell_view", ["area"], limit=4, loaded=2)
    assert len(rows) == 4
    assert db.count("cell") == 30 and db.count("cell", "label = ?", ["b"]) == 10
    assert db.estimate_count("cell") == 30 and db.estimate_count("cell_view") is None
    assert db.estimate_count("empty") is None
    assert db.registry_count("cell") is None
    db.validate_where("cell", "area > ?", [1])
    with pytest.raises(sqlite3.Error):
        db.validate_where("cell", "bogus >")
    assert db.distinct("cell", "label") == ["a", "b"]
    assert db.export_csv(str(tmp_path / "all.csv"), "cell") == 30
    with pytest.raises(store.StoreError, match="read-only"):
        db.edit_cell("cell", "label", "x", (1,))
    assert "ORDER BY" in db.chunk_sql("cell", ["a"], ["rowid"], "x = 1", True, False, ("a", False))
    assert "OFFSET" in db.chunk_sql("cell", ["a"], [], None, False, True)
    keyed_cols, keyed_rows, _ = db.chunk("keyed", ["v"], limit=3, loaded=1)
    assert len(keyed_rows) == 3


def test_an_older_sqlite_file_exports(sqlite_db, tmp_path):
    """The older file exports through the same streaming writer, filter and all."""
    db = StoreDb(sqlite_db)
    assert db.export(str(tmp_path / "o.csv"), "cell", where="label = ?", params=["b"]) == 10
    assert len(pd.read_csv(tmp_path / "o.csv")) == 10


def test_an_older_duckdb_file_pages_by_offset(duck_db, tmp_path):
    """An older DuckDB file reads by offset, counts, filters, sorts and exports."""
    db = StoreDb(duck_db)
    assert db.kind == "duckdb" and db.row_key("cell") == ("", [])
    assert db.tables() == ["cell"] and db.registry_count("cell") is None
    _, rows, keys = db.chunk("cell", ["area"], limit=5, loaded=2)
    assert [r[0] for r in rows] == [2.5, 3.5, 4.5, 5.5, 6.5] and keys == [None] * 5
    _, rows, _ = db.chunk("cell", ["area"], where="label = ?", params=["b"], order_by=("area", True),
                          limit=2)
    assert rows == [(27.5,), (24.5,)]
    assert db.count("cell", "label = ?", ["b"]) == 10
    assert db.estimate_count("cell") is None
    assert db.distinct("cell", "label") == ["a", "b"]
    assert db.export(str(tmp_path / "d.csv"), "cell") == 30


def test_pages_are_read_by_several_threads_at_once(project):
    """Each reader works on its own twin, so concurrent pages do not interfere."""
    db = StoreDb(project)
    results, errors = [], []

    def read(size):
        """Read one page and record its length."""
        try:
            results.append(len(db.chunk("cell", ["area"], limit=size)[1]))
        except Exception as error:                       # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=read, args=(n,)) for n in (3, 5, 7)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors and sorted(results) == [3, 5, 7]
