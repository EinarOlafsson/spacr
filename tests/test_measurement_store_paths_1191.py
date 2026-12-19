"""Item 1191: ``spacr.measurement_store`` on the paths its round-trip tests leave out.

Every test builds a small project folder and calls the real store; nothing is mocked.
"""
from __future__ import annotations

import os
import sqlite3

import numpy as np
import pandas as pd
import pytest

from spacr import measurement_store as ms
from spacr import store


def _cells(field, n, column="c1", extra=False, plate="plate1"):
    """``n`` cell rows of one field, with the columns Measure writes."""
    frame = pd.DataFrame({
        "object_label": np.arange(1, n + 1), "plateID": plate, "rowID": "r1",
        "columnID": column, "fieldID": f"f{field}",
        "prcf": f"{plate}_r1_{column}_f{field}",
        "file_name": f"{plate}_r1{column}_{field}",
        "cell_area": np.linspace(100.0, 900.0, n)})
    frame["prcfo"] = frame["prcf"] + "_o" + frame["object_label"].astype(str)
    if extra:
        frame["cell_extra"] = 1.5
    return frame


@pytest.fixture
def project(tmp_path):
    """A store project folder and its ``measurements.db`` locator."""
    db = tmp_path / "measurements" / "measurements.db"
    ms.ensure_store(db)
    yield str(db)
    ms.forget_sessions()


@pytest.fixture
def folder(project):
    """The measurements folder of :func:`project`."""
    return os.path.dirname(project)


def _legacy(path, frame=None):
    """Write a legacy ``measurements.db`` holding a ``cell`` table."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with sqlite3.connect(path) as conn:
        (_cells(1, 2) if frame is None else frame).to_sql("cell", conn, index=False)
    return path


def test_locators_resolve_files_folders_and_run_folders(tmp_path):
    run = tmp_path / "run"
    (run / "measurements").mkdir(parents=True)
    assert ms.project_of(run) == str(run / "measurements")
    assert ms.project_of(run / "measurements") == str(run / "measurements")
    assert ms.project_of(run / "x" / "a.db") == str(run / "x")
    assert ms.project_of(tmp_path / "plain") == str(tmp_path / "plain")
    assert ms._file(123) is None
    assert ms._file(tmp_path / "spacr.duckdb") is None
    assert ms._file(tmp_path / "missing.csv") is None
    (tmp_path / "other.db").write_text("x")
    assert ms._file(tmp_path / "other.db") == str(tmp_path / "other.db")


def test_an_empty_or_broken_sqlite_file_beside_a_catalog_is_not_a_project_database(tmp_path):
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "spacr.duckdb").write_text("catalog")
    zero = folder / "measurements.db"
    zero.write_bytes(b"")
    assert ms.legacy_database(zero) is None
    with sqlite3.connect(zero) as conn:
        conn.execute("CREATE TABLE t (a)")
    assert ms.legacy_database(zero) == str(zero)
    zero.write_bytes(b"this is not a database file at all, just text" * 10)
    assert ms._empty_sqlite(str(zero)) is False
    assert ms.legacy_database(zero) == str(zero)
    (folder / "STORE_VERSION").write_text("1")
    assert ms.legacy_database(zero) is None


def test_store_folder_and_native_name_only_a_store_project(project, folder, tmp_path):
    assert ms.store_native(project)
    assert ms.store_folder(project) == folder
    assert ms.store_folder(123) is None
    assert ms.store_folder(os.path.join(folder, "other.db")) is None
    plain = tmp_path / "plain" / "measurements.db"
    assert ms.store_folder(plain) is None and not ms.store_native(plain)


def test_ensure_store_keeps_a_legacy_file_when_told_to_and_retires_it_otherwise(tmp_path):
    db = _legacy(str(tmp_path / "old" / "measurements.db"))
    assert ms.ensure_store(db, retire=False) == str(tmp_path / "old")
    assert os.path.isfile(db) and not os.path.isfile(tmp_path / "old" / store.CATALOG)
    assert ms.exists(db)
    ms.ensure_store(db)
    assert not os.path.isfile(db) and ms.store_native(db)
    assert len(ms.read(db, "cell")) == 2
    ms.forget_sessions()


def test_exists_reads_files_stores_and_other_database_names(tmp_path, project):
    assert ms.exists(project)
    assert not ms.exists(tmp_path / "nothing" / "other.db")
    assert not ms.exists(tmp_path / "nothing")


def test_text_values_become_partition_names():
    assert ms._text(None) == "_" and ms._text(float("nan")) == "_" and ms._text("") == "_"
    assert ms._text([1, 2]) == "[1, 2]"
    assert ms._text(3) == "3"


def test_rows_are_partitioned_by_plate_and_well_columns_or_by_their_keys():
    by_ids = pd.DataFrame({"plateID": ["p", "p"], "rowID": ["A", "B"], "columnID": ["1", "2"]})
    assert [(p, w, list(r)) for p, w, r in ms._partitions(by_ids)] == [
        ("p", "A1", [0]), ("p", "B2", [1])]
    by_columns = pd.DataFrame({"plate": ["p", "q"], "well": ["A1", "A1"]})
    assert [(p, w) for p, w, _r in ms._partitions(by_columns)] == [("p", "A1"), ("q", "A1")]
    by_key = pd.DataFrame({"prcfo": ["p1_A_1_f1_o3", "weird"]})
    assert {(p, w) for p, w, _r in ms._partitions(by_key)} == {("p1", "A1"), ("weird", "_")}
    by_file = pd.DataFrame({"file_name": ["p1_A1_2", None]})
    got = {(p, w) for p, w, _r in ms._partitions(by_file)}
    assert ("_run", "_run") in got
    nothing = pd.DataFrame({"area": [1.0, 2.0]})
    assert [(p, w, list(r)) for p, w, r in ms._partitions(nothing)] == [("_run", "_run", [0, 1])]
    only_well = pd.DataFrame({"well": ["A1", "B2"]})
    assert [(p, w) for p, w, _r in ms._partitions(only_well)] == [("_run", "A1"), ("_run", "B2")]
    with_plate = pd.DataFrame({"prcf": ["p1_A_1_f1"], "plate": ["named"]})
    assert ms._partitions(with_plate)[0][0] == "named"


def test_crop_tables_keep_their_pointer_columns_under_the_stored_names():
    frame = pd.DataFrame({"crop_store": ["s"], "crop_index": [1], "x": [1]})
    stored = ms._stored_names("ssCell_Crops", frame)
    assert list(stored.columns) == ["pool_store", "pool_index", "x"]
    back = ms._given_names("ssCell_Crops", stored)
    assert "crop_store" in back.columns and "pool_store" not in back.columns
    assert ms._stored_names("cell", frame) is frame and ms._given_names("cell", frame) is frame
    assert ms._stored_names("ssCell_Crops", pd.DataFrame({"x": [1]})).columns.tolist() == ["x"]


def test_clean_makes_every_object_column_one_type():
    frame = pd.DataFrame({"mixed": [1, "a", None], "num": [1, 2.5, None], "bytes": [b"a", b"b", b"c"],
                          "none": [None, None, None], "text": ["a", "b", "c"]}, dtype=object)
    frame.index = [5, 6, 7]
    cleaned = ms._clean(frame)
    assert list(cleaned.index) == [0, 1, 2]
    assert cleaned["mixed"].tolist() == ["1", "a", None]
    assert cleaned["bytes"].tolist() == [b"a", b"b", b"c"]
    assert cleaned["none"].isna().all() and cleaned["none"].dtype == object
    assert cleaned["num"].tolist()[:2] == [1, 2.5]


def test_a_field_packet_collects_instead_of_writing(project):
    assert ms.append(project, "cell", None) == 0 and ms.append(project, "cell", _cells(1, 0)) == 0
    assert not ms.in_packet()
    with ms.field_packet() as packet:
        assert ms.in_packet()
        assert ms.append(project, "cell", _cells(1, 2)) == 2
    assert len(packet["cell"]) == 1 and not ms.in_packet()
    assert ms.append(project, "cell", _cells(1, 2)) == 2
    assert len(ms.read(project, "cell")) == 2


def test_upsert_merges_by_key_and_keeps_old_columns():
    old = pd.DataFrame({"file_name": ["a", "b"], "x": [1, 2], "y": [5, 6]})
    new = pd.DataFrame({"file_name": ["b", "c"], "x": [20, 30]})
    merged = ms._merge_upsert(old, new, ("file_name",))
    assert merged["file_name"].tolist() == ["a", "b", "c"]
    assert merged["x"].tolist() == [1, 20, 30] and merged["y"].tolist()[:2] == [5, 6]
    assert ms._merge_upsert(None, new, ("file_name",))["file_name"].tolist() == ["b", "c"]
    assert len(ms._merge_upsert(old, new, ("absent",))) == 4


def test_a_replace_table_is_replaced_and_a_type_change_rewrites_every_well(project, folder):
    ms.write_rows(folder, "settings", pd.DataFrame({"name": ["a"], "value": ["1"]}))
    ms.write_rows(folder, "settings", pd.DataFrame({"name": ["b"], "value": ["2"]}))
    assert ms.read(project, "settings")["name"].tolist() == ["b"]
    first = _cells(1, 2).assign(n=[1, 2])
    second = _cells(1, 2, column="c2").assign(n=[3, 4])
    ms.write_rows(folder, "cell", pd.concat([first, second], ignore_index=True))
    ms.write_rows(folder, "cell", _cells(1, 2).assign(n=[1.5, 2.5]))
    cells = ms.read(project, "cell")
    assert len(cells) == 6 and cells["n"].dtype == float and 1.5 in cells["n"].tolist()
    ms.write_rows(folder, "cell", _cells(3, 2, extra=True))
    assert "cell_extra" in ms.read(project, "cell").columns


def test_a_packet_of_a_field_with_an_odd_name_goes_to_the_run_partition(project):
    with ms.field_packet() as packet:
        ms.append(project, "cell", pd.DataFrame({"cell_area": [1.0, 2.0]}))
        ms.append(project, "image", pd.DataFrame([{"file_name": "odd", "measured": 1}]))
        ms.append(project, "empty", pd.DataFrame({"a": [1]}))
    packet["empty"] = [None]
    written = ms.spool_field(project, "oddname.npy", packet, ticket="t1", run_id="r")
    assert written == {"cell": 2, "image": 1}
    assert ms.spooled_fields(project) == ["oddname.npy"]
    assert ms.measured_fields(project) == ["oddname.npy"]
    report = ms.compact(project, run_id="r", settings={"k": 1})
    assert report["tables"]["cell"] == 2 and not os.path.isdir(ms.spool_of(project))
    assert ms.measured_fields(project) == ["oddname.npy"]


def test_compact_reports_nothing_for_a_missing_or_empty_spool(project):
    assert ms.compact(project) == {"project": os.path.dirname(project), "tables": {}}
    assert ms.spooled_fields(project) == []
    os.makedirs(ms.spool_of(project))
    assert ms.spooled_fields(project) == []
    assert ms.compact(project)["tables"] == {}
    assert not os.path.isdir(ms.spool_of(project))
    ms.discard_spool(project)


def test_fields_of_one_plate_in_two_wells_compact_into_one_table(project):
    for number, column in ((2, "c1"), (1, "c2"), (3, "c1")):
        with ms.field_packet() as packet:
            ms.append(project, "cell", _cells(number, 2, column))
            ms.append(project, "cell", _cells(number, 1, column).assign(cell_extra=2.0))
        ms.spool_field(project, f"plate1_r1{column}_{number}.npy", packet, ticket=f"t{number}")
    ms.compact(project, run_id="r", channels=["c1"])
    cells = ms.read(project, "cell")
    assert len(cells) == 9 and "cell_extra" in cells.columns
    with ms.field_packet() as packet:
        ms.append(project, "cell", _cells(4, 2, "c1"))
    ms.spool_field(project, "plate1_r1c1_4.npy", packet, ticket="t4")
    ms.compact(project, run_id="r2")
    assert len(ms.read(project, "cell")) == 11


def test_field_order_sorts_by_field_then_time_and_odd_names_last():
    stems = ["p_A1_10", "p_A1_2", "plate@p_A1_2", "zzz"]
    ordered = sorted(stems, key=ms._field_order)
    assert ordered[-1] == "zzz" and ordered.index("p_A1_2") < ordered.index("p_A1_10")
    assert ms._field_order("zzz") == (1 << 62, -1, "zzz")


def test_reading_a_missing_table_or_project_gives_an_empty_frame(project, tmp_path):
    assert ms.read(project, "nope").empty
    assert ms.read(tmp_path / "nowhere" / "measurements.db", "cell").empty
    assert ms.tables(tmp_path / "nowhere" / "measurements.db") == []
    assert ms.tables(project) == []


def test_a_legacy_database_is_read_as_a_whole_table(tmp_path):
    db = _legacy(str(tmp_path / "old" / "measurements.db"))
    assert ms.tables(db) == ["cell"]
    assert len(ms.read(db, "cell")) == 2
    assert ms.read(db, "other").empty
    conn = ms.connect(db)
    assert isinstance(conn, sqlite3.Connection)
    conn.close()
    (tmp_path / "unrelated").mkdir()
    odd = ms.connect(tmp_path / "unrelated" / "x.sqlite")
    odd.close()


def test_legacy_shape_hides_the_stores_own_columns_and_turns_flags_into_numbers():
    frame = pd.DataFrame({"plate": ["_run"], "well": ["_run"], "object_key": [1],
                          "crop_store": [None], "crop_index": [None], "flag": [True],
                          "empty": [np.nan], "area": [2.5]})
    shaped = ms.legacy_shape(frame, "cell")
    assert list(shaped.columns) == ["flag", "empty", "area"]
    assert shaped["flag"].tolist() == [1] and shaped["empty"].dtype == object
    assert ms.legacy_shape(frame, "ssCell_Crops") is frame
    named = pd.DataFrame({"plate": ["p9"], "well": ["A1"], "plateID": ["p1"], "rowID": ["B"],
                          "columnID": ["2"]})
    assert "plate" in ms.legacy_shape(named, "cell").columns
    assert ms._partition_only(pd.DataFrame({"x": []})) == []
    assert ms._partition_only(pd.DataFrame({"plate": [], "well": []})) == ["plate", "well"]


def test_tables_are_archived_with_their_parts_and_dropped(project, folder):
    ms.write_rows(folder, "cell", _cells(1, 2))
    assert ms.archive_tables(project, ["absent"]) == {}
    moved = ms.archive_tables(project, ["cell", "absent"])
    assert list(moved) == ["cell"] and os.path.isdir(moved["cell"])
    assert "cell" not in ms.tables(project)


def test_retiring_a_legacy_file_skips_the_tables_a_run_rebuilds(tmp_path, capsys):
    path = str(tmp_path / "old" / "measurements.db")
    _legacy(path)
    with sqlite3.connect(path) as conn:
        _cells(1, 2).to_sql("keep_me", conn, index=False)
        pd.DataFrame({"a": []}).to_sql("empty_table", conn, index=False)
    assert ms.retire_legacy_database(tmp_path / "none" / "measurements.db") is None
    archived = ms.retire_legacy_database(path, keep=["keep_me"])
    assert os.path.isfile(archived) and "copied into the spaCR store" in capsys.readouterr().out
    assert ms.tables(path) == ["cell"]
    ms.forget_sessions()


def _crops(plate="plate1", n=2, column="c1"):
    """Rows of a crop table: one png path per object."""
    frame = _cells(1, n, column, plate=plate)
    frame["png_path"] = [f"{plate}_{column}_{i}.png" for i in range(n)]
    return frame


def test_the_registered_wells_of_a_table_are_listed_or_none(project, folder, tmp_path):
    assert ms._registered(str(tmp_path / "bare"), "cell") is None
    assert ms._registered(folder, "cell") is None
    ms.write_rows(folder, "cell", pd.concat([_cells(1, 2), _cells(1, 2, "c2")]))
    assert ms._registered(folder, "cell") == [("plate1", "r1c1"), ("plate1", "r1c2")]
    assert ms._existing_well(folder, "cell", "plate1", "r1c1") is not None
    assert ms._existing_well(folder, "cell", "plate1", "r9c9") is None
    assert ms._existing_wells(str(tmp_path / "bare"), "cell") == {}
    assert ms._existing_wells(folder, "absent") == {}
    assert list(ms._existing_wells(folder, "cell", [("plate1", "r1c1"), ("x", "y")])) == [
        ("plate1", "r1c1")]


def test_nothing_is_written_for_empty_wells(folder):
    assert ms.rewrite_table(folder, "cell", {("p", "w"): None, ("p", "x"): []}) == 0
    assert ms.rewrite_table(folder, "cell", {("p", "w"): pd.DataFrame({"a": []})}) == 0
    wrote = ms.rewrite_table(folder, "cell", {("p", "w"): [pd.DataFrame({"a": [2, 1]}),
                                                           pd.DataFrame({"a": []})]}, sort=False)
    assert wrote == 2


def test_new_columns_are_listed_and_a_type_change_is_refused(project, folder):
    import pyarrow as pa

    ms.write_rows(folder, "cell", _cells(1, 2))
    more = pa.table({"cell_area": [1.0], "extra_a": [1], "extra_b": ["x"]})
    again = pa.table({"cell_area": [1.0], "extra_a": [2]})
    assert ms._added_columns(folder, "cell", [more, again]) == ["extra_a", "extra_b"]
    assert ms._added_columns(folder, "cell", [pa.table({"cell_area": ["text"]})]) is None
    assert ms._added_columns(folder, "cell", [pa.table({"cell_area": [1.0]})]) == []
    assert ms._schema_fits(folder, "absent", [more])


def test_spooled_fields_of_two_wells_are_compacted_per_well(project):
    for number, column in ((1, "c1"), (2, "c2")):
        with ms.field_packet() as packet:
            ms.append(project, "cell", _cells(number, 2, column))
        ms.spool_field(project, f"plate1_r1{column}_{number}.npy", packet, ticket=f"t{number}")
    with ms.field_packet() as packet:
        both = pd.concat([_cells(3, 2, "c1"), _cells(3, 2, "c2")], ignore_index=True)
        ms.append(project, "cell", both)
    ms.spool_field(project, "plate1_r1c1_3.npy", packet, ticket="t3")
    report = ms.compact(project, run_id="r")
    assert report["tables"]["cell"] == 8 and len(ms.read(project, "cell")) == 8
    ms.discard_spool(project)


def test_a_spool_without_a_catalog_is_discarded(project):
    spool = ms.spool_of(project)
    os.makedirs(os.path.join(spool, "tables"))
    assert ms.compact(project)["tables"] == {}
    assert not os.path.isdir(spool)


def test_the_connection_reads_like_sqlite_with_rows_by_name_and_by_position(project, folder):
    ms.write_rows(folder, "cell", _cells(1, 3))
    conn = ms.connect(project)
    assert conn.row_factory is None and conn.total_changes == 0
    conn.row_factory = sqlite3.Row
    cur = conn.execute("SELECT cell_area, object_label FROM cell ORDER BY object_label")
    first = cur.fetchone()
    assert first["cell_area"] == 100.0 and first[1] == 1 and first.keys() == ["cell_area", "object_label"]
    assert len(cur.fetchmany(1)) == 1 and len(list(cur)) == 1
    conn.row_factory = lambda cursor, row: {d[0]: v for d, v in zip(cursor.description, row)}
    assert conn.execute("SELECT object_label FROM cell ORDER BY 1").fetchone() == {"object_label": 1}
    conn.row_factory = None
    assert conn.cursor().execute("SELECT COUNT(*) FROM cell").fetchone() == (3,)
    assert conn.executemany("SELECT ?", []).rowcount == -1
    conn.close()
    conn.close()


def test_sql_housekeeping_statements_are_accepted_and_ignored(project, folder):
    ms.write_rows(folder, "cell", _cells(1, 2))
    conn = ms.connect(project)
    for text in ("BEGIN", "SAVEPOINT a", "RELEASE a", "COMMIT", "ROLLBACK", "VACUUM",
                 "CREATE INDEX i ON cell (cell_area)", "PRAGMA journal_mode=WAL"):
        conn.execute(text)
    assert [r[1] for r in conn.execute("PRAGMA table_info(cell)").fetchall()]
    conn.rollback()
    with conn as same:
        assert same is conn
    conn.close()


def test_rowid_sql_holds_the_table_in_memory_and_refuses_one_too_large(project, folder, monkeypatch):
    ms.write_rows(folder, "cell", _cells(1, 3))
    conn = ms.connect(project)
    assert len(conn.execute("SELECT rowid FROM cell").fetchall()) == 3
    assert len(conn.execute('SELECT rowid FROM "cell"').fetchall()) == 3
    conn.close()
    ms.write_rows(folder, "image", pd.DataFrame([{"file_name": "a", "measured": 1}]))
    monkeypatch.setattr(ms, "ROWID_VALUES", 1)
    ms.forget_sessions()
    conn = ms.connect(project)
    with pytest.raises(sqlite3.OperationalError, match="too many to address by rowid"):
        conn.execute("SELECT rowid FROM cell")
    conn.close()


def test_a_readonly_connection_and_a_measurement_table_refuse_writes(project, folder):
    ms.write_rows(folder, "cell", _cells(1, 2))
    read_only = ms.connect(project, readonly=True)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        read_only.execute("CREATE TABLE t (a)")
    read_only.close()
    conn = ms.connect(project)
    with pytest.raises(sqlite3.OperationalError, match="read-only here"):
        conn.execute("DELETE FROM cell")
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("SELECT * FROM table_that_is_not_there")
    conn.close()


def test_edits_to_a_crop_table_are_written_back_into_the_store(project, folder):
    ms.write_rows(folder, "png_list", _crops(n=3))
    conn = ms.connect(project)
    conn.execute("ALTER TABLE png_list ADD COLUMN label INTEGER")
    conn.execute("UPDATE png_list SET label = 4 WHERE png_path = 'plate1_c1_1.png'")
    assert conn.total_changes >= 1
    conn.commit()
    conn.commit()
    conn.close()
    ms.forget_sessions()
    back = ms.read(project, "png_list").set_index("png_path")
    assert back.loc["plate1_c1_1.png", "label"] == 4 and back["label"].isna().sum() == 2


def test_a_table_made_through_the_connection_is_stored_and_editable_afterwards(project, folder):
    ms.write_rows(folder, "cell", _cells(1, 3))
    conn = ms.connect(project)
    conn.execute("CREATE TABLE picked AS SELECT prcfo, cell_area FROM cell")
    assert ("picked",) in conn.execute("SELECT name FROM sqlite_master").fetchall()
    conn.commit()
    conn.execute("UPDATE picked SET cell_area = 0")
    conn.commit()
    conn.close()
    ms.forget_sessions()
    assert ms.read(project, "picked")["cell_area"].eq(0).all()
    conn = ms.connect(project)
    conn.execute("CREATE TABLE lonely AS SELECT 1 AS a WHERE false")
    conn.commit()
    conn.close()
    assert "lonely" not in ms.tables(project)


def test_a_crop_table_edit_that_adds_a_new_type_rewrites_every_well(project, folder):
    both = pd.concat([_crops(column="c1"), _crops(column="c2")], ignore_index=True)
    ms.write_rows(folder, "png_list", both)
    conn = ms.connect(project)
    conn.execute("ALTER TABLE png_list ADD COLUMN note VARCHAR")
    conn.execute("UPDATE png_list SET note = 'x' WHERE png_path LIKE '%c1_0.png'")
    conn.commit()
    conn.close()
    ms.forget_sessions()
    notes = ms.read(project, "png_list")["note"]
    assert notes.notna().sum() == 1 and len(notes) == 4


def test_the_cache_keeps_only_the_newest_sessions_and_forgetting_survives_a_broken_one(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "SESSION_CACHE_LIMIT", 1)
    ms.forget_sessions()
    made = []
    for name in ("a", "b"):
        db = tmp_path / name / "measurements.db"
        ms.ensure_store(db)
        ms.write_rows(os.path.dirname(db), "cell", _cells(1, 2))
        made.append(ms.connect(db))
    assert len(ms._SESSIONS) == 1
    for conn in made:
        conn.close()

    class Broken:
        """A session whose store cannot be closed."""

        class store:
            """The store of the broken session."""

            @staticmethod
            def close():
                """Fail."""
                raise RuntimeError("already closed")

    ms._SESSIONS[("broken",)] = Broken()
    ms.forget_sessions()
    assert ms._SESSIONS == {}


def test_reading_a_sealed_store_leaves_it_sealed_and_only_a_write_unseals_it(project, folder):
    """A read-only open (a GUI browsing a finished run) must not unseal the store."""
    from spacr.store_seal import is_sealed, seal

    ms.write_rows(folder, "png_list", _crops(n=3))
    ms.write_rows(folder, "cell", _cells(1, 2))
    seal(folder)
    assert is_sealed(folder)
    before = ms.read(project, "cell")
    conn = ms.connect(project, readonly=True)
    assert len(conn.execute("SELECT * FROM cell").fetchall()) == 2
    conn.close()
    ms.forget_sessions()
    assert is_sealed(folder)
    assert ms.read(project, "cell").equals(before)

    conn = ms.connect(project)
    conn.execute("ALTER TABLE png_list ADD COLUMN label INTEGER")
    conn.execute("UPDATE png_list SET label = 4 WHERE png_path = 'plate1_c1_1.png'")
    conn.commit()
    conn.close()
    ms.forget_sessions()
    assert not is_sealed(folder)
    back = ms.read(project, "png_list").set_index("png_path")
    assert back.loc["plate1_c1_1.png", "label"] == 4
