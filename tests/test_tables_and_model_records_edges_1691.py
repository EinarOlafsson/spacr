"""The refusals and fallbacks of the table readers, the model record and two small helpers."""
from __future__ import annotations

import json
import os
import sqlite3

import numpy as np
import pandas as pd
import pytest

from spacr import tabular
from spacr._merged_names import _elapsed_frames
from tests.test_tabular_measurement_stores import postgres  # noqa: F401  (fixture)


# settings tables ----------------------------------------------------------

def test_a_settings_table_is_read_from_either_pair_of_columns():
    asked = pd.DataFrame({"setting_key": ["a", "b", "c"], "setting_value": ["3", np.nan, "[1, 2]"]})
    assert tabular._settings_from_table(asked, "setting_key", "setting_value") == {
        "a": 3, "b": None, "c": [1, 2]}
    saved = asked.rename(columns={"setting_key": "Key", "setting_value": "Value"})
    assert tabular._settings_from_table(saved)["a"] == 3


def test_a_table_without_settings_columns_is_refused_by_name():
    with pytest.raises(ValueError, match=r"wells\.csv has \['x'\]"):
        tabular._settings_from_table(pd.DataFrame({"x": [1]}), source="/data/wells.csv")


# reading some columns -----------------------------------------------------

def test_some_columns_of_a_csv_and_of_an_empty_parquet_table(tmp_path):
    frame = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0], "c": ["x", "y"]})
    frame.to_csv(tmp_path / "t.csv", index=False)
    got = tabular.read_table_columns(tmp_path / "t.csv", ["c", "a", "absent", "a"])
    pd.testing.assert_frame_equal(got, frame[["c", "a"]])
    frame.head(0).to_parquet(tmp_path / "t.parquet")
    empty = tabular.read_table_columns(tmp_path / "t.parquet", ["b", "a"])
    assert list(empty.columns) == ["b", "a"] and empty.empty


def test_parts_whose_types_do_not_promote_are_joined_as_pandas_does(tmp_path):
    parts = []
    for number, values in enumerate(([1, 2], ["x", "y"])):
        parts.append(str(tmp_path / f"{number}.parquet"))
        pd.DataFrame({"n": [number, number], "v": values}).to_parquet(parts[-1])
    pa = pytest.importorskip("pyarrow")
    schemas = [pa.schema([("v", pa.int64())]), pa.schema([("v", pa.string())])]
    assert tabular._promoted_columns(schemas, pa) is None
    assert tabular._promoted_columns(
        [pa.schema([("v", pa.int64())]), pa.schema([("v", pa.int32())])], pa) is None


def test_a_part_that_cannot_be_joined_leaves_no_table(tmp_path):
    part = str(tmp_path / "0.parquet")
    pd.DataFrame({"n": [1, 2]}).to_parquet(part)

    def refuse(frame):
        raise ValueError("this table does not conform")

    target = tmp_path / "out.parquet"
    with pytest.raises(ValueError, match="does not conform"):
        tabular.write_table_from_parts([part], str(target), conform=refuse)
    assert os.listdir(tmp_path) == ["0.parquet"]


# databases ----------------------------------------------------------------

def test_a_read_only_connection_cannot_migrate(tmp_path):
    with pytest.raises(ValueError, match="cannot migrate"):
        tabular._connect(str(tmp_path / "m.db"), migrate=True, read_only=True)
    assert not os.path.exists(tmp_path / "m.db")


def test_what_is_not_a_path_is_not_a_measurement_store(tmp_path):
    conn = sqlite3.connect(":memory:")
    try:
        assert tabular._is_project_folder(conn) is False
        assert tabular._store_project(conn) is None
    finally:
        conn.close()
    with pytest.raises(ValueError, match="is not a spaCR measurement store"):
        tabular.database_tables(str(tmp_path))


def test_listing_the_tables_migrates_only_when_asked(tmp_path, monkeypatch):
    from spacr import database_schema

    db = str(tmp_path / "measurements.db")
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE cell (prcfo TEXT, cell_area REAL)")
    conn.close()
    migrated = []
    monkeypatch.setattr(database_schema, "ensure_database_schema", migrated.append)
    assert "cell" in tabular.database_tables(db) and migrated == []
    assert "cell" in tabular.database_tables(db, migrate=True) and migrated == [db]
    tabular.write_database(pd.DataFrame({"a": [1]}), db, "scratch")
    assert migrated == [db]
    tabular.write_database(pd.DataFrame({"a": [2]}), db, "scratch", migrate=True)
    assert migrated == [db, db]


def test_a_postgres_read_takes_the_columns_asked_for_and_names_a_missing_table(postgres):  # noqa: F811
    dsn = "postgresql://"
    tabular.write_database(pd.DataFrame({"prcfo": ["a", "b"], "x": [1, 2], "y": [3, 4]}), dsn, "cell")
    (frame,) = tabular.read_database(dsn, "cell", canonicalise=False, report=None,
                                     columns=lambda table, names: [n for n in names if n != "x"])
    assert list(frame.columns) == ["prcfo", "y"] and len(frame) == 2
    with pytest.raises(ValueError, match="Table not found in database: nucleus"):
        tabular.read_database(dsn, ["cell", "nucleus"], canonicalise=False, report=None)


def test_a_store_project_refuses_replaces_and_writes_the_index(tmp_path):
    from spacr import store

    folder = tmp_path / "measurements"
    store.write_table(str(folder), "cells", pd.DataFrame({"object_key": [1]}), plate="p1", well="A1")
    store.register(str(folder))
    target = str(folder / "measurements.db")
    frame = pd.DataFrame({"score": [1.0, 2.0]}, index=pd.Index([7, 8], name="row"))
    tabular.write_database(frame, target, "scores", index=True)
    assert not os.path.exists(target)
    (stored,) = tabular.read_database(target, "scores", canonicalise=False, report=None)
    assert sorted(stored["row"]) == [7, 8]
    with pytest.raises(ValueError, match="already exists"):
        tabular.write_database(frame, target, "scores", if_exists="fail")
    tabular.write_database(frame.head(1), target, "scores", if_exists="replace")
    (stored,) = tabular.read_database(target, "scores", canonicalise=False, report=None)
    assert list(stored["score"]) == [1.0]


def test_a_missing_table_of_a_store_is_named(tmp_path):
    db = str(tmp_path / "m.db")
    pd.DataFrame({"a": [1]}).pipe(tabular.write_database, db, "cell")
    with pytest.raises(ValueError, match="Table not found in database: nucleus"):
        next(tabular._iter_chunks(db, "nucleus"))


def test_appended_columns_get_the_type_pandas_gives_them(tmp_path):
    db = str(tmp_path / "m.db")
    tabular.write_database(pd.DataFrame({"a": [1]}), db, "t")
    tabular.write_database(pd.DataFrame({
        "a": [2], "count": [3], "flag": [True], "area": [0.5], "note": ["x"],
        "seen": pd.to_datetime(["2026-12-26"])}), db, "t")
    conn = sqlite3.connect(db)
    types = {row[1]: row[2] for row in conn.execute("PRAGMA table_info(t)")}
    conn.close()
    assert {k: types[k] for k in ("count", "flag", "area", "note", "seen")} == {
        "count": "INTEGER", "flag": "INTEGER", "area": "REAL", "note": "TEXT", "seen": "TIMESTAMP"}


def test_a_column_another_writer_added_meanwhile_is_taken_as_present():
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE t (a INTEGER, b REAL)")
        frame = pd.DataFrame({"a": [1], "b": [2.0]})
        tabular._sqlite_add_missing_columns(conn, "t", frame, ["a"], False)
        assert tabular._sqlite_table_columns(conn, "t") == ["a", "b"]
        with pytest.raises(sqlite3.OperationalError, match="no such table"):
            tabular._sqlite_add_missing_columns(conn, "gone", frame, ["a"], False)
    finally:
        conn.close()


# the record beside a model ------------------------------------------------

def _settings_csv(folder, **rows):
    pd.DataFrame({"Key": list(rows), "Value": list(rows.values())}).to_csv(
        folder / "settings.csv", index=False)
    os.utime(folder / "settings.csv", (1000, 1000))


def test_the_record_of_a_fold_model_is_found_in_the_run_folder(tmp_path):
    pytest.importorskip("torch")
    from spacr.torch_artifacts import _training_record

    fold = tmp_path / "fold_1" / "inner_2"
    fold.mkdir(parents=True)
    model = fold / "model.pth"
    model.write_bytes(b"x")
    _settings_csv(tmp_path, train="True", classes="['nc', 'pc']", note="free text")
    settings, counts = _training_record(str(model))
    assert settings["classes"] == ["nc", "pc"] and settings["note"] == "free text"
    assert counts == {}


@pytest.mark.parametrize("case", ["newer", "not a training run"])
def test_a_record_that_is_not_of_this_training_is_passed_over(tmp_path, case):
    pytest.importorskip("torch")
    from spacr.torch_artifacts import _training_record

    model = tmp_path / "model.pth"
    model.write_bytes(b"x")
    _settings_csv(tmp_path, train="True" if case == "newer" else "False", classes="['nc', 'pc']")
    if case == "newer":
        os.utime(model, (500, 500))
    (tmp_path / "model.card.json").write_text(json.dumps({
        "settings": {"classes": {"nc": ["c1"], "pc": ["c2"]}, "class_folder_names": ["nc", "pc"],
                     "loss_type": "focal_loss"},
        "training_set": {"class_balance": {"train": {"nc": 4, "pc": 6}}}}))
    settings, counts = _training_record(str(model))
    assert settings == {"loss_type": "focal_loss"}, "a card sorts its keys, so its class order is not used"
    assert counts == {"nc": 4, "pc": 6}


# small helpers ------------------------------------------------------------

def test_repeated_timepoints_fall_back_to_the_frame_numbers():
    track = pd.DataFrame({"timeID": [1, 1, 3], "frame": [0, 1, 4]})
    assert _elapsed_frames(track, step=1.0).tolist() == [1.0, 3.0]
    assert _elapsed_frames(track.assign(timeID=[2, 4, 8]), step=2.0).tolist() == [1.0, 2.0]


def test_a_zoom_that_reaches_a_deleted_label_does_nothing(qtbot):
    shiboken6 = pytest.importorskip("shiboken6")
    from spacr.qt.widgets.empty_state import _WrappedLabel

    label = _WrappedLabel("Choose a folder to begin")
    height = label.height()
    label._fit_wrapped_height()
    assert label.height() == height
    shiboken6.delete(label)
    assert label._fit_wrapped_height() is None
