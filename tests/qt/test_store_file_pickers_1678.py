"""Pickers that had no way to choose ``spacr.duckdb`` list it and use the project."""
from __future__ import annotations

import os
import shutil
import sqlite3

import pytest

pytest.importorskip("PySide6")

from tests.qt.test_find_similar_alpha_gate import alpha, annotate, plate  # noqa: E402,F401

pytestmark = pytest.mark.qt


@pytest.fixture
def store_plate(plate, tmp_path):  # noqa: F811
    """A copy of the example plate whose measurements are a store, without measurements.db."""
    from spacr.measurement_store import retire_legacy_database

    other = tmp_path / "plate2"
    shutil.copytree(plate, other)
    database = other / "measurements" / "measurements.db"
    with sqlite3.connect(database) as db:
        rows = db.execute("SELECT png_path FROM png_list").fetchall()
        db.executemany("UPDATE png_list SET png_path=? WHERE png_path=?",
                       [(path.replace(str(plate), str(other)), path) for (path,) in rows])
    retire_legacy_database(str(database))
    assert not database.exists()
    return other


def _picks(monkeypatch, module, name, path, seen):
    """Let the file dialog ``name`` of ``module`` return ``path`` and record its filter."""
    def choose(parent, title="", start="", filters="", *args, **kwargs):
        seen.append(filters)
        return ([str(path)] if name.endswith("Names") else str(path)), filters

    monkeypatch.setattr(module.QFileDialog, name, choose)


def test_add_plate_takes_the_store_of_a_new_project(qtbot, annotate, store_plate, monkeypatch):  # noqa: F811
    from spacr.qt.screens import annotate as module

    catalog, seen = store_plate / "measurements" / "spacr.duckdb", []
    _picks(monkeypatch, module, "getOpenFileName", catalog, seen)
    assert annotate._on_add_similarity_plate()
    assert "spacr.duckdb" in seen[0] and "*.db" in seen[0]
    named = str(store_plate / "measurements" / "measurements.db")
    assert annotate._similar_paths()[1:] == (named,)
    assert annotate._on_add_similarity_plate(named)
    assert annotate._similar_paths()[1:] == (named,)
    annotate._set_focus_slot(0)
    annotate._similar_k.setValue(30)
    annotate._on_find_similar()
    qtbot.waitUntil(lambda: annotate._similar_worker is None, timeout=20000)
    assert annotate._similar_navigation is not None, annotate._status_label.text()
    assert named in set(annotate._similar_navigation["hits"].db_path)


def test_adding_the_open_store_project_adds_no_second_plate(annotate, store_plate):  # noqa: F811
    own = store_plate / "measurements"
    annotate._settings.db_path = str(own / "measurements.db")
    assert annotate._on_add_similarity_plate(str(own / "spacr.duckdb"))
    assert annotate._similar_paths() == (str(own / "measurements.db"),)


def test_add_databases_lists_and_attaches_a_store(qtbot, store_plate, monkeypatch):
    from spacr.plate_measurements import merge_plate_databases
    from spacr.qt.widgets import file_list as module

    table = module.PairedFileTableWidget()
    qtbot.addWidget(table)
    catalog, seen = store_plate / "measurements" / "spacr.duckdb", []
    _picks(monkeypatch, module, "getOpenFileNames", catalog, seen)
    table._pick("database")
    assert "spacr.duckdb" in seen[0]
    rows = table.get_value()
    assert [os.path.dirname(row["database"]) for row in rows] == [str(catalog.parent)]
    assert table.missing_databases() == []
    assert table._side_for_path(str(catalog)) == "database"
    merged = merge_plate_databases([{"plate": "plate2", "database": rows[0]["database"]}],
                                   ("cell",))
    assert len(merged.frame) == 20


def test_well_label_table_picker_lists_the_store(qtbot, qt_theme_applied, store_plate, monkeypatch):
    from spacr.qt.screens import embeddings as module

    screen = module.EmbeddingsScreen()
    qtbot.addWidget(screen)
    catalog, seen = store_plate / "measurements" / "spacr.duckdb", []
    asked = []

    def choose(parent, title="", start="", filters="", *args, **kwargs):
        seen.append(filters)
        return (str(catalog), filters) if len(seen) == 1 else (asked.append(title) or "", "")

    monkeypatch.setattr(module.QFileDialog, "getOpenFileName", choose)
    assert screen._learn_from_well_labels() == ""
    assert "spacr.duckdb" in seen[0]
    assert len(asked) == 1


def test_the_gui_import_reads_none_as_not_set(tmp_path):
    """The Import settings button and the command line read one file alike."""
    from spacr.qt.screens.app_screen import AppScreen

    path = tmp_path / "settings.csv"
    path.write_text("Key,Value\nholdout_plate,None\nannotation_column,NA\nclass_balance,none\n",
                    encoding="utf-8")
    assert AppScreen._load_settings_csv(str(path)) == {
        "holdout_plate": None, "annotation_column": None, "class_balance": "none"}
