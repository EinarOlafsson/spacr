"""Item 1247: a label lands on the crop it was given to, and a lost write is reported.

Synthetic projects only: small legacy ``measurements.db`` files, a crop-set
project and a simulated store project.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spacr.qt import annotate_engine as engine
from spacr.qt.screens import annotate as annotate_mod
from tests.qt.test_annotate_keyboard import (  # noqa: F401
    _db_labels,
    _labels,
    _open_screen,
    _stop,
    _wait_saved,
    kbd_source,
)

sys.path.insert(0, str(Path(__file__).parents[1] / "data" / "crops_1076"))

pytestmark = pytest.mark.qt


@pytest.fixture
def opened(qtbot, kbd_source):
    """The Annotate screen on twelve crops, six to a page."""
    screen = _open_screen(qtbot, kbd_source)
    yield screen
    _stop(screen)


def _db(tmp_path, tables=("png_list",), rows=4):
    """A legacy database with metadata and one crop table per name."""
    db = tmp_path / "expt" / "measurements" / "measurements.db"
    db.parent.mkdir(parents=True)
    with sqlite3.connect(db) as conn:
        for name in tables:
            conn.execute(f'CREATE TABLE "{name}" (png_path TEXT, prcfo TEXT, '
                         "plateID TEXT, rowID TEXT, columnID TEXT, fieldID TEXT, "
                         "cell_id TEXT, annotate INTEGER, pred REAL)")
            conn.executemany(
                f'INSERT INTO "{name}" VALUES (?,?,?,?,?,?,?,?,?)',
                [(f"/{name}/{i}.png", f"p1_r1_c1_f1_o{i}", "p1", "r1", "c1",
                  "f1", f"o{i}", None, 0.1 * i) for i in range(1, rows + 1)])
    return str(db)


def _crop_set(tmp_path):
    """A project with one generated crop set; its database path and table."""
    import golden_cases as gc
    from spacr.annotation_dataset import generate_annotation_dataset

    project = gc.project_for("syn", tmp_path)
    report = generate_annotation_dataset({
        "src": str(project), "stream_source": "array", "object_array": "cell",
        "channel_arrays": [0, 1, 2], "mask_dims": {"cell": 3, "nucleus": 4}})
    return project, str(project / "measurements" / "measurements.db"), report


def test_a_page_reloaded_behind_the_class_question_is_not_labelled(
        opened, monkeypatch):
    asked_about = [p for p, _ in opened._page_paths]

    def _ask(_count, _what):
        opened._offset = 6
        opened._load_page()
        return 3

    monkeypatch.setattr(opened, "_ask_class", _ask)
    opened._on_annotate_page()
    assert not set(opened._pending_updates) - set(asked_about)


def test_a_page_reloaded_behind_the_count_question_is_not_labelled(
        opened, monkeypatch):
    asked_about = opened._page_paths[0][0]

    def _ask(_current):
        opened._offset = 6
        opened._load_page()
        return 14

    monkeypatch.setattr(opened, "_ask_count", _ask)
    opened._focus_slot = 0
    opened._kbd_type_count()
    assert not set(opened._pending_updates) - {asked_about}


def test_a_filtered_page_keeps_its_labels_when_the_user_pages_back(
        opened, qtbot, kbd_source):
    opened._filtered_rows = [(p, None) for p in _db_labels(kbd_source)]
    opened._load_page()
    path = opened._page_paths[0][0]
    opened._toggle_annotation(0, 2)
    opened._on_next()
    opened._on_prev()
    assert opened._page_paths[0] == (path, 2)
    _wait_saved(opened, qtbot)
    assert _db_labels(kbd_source)[path] == 2


def test_a_page_read_before_the_writer_has_committed_shows_the_new_label(
        opened, monkeypatch):
    import threading

    from spacr import store

    real, go = store.EditJournal.add_batch, threading.Event()

    def _slow(self, *args, **kwargs):
        go.wait(20)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(store.EditJournal, "add_batch", _slow)
    path = opened._page_paths[0][0]
    opened._toggle_annotation(0, 2)
    opened._on_next()
    opened._on_prev()
    shown = opened._page_paths[0]
    go.set()
    assert shown == (path, 2)


def test_labels_that_could_not_be_saved_are_not_dropped_with_the_writer(
        opened, kbd_source, monkeypatch):
    from spacr import store

    real = store.EditJournal.add_batch

    def _locked(self, *_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store.EditJournal, "add_batch", _locked)
    path = opened._page_paths[0][0]
    opened._toggle_annotation(0, 1)
    opened._flush_pending()
    opened._worker._thread.join(10)
    assert "locked" in opened._worker.last_error
    monkeypatch.setattr(store.EditJournal, "add_batch", real)
    opened._drain_saves()
    opened._drain_saves()
    assert _db_labels(kbd_source)[path] == 1


def test_a_batch_queued_while_a_save_fails_is_kept_as_unsaved(
        tmp_path, monkeypatch):
    from spacr import store

    db = _db(tmp_path)
    worker = engine.SaveWorker(db, "annotate")

    def _locked(self, *_args, **_kwargs):
        worker.submit({"/png_list/2.png": 2})
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store.EditJournal, "add_batch", _locked)
    worker.start()
    worker.submit({"/png_list/1.png": 1})
    worker._thread.join(10)
    assert worker._failed_batch == {"/png_list/1.png": 1, "/png_list/2.png": 2}


def test_a_label_for_a_crop_no_longer_in_the_table_is_reported(tmp_path):
    db = _db(tmp_path)
    worker = engine.SaveWorker(db, "annotate")
    worker.start()
    worker.submit({"/png_list/1.png": 1, "/png_list/gone.png": 1})
    worker.stop(wait=True)
    assert worker.last_error is None and worker._unmatched == 1
    assert engine.class_counts(db, "annotate") == [(1, 1)]


def test_labels_made_while_the_database_is_away_are_saved_when_it_is_back(
        opened, qtbot, kbd_source):
    """A network folder is unmounted when the writer starts, then comes back."""
    from spacr import active_learning

    folder, away = kbd_source / "measurements", kbd_source / "away"
    paths = [p for p, _ in opened._page_paths]
    opened._worker.stop(wait=True)
    folder.rename(away)
    opened._worker = annotate_mod.SaveWorker(
        str(folder / "measurements.db"), "annotate")
    opened._worker.start()
    opened._worker._thread.join(10)
    for slot in (0, 1):
        opened._toggle_annotation(slot, 2)
        opened._flush_pending()
        opened._worker._thread.join(10)
    opened._refresh_status_label()
    assert "Save failed" in opened._status_label.text()
    away.rename(folder)
    opened._retry_at = 0.0
    qtbot.waitUntil(lambda: _db_labels(kbd_source)[paths[1]] == 2, timeout=5000)
    assert _db_labels(kbd_source)[paths[0]] == 2
    qtbot.waitUntil(lambda: len(active_learning.label_rounds(
        str(folder / "measurements.db"), "annotate")) == 2, timeout=5000)
    opened._refresh_status_label()
    assert "Save failed" not in opened._status_label.text()


def test_a_store_label_for_a_crop_not_in_the_table_is_reported(tmp_path):
    from spacr import store

    folder = _browser_store(tmp_path)
    db = str(Path(folder) / "measurements.db")
    engine.ensure_annotation_column(db, "annotate")
    worker = engine.SaveWorker(db, "annotate")
    worker.start()
    worker.submit({"/c/1.png": 1, "/c/gone.png": 1})
    worker.stop(wait=True)
    with store.open(folder) as held:
        assert held.edits(column="annotate")["key"].tolist() == ["/c/1.png"]
    assert worker.last_error is None and worker._unmatched == 1


def test_a_label_added_while_the_journal_is_folded_is_kept(tmp_path, monkeypatch):
    """compact() in the process that is annotating folds the open journal."""
    import threading

    from spacr import store

    folder = _browser_store(tmp_path)
    real, late = store._publish_edit_file, []
    with store.journal(folder, kind="annotation", source="annotator") as journal:
        journal.add("/c/1.png", 1, column="annotate", table="png_list")

        def _slow(*args, **kwargs):
            if not late:
                late.append(threading.Thread(target=lambda: journal.add(
                    "/c/2.png", 2, column="annotate", table="png_list")))
                late[0].start()
                late[0].join(2)
            return real(*args, **kwargs)

        monkeypatch.setattr(store, "_publish_edit_file", _slow)
        store.compact(folder)
        late[0].join(30)
    with store.open(folder) as held:
        labels = held.edits(column="annotate")
    assert dict(zip(labels["key"], labels["value_num"])) == {
        "/c/1.png": 1, "/c/2.png": 2}


def test_the_screen_says_when_a_label_found_no_crop(opened, kbd_source):
    path = opened._page_paths[0][0]
    with sqlite3.connect(kbd_source / "measurements" / "measurements.db") as conn:
        conn.execute("DELETE FROM png_list WHERE png_path = ?", (path,))
    opened._toggle_annotation(0, 1)
    opened._flush_pending()
    opened._worker.stop(wait=True)
    opened._refresh_status_label()
    assert "not saved" in opened._status_label.text()


def test_replacing_a_label_another_window_saved_is_said(opened, kbd_source):
    db = kbd_source / "measurements" / "measurements.db"
    path = opened._page_paths[0][0]
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE png_list SET annotate = 2 WHERE png_path = ?", (path,))
    opened._toggle_annotation(0, 1)
    opened._toggle_annotation(1, 1)
    opened._flush_pending()
    opened._toggle_annotation(1, 2)
    opened._flush_pending()
    opened._worker.stop(wait=True)
    opened._refresh_status_label()
    assert "1 label(s) replaced" in opened._status_label.text()


def test_another_source_is_not_opened_over_labels_that_cannot_be_saved(
        opened, tmp_path, monkeypatch):
    from spacr import store

    def _locked(self, *_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store.EditJournal, "add_batch", _locked)
    said = []
    monkeypatch.setattr(opened, "_blind_warning",
                        lambda title, text: said.append(text))
    other, before = _db(tmp_path / "other"), opened._settings.db_path
    path = opened._page_paths[0][0]
    opened._toggle_annotation(0, 1)
    opened._open_source(str(Path(other).parents[1]))
    assert opened._settings.db_path == before and "locked" in said[0]
    assert opened._worker._failed_batch == {path: 1}


def test_a_new_column_does_not_take_the_unsaved_labels_of_the_old_one(
        opened, qtbot, kbd_source, monkeypatch):
    from dataclasses import replace

    from PySide6.QtWidgets import QDialog

    from spacr import active_learning

    path = opened._page_paths[0][0]
    opened._toggle_annotation(0, 1)
    opened._store_verdict(path, 1)
    wanted = replace(opened._settings, annotation_column="second")
    monkeypatch.setattr(annotate_mod._SettingsDialog, "exec",
                        lambda _self: QDialog.Accepted)
    monkeypatch.setattr(annotate_mod._SettingsDialog, "collect",
                        lambda _self: wanted)
    opened._on_open_settings()
    qtbot.waitUntil(lambda: not opened.is_busy(), timeout=5000)
    opened._worker.stop(wait=True)
    db = str(kbd_source / "measurements" / "measurements.db")
    with sqlite3.connect(db) as conn:
        columns = [r[1] for r in conn.execute("PRAGMA table_info(png_list)")]
        stored = dict(zip(columns, conn.execute(
            "SELECT * FROM png_list WHERE png_path = ?", (path,)).fetchone()))
    assert stored["annotate"] == 1 and stored["annotate_verdict"] == 1
    assert stored["second"] is None and stored.get("second_verdict") is None
    assert len(active_learning.label_rounds(db, "annotate")) == 1
    assert len(active_learning.label_rounds(db, "second")) == 0


def test_a_threshold_move_does_not_write_into_another_source(
        opened, kbd_source, monkeypatch):
    path = opened._page_paths[0][0]
    frame = pd.DataFrame({"png_path": [path], "suggested": [1],
                          "confidence": [0.9], "p_1": [0.9], "p_2": [0.1]})
    monkeypatch.setattr("spacr.suggest._threshold_suggestions",
                        lambda *_a, **_k: np.array([1.0]))
    opened._suggest_cache = {"frame": frame, "classes": [1, 2], "live": True,
                             "source": ("/elsewhere.db", "png_list", "annotate")}
    assert opened._apply_suggest_thresholds({}) is None
    assert _db_labels(kbd_source)[path] is None


def test_a_model_round_fits_the_open_crop_table(opened, monkeypatch):
    asked = {}

    class _Stop(Exception):
        """Ends the action once its options are known."""

    def _worker(_db, _column, options, **_kwargs):
        asked.update(options)
        raise _Stop

    monkeypatch.setattr(annotate_mod, "_RetrainWorker", _worker)
    monkeypatch.setattr(annotate_mod, "_SuggestWorker", _worker)
    monkeypatch.setattr(opened, "_drain_saves", lambda keep=False: True)
    opened._settings.png_table = "png_list_2"
    for start in (opened._on_retrain,
                  lambda: opened._start_suggest(this_page=False)):
        asked.clear()
        with pytest.raises(_Stop):
            start()
        assert asked["table"] == "png_list_2"


def test_a_measurement_filter_returns_the_open_crop_table(tmp_path, monkeypatch):
    db = _db(tmp_path, ("png_list", "png_list_2"))
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE png_list_2 SET annotate = 2")
    frame = pd.DataFrame({"prcfo": ["p1_r1_c1_f1_o1", "p1_r1_c1_f1_o2"],
                          "png_path": ["/png_list/1.png", "/png_list/2.png"],
                          "annotate": [None, None], "cell_area": [1.0, 9.0]})
    monkeypatch.setattr("spacr.io._read_and_join_tables", lambda _db: frame.copy())
    assert engine.fetch_filtered_paths(
        db, "annotate", ["cell_area"], [5.0], ["higher"],
        table="png_list_2") == [["/png_list_2/2.png", 2]]


def test_an_unknown_measurement_does_not_match_every_crop(tmp_path, monkeypatch):
    db = _db(tmp_path)
    frame = pd.DataFrame({"png_path": ["a.png", "b.png"], "cell_area": [1.0, 9.0]})
    monkeypatch.setattr("spacr.io._read_and_join_tables", lambda _db: frame.copy())
    rule = {"threshold": 5.0, "direction": "higher"}
    assert engine.paths_by_measurements(
        db, "annotate", [{"column": "cell_area", **rule}]) == ["b.png"]
    with pytest.raises(ValueError, match="cell_aera"):
        engine.paths_by_measurements(
            db, "annotate", [{"column": "cell_aera", **rule}])


def _dialog(qtbot, db, table="png_list"):
    """The auto-annotate dialog on one database."""
    settings = engine.AnnotateSettings(db_path=db, png_table=table)
    dialog = annotate_mod._AutoAnnotateDialog(settings)
    qtbot.addWidget(dialog)
    return dialog


def test_changing_the_values_after_a_preview_withdraws_the_preview(qtbot, tmp_path):
    dialog = _dialog(qtbot, _db(tmp_path))
    dialog._values.setText("p1")
    dialog._on_preview()
    assert dialog._apply.isEnabled()
    dialog._values.setText("p2")
    assert not dialog._apply.isEnabled() and dialog.matched_paths() == []


def test_changing_the_rules_after_a_preview_withdraws_the_preview(
        qtbot, tmp_path, monkeypatch):
    dialog = _dialog(qtbot, _db(tmp_path))
    dialog._source.setCurrentIndex(1)
    monkeypatch.setattr(engine, "_crops_by_measurements", lambda *a, **k: ["x.png"])
    dialog._rules.setPlainText("cell_area > 5")
    dialog._on_preview()
    assert dialog._apply.isEnabled()
    dialog._rules.setPlainText("cell_area > 50")
    assert not dialog._apply.isEnabled()


def test_an_inclusive_rule_is_not_read_as_a_strict_one(qtbot, tmp_path, monkeypatch):
    db = _db(tmp_path)
    frame = pd.DataFrame({"png_path": ["a.png", "b.png", "c.png"],
                          "pathogen_count": [0, 1, 2]})
    monkeypatch.setattr("spacr.io._read_and_join_tables", lambda _db: frame.copy())
    dialog = _dialog(qtbot, db)
    dialog._rules.setPlainText("pathogen_count >= 1")
    assert engine.paths_by_measurements(
        db, "annotate", dialog.parsed_rules()) == ["b.png", "c.png"]
    dialog._rules.setPlainText("pathogen_count <= 1")
    assert engine.paths_by_measurements(
        db, "annotate", dialog.parsed_rules()) == ["a.png", "b.png"]


def test_auto_annotate_matches_the_open_crop_table(qtbot, tmp_path):
    db = _db(tmp_path, ("png_list", "png_list_2"))
    dialog = _dialog(qtbot, db, "png_list_2")
    dialog._values.setText("p1")
    dialog._on_preview()
    assert dialog.matched_paths() and all(
        p.startswith("/png_list_2/") for p in dialog.matched_paths())


def test_the_uncertainty_queue_reads_the_open_crop_table(tmp_path):
    db = _db(tmp_path, ("png_list", "png_list_2"))
    settings = engine.AnnotateSettings(
        db_path=db, png_table="png_list_2", queue_by_uncertainty=True)
    rows = annotate_mod._compute_total(settings, False)["filtered_rows"]
    assert rows and all(p.startswith("/png_list_2/") for p, _ in rows)


def test_a_routed_request_reads_the_open_crop_table(qtbot, tmp_path):
    from spacr.selection import ObjectRequest

    db = _db(tmp_path, ("png_list", "png_list_2"))
    screen = annotate_mod.AnnotateScreen()
    qtbot.addWidget(screen)
    screen._settings.db_path, screen._settings.png_table = db, "png_list_2"
    screen.open_object_request(ObjectRequest(
        keys=["p1_r1_c1_f1_o1"], reason="r", source="test"))
    assert [p for p, _ in screen._object_rows] == ["/png_list_2/1.png"]


def test_opening_another_set_drops_the_rows_of_the_first(qtbot, tmp_path):
    from spacr.selection import ObjectRequest

    db = _db(tmp_path, ("png_list", "png_list_2"))
    screen = annotate_mod.AnnotateScreen()
    qtbot.addWidget(screen)
    screen._compute_grid_dims = lambda: None
    screen._settings.crop_source = "png"
    screen._rebuild_grid()
    screen._open_source(str(Path(db).parents[1]))
    qtbot.waitUntil(lambda: len(screen._page_paths) == 4, timeout=5000)
    try:
        screen.open_object_request(ObjectRequest(
            keys=["p1_r1_c1_f1_o1"], reason="r", source="test"))
        screen._local_verdicts["/png_list_2/1.png"] = 1
        screen._adopt_set("png_list_2")
        qtbot.waitUntil(lambda: not screen.is_busy(), timeout=5000)
        qtbot.waitUntil(lambda: len(screen._page_paths) == 4, timeout=5000)
        assert all(p.startswith("/png_list_2/") for p, _ in screen._page_paths)
        assert not screen._local_verdicts
    finally:
        _stop(screen)


def test_a_set_without_the_annotation_column_gains_it_when_opened(qtbot, tmp_path):
    db = _db(tmp_path)
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE png_list_2 (png_path TEXT)")
        conn.execute("INSERT INTO png_list_2 VALUES ('/png_list_2/1.png')")
    screen = annotate_mod.AnnotateScreen()
    qtbot.addWidget(screen)
    screen._settings.db_path = db
    screen._worker = engine.SaveWorker(db, "annotate")
    screen._worker.start()
    try:
        screen._adopt_set("png_list_2")
        qtbot.waitUntil(lambda: screen._page_paths != [], timeout=5000)
        assert screen._page_paths == [("/png_list_2/1.png", None)]
    finally:
        _stop(screen)


def test_a_bulk_label_replaces_an_unsaved_label_on_the_same_crop(
        opened, qtbot, kbd_source):
    path = opened._page_paths[0][0]
    opened._toggle_annotation(0, 2)
    opened._apply_bulk_annotation([path], 1)
    opened._flush_pending()
    opened._worker.stop(wait=True)
    assert _db_labels(kbd_source)[path] == 1


def test_a_sorted_or_blinded_crop_set_keeps_its_last_crop(tmp_path):
    _project, db, report = _crop_set(tmp_path)
    settings = engine.AnnotateSettings(db_path=db, png_table=report["table"])
    outcome = annotate_mod._compute_total(settings, False)
    assert outcome["total"] == report["written"]
    assert annotate_mod._sorted_total(
        outcome, settings, "class_last")["total"] == report["written"]
    assert annotate_mod._blinded_total(
        outcome, settings, {})["total"] == report["written"]


def test_two_windows_on_one_crop_set_keep_both_labels(tmp_path, monkeypatch):
    import threading

    from spacr import crop_store

    project, _db_path, report = _crop_set(tmp_path)
    rows = crop_store.read_crop_set(project, report["set"])
    keys = [str(r["crop_key"]) for r in rows if r["well"] == rows[0]["well"]][:2]
    real, other = crop_store._store_set_rows, []

    def _second_window(*args, **kwargs):
        if not other:
            other.append(threading.Thread(
                target=crop_store.annotate_crop_set,
                args=(project, report["set"], {keys[1]: 2})))
            other[0].start()
            other[0].join(3)
        return real(*args, **kwargs)

    monkeypatch.setattr(crop_store, "_store_set_rows", _second_window)
    crop_store.annotate_crop_set(project, report["set"], {keys[0]: 1})
    other[0].join(60)
    assert crop_store.crop_set_column(project, report["set"], "annotate") == {
        keys[0]: 1, keys[1]: 2}


def test_a_failed_crop_set_save_keeps_the_judgements_too(tmp_path, monkeypatch):
    from spacr import crop_store

    _project, db, report = _crop_set(tmp_path)

    def _full(*_args, **_kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(crop_store, "annotate_crop_set", _full)
    worker = annotate_mod.SaveWorker(db, "annotate", table=report["table"])
    worker.submit({"k": 1}, column="annotate_verdict")
    worker.submit({"k": 1})
    worker.start()
    worker._thread.join(10)
    assert worker._failed_batch == {"k": 1}
    assert worker._failed_extra == {"annotate_verdict": {"k": 1}}


def test_store_pages_keep_their_order_while_labels_are_added(tmp_path):
    from spacr import store

    folder = tmp_path / "measurements"
    n = 20000
    rng = np.random.default_rng(3)
    paths = [f"/c/{i:06d}.png" for i in rng.permutation(n)]
    store.write_table(str(folder), "png_list", pd.DataFrame({
        "png_path": paths, "file_name": paths}),
        plate="p1", well="A01", sort_by=None)
    store.register(str(folder))
    db = str(folder / "measurements.db")
    engine.ensure_annotation_column(db, "annotate")
    before = [p for p, _ in engine.fetch_page(db, "annotate", 0, n)]
    for labelled in (paths[5000:5010], paths):
        store.edit(db, [{"key": p, "value": 1} for p in labelled],
                   kind="annotation", source="annotator", table="png_list",
                   column="annotate")
        assert [p for p, _ in engine.fetch_page(db, "annotate", 0, n)] == before


def _browser_store(tmp_path):
    """A store with one crop table and a small object table."""
    from spacr import store

    folder = tmp_path / "measurements"
    store.write_table(str(folder), "png_list", pd.DataFrame({
        "png_path": ["/c/1.png", "/c/2.png"], "object_key": [1, 2],
        "note": ["a", "b"]}), plate="p1", well="A01", sort_by=["object_key"])
    store.write_table(str(folder), "cell", pd.DataFrame({
        "object_key": [1, 1, 2, 2], "timeID": [0, 1, 0, 1],
        "fieldID": ["01", "01", "02", "f3"],
        "cell_area": [10.0, 11.0, 20.0, 21.0]}),
        plate="p1", well="A01", sort_by=["object_key"])
    store.register(str(folder))
    return str(folder)


@pytest.fixture
def browser(qtbot, monkeypatch, tmp_path):
    """A synchronous Database Browser with editing allowed."""
    from spacr import store
    from spacr.qt.screens import db_browser

    store.release_shared()
    monkeypatch.setattr(db_browser, "get_db_browser_editable", lambda: True)
    screen = db_browser.DbBrowserScreen(threaded=False)
    screen.confirm_edit_mode = lambda _message: True
    qtbot.addWidget(screen)
    yield screen
    store.release_shared()


def test_a_browser_edit_is_undone_by_typing_the_measured_value(browser, tmp_path):
    from spacr import store

    folder = _browser_store(tmp_path)
    assert browser.set_database(folder) and browser.select_table("cell")
    assert browser.enable_edit_mode(), browser.status_text()
    assert browser.edit_cell(0, "cell_area", "12.5"), browser.status_text()
    browser.refresh()
    assert browser.edit_cell(0, "cell_area", "10.0"), browser.status_text()
    with store.open(folder) as held:
        labeled = held.query(table="cell_labeled")
        assert len(held.edits(kind="browser", latest=False)) == 2
    first = labeled[(labeled["object_key"] == 1) & (labeled["timeID"] == 0)]
    assert first["cell_area"].tolist() == [10.0]


def test_the_labelled_view_lists_every_row_and_follows_new_edits(browser, tmp_path):
    from spacr import store

    folder = _browser_store(tmp_path)

    def _save(value):
        store.edit(folder, [{"object_key": 1, "timeID": 1, "value": value}],
                   kind="annotation", source="annotator", table="cell",
                   column="annotate")

    _save(3)
    assert browser.set_database(folder) and browser.select_table("cell_labeled")
    column = browser.preview_columns().index("annotate")
    assert [r[column] for r in browser.preview_rows()] == [None, 3, None, None]
    _save(4)
    browser.refresh()
    assert [r[column] for r in browser.preview_rows()] == [None, 4, None, None]
    assert browser.enable_edit_mode(), browser.status_text()
    assert browser.edit_cell(1, "annotate", "5"), browser.status_text()
    with store.open(folder) as held:
        assert set(held.edits(latest=False)["table"]) == {"cell"}


def test_a_browser_edit_of_a_crop_row_is_recorded_or_refused(browser, tmp_path):
    from spacr import store

    folder = _browser_store(tmp_path)
    assert browser.set_database(folder) and browser.select_table("png_list")
    assert browser.enable_edit_mode(), browser.status_text()
    said = browser.edit_cell(0, "note", "z")
    with store.open(folder) as held:
        recorded = len(held.edits(kind="browser", latest=False))
    assert said is (recorded == 1), browser.status_text()


def test_a_browser_edit_of_one_time_point_leaves_the_others(browser, tmp_path):
    from spacr import store

    folder = _browser_store(tmp_path)
    assert browser.set_database(folder) and browser.select_table("cell")
    assert browser.enable_edit_mode(), browser.status_text()
    said = browser.edit_cell(1, "cell_area", "99")
    with store.open(folder) as held:
        frame = held.query(table="cell_labeled") if said else held.query(table="cell")
    changed = frame[frame["cell_area"] == 99.0]
    if said:
        assert changed[["object_key", "timeID"]].values.tolist() == [[1, 1]]


@pytest.mark.parametrize("kind", ["store", "legacy"])
def test_a_text_column_holding_digits_can_be_filtered(browser, tmp_path, kind):
    folder = _browser_store(tmp_path)
    if kind == "legacy":
        folder = str(tmp_path / "old.db")
        with sqlite3.connect(folder) as conn:
            conn.execute("CREATE TABLE cell (fieldID TEXT, cell_area REAL)")
            conn.executemany("INSERT INTO cell VALUES (?, ?)", [
                ("01", 10.0), ("01", 11.0), ("02", 20.0), ("f3", 21.0)])
    assert browser.set_database(folder) and browser.select_table("cell")
    assert browser.set_filter("fieldID", "=", "01"), browser.status_text()
    assert len(browser.preview_rows()) == 2, browser.status_text()


@pytest.mark.parametrize("order", [("object_key",), ()])
def test_rows_that_share_a_sort_key_are_all_paged(tmp_path, order):
    from spacr import store
    from spacr.store_browse import StoreDb

    folder = str(tmp_path / "measurements")
    names = [f"/c/{kind}_{i}.png" for i in range(1, 6)
             for kind in ("cell", "nucleus", "pathogen")]
    store.write_table(folder, "png_list", pd.DataFrame({
        "png_path": names,
        "object_key": [i for i in range(1, 6) for _ in range(3)],
        "timeID": pd.array([None] * 15, dtype="Int64")}),
        plate="p1", well="A01", sort_by=order)
    store.register(folder)
    store.release_shared()
    db = StoreDb(folder)
    seen, after = [], None
    while True:
        _cols, rows, keys = db.chunk("png_list", ["png_path"], limit=4,
                                     after=after)
        seen += [r[0] for r in rows]
        if len(rows) < 4:
            break
        after = keys[-1]
    store.release_shared()
    assert sorted(seen) == sorted(names)
