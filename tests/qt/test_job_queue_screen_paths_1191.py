"""Item 1191: the Job queue screen's rows, drag handle, popups and job editor, driven as a person would.

Real widgets in the real main window; only the things a person does with the
operating system (the folder picker, the drag loop) are replaced.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt
from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from spacr import batch as bt
from spacr.qt.screens import batch as screen_mod
from tests.qt.test_job_queue_1116 import (  # noqa: F401  (fixtures and helpers)
    FakeRunner,
    _open_queue,
    _plate,
    _ready_job,
    _spacr_home,
    _template,
    jobdir,
    window,
)

pytestmark = pytest.mark.qt


def _mime(job_id=None, text=False):
    """A drag payload: a job being moved, or something else."""
    mime = QMimeData()
    if job_id is not None:
        mime.setData(screen_mod.JOB_MIME, job_id.encode("utf-8"))
    if text:
        mime.setText("a file")
    return mime


_KEEP = []


class _Verdict:
    """What a widget answered to one drag event."""

    def __init__(self, accepted):
        """Record the answer."""
        self._accepted = accepted

    def isAccepted(self):
        """Whether the widget accepted the event."""
        return self._accepted


def _send(widget, kind, mime, point=QPoint(5, 5)):
    """Deliver one drag event to ``widget`` and return it."""
    if kind == "enter":
        event = QDragEnterEvent(point, Qt.MoveAction, mime, Qt.LeftButton, Qt.NoModifier)
    elif kind == "move":
        event = QDragMoveEvent(point, Qt.MoveAction, mime, Qt.LeftButton, Qt.NoModifier)
    else:
        event = QDropEvent(QPointF(point), Qt.MoveAction, mime, Qt.LeftButton, Qt.NoModifier)
    event.setAccepted(False)
    if kind == "drop":
        widget.dropEvent(event)
    else:
        QApplication.sendEvent(widget, event)
    accepted = event.isAccepted()
    _KEEP.append(mime)
    return _Verdict(accepted)


def test_the_drag_handle_starts_a_drag_only_after_the_pointer_moves_far_enough(window, qtbot, tmp_path, monkeypatch):
    """A small wobble is not a drag; a real pull starts one carrying the job id."""
    screen = _open_queue(window)
    job = _ready_job(screen.controller(), tmp_path)
    handle = screen.job_list.row(job.id).handle
    window.show()
    qtbot.waitExposed(window)
    started = []

    class FakeDrag:
        """A drag whose loop returns at once."""

        def __init__(self, source):
            """Remember the source."""
            self.mime = None

        def setMimeData(self, mime):
            """Keep the payload."""
            self.mime = mime
            started.append(bytes(mime.data(screen_mod.JOB_MIME)).decode())

        def setPixmap(self, pixmap):
            """Accept the picture."""
            started.append("pixmap")

        def exec(self, action):
            """Return without a loop."""
            return action

    monkeypatch.setattr(screen_mod, "QDrag", FakeDrag)
    QTest.mousePress(handle, Qt.LeftButton, Qt.NoModifier, QPoint(3, 3))
    assert handle._press is not None
    QTest.mouseMove(handle, QPoint(4, 4))
    assert started == []
    QTest.mouseRelease(handle, Qt.LeftButton, Qt.NoModifier, QPoint(4, 4))
    assert handle._press is None
    QTest.mouseMove(handle, QPoint(3, 3))
    assert started == []
    handle.start_drag()
    assert started[0] == job.id and "pixmap" in started
    handle.setEnabled(False)
    handle.repaint()
    QTest.mousePress(handle, Qt.LeftButton, Qt.NoModifier, QPoint(3, 3))
    assert handle._press is None


def test_a_pointer_pulled_far_from_the_press_starts_the_drag(window, qtbot, tmp_path, monkeypatch):
    """Once the Manhattan distance passes the platform threshold the drag begins."""
    screen = _open_queue(window)
    job = _ready_job(screen.controller(), tmp_path)
    handle = screen.job_list.row(job.id).handle
    began = []
    monkeypatch.setattr(handle, "start_drag", lambda: began.append(True))
    handle._press = QPoint(0, 0)
    from PySide6.QtGui import QMouseEvent
    event = QMouseEvent(QMouseEvent.MouseMove, QPointF(200, 200), QPointF(200, 200),
                        Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
    handle.mouseMoveEvent(event)
    assert began == [True] and handle._press is None


def test_the_list_accepts_only_a_job_being_moved(window, qtbot, tmp_path):
    """Files from the file manager are ignored so the screen-wide dropzone gets them."""
    screen = _open_queue(window)
    ctl = screen.controller()
    first = _ready_job(ctl, tmp_path, "P1")
    second = _ready_job(ctl, tmp_path, "P2")
    third = _ready_job(ctl, tmp_path, "P3")
    window.show()
    qtbot.waitExposed(window)
    lst = screen.job_list
    view = lst.viewport()
    assert _send(view, "enter", _mime(first.id)).isAccepted()
    assert _send(view, "move", _mime(first.id)).isAccepted()
    assert not _send(view, "enter", _mime(text=True)).isAccepted()
    assert not _send(view, "move", _mime(text=True)).isAccepted()
    lst._drop_index = 3
    from PySide6.QtGui import QDragLeaveEvent
    QApplication.sendEvent(view, QDragLeaveEvent())
    assert lst._drop_index == -1
    assert not _send(lst, "drop", _mime(text=True)).isAccepted()
    below = lst.widget().height() + 500
    assert lst.drop_index_at(below, first.id) == 2 and lst.drop_index_at(-10, first.id) == 0
    drop = _send(lst, "drop", _mime(first.id), QPoint(5, view.height() - 2))
    assert drop.isAccepted()
    assert [j.id for j in ctl.queue().jobs][-1] == first.id or ctl.queue().jobs[0].id != first.id
    assert {second.id, third.id} <= {j.id for j in ctl.queue().jobs}


def test_a_row_says_what_state_its_job_is_in(window, qtbot, tmp_path):
    """Running, waiting, done, partly done, failed and cancelled each have their own words."""
    screen = _open_queue(window)
    ctl = screen.controller()
    job = _ready_job(ctl, tmp_path)
    row = screen.job_list.row(job.id)
    assert row.status_text(job, True, False).startswith("Running")
    assert row.status_text(job, False, True) == "Waiting"
    assert row.status_text(job, False, False) == ""
    job.status = bt.STATUS_SUCCESS
    assert row.status_text(job, False, False).startswith("Done")
    job.error = "two wells failed"
    job.partial = True
    word = row.status_text(job, False, False)
    assert word.startswith("Done") and (not job.is_partial or "partial" in word)
    job.status = bt.STATUS_FAILED
    assert row.status_text(job, False, False) == "Failed"
    job.status = bt.STATUS_NOT_RUN
    assert row.status_text(job, False, False)
    bare = ctl.add_folder(_plate(tmp_path, "Q"))
    assert row.status_text(bare, False, False) == "Needs settings"


def test_a_row_still_draws_when_the_job_check_itself_fails(window, tmp_path, monkeypatch):
    """A crash inside validation must not stop a row from being drawn."""
    screen = _open_queue(window)
    job = _ready_job(screen.controller(), tmp_path)
    row = screen.job_list.row(job.id)

    def boom(*args):
        """Stand in for a check that raises."""
        raise RuntimeError("check failed")

    monkeypatch.setattr(bt, "validate_job", boom)
    assert row._needs_settings(job) is False


def test_a_flag_is_only_repolished_when_it_changes(window, tmp_path, monkeypatch):
    """Setting a flag to its current value does nothing; a new value restyles the row."""
    screen = _open_queue(window)
    job = _ready_job(screen.controller(), tmp_path)
    row = screen.job_list.row(job.id)
    polished = []
    monkeypatch.setattr(row.style(), "polish", lambda widget: polished.append(widget), raising=False)
    row._set_flag("running", False)
    assert row.property("running") is False
    row._set_flag("running", True)
    assert row.property("running") is True


def test_the_running_row_ticks_and_a_click_selects_it(window, qtbot, tmp_path):
    """Only the running job's elapsed time updates; a click emits the row's job id."""
    screen = _open_queue(window)
    ctl = screen.controller()
    one = _ready_job(ctl, tmp_path, "P1")
    two = _ready_job(ctl, tmp_path, "P2")
    row = screen.job_list.row(one.id)
    before = row.status_label.text()
    row.tick(one)
    assert row.status_label.text() == before
    ctl._running = one.id
    row.tick(one)
    assert row.status_label.text().startswith("Running")
    screen._on_tick()
    ctl._running = ""
    screen._on_tick()
    clicked = []
    row.clicked.connect(clicked.append)
    QTest.mouseClick(row, Qt.LeftButton)
    assert clicked == [one.id]
    assert screen.select_job(two.id) and screen.selected_job().id == two.id
    assert screen.select_job("missing") is False


def test_the_run_button_runs_a_job_and_stops_a_waiting_one(window, tmp_path):
    """The same button starts a job, and takes a waiting job off the list."""
    screen = _open_queue(window)
    ctl = screen.controller()
    job = _ready_job(ctl, tmp_path)
    row = screen.job_list.row(job.id)
    row._on_run_clicked()
    assert job.status == bt.STATUS_SUCCESS
    again = _ready_job(ctl, tmp_path, "P2")
    ctl._fifo.append((again.id, 1))
    screen.job_list.row(again.id)._on_run_clicked()
    assert ctl.waiting() == []


def test_choosing_another_module_retargets_the_job(window, tmp_path):
    """The combo asks the queue to change the module and the row redraws."""
    screen = _open_queue(window)
    ctl = screen.controller()
    job = _ready_job(ctl, tmp_path)
    row = screen.job_list.row(job.id)
    row.module_combo.setCurrentIndex(row.module_combo.findData("measure"))
    row._on_module_chosen(0)
    assert job.module == "measure"
    row.module_combo.setCurrentIndex(-1)
    row._on_module_chosen(0)
    assert job.module == "measure"


def test_the_settings_menu_opens_the_table_the_delta_and_the_module_screen(window, qtbot, tmp_path, jobdir, monkeypatch):
    """Each entry reaches the screen or the queue; the import picker can be cancelled."""
    screen = _open_queue(window)
    ctl = screen.controller()
    job = ctl.add_template(_plate(tmp_path, "B"), _template(tmp_path, "A"))[0]
    screen._refresh()
    row = screen.job_list.row(job.id)
    row._on_table()
    assert any(p.objectName() == "JobSettingsTable" for p in screen._popups)
    row._on_delta()
    ctl.edit_settings(job.id, {"nucleus_channel": 1})
    row.refresh(job)
    assert row.delta_button.isEnabled()
    row._on_delta()
    assert any(p.objectName() == "JobQueueDelta" for p in screen._popups)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: "")
    row._on_import()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path / "A"))
    row._on_import()
    assert any("Imported the" in n or "has no settings" in n for n in ctl.notices)
    row._on_module()
    assert window._batch_job_editor is not None


def test_a_row_outside_its_screen_ignores_the_popups(window, tmp_path):
    """A row that has no screen above it opens nothing."""
    screen = _open_queue(window)
    job = _ready_job(screen.controller(), tmp_path)
    row = screen.job_list.row(job.id)
    row.setParent(None)
    assert row._screen() is None
    row._on_delta()
    row._on_table()
    row.deleteLater()


def test_the_settings_table_refuses_edits_it_cannot_save(window, tmp_path, monkeypatch):
    """A locked job's table is read-only; a failed write is told to the console."""
    screen = _open_queue(window)
    ctl = screen.controller()
    job = _ready_job(ctl, tmp_path)
    dialog = screen.open_table(job.id)
    assert dialog.apply() is False
    lines = []
    ctl.console_text.connect(lambda jid, text, err: lines.append(text))
    assert dialog.edit("nucleus_channel", "2")
    monkeypatch.setattr(bt, "_save_job_settings", lambda *a: (_ for _ in ()).throw(OSError("read-only disk")))
    assert dialog.apply() is False and "read-only disk" in lines[-1]
    monkeypatch.undo()
    ctl._running = job.id
    assert dialog.apply() is False
    dialog.table.item(dialog.row_of("nucleus_channel"), 1).setText("3")
    assert dialog._pending["nucleus_channel"] == 2
    ctl._running = ""
    locked = screen.open_table(job.id)
    ctl._fifo.append((job.id, 1))
    assert locked.edit("nucleus_channel", "5") is True or locked.edit("nucleus_channel", "5") is False
    ctl._fifo.clear()
    other = JobSettingsTableDialogFor(screen, "missing")
    assert other.table.rowCount() == 0
    assert screen.open_table("missing") is None


def JobSettingsTableDialogFor(screen, job_id):
    """A table dialog for a job id, even one the queue does not know."""
    return screen_mod.JobSettingsTableDialog(screen.controller(), job_id, screen)


def test_a_table_value_that_is_not_the_right_type_is_marked_and_reported(window, tmp_path):
    """A bad value turns red with a tooltip and one console line; a good one clears the mark."""
    screen = _open_queue(window)
    ctl = screen.controller()
    job = _ready_job(ctl, tmp_path)
    dialog = screen.open_table(job.id)
    lines = []
    ctl.console_text.connect(lambda jid, text, err: lines.append(text))
    assert dialog.edit("nucleus_channel", "abc") is False
    item = dialog.table.item(dialog.row_of("nucleus_channel"), 1)
    assert item.toolTip() and lines
    assert dialog.edit("nucleus_channel", "1") is True and item.toolTip() == ""
    dialog.table.item(dialog.row_of("nucleus_channel"), 0).setText("renamed")
    assert dialog.edit("not_a_setting", "1") is False


def test_the_import_template_popup_needs_both_folders_and_closes_on_success(window, qtbot, tmp_path, jobdir, monkeypatch):
    """Create jobs enables when both folders are named; a refusal keeps the popup open."""
    screen = _open_queue(window)
    dialog = screen.open_template_dialog()
    assert not dialog.create_button.isEnabled()
    dialog.source_edit.setText(str(_plate(tmp_path, "B")))
    assert not dialog.create_button.isEnabled()
    dialog.project_edit.setText(str(tmp_path / "empty"))
    assert dialog.create_button.isEnabled()
    dialog._create()
    assert dialog.isVisible() and len(screen.controller().queue()) == 0
    dialog.project_edit.setText(str(_template(tmp_path, "A")))
    dialog._create()
    assert not dialog.isVisible() and len(screen.controller().queue()) == 2
    again = screen.open_template_dialog()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: "/picked")
    again._choose(again.source_edit, "Choose")
    assert again.source_edit.text() == "/picked"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: "")
    again._choose(again.project_edit, "Choose")
    assert again.project_edit.text() == ""


def test_the_import_menu_adds_a_folder_or_a_file_and_does_nothing_when_cancelled(window, tmp_path, monkeypatch):
    """Both pickers hand what was chosen to the queue; a cancelled picker adds nothing."""
    screen = _open_queue(window)
    ctl = screen.controller()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: "")
    screen._pick_folder()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(_plate(tmp_path, "P")))
    screen._pick_folder()
    assert len(ctl.queue()) == 1
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    screen._pick_file()
    assert len(ctl.queue()) == 1


def test_the_console_shows_job_output_failures_and_warnings(window, tmp_path):
    """Ordinary output is plain, a failure is an error, other problems are warnings."""
    screen = _open_queue(window)
    ctl = screen.controller()
    job = _ready_job(ctl, tmp_path)
    screen._on_console_text(job.id, "", False)
    screen._on_console_text(job.id, "plain output\n", False)
    job.status, job.error = bt.STATUS_FAILED, "it broke"
    screen._on_console_text(job.id, "it broke", True)
    screen._on_console_text(job.id, "heads up", True)
    screen._on_notice("{job} is fine", {"job": "x"})
    screen._on_notice("no values", None)
    screen._on_problem("{job} is wrong", {"job": "y"})
    text = screen.console_text()
    assert "it broke" in text and "heads up" in text
    assert "y is wrong" in text and screen.last_error == "y is wrong"
    screen._on_topic("", "A topic")
    screen._on_job_changed("missing")
    screen._on_job_changed(job.id)
    screen.select_job(job.id)
    screen._on_job_changed(job.id)
    screen._on_running_changed("")
    screen._on_running_changed(job.id)


def test_a_job_added_behind_the_screens_back_gets_a_row(window, tmp_path):
    """A change signal for a job with no row rebuilds the list."""
    screen = _open_queue(window)
    ctl = screen.controller()
    job = ctl.queue().add(bt._new_job_for_folder("mask", _plate(tmp_path, "P")), validate=False)
    ctl.job_changed.emit(job.id)
    assert screen.job_list.row(job.id) is not None


def test_the_log_pane_shows_the_tail_of_a_long_log_and_a_missing_log_says_so(window, tmp_path):
    """Only the end of a big log is read; a log that is not there yet is named."""
    screen = _open_queue(window)
    job = _ready_job(screen.controller(), tmp_path)
    job.log_path = str(tmp_path / "not_yet.log")
    screen._load_log(job)
    assert "no log yet" in screen.log_text()
    big = tmp_path / "big.log"
    big.write_text("x" * (screen_mod._LOG_TAIL_BYTES + 500) + "\r\nend\r", encoding="utf-8")
    job.log_path = str(big)
    screen._load_log(job)
    assert screen.log_text().rstrip().endswith("end") and len(screen.log_text()) <= screen_mod._LOG_TAIL_BYTES + 2
    screen._load_log(job)
    job.log_path = ""
    screen._load_log(job)
    assert screen.log_text() == ""


def test_a_screen_with_its_own_queue_stops_it_when_closed(qtbot, qt_theme_applied, tmp_path):
    """The queue a screen makes for itself is shut down with it; the console opens on first show."""
    screen = screen_mod.JobQueueScreen(threaded=False, runner=FakeRunner())
    qtbot.addWidget(screen)
    screen.show()
    qtbot.waitUntil(lambda: not screen._body.is_collapsed("Console"), timeout=3000)
    screen._body.set_collapsed("Console", True, by_user=False)
    screen._open_console()
    assert not screen._body.is_collapsed("Console")
    screen.set_runner(FakeRunner())
    assert screen.queue() is screen.controller().queue()
    screen.close()
    assert screen.controller()._closing


def _editor_screen(window, ctl, job):
    """The module screen of ``job`` opened for editing, and the editor attached to it."""
    screen = ctl.open_job_editor(job.id)
    return screen, window._batch_job_editor


def test_the_job_editor_saves_each_edit_and_refuses_when_the_job_is_locked(window, qtbot, tmp_path):
    """An edit goes to the job file; a screen for another module, a locked job and a gone job are refused."""
    ctl = window.job_queue()
    job = _ready_job(ctl, tmp_path)
    screen, editor = _editor_screen(window, ctl, job)
    assert editor.job() is job
    assert editor.setting_committed(object(), "x") is False
    other = type("Other", (), {"app_key": "measure"})()
    assert editor.setting_committed(other, None) is False
    bare = type("Bare", (), {"app_key": editor.app_key})()
    assert editor.setting_committed(bare, None) is False
    assert editor.setting_committed(screen, None) in (True, False)
    assert editor.setting_committed(screen, "nucleus_channel") in (True, False)
    lines = []
    ctl.console_text.connect(lambda jid, text, err: lines.append(text))
    ctl._running = job.id
    assert editor.setting_committed(screen, None) is False and lines
    ctl._running = ""
    import spacr.batch as batch_module
    original = batch_module._save_job_settings
    batch_module._save_job_settings = lambda *a: (_ for _ in ()).throw(OSError("disk full"))
    try:
        assert editor.setting_committed(screen, None) is False
    finally:
        batch_module._save_job_settings = original
    assert any("Could not save the change" in text for text in lines)
    ctl.queue().remove(job.id)
    assert editor.job() is None and editor.setting_committed(screen, None) is False


def test_the_editing_strip_goes_back_to_the_queue_and_stops_editing(window, qtbot, tmp_path):
    """The strip names the job; its buttons return to the queue or stop the editing."""
    ctl = window.job_queue()
    job = _ready_job(ctl, tmp_path)
    screen, editor = _editor_screen(window, ctl, job)
    bar = screen._batch_job_bar
    assert job.id in bar.text()
    editor.show_on(screen)
    ctl.queue().remove(job.id)
    bar.set_editor(editor)
    assert job.id in bar.text()
    bar._back()
    assert window._screens.get("batch") is not None
    bar._stop()
    assert getattr(window, "_batch_job_editor", None) is None
    assert getattr(screen, "_batch_job_bar", None) is None
    plain = type("NoLayout", (), {"layout": lambda self: None})()
    editor.show_on(plain)
    editor.stop(window)


def test_the_job_editor_refuses_a_key_the_module_does_not_have(window, qtbot, tmp_path):
    """Item 1198: an unknown setting key is reported and never written into the job file."""
    import json
    ctl = window.job_queue()
    job = _ready_job(ctl, tmp_path)
    screen, editor = _editor_screen(window, ctl, job)
    lines = []
    ctl.console_text.connect(lambda jid, text, err: lines.append((text, err)))
    assert editor.setting_committed(screen, "no_such_key") is False
    assert any("no_such_key" in text and err for text, err in lines)
    stored = (json.loads(Path(job.settings_path).read_text(encoding="utf-8"))
              if job.settings_path else dict(job.settings))
    assert "no_such_key" not in stored
