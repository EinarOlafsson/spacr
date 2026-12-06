"""The Database Browser's edit guards on a spaCR store project.

Edit mode is live since the store edit log (S5, ``spacr.store.edit``): the
Browser arms it on a store project and records one edit row per cell. S6
(0216450fe5) deleted the SQLite-era guard tests along with the SQLite write
path, and run 47674228639 then read the guards themselves as untested.
These tests drive every refusal against a store project; the happy path is
in ``tests/qt/test_s6_db_browser_store.py``.
"""
from __future__ import annotations

import pytest

from spacr import store
from spacr.qt.screens import db_browser as browser_mod
from tests.qt.test_s6_db_browser_store import (  # noqa: F401  (fixtures)
    _allow_editing,
    _isolated,
    _screen_project,
    screen,
)

pytestmark = pytest.mark.qt


@pytest.fixture
def written(monkeypatch):
    """Stand in for the edit log; record what the Browser asks it to write."""
    rows = []

    def _edit(target, edits, *, kind, author, source, session=None):
        """Record the edit rows."""
        rows.extend(edits)
        return len(edits)

    monkeypatch.setattr(store, "edit", _edit, raising=False)
    return rows


@pytest.fixture
def small(tmp_path):
    path = str(tmp_path / "measurements")
    _screen_project(path, plates=1, wells=1, fields=1, cells_per_field=5,
                    n_features=60)
    return path


@pytest.fixture
def armed(screen, small, written):
    _allow_editing()
    screen.confirm_edit_mode = lambda _message: True
    assert screen.set_database(small) is True, screen.status_text()
    assert screen.enable_edit_mode() is True, screen.status_text()
    return screen


def test_a_declined_confirmation_stays_read_only(screen, small, written):
    _allow_editing()
    screen.confirm_edit_mode = lambda _message: False
    screen.set_database(small)
    assert screen.enable_edit_mode() is False
    assert not screen.edit_mode_enabled()
    assert "still read-only" in screen.status_text()


def test_a_raising_confirmation_stays_read_only(screen, small, written):
    _allow_editing()

    def _boom(_message):
        raise RuntimeError("no display")

    screen.confirm_edit_mode = _boom
    screen.set_database(small)
    assert screen.enable_edit_mode() is False
    assert not screen.edit_mode_enabled()
    assert "no display" in screen.status_text()


def test_a_database_opened_for_the_user_is_not_armed(screen, small, written):
    _allow_editing()
    screen.confirm_edit_mode = lambda _m: pytest.fail("must not be asked")
    screen.set_database(small, explicit=False)
    assert screen.enable_edit_mode() is False
    assert "opened for you" in screen.status_text()


@pytest.mark.parametrize("button", ["Yes", "Cancel"])
def test_the_default_confirmation_is_a_dialog_that_must_be_accepted(
        screen, small, monkeypatch, button):
    answer = getattr(browser_mod.QMessageBox, button)
    monkeypatch.setattr(browser_mod.QMessageBox, "exec", lambda _box: answer)
    screen.set_database(small)
    assert screen._default_confirm("Edit?") is (button == "Yes")


def test_the_toggle_asks_and_unticking_disarms(screen, small, written):
    _allow_editing()
    changes = []
    screen.edit_mode_changed.connect(changes.append)
    screen.confirm_edit_mode = lambda _message: False
    screen.set_database(small)
    screen._edit_check.setChecked(True)
    assert not screen.edit_mode_enabled() and not screen._edit_check.isChecked()
    screen.confirm_edit_mode = lambda _message: True
    screen._edit_check.setChecked(True)
    assert screen.edit_mode_enabled()
    screen._edit_check.setChecked(False)
    assert not screen.edit_mode_enabled()
    assert "back to read-only" in screen.status_text()
    assert changes == [True, False]


def test_an_edit_shows_its_statement_and_records_one_row(armed, written):
    assert armed.edit_cell(0, "cell_area", "12.5") is True, armed.status_text()
    assert armed.pending_edit_sql().startswith("store.edit cell.cell_area where")
    assert len(written) == 1 and written[0]["value"] == 12.5


def test_editing_a_cell_to_its_current_value_writes_nothing(armed, written):
    current = armed._model.value(0, "cell_area")
    assert armed.edit_cell(0, "cell_area", repr(current)) is True
    assert "already that value" in armed.status_text()
    assert written == []


def test_an_unknown_column_is_refused(armed, written):
    assert armed.edit_cell(0, "no_such_column", "1") is False
    assert "not a column" in armed.status_text()
    assert written == []


def test_an_uncoercible_value_is_refused(armed, written):
    assert armed.edit_cell(0, "cell_area", "abc") is False
    assert "Edit refused" in armed.status_text()
    assert written == []


def test_a_failing_edit_log_is_reported(armed, monkeypatch):
    def _fail(*_args, **_kwargs):
        raise ValueError("edit log is locked")

    monkeypatch.setattr(store, "edit", _fail, raising=False)
    assert armed.edit_cell(0, "cell_area", "3") is False
    assert "Edit failed" in armed.status_text()
    assert "locked" in armed.status_text()


def test_without_a_table_nothing_is_edited(armed, written):
    armed._table = ""
    assert armed.edit_cell(0, "cell_area", "3") is False
    assert "pick a table first" in armed.status_text()


def test_edit_mode_armed_for_another_database_turns_itself_off(armed, written):
    armed._edit_path = armed._db.path + ".other"
    assert armed.edit_cell(0, "cell_area", "3") is False
    assert "different database" in armed.status_text()
    assert not armed.edit_mode_enabled()


def test_a_table_without_a_row_key_stays_read_only(armed, written, monkeypatch):
    monkeypatch.setattr(armed._db, "row_key", lambda _table: ("none", []))
    assert armed.edit_cell(0, "cell_area", "3") is False
    assert "no rowid and no primary key" in armed.status_text()
    armed._update_edit_ui()
    assert "has no row key" in armed._edit_note.text()
    assert written == []


def test_an_incomplete_row_address_is_refused(armed, written, monkeypatch):
    key = armed._model.row_key(0)
    monkeypatch.setattr(armed._model, "row_key", lambda _row: tuple(key[:-1]))
    assert armed.edit_cell(0, "cell_area", "3") is False
    assert "incomplete" in armed.status_text()
    assert written == []


def test_a_table_list_that_cannot_be_read_is_reported(screen, small, monkeypatch):
    screen.set_database(small)

    def _unreadable():
        raise OSError("disk went away")

    monkeypatch.setattr(screen._db, "tables", _unreadable)
    assert screen.select_table("cell") is False
    assert screen.status_text()
