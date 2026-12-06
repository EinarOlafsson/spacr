"""Job queue paths kept from the old Batch Runner through the 1116 rewrite.

The coverage gate on run 47674228639 found these lines, covered before the
rewrite, untested after it: the log pane clears when no job is selected and
says why when a log cannot be read; the settings table refuses a key it does
not show; the "Settings file or saved queue..." menu action adds what was
picked and nothing when the picker is cancelled.
"""
from __future__ import annotations

import pytest

from tests.qt.test_job_queue_1116 import (  # noqa: F401  (fixtures)
    _open_queue,
    _ready_job,
    _spacr_home,
    window,
)

pytestmark = pytest.mark.qt


def test_the_log_pane_clears_when_no_job_is_selected(window, tmp_path):
    screen = _open_queue(window)
    job = _ready_job(screen.controller(), tmp_path)
    log = tmp_path / "job.log"
    log.write_text("something ran\n", encoding="utf-8")
    job.log_path = str(log)
    screen._load_log(job)
    assert screen.log_text() == "something ran\n"
    screen._load_log(None)
    assert screen.log_text() == ""


def test_an_unreadable_log_says_so_in_the_pane(window, tmp_path, monkeypatch):
    import spacr.qt.screens.batch as batch_mod

    screen = _open_queue(window)
    job = _ready_job(screen.controller(), tmp_path)
    log = tmp_path / "locked.log"
    log.write_text("hidden\n", encoding="utf-8")
    job.log_path = str(log)

    def _refuse(*_args, **_kwargs):
        raise PermissionError("permission denied")

    monkeypatch.setattr(batch_mod, "open", _refuse, raising=False)
    screen._load_log(job)
    assert "could not read" in screen.log_text()
    assert str(log) in screen.log_text()
    assert "permission denied" in screen.log_text()


def test_the_settings_table_refuses_a_setting_it_does_not_show(window, tmp_path):
    screen = _open_queue(window)
    job = _ready_job(screen.controller(), tmp_path)
    dialog = screen.open_table(job.id)
    assert dialog.row_of("no_such_setting_anywhere") < 0
    assert dialog.edit("no_such_setting_anywhere", "1") is False
    assert not dialog.apply_button.isEnabled()


@pytest.mark.parametrize("picked", [True, False], ids=["picked", "cancelled"])
def test_the_settings_file_action_adds_only_what_was_picked(window, tmp_path,
                                                             monkeypatch, picked):
    import spacr.qt.screens.batch as batch_mod

    screen = _open_queue(window)
    added = []
    monkeypatch.setattr(screen.controller(), "add_path", added.append)
    chosen = str(tmp_path / "mask_settings.json") if picked else ""
    monkeypatch.setattr(batch_mod.QFileDialog, "getOpenFileName",
                        staticmethod(lambda *_a, **_k: (chosen, "")))
    screen._pick_file()
    assert added == ([chosen] if picked else [])
