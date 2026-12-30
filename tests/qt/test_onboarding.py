"""Tests for the Batch-5 onboarding features."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_qsettings(monkeypatch, qt_theme_applied, tmp_path):
    """Redirect QSettings into ``tmp_path`` before clearing it.

    NativeFormat has to move as well: ``QSettings("spacr", "qt")`` — the
    object ``first_run._settings()`` builds — ignores ``setDefaultFormat`` and
    ``setPath(IniFormat, ...)``, so the Ini-only redirect left ``.clear()``
    wiping the developer's real ``~/.config/spacr/qt.conf``.

    **SystemScope has to move too, and leaving it behind was a real bug.**
    ``tests/conftest.py::_redirect_qsettings`` points all four (format, scope)
    pairs at one per-test sandbox directory, so ``<sandbox>/spacr/qt.conf`` is
    the UserScope file AND the SystemScope file. ``_skip_first_launch_tour``
    (autouse in ``tests/qt/conftest.py``, and it runs before this fixture)
    writes the "tour seen" flag into it. Moving UserScope alone therefore left
    SystemScope still pointing at a file that says the tour was seen — and
    ``QSettings`` falls back from UserScope to SystemScope on a missing key, so
    ``reset_tour_state()`` removed the flag and ``was_tour_shown()`` answered
    True anyway. The two tests that assert the reset were red on the fallback,
    not on ``first_run``.
    """
    from PySide6.QtCore import QCoreApplication, QSettings
    QCoreApplication.setOrganizationName("spacr-test")
    QCoreApplication.setApplicationName("qt-onboarding-test")
    QSettings.setDefaultFormat(QSettings.IniFormat)
    for fmt in (QSettings.NativeFormat, QSettings.IniFormat):
        for scope in (QSettings.UserScope, QSettings.SystemScope):
            QSettings.setPath(fmt, scope, str(tmp_path))
    QSettings("spacr", "qt").clear()
    # `_skip_first_launch_tour` (autouse in conftest) marks the tour
    # seen so MainWindow-constructing tests don't fire the overlay,
    # but our `.clear()` above wipes it. Re-mark AFTER clearing.
    try:
        from spacr.qt.first_run import mark_tour_seen
        mark_tour_seen()
    except Exception:
        pass
    yield


# ---------------------------------------------------------------------------
# First-launch tour state
# ---------------------------------------------------------------------------

def test_tour_state_defaults_to_unseen(qt_theme_applied):
    # The _isolated_qsettings fixture marks the tour seen so
    # MainWindow-constructing tests skip the overlay; here we
    # explicitly want the "no state stored" case.
    from spacr.qt.first_run import (
        was_tour_shown, reset_tour_state,
    )
    reset_tour_state()
    assert was_tour_shown() is False


def test_mark_and_reset_tour_state(qt_theme_applied):
    from spacr.qt.first_run import (
        mark_tour_seen, was_tour_shown, reset_tour_state,
    )
    mark_tour_seen()
    assert was_tour_shown() is True
    reset_tour_state()
    assert was_tour_shown() is False


def test_maybe_show_tour_respects_seen_flag(qtbot, qt_theme_applied):
    from spacr.qt.app import MainWindow
    from spacr.qt.first_run import (
        maybe_show_tour, mark_tour_seen,
    )
    win = MainWindow()
    qtbot.addWidget(win)
    mark_tour_seen()
    assert maybe_show_tour(win) is None    # already seen → skipped


def test_maybe_show_tour_force_bypasses_seen(qtbot, qt_theme_applied):
    from spacr.qt.app import MainWindow
    from spacr.qt.first_run import maybe_show_tour, mark_tour_seen
    win = MainWindow()
    qtbot.addWidget(win)
    mark_tour_seen()
    overlay = maybe_show_tour(win, force=True)
    assert overlay is not None
    overlay.close()


def test_default_tour_has_at_least_five_steps():
    from spacr.qt.first_run import DEFAULT_TOUR
    assert len(DEFAULT_TOUR) >= 5
    for step in DEFAULT_TOUR:
        assert step.title and step.body


# ---------------------------------------------------------------------------
# Recent runs on the home page
# ---------------------------------------------------------------------------

def _recent_runs_texts(qtbot, win):
    """Open Home's Recent runs folder and return its texts once the journal is read.

    The folder is shut on a first start. Home reads the journal on a worker
    when the folder is opened. Only the panel's own labels are returned: the
    News panel shows the newest release notes, whose text names modules.
    """
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QLabel
    aside = win._startup._navigator_aside
    folder = aside._navigator_folders["Recent runs"]
    assert folder.shut
    with qtbot.waitSignal(aside._journal_jobs.job_finished, timeout=30000) as read:
        folder.set_shut(False)
    assert read.args == [True]
    # the hint shown before the journal was read is deleted when Qt returns to its event loop
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    return [w.text() for w in aside._recent.findChildren(QLabel)]


def test_home_page_shows_empty_hint_when_history_empty(
        qtbot, qt_theme_applied, tmp_path, monkeypatch,
):
    """The Insights dashboard now always shows the Recent-runs card,
    even when the journal is empty — but the card body should say
    "No runs yet…" rather than list runs."""
    from spacr import run_journal as rj
    monkeypatch.setattr(rj, "runs_root", lambda: tmp_path)
    from spacr.qt.app import MainWindow
    win = MainWindow()
    qtbot.addWidget(win)
    labels = _recent_runs_texts(qtbot, win)
    # Card header IS present ("RECENT RUNS") but body should carry the
    # "No runs yet" hint.
    assert any("RECENT RUNS" in lbl for lbl in labels)
    assert any("No runs yet" in lbl for lbl in labels)


def test_home_page_shows_recent_runs_when_history_present(
        qtbot, qt_theme_applied, tmp_path, monkeypatch,
):
    from spacr import run_journal as rj
    monkeypatch.setattr(rj, "runs_root", lambda: tmp_path)
    with rj.open_run("mask", {"src": "/tmp/x"}):
        pass
    from spacr.qt.app import MainWindow
    win = MainWindow()
    qtbot.addWidget(win)
    labels = _recent_runs_texts(qtbot, win)
    assert any("RECENT RUNS" in lbl for lbl in labels)
    assert "Mask" in labels, "the run is a row with the name of its module"
    assert "No runs yet." not in labels


# ---------------------------------------------------------------------------
# Empty-state banner on AppScreen
# ---------------------------------------------------------------------------

def test_empty_state_banner_visible_when_src_empty(qtbot, qt_theme_applied):
    from spacr.qt.screens.app_screen import AppScreen
    screen = AppScreen("mask")
    qtbot.addWidget(screen)
    assert screen._empty_state_card is not None


def test_empty_state_banner_hides_when_src_gets_text(qtbot, qt_theme_applied):
    from PySide6.QtWidgets import QLineEdit
    from spacr.qt.screens.app_screen import AppScreen
    screen = AppScreen("mask")
    qtbot.addWidget(screen)
    src_widget = screen._settings_model._widgets.get("src")
    assert isinstance(src_widget, QLineEdit)
    src_widget.setText("/tmp/some/plate")
    for _ in range(3):
        qtbot.wait(30)
    assert not screen._empty_state_card.isVisible()


# ---------------------------------------------------------------------------
# Command palette wire
# ---------------------------------------------------------------------------

def test_command_palette_can_be_constructed(qtbot, qt_theme_applied):
    from spacr.qt.app import MainWindow
    from spacr.qt.command_palette import CommandPalette
    win = MainWindow()
    qtbot.addWidget(win)
    palette = CommandPalette(win)
    qtbot.addWidget(palette)
    # Commands should include at least the apps + Preferences + shortcut cheat
    labels = [c.label for c in palette._commands]
    assert any("Mask" in l for l in labels)
    assert any("Preferences" in l for l in labels)
    assert any("shortcuts" in l.lower() for l in labels)


def test_command_palette_filter_narrows_results(qtbot, qt_theme_applied):
    from spacr.qt.app import MainWindow
    from spacr.qt.command_palette import CommandPalette
    win = MainWindow()
    qtbot.addWidget(win)
    palette = CommandPalette(win)
    qtbot.addWidget(palette)
    palette._on_filter("preferences")
    # After filtering, at least one visible row should mention preferences
    from PySide6.QtWidgets import QListWidgetItem
    visible = [palette._list.item(i).text()
                for i in range(palette._list.count())]
    assert any("Preferences" in v for v in visible)
