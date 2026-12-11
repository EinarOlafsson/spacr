"""Typing into a channel must not rearrange the form under the typist.

Reported 2026-08-28: "i try to type 1 into nuclear channel and the
application hangs". `_on_object_switch_changed` was connected to every
channel, count and type on the panel, and ran the whole object-visibility
pass synchronously on each character -- reading every value, deciding all
1,551 gated rows, and BUILDING the rows it decided to show. On the GUI
thread, once per keypress.
"""
from __future__ import annotations

import time

import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLineEdit

import spacr.qt.app as app_module


@pytest.fixture
def mask(qapp):
    win = app_module.MainWindow()
    win.resize(1200, 800)
    win.show()
    win.activateWindow()
    win._on_nav_selected("mask")
    qapp.processEvents()
    yield win._screens["mask"]
    win.close()
    win.deleteLater()


def _type_into(widget, text: str) -> None:
    """Deliver real keyboard edits, including the input that suspends idle work."""
    editor = widget if isinstance(widget, QLineEdit) else widget.lineEdit()
    editor.setFocus()
    editor.selectAll()
    QTest.keyClicks(editor, text)
    assert editor.text() == text


@pytest.mark.parametrize(
    "key", ["nucleus_channel", "cell_channel", "pathogen_channel"])
def test_a_keystroke_is_cheap(mask, qapp, key):
    """The budget is generous; the defect it catches was a hang."""
    widget = mask._settings_model._widgets.get(key)
    if widget is None:
        pytest.skip(f"{key} is not on this panel")

    costs = []
    for index in range(6):
        started = time.perf_counter()
        _type_into(widget, str(index % 3))
        qapp.processEvents()
        costs.append(time.perf_counter() - started)

    # The typical keystroke must stay cheap; one slow keystroke on a shared,
    # coverage-instrumented runner (457 ms seen once) is not the defect, which
    # cost seconds on every keystroke.
    typical = sorted(costs)[len(costs) // 2]
    worst = max(costs)
    print(f"{key}: keystroke ms {[round(c * 1000) for c in costs]}")
    assert typical < 0.20, (
        f"typing into {key} cost {typical * 1000:.0f} ms a typical keystroke")
    assert worst < 1.0, (
        f"typing into {key} cost {worst * 1000:.0f} ms one keystroke")


def test_the_rule_follows_nothing(mask):
    """The form is decided when it opens, and not again while typing."""
    model = mask._settings_model
    # Connecting nothing is the fix; a connection here is the regression.
    assert model._connect_object_visibility_signals() is None
    assert model._on_object_switch_changed() is None


def test_every_setting_on_the_form_is_collected(mask):
    """Every setting the form HOLDS is collected.

    The number is smaller than it was, deliberately: a run with no
    organelles and no nucleus channel does not build those settings at all
    (300), so counting them was counting the noise that change removed. What
    matters is that nothing on the form is lost and the settings that decide
    the form are always there.
    """
    model = mask._settings_model
    collected = model.collect() or {}
    assert len(collected) > 150
    for key in ("nucleus_channel", "cell_channel", "pathogen_channel",
                "number_of_organelles"):
        assert key in collected, f"{key} decides the form and must be on it"
    # Nothing the panel built is missing from what it collects.
    missing = [k for k in model._widgets if k not in collected]
    assert missing == [], f"{len(missing)} built settings are not collected"


def test_a_typed_channel_reaches_the_run(mask, qapp):
    """The value still counts -- only the form stops rearranging itself."""
    model = mask._settings_model
    widget = model._widgets.get("nucleus_channel")
    if widget is None:
        pytest.skip("nucleus_channel is not on this panel")
    _type_into(widget, "1")
    qapp.processEvents()
    assert str((model.collect() or {}).get("nucleus_channel", "")) == "1"


def test_the_table_shows_a_typed_channel_once_the_typist_pauses(mask, qtbot):
    """A channel typed key by key redraws the per-object table once, after the
    last key, and the table then shows the object the channel switched on."""
    grid = getattr(mask, "_object_grid", None)
    widget = mask._settings_model._widgets.get("pathogen_channel")
    if grid is None or widget is None:
        pytest.skip("this panel has no per-object table or pathogen channel")
    _type_into(widget, "")
    qtbot.waitUntil(lambda: "pathogen" not in grid.objects(), timeout=5000)
    redraws = []
    original = grid.set_settings
    grid.set_settings = lambda settings: (redraws.append(1), original(settings))
    try:
        for text in ("1", "12", "1"):
            _type_into(widget, text)
        qtbot.waitUntil(lambda: "pathogen" in grid.objects(), timeout=5000)
    finally:
        del grid.set_settings
    assert redraws == [1]
