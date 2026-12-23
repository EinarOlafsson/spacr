"""A model zoo picker deleted mid-draw stops drawing instead of raising.

Hosted run 51264136940 (Coverage shard 3, 2026-12-23): a stepwise picker left
by an earlier test still had row slices queued; one ran after its table was
deleted and raised "QTableWidget already deleted" inside a later test.
"""
from PySide6.QtCore import QCoreApplication, QEvent
from shiboken6 import isValid

from spacr.qt.widgets import model_zoo_picker as picker


def test_queued_slices_of_a_deleted_picker_draw_nothing(qtbot, monkeypatch):
    monkeypatch.setattr(picker.ModelZooPicker, "_STEP_BUDGET_S", 0.0)
    dialog = picker.ModelZooPicker(stepwise=True)
    drawn = []
    real = dialog._draw_row
    monkeypatch.setattr(dialog, "_draw_row", lambda row: (drawn.append(row), real(row)))
    dialog._drawn_signature = None
    dialog._rebuild_in_steps(dialog._entries * 3 or [dialog.STOCK_MODEL] * 3)
    dialog.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert not isValid(dialog)
    qtbot.wait(50)
    assert drawn == []


def test_a_slice_whose_table_is_gone_returns_without_drawing(qtbot, monkeypatch):
    dialog = picker.ModelZooPicker(stepwise=True)
    drawn = []
    monkeypatch.setattr(dialog, "_draw_row", drawn.append)
    dialog._begin_rebuild([dialog.STOCK_MODEL])
    dialog.table.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    try:
        dialog._draw_a_slice(dialog._draw_generation, 0)
        assert drawn == []
    finally:
        # Deleted, not closed: closing reads the table this test removed.
        dialog.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
