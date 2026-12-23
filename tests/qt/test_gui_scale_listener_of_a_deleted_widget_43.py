"""A GUI scale listener whose widget Qt has deleted is dropped, not called.

Hosted run 51179270497 (Qt shard 5, 2026-12-23): a measure preview left by an
earlier test kept its Python wrapper after Qt deleted it, and its scale
listener raised "Internal C++ object already deleted" when the scale moved.
"""
import logging

from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QWidget
from shiboken6 import isValid


class _Listening(QWidget):
    """A widget that counts the scale changes it hears about."""

    def __init__(self):
        super().__init__()
        self.heard = []

    def on_scale(self, scale):
        """Record the scale and touch the C++ object, as a real listener does."""
        self.heard.append(scale)
        self.setMinimumWidth(10)


def test_a_listener_of_a_deleted_widget_is_dropped_and_a_live_one_still_called(
        qtbot, monkeypatch, caplog):
    from spacr.qt import gui_scale

    monkeypatch.setattr(gui_scale, '_LISTENERS', [])
    monkeypatch.setattr(gui_scale, '_SCALE', 1.0)
    gone, alive = _Listening(), _Listening()
    qtbot.addWidget(alive)
    plain = []
    gui_scale.add_listener(gone.on_scale)
    gui_scale.add_listener(alive.on_scale)
    gui_scale.add_listener(plain.append)
    gone.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert not isValid(gone)
    with caplog.at_level(logging.DEBUG, logger=gui_scale.LOG.name):
        gui_scale.set_gui_scale_live(.75)
    assert not any('listener failed' in record.getMessage() for record in caplog.records)
    assert gone.heard == [] and alive.heard == [.75] and plain == [.75]
    assert len(gui_scale._LISTENERS) == 2
