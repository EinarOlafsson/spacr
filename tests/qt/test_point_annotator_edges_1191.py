"""Item 1191: the point annotator on odd images, odd mouse buttons and an empty queue."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402


def _crops(tmp_path, n=2, size=64):
    """Tiny clean crops and matching overlays."""
    root = tmp_path / "handcheck_crops"
    clean = root / "annotate_clean"
    clean.mkdir(parents=True)
    overlays = root / "overlays"
    overlays.mkdir()
    for i in range(n):
        Image.fromarray(np.full((size, size), 40 * (i + 1), np.uint8)).save(
            clean / f"crop{i:02d}_clean.png")
        Image.fromarray(np.full((size, size, 3), 200, np.uint8)).save(
            overlays / f"crop{i:02d}_spaCR_outlines.png")
    return clean, overlays


def _dialog(qtbot, tmp_path, hide=True):
    """An open point annotator on two crops."""
    from spacr.point_annotation import build_point_queue
    from spacr.qt.point_annotator import PointAnnotatorDialog

    clean, overlays = _crops(tmp_path)
    dialog = PointAnnotatorDialog(build_point_queue(clean), overlays=[overlays],
                                  hide_overlays=hide)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitExposed(dialog)
    return dialog


def test_pixels_are_shown_as_saved_or_stretched(qt_theme_applied):
    """Colour and grey 8-bit pixels keep their values; other depths stretch to 8 bits."""
    from spacr.qt.point_annotator import _display_pixels

    rgba = np.zeros((6, 5, 4), np.uint8)
    rgba[..., 0] = 200
    image = _display_pixels(rgba)
    assert (image.width(), image.height()) == (5, 6)
    assert image.pixelColor(0, 0).red() == 200
    many = np.zeros((6, 5, 7), np.uint8)
    many[..., 0] = 90
    assert _display_pixels(many).pixelColor(1, 1).red() == 90
    wide = np.tile(np.arange(5, dtype=np.uint16) * 1000, (6, 1))
    stretched = _display_pixels(wide)
    assert stretched.pixelColor(0, 0).red() == 0 and stretched.pixelColor(4, 0).red() == 255
    flat = _display_pixels(np.full((4, 4), 7, np.uint16))
    assert flat.pixelColor(2, 2).red() == 0


def _wheel(view, dy=0, dx=0):
    """Send a real wheel event to the view."""
    centre = QPointF(view.viewport().rect().center())
    event = QWheelEvent(centre, view.viewport().mapToGlobal(centre), QPoint(0, 0),
                        QPoint(dx, dy), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    view.wheelEvent(event)
    return event


def test_the_wheel_zooms_in_out_and_ignores_a_zero_notch(qtbot, qt_theme_applied, tmp_path):
    """One wheel notch is one zoom step; no notch changes nothing."""
    dialog = _dialog(qtbot, tmp_path)
    view = dialog.view
    start = view.transform().m11()
    assert _wheel(view, dy=120).isAccepted()
    zoomed = view.transform().m11()
    assert zoomed > start
    _wheel(view, dx=-120)
    assert view.transform().m11() < zoomed
    steady = view.transform().m11()
    _wheel(view)
    assert view.transform().m11() == steady


def test_an_unused_mouse_button_does_nothing(qtbot, qt_theme_applied, tmp_path):
    """Only the left and right buttons edit; another button leaves the points alone."""
    dialog = _dialog(qtbot, tmp_path)
    viewport = dialog.view.viewport()
    qtbot.mouseClick(viewport, Qt.BackButton, Qt.NoModifier, viewport.rect().center())
    assert dialog.session.count == 0


def test_fitting_an_empty_view_and_opening_nothing_are_harmless(qtbot, qt_theme_applied, tmp_path):
    """A view with no picture cannot fit, and an index outside the session opens nothing."""
    from spacr.qt.point_annotator import _PointView

    empty = _PointView()
    qtbot.addWidget(empty)
    empty.fit()
    dialog = _dialog(qtbot, tmp_path)
    assert dialog.open_index(99) is False and dialog.open_index(-1) is False
    assert dialog.index == 0


def test_a_queue_with_no_images_opens_an_empty_window(qtbot, qt_theme_applied, tmp_path):
    """An empty queue shows no image and every action is a no-op."""
    from spacr.point_annotation import build_point_queue
    from spacr.qt.point_annotator import PointAnnotatorDialog

    clean, _overlays = _crops(tmp_path)
    queue = dataclasses.replace(build_point_queue(clean), items=[])
    dialog = PointAnnotatorDialog(queue)
    qtbot.addWidget(dialog)
    assert dialog.session is None and dialog.index == -1
    dialog.mark_done()
    dialog._refresh()
    dialog._show_current()
    dialog._on_toggle_unsure()
    dialog._on_undo()
    assert dialog._count.text() == ""


def test_unsure_without_a_cursor_marks_the_last_point_and_a_miss_removes_nothing(
        qtbot, qt_theme_applied, tmp_path):
    """With no cursor over the picture 'unsure' goes to the last point; a far right click removes none."""
    dialog = _dialog(qtbot, tmp_path)
    dialog.session.add(5, 5)
    dialog.session.add(9, 9)
    dialog.view.cursor_pixel = None
    dialog._on_toggle_unsure()
    assert [p.unsure for p in dialog.session.points] == [False, True]
    dialog._on_remove(40.0, 40.0, 1.0)
    assert dialog.session.count == 2
    dialog._on_toggle_unsure()
    dialog._on_undo()
    dialog._on_undo()
    dialog._on_undo()
    assert dialog.session.count == 1


def test_overlays_cycle_when_allowed_and_lock_every_edit(qtbot, qt_theme_applied, tmp_path):
    """Unhidden overlays cycle with O and back to the image; edits are refused while one shows."""
    dialog = _dialog(qtbot, tmp_path, hide=False)
    dialog.session.add(5, 5)
    dialog._on_cycle_overlay()
    assert dialog._overlay_index == 0 and dialog._btn_overlay.isChecked()
    dialog._on_toggle_unsure()
    dialog._on_undo()
    assert dialog.session.points[0].unsure is False and dialog.session.count == 1
    dialog._on_cycle_overlay()
    assert dialog._overlay_index == -1 and not dialog._btn_overlay.isChecked()


def test_a_blind_session_does_not_cycle_overlays(qtbot, qt_theme_applied, tmp_path):
    """While overlays are hidden the cycle key does nothing."""
    dialog = _dialog(qtbot, tmp_path, hide=True)
    dialog._on_cycle_overlay()
    assert dialog._overlay_index == -1
