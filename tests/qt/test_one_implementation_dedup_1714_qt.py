"""D1 (Qt, item 1714): the second round of merged helpers, and the bugs found on the way."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QComboBox  # noqa: E402

BLANKS = "  \n \t\n"

FAILURE_SCREENS = {
    "convert": ("ConvertScreen", "Conversion failed"),
    "foreign": ("ForeignScreen", "Import failed"),
    "image_import": ("ImageImportScreen", "Import failed"),
    "align": ("AlignScreen", "Align failed"),
    "report": ("ReportScreen", "Report failed"),
}


@pytest.mark.parametrize("module", sorted(FAILURE_SCREENS))
@pytest.mark.parametrize("text,shown", [
    (BLANKS, "unknown error"),
    ("", "unknown error"),
    (None, "unknown error"),
    ("Traceback\nValueError: nope\n", "ValueError: nope"),
])
def test_a_failed_job_names_its_error_even_when_the_text_is_blank(module, text, shown, qtbot):
    name, prefix = FAILURE_SCREENS[module]
    screen = getattr(importlib.import_module("spacr.qt.screens." + module), name)(threaded=False)
    qtbot.addWidget(screen)
    screen._busy = True
    screen._on_worker_error_text(text)
    assert screen._busy is False
    assert screen.last_error == f"{prefix}: {shown}"


def test_the_queue_and_the_data_manager_take_a_blank_error_text():
    from spacr.qt.job_queue import JobQueueController
    from spacr.qt.screens.data_manager import DataManagerScreen

    queue = SimpleNamespace(_worker_error="")
    JobQueueController._on_worker_error_text(queue, BLANKS)
    assert queue._worker_error == "unknown error"
    notes = []
    manager = SimpleNamespace(_note=lambda line, warn: notes.append((line, warn)))
    DataManagerScreen._on_worker_error_text(manager, BLANKS)
    assert notes == [("unknown error", True)]


@pytest.mark.parametrize("module", ["ai_chat_panel", "console_panel", "gate_console"])
@pytest.mark.parametrize("key", [Qt.Key_Return, Qt.Key_Enter])
def test_every_chat_box_sends_on_enter_and_breaks_the_line_on_shift_enter(module, key, qtbot):
    box = importlib.import_module("spacr.qt.widgets." + module)._ChatInput()
    qtbot.addWidget(box)
    sent = []
    box.submitted.connect(lambda: sent.append(box.toPlainText()))
    qtbot.keyClicks(box, "a")
    qtbot.keyClick(box, key, Qt.ShiftModifier)
    qtbot.keyClicks(box, "b")
    assert sent == []
    assert box.toPlainText() == "a\nb"
    qtbot.keyClick(box, key)
    assert sent == ["a\nb"]
    assert box.toPlainText() == "a\nb"


@pytest.mark.parametrize("show_raw", [True, False])
def test_the_chat_panel_always_shows_the_error_it_sent(show_raw, qtbot, monkeypatch):
    from spacr import crashreport
    from spacr.qt.widgets.ai_chat_panel import AIChatPanel

    panel = AIChatPanel()
    qtbot.addWidget(panel)
    monkeypatch.setattr(panel, "_current_provider", lambda: SimpleNamespace(name="p"))
    monkeypatch.setattr(crashreport, "network_allowed", lambda: True)
    monkeypatch.setitem(crashreport._ERROR_POLICY_CACHE, "affirmed_policy", {"provider": "p"})
    monkeypatch.setattr(panel, "_start_stream", lambda **_: None)
    panel._error_batch_ready.emit("ValueError: nope", "mask", show_raw, "p", [])
    assert "ValueError: nope" in panel._messages[-1]["content"]


def test_the_timelapse_view_offers_the_live_menu_and_keeps_a_retired_name(qtbot):
    from spacr.qt.widgets import live_preview, timelapse_preview

    assert timelapse_preview._model_menu is live_preview._model_menu
    panel = timelapse_preview.TimelapsePreviewPanel(threaded=False)
    qtbot.addWidget(panel)
    box = panel._model_box

    def names():
        return [box.itemText(i) for i in range(box.count())]

    key = live_preview._model_keys_for("cell", "")[0]
    retired = {"cyto", "cyto2", "cyto3", "nuclei"}
    assert "cpsam" in names() and not retired & set(names())
    for name in sorted(retired):
        panel.apply_settings({"timelapse_objects": ["cell"], key: name})
        assert box.currentText() == name
        panel.refresh_model_choices()
        assert box.currentText() == name
        assert name in names()


def test_new_models_are_added_in_menu_order_and_nothing_is_removed(qtbot):
    from spacr.qt.widgets.live_preview import _add_new_models

    box = QComboBox()
    qtbot.addWidget(box)
    box.addItems(["cpsam", "mine"])
    box.setCurrentText("mine")
    _add_new_models(box, ("cpsam", "new"))
    assert [box.itemText(i) for i in range(box.count())] == ["cpsam", "new", "mine"]
    assert box.currentText() == "mine"


SPECS = {
    "control_chart": ("ControlChartSpec", {"value": "v", "plate": "p", "rules": [1, 2]}),
    "outlier_model": ("OutlierSpec", {"features": ["a", "b"], "well_keys": None}),
    "pivot_spec": ("PivotSpec", {"rows": ["r"], "values": ["v"]}),
    "feature_rank": ("ExplorerSpec", {"label": "l", "features": ["a"]}),
    "pca_model": ("PCASpec", {"features": ["a", "b"]}),
    "dose_response": ("DoseResponseSpec", {"concentration": "c", "response": "r"}),
}


@pytest.mark.parametrize("module", sorted(SPECS))
def test_a_saved_spec_opens_without_its_unknown_keys(module):
    name, payload = SPECS[module]
    cls = getattr(importlib.import_module("spacr.qt.widgets." + module), name)
    spec = cls.from_dict({**payload, "from_a_later_version": 1})
    for key, value in payload.items():
        want = tuple(value or ()) if key in ("rules", "features", "well_keys", "rows", "values") else value
        assert getattr(spec, key) == want
    assert cls.from_dict(spec.to_dict()) == spec


def test_a_threshold_moves_only_the_axis_that_shows_the_column():
    from spacr.qt.widgets.gate_spec import BoxGate, GateError, RectGate

    rect = RectGate(name="r", x_column="a", y_column="b", x_low=0, x_high=1, y_low=0, y_high=1)
    moved = rect.with_threshold("b", 9, 3)
    assert (moved.x_low, moved.x_high, moved.y_low, moved.y_high) == (0, 1, 3, 9)
    box = BoxGate(name="b", x_column="a", y_column="b", z_column="c",
                  x_low=0, x_high=1, y_low=0, y_high=1, z_low=0, z_high=1)
    moved = box.with_threshold("c", None, 5)
    assert (moved.z_low, moved.z_high, moved.x_high) == (None, 5, 1)
    for gate in (rect, box):
        with pytest.raises(GateError):
            gate.with_threshold("elsewhere", 0, 1)


def test_the_ledger_names_the_step_that_was_taken():
    from spacr.qt.screens.make_masks import MakeMasksScreen

    for step in ("undo", "redo"):
        calls = []
        screen = SimpleNamespace(_step_history=calls.append)
        getattr(MakeMasksScreen, f"_on_{step}")(screen)
        assert calls == [step]
