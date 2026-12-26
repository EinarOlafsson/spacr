"""D1 (Qt): the merged screen helpers run once, through their one owner.

Each screen that lost a copy is still exercised through its real call path:
``load_path`` on six table screens, the job lifecycle on seven screens, the
focus outline on the custom controls and the widget liveness probes.
"""
from __future__ import annotations

import importlib

import pandas as pd
import pytest

pytest.importorskip("PySide6")

from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtWidgets import QWidget  # noqa: E402

from spacr.qt.screens import graph_builder as gb  # noqa: E402
from spacr.qt.bridge import ScreenJobs, StopJobsOnClose  # noqa: E402

TABLE_SCREENS = {
    "control_chart": "ControlChartScreen",
    "feature_explorer": "FeatureExplorerScreen",
    "outliers": "OutliersScreen",
    "pca": "PCAScreen",
    "tabulate": "TabulateScreen",
    "trellis": "TrellisScreen",
}

JOB_SCREENS = {
    "agreement": ("AgreementScreen", True),
    "align": ("AlignScreen", False),
    "convert": ("ConvertScreen", False),
    "foreign": ("ForeignScreen", False),
    "image_import": ("ImageImportScreen", False),
    "report": ("ReportScreen", False),
    "model_compare": ("ModelCompareScreen", True),
}


def _screen_class(module, name):
    return getattr(importlib.import_module("spacr.qt.screens." + module), name)


@pytest.mark.parametrize("module", sorted(TABLE_SCREENS))
def test_every_table_screen_loads_a_file_through_the_one_load_path(module, qtbot, tmp_path, monkeypatch):
    cls = _screen_class(module, TABLE_SCREENS[module])
    assert "load_path" not in vars(cls)
    assert cls.load_path is gb.TablePathLoader.load_path
    screen = cls(threaded=False)
    qtbot.addWidget(screen)
    loaded = []
    monkeypatch.setattr(screen, "_on_frame_loaded", lambda result: loaded.append(result))
    if module == "control_chart":
        from spacr.qt.screens import control_chart

        monkeypatch.setattr(control_chart, "_read_control_chart_table",
                            lambda path, table: pd.DataFrame({"read_by": ["control chart"]}))
    target = tmp_path / "rows.csv"
    target.write_text("condition,cell_area\na,10\nb,12\n", encoding="utf-8")
    screen.load_path(str(target))
    assert len(loaded) == 1
    table, frame = loaded[0]
    assert table is None
    if module == "control_chart":
        assert list(frame["read_by"]) == ["control chart"]
    else:
        assert frame.shape == (2, 2)
    assert screen._table_picker.isHidden()


@pytest.mark.parametrize("module", sorted(TABLE_SCREENS))
def test_a_file_whose_tables_cannot_be_listed_says_so(module, qtbot, tmp_path, monkeypatch):
    screen = _screen_class(module, TABLE_SCREENS[module])(threaded=False)
    qtbot.addWidget(screen)

    def refuse(_path):
        raise RuntimeError("not a database")

    monkeypatch.setattr(gb, "table_names", refuse)
    failures = []
    if module == "outliers":
        screen.failed.connect(failures.append)
    target = tmp_path / "broken.db"
    target.write_bytes(b"junk")
    screen.load_path(str(target))
    assert screen._source.text() == "could not read broken.db: not a database"
    if module == "outliers":
        assert failures == ["could not read broken.db: not a database"]


@pytest.mark.parametrize("module", sorted(JOB_SCREENS))
def test_every_job_screen_runs_a_job_inline_through_the_shared_lifecycle(module, qtbot):
    name, stops_on_close = JOB_SCREENS[module]
    cls = _screen_class(module, name)
    assert issubclass(cls, ScreenJobs)
    assert issubclass(cls, StopJobsOnClose) is stops_on_close
    if module != "align":
        assert cls.active_jobs is ScreenJobs.active_jobs
    screen = cls(threaded=False)
    qtbot.addWidget(screen)
    got = []
    with qtbot.waitSignal(screen.job_finished, timeout=5000) as finished:
        assert screen._run_job(lambda: 41 + 1, got.append) is True
    assert got == [42]
    assert finished.args == [True]
    assert screen.active_jobs() == 0
    screen.close()


@pytest.mark.parametrize("module", ["agreement", "align", "convert", "foreign", "image_import"])
def test_a_threaded_job_hands_its_result_back_on_the_gui_thread(module, qtbot):
    name, _ = JOB_SCREENS[module]
    cls = _screen_class(module, name)
    assert cls._run_job is ScreenJobs._run_job
    assert cls._on_job_settled is ScreenJobs._on_job_settled
    screen = cls(threaded=True)
    qtbot.addWidget(screen)
    got = []
    with qtbot.waitSignal(screen.job_finished, timeout=20000) as finished:
        assert screen._run_job(lambda: "done", got.append) is True
    assert finished.args == [True]
    assert got == ["done"]
    qtbot.waitUntil(lambda: screen.active_jobs() == 0, timeout=20000)


def test_the_capture_helper_stores_the_result():
    payload = {}
    ScreenJobs._capture(lambda: 7, payload)
    assert payload == {"result": 7}


def test_liveness_probes_have_one_implementation_per_rule(qtbot, monkeypatch):
    from spacr.qt import button_roles, i18n, preferences
    from spacr.qt.screens import outliers, settings_model

    asked = []
    with monkeypatch.context() as patch:
        patch.setattr(button_roles, "alive", lambda w: asked.append(w) or True)
        assert preferences._widget_is_alive(None) is True
    assert asked == [None]
    assert settings_model._widget_is_alive is button_roles.alive
    assert outliers._alive is i18n._a11y_alive
    widget = QWidget()
    qtbot.addWidget(widget)
    assert button_roles.alive(widget) is True
    assert button_roles.alive(None) is False
    assert i18n._a11y_alive(widget) is True
    assert i18n._a11y_alive(None) is False


def test_the_focus_outline_is_painted_by_one_function(qtbot):
    from spacr.qt.widgets.figure_grid_view import _paint_strong_focus_ring

    class Ringed(QWidget):
        def paintEvent(self, event):
            super().paintEvent(event)
            _paint_strong_focus_ring(self)

    widget = Ringed()
    qtbot.addWidget(widget)
    widget.resize(20, 20)
    widget._strong_focus_ring = (2, "#ff0000")
    widget.hasFocus = lambda: True
    image = widget.grab().toImage()
    assert QColor(image.pixel(1, 1)) == QColor("#ff0000")
    widget.hasFocus = lambda: False
    image = widget.grab().toImage()
    assert QColor(image.pixel(1, 1)) != QColor("#ff0000")
