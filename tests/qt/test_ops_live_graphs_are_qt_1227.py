"""Item 1227: every OPS live graph is a pyqtgraph widget and responds to the mouse.

The OPS live code imports no matplotlib. On every tab, each graph is a
``pyqtgraph`` plot with its own view box (wheel zoom, drag pan, auto-range
reset), and a scatter that names point ``keys`` reports a click through its
``point_clicked`` signal.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

import spacr  # noqa: E402
from tests.qt.test_ops_live_queue_0at import STEPS, _run, live  # noqa: E402,F401

pytestmark = pytest.mark.qt


def test_the_ops_live_code_imports_no_matplotlib():
    root = Path(spacr.__file__).parent
    pattern = re.compile(r"^\s*(?:from|import)\s+matplotlib|^\s*import\s+.*\bpyplot\b", re.M)
    for relative in ("ops_live.py", "qt/widgets/ops_live_preview.py"):
        text = (root / relative).read_text(encoding="utf-8")
        assert not pattern.search(text), relative
        assert "FigureCanvas" not in text, relative


@pytest.mark.parametrize("step", STEPS)
def test_every_graph_of_a_tab_is_a_pyqtgraph_plot_with_a_mouse_view(qtbot, live, step):
    import pyqtgraph as pg
    from PySide6.QtWidgets import QWidget

    panel, runner = live()
    _run(qtbot, panel, runner, step)
    page = panel.page(step)
    for graph in page.graphs:
        if graph.plot is None or graph.plot.isHidden() and graph.message.isVisibleTo(graph):
            continue
        assert isinstance(graph.plot, pg.PlotWidget)
        view = graph.plot.getViewBox()
        assert any(view.mouseEnabled()), "the graph zooms and pans with the mouse"
        assert graph.plot.getPlotItem().vb is view
    for widget in page.findChildren(QWidget):
        assert "Canvas" not in type(widget).__name__, type(widget).__name__


def test_a_scatter_with_keys_reports_the_clicked_point(qtbot):
    from spacr.qt.widgets.ops_live_preview import _QtGraph, _theme_colours

    graph = _QtGraph()
    qtbot.addWidget(graph)
    spec = {"kind": "scatter", "title": "t", "x_label": "x", "y_label": "y",
            "sets": [("", np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 0.5]),
                      "#4c78a8", False)],
            "keys": ["a", "b", "c"]}
    graph.show_spec(spec, _theme_colours())
    assert len(graph.scatter_items) == 1
    got = []
    graph.point_clicked.connect(got.append)
    item = graph.scatter_items[0]
    graph._on_points_clicked(item, item.points()[2:3])
    assert got == [2]
    view = graph.plot.getViewBox()
    before = view.viewRange()
    view.scaleBy((0.5, 0.5))
    assert view.viewRange() != before
    view.autoRange()
    assert np.allclose(view.viewRange(), before, rtol=1e-3, atol=1e-3)
