"""Item 1227: every OPS live graph is a pyqtgraph widget and responds to the mouse.

The OPS live code imports no matplotlib. On every tab, each graph is a
``pyqtgraph`` plot with its own view box (wheel zoom, drag pan, auto-range
reset), a scatter that names point ``keys`` reports a click through its
``point_clicked`` signal, and the mark under the mouse shows its values.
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


BLUE = "#4c78a8"

#: One graph of every kind: the spec, a place on a mark, the lines its value box
#: shows, and a place that holds no mark.
HOVER = {
    "bars": ({"x": np.arange(3.0), "heights": np.array([4.0, 9.0, 2.0]), "width": 0.6,
              "ticks": ["Guide", "Decoy", "None"], "labels": True}, (1.0, 5.0),
             ["Call: Decoy", "Nuclei: 9"], (0.5, 5.0)),
    "histogram": ({"kind": "bars", "x": np.array([0.05, 0.15]), "heights": np.array([3.0, 8.0]),
                   "width": 0.1}, (0.15, 6.0), ["Call: 0.15", "Nuclei: 8"], (0.05, 6.0)),
    "grouped": ({"x": np.arange(2.0), "ticks": ["1", "2"],
                 "series": [("Shift y", [-3.0, -6.0], BLUE), ("Shift x", [5.0, 10.0], BLUE)]},
                (0.8, -4.0), ["Shift y", "Call: 2", "Nuclei: -6"], (0.8, 4.0)),
    "stacked": ({"x": np.arange(2.0), "ticks": ["1255", "1264"],
                 "layers": [("matched", [6.0, 8.0], BLUE), ("not matched", [2.0, 4.0], BLUE)]},
                (1.0, 10.0), ["not matched", "Call: 1264", "Nuclei: 4"], (0.5, 5.0)),
    "scatter": ({"sets": [("", np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.5, 0.5]), BLUE, False)],
                 "keys": ["ATP1A1", "RPL3", "POLR2A"]}, (1.0, 1.5),
                ["RPL3", "Call: 1", "Nuclei: 1.5"], (0.5, 1.5)),
    "line, a long axis name": (
        {"kind": "line", "x_label": "Minimum cells per gene (ops_profile_min_cells)",
         "series": [("", np.arange(5.0), np.array([100.0, 80.0, 60.0, 40.0, 20.0]), BLUE)]},
        (2.0, 60.0), ["Minimum cells per gene (ops_profile_min_cells): 2", "Nuclei: 60"],
        (3.0, 90.0)),
    "line": ({"series": [("", np.arange(5.0), np.array([100.0, 80.0, 60.0, 40.0, 20.0]), BLUE)],
              "markers": True, "y_min": 0.0, "y_max": 100.0}, (3.0, 40.0),
             ["Call: 3", "Nuclei: 40"], (3.0, 90.0)),
    "heatmap": ({"values": np.array([[1.0, -2.0], [0.5, 0.0]]), "columns": ["area", "DAPI"],
                 "rows": ["RPL3", "RPL4"], "scale": "z"}, (1.5, 0.5),
                ["Nuclei: RPL3", "Call: DAPI", "z: -2"], (2.5, 0.5)),
    "groups": ({"groups": [("genes (n = 41)", np.linspace(0.0, 40.0, 41), BLUE)]}, (0.0, 20.0),
               ["genes (n = 41)", "20", "10", "30"], (0.5, 20.0)),
}


@pytest.mark.parametrize("name", list(HOVER))
def test_the_mark_under_the_mouse_shows_its_values(qtbot, name):
    """A real mouse move over a mark opens the box with its values; beside it, none."""
    from PySide6.QtCore import QPointF
    from PySide6.QtTest import QTest

    from spacr.qt.widgets.ops_live_preview import _QtGraph, _theme_colours

    spec, on, words, off = HOVER[name]
    graph = _QtGraph()
    qtbot.addWidget(graph)
    graph.resize(500, 500)
    graph.show()
    qtbot.waitExposed(graph)
    graph.show_spec({"kind": name, "title": "t", "x_label": "Call", "y_label": "Nuclei", **spec},
                    _theme_colours())
    qtbot.wait(20)

    def move(place):
        """Move the mouse to a place in axis units."""
        scene = graph.plot.getViewBox().mapViewToScene(QPointF(*place))
        QTest.mouseMove(graph.plot.viewport(), graph.plot.mapFromScene(scene))
        qtbot.wait(10)
    move(off)
    assert not graph._value_box.isVisible()
    move(on)
    assert graph._value_box.isVisible()
    shown = graph._value_box.toPlainText()
    for word in words:
        assert word in shown, (word, shown)
    if name != "groups":
        assert shown.splitlines() == words
    graph.plot.grab()
    frame = graph.plot.getViewBox().sceneBoundingRect()
    box = graph._value_box.mapRectToScene(graph._value_box.boundingRect())
    assert frame.adjusted(-1, -1, 1, 1).contains(box), "the box is not cut off"
    move(off)
    assert not graph._value_box.isVisible()


@pytest.mark.parametrize("step", STEPS)
def test_every_graph_of_a_tab_answers_the_mouse(qtbot, live, step):
    panel, runner = live()
    _run(qtbot, panel, runner, step)
    drawn = [g for g in panel.page(step).graphs if not g.message.isVisibleTo(g)]
    for graph in drawn:
        marks = sum(len(xs) for xs, _ys, _text in graph._points) + len(graph._areas)
        assert marks > 0 and graph._value_box is not None, graph.title.text()


def test_a_negative_bar_is_drawn_whole(qtbot):
    from spacr.qt.widgets.ops_live_preview import _QtGraph, _theme_colours

    graph = _QtGraph()
    qtbot.addWidget(graph)
    graph.show_spec({"kind": "grouped", "title": "Cycle alignment offsets", "x_label": "Cycle",
                     "y_label": "Shift (px)", "x": np.arange(2.0), "ticks": ["1", "2"],
                     "series": [("y", [0.0, -9.0], BLUE), ("x", [0.0, 10.0], BLUE)]},
                    _theme_colours())
    low, high = graph.plot.getViewBox().viewRange()[1]
    assert low < -9.0 and high > 10.0


def test_the_data_fill_the_graph_once_it_has_its_size(qtbot):
    """The room for the symbols is in pixels: a range fitted before the graph is laid
    out left more than half of the plot empty."""
    from spacr.qt.widgets.ops_live_preview import _QtGraph, _theme_colours

    graph = _QtGraph()
    qtbot.addWidget(graph)
    graph.show_spec({**HOVER["scatter"][0], "kind": "scatter"}, _theme_colours())
    graph.resize(600, 600)
    graph.show()
    qtbot.waitExposed(graph)
    qtbot.wait(20)
    view = graph.plot.getViewBox()
    (left, right), (bottom, top) = view.viewRange()
    assert 2.0 / (right - left) > 0.8 and 1.5 / (top - bottom) > 0.8
    view.scaleBy((0.5, 0.5))
    view.sigRangeChangedManually.emit(view.state["mouseEnabled"])
    zoomed = view.viewRange()
    graph.resize(500, 500)
    qtbot.wait(20)
    assert np.allclose(view.viewRange(), zoomed), "a resize keeps the zoom of the user"


def test_ranked_cells_per_gene_are_read_on_a_log_axis(qtbot):
    """The non-targeting row holds a hundred times the cells of a gene."""
    from spacr.qt.widgets.ops_live_preview import _QtGraph, _theme_colours

    graph = _QtGraph()
    qtbot.addWidget(graph)
    graph.show_spec({"kind": "line", "x_label": "Gene rank", "y_label": "Cells per gene",
                     "log_y": True, "y_min": 0.0,
                     "series": [("all genes", np.array([1.0, 2.0, 3.0]),
                                 np.array([2445.0, 60.0, 12.0]), BLUE)]}, _theme_colours())
    assert graph.hover_text(2.0, np.log10(60.0)).splitlines()[-1] == "Cells per gene: 60"
    low, high = graph.plot.getViewBox().viewRange()[1]
    assert low == 0.0 and high > np.log10(2445.0)


def test_the_colours_of_the_heatmap_are_those_of_its_colour_bar(qtbot):
    from spacr.qt.widgets.ops_live_preview import _QtGraph, _theme_colours

    graph = _QtGraph()
    qtbot.addWidget(graph)
    graph.show_spec({"kind": "heatmap", **HOVER["heatmap"][0]}, _theme_colours())
    image = next(item for item in graph.items() if type(item).__name__ == "ImageItem")
    assert image.opacity() == 1.0
