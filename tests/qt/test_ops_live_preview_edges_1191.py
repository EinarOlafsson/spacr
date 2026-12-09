"""Item 1191: the OPS Live preview on empty, odd and failing inputs.

Real widgets, offscreen, with tiny synthetic results; only the step runner
(which would open sequencing data) is replaced, with full-signature stand-ins.
"""
from __future__ import annotations

import threading

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from PySide6.QtCore import Qt  # noqa: E402

from spacr import ops_live  # noqa: E402
from spacr.qt.widgets import ops_live_preview as live  # noqa: E402
from tests.qt.test_ops_live_preview_971 import _fake_result  # noqa: E402

pytestmark = pytest.mark.qt


def _colours():
    """The theme colours a preview draws in."""
    return live._theme_colours()


def test_small_picture_helpers_handle_degenerate_input(qapp):
    """Bad colours, all-NaN images, empty masks and empty point lists do not raise."""
    assert live._colour("#12").tolist() == [1.0, 1.0, 1.0]
    assert live._levels(np.full((3, 3), np.nan)) == (0.0, 1.0)
    assert live._scaled(np.full((3, 3), np.nan)).sum() == 0
    assert live._outline(np.zeros((0, 4), np.int32)).shape == (0, 4)
    picture = np.zeros((6, 6, 3), np.float32)
    live._dots(picture, np.zeros((0, 2)), "#ffffff")
    assert picture.sum() == 0
    assert live._histogram([np.nan], "t", "x", "y", "nothing")["kind"] == "message"


def test_the_first_column_falls_back_to_a_numeric_one():
    """A named column wins, then any numeric column other than the keys, else none."""
    table = pd.DataFrame({"site": [1], "label": [2], "area": [3.0], "name": ["a"]})
    assert live._first_column(table, "missing", "area") == "area"
    assert live._first_column(table, "missing") == "area"
    assert live._first_column(table.drop(columns=["area"]), "missing") is None


def test_editor_values_are_typed_and_round_trip(qapp):
    """Line edits read as numbers, lists or text; empty is unset; spin boxes ignore None."""
    from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QLineEdit, QSpinBox

    edit = QLineEdit()
    assert live._editor_value(edit) is None
    edit.setText("3")
    assert live._editor_value(edit) == 3
    edit.setText("[1, 2]")
    assert live._editor_value(edit) == "[1, 2]"
    edit.setText("word")
    assert live._editor_value(edit) == "word"
    edit.setProperty("opsListValue", True)
    edit.setText("1; 2, x")
    assert live._editor_value(edit) == [1, 2, "x"]
    live._set_editor_value(edit, (4, 5))
    assert edit.text() == "4, 5"
    live._set_editor_value(edit, None)
    assert edit.text() == ""
    spin, dspin, box = QSpinBox(), QDoubleSpinBox(), QCheckBox()
    live._set_editor_value(spin, 7)
    live._set_editor_value(spin, None)
    live._set_editor_value(dspin, 1.5)
    live._set_editor_value(box, 1)
    assert (live._editor_value(spin), live._editor_value(dspin),
            live._editor_value(box)) == (7, 1.5, True)


@pytest.mark.parametrize("key", ["ops_read_threshold", "ops_ring_owner", "not_a_setting"])
def test_each_kind_of_setting_gets_an_editor(qapp, key):
    """A flag gets a check box, a number a spin box, anything else a line edit."""
    from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QLineEdit, QSpinBox

    from spacr.ops_settings import OPS_DEFAULTS

    editor = live._editor_for(key, OPS_DEFAULTS.get(key, "text"))
    assert isinstance(editor, (QCheckBox, QSpinBox, QDoubleSpinBox, QLineEdit))
    assert live._editor_signal(editor) is not None


def test_the_align_tab_draws_a_placed_field_and_a_finer_window(qapp):
    """A phenotype field with files is outlined on the mosaic, and a window can be redrawn."""
    result = _fake_result("align")
    result["fields"] = [dict(result["fields"][0], files={"DAPI": "unused.tif"})]
    drawn = live._DRAW["align"](result, _colours())
    assert drawn["region_fields"] == [7]
    picture = live._mosaic_picture(result, _colours(), np.random.default_rng(0).random((6, 11)),
                                   0.0, 0.0, 8.0)
    assert picture.shape == (6, 11, 3) and picture.dtype == np.uint8


def test_the_spots_tab_without_reads_and_the_objects_tab_without_cells(qapp):
    """No reads give no read rows; no cells give sentences in place of the histograms."""
    spots = _fake_result("spots")
    spots.update(reads=[], read_quality=np.zeros(0))
    drawn = live._DRAW["spots"](spots, _colours())
    assert all(row[0] != "read" for row in drawn["rows"])
    objects = _fake_result("objects")
    objects["table"] = objects["table"].iloc[0:0]
    drawn = live._DRAW["objects"](objects, _colours())
    assert [g["kind"] for g in drawn["graphs"]] == ["message", "message"]
    region = dict(_fake_result("objects"), sbs_crop=(4, 4, 32), sbs_site=2)
    assert "genotyped region" in live._DRAW["objects"](region, _colours())["sample"]


@pytest.mark.parametrize("kind", ["profiles", "test", "run"])
def test_the_merge_tab_names_where_its_inputs_came_from(qapp, kind):
    """The sample line says whether the test data, the profiles or a run was used."""
    result = dict(_fake_result("merge"), used={"kind": kind, "path": "somewhere"})
    sample = live._DRAW["merge"](result, _colours())["sample"]
    assert ("somewhere" in sample) == (kind == "run")


def test_the_merge_tab_with_nothing_matched_and_few_columns(qapp):
    """No fields, cells, nuclei or matches leave sentences; bare gene tables still list."""
    result = dict(_fake_result("merge"), cells=None, merged=None, objects=None, per_field=[],
                  genes=pd.DataFrame({"gene": ["A", "B"], "n_cells": [3, 1]}))
    drawn = live._DRAW["merge"](result, _colours())
    kinds = [g["kind"] for g in drawn["graphs"]]
    assert kinds.count("message") == 2 and drawn["rows"][0][0] == "A"
    featured = dict(result, genes=pd.DataFrame({"gene": ["A", "B"],
                                                "cell_area": [10.0, 20.0],
                                                "cell_solidity": [0.9, 0.8]}))
    drawn = live._DRAW["merge"](featured, _colours())
    assert any(g["kind"] == "heatmap" for g in drawn["graphs"])
    empty_cells = dict(result, cells=pd.DataFrame(columns=["site", "label", "y", "x"]))
    assert live._merge_points(empty_cells)[1] is None
    unmatched = dict(_fake_result("merge"), merged=pd.DataFrame(columns=["site", "label",
                                                                          "object_id"]))
    assert live._merge_points(unmatched)[1] is None


def test_the_cluster_and_voyager_tabs_with_little_to_show(qapp):
    """Two components, a STRING score and an empty role table are all drawn plainly."""
    base = _fake_result("cluster")
    flat = dict(base, components=base["components"][:, :2], n_components=2,
                string={"precision": 0.5, "recall": 0.25})
    drawn = live._DRAW["cluster"](flat, _colours())
    assert drawn["graphs"][1]["kind"] == "message"
    assert "STRING" in drawn["graphs"][-1]["title"]
    voyager = _fake_result("voyager3")
    none_real = dict(voyager, clusters=voyager["clusters"].iloc[0:0])
    assert live._DRAW["voyager3"](none_real, _colours())["graphs"][0]["kind"] == "message"
    no_shuffle = dict(voyager, clusters=voyager["clusters"][voyager["clusters"].kind == "real"])
    assert len(live._DRAW["voyager3"](no_shuffle, _colours())["graphs"][1]["series"]) == 1


def test_a_point_tile_names_the_cluster_and_the_neighbours():
    """The tile of a clicked gene lists its cluster, cells and nearest genes; a miss is empty."""
    tile = {"genes": ["A", "B", "C"], "clusters": [0, 0, 1], "n_cells": [5, 6],
            "components": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]])}
    text = live._point_tile_html(tile, 0)
    assert "<h3>A</h3>" in text and "B" in text and "Nearest" in text
    assert live._point_tile_html(tile, 9) == ""
    bare = live._point_tile_html({"genes": ["A"], "components": None}, 0)
    assert "<h3>A</h3>" in bare and "Cluster" not in bare
    big = live._point_tile_html({"genes": [f"G{i}" for i in range(20)],
                                 "clusters": [0] * 20, "components": None}, 0)
    assert "…" in big
    outside = live._point_tile_html({**tile, "n_cells": [5]}, 2)
    assert "Cells" not in outside


def _spec(kind, **over):
    """A minimal graph spec of one kind."""
    base = {"title": "t", "x_label": "x", "y_label": "y", "kind": kind}
    base.update(over)
    return base


def test_every_graph_kind_draws_in_a_real_widget(qtbot, qt_theme_applied):
    """Heatmaps, groups, segments and notes draw; a message hides the plot."""
    colours = _colours()
    graph = live._QtGraph()
    qtbot.addWidget(graph)
    graph.show()
    graph.show_spec(_spec("heatmap", values=[[1.0, -1.0], [np.nan, 0.5]],
                          rows=["a", "b"], columns=["c", "d"], scale="z"), colours)
    assert graph.items()
    graph.show_spec(_spec("groups", groups=[("empty", [], "#4A9EFF"), ("few", [1.0, 2.0], "#4A9EFF"),
                                            ("some", [1.0, 2.0, 3.0, 4.0], "#4A9EFF"),
                                            ("many", list(np.arange(30.0)), "#4A9EFF")]),
                    colours)
    graph.show_spec(_spec("scatter", segments=(np.array([0.0]), np.array([0.0]), np.array([1.0]),
                                               np.array([1.0]), "#ff0000"),
                          sets=[("a", [0.0, 1.0], [0.0, 1.0], "#4A9EFF", False)]), colours)
    assert graph.scatter_items
    graph.show_spec(_spec("message", text="nothing to draw"), colours)
    assert graph.message.isVisibleTo(graph) and "nothing" in graph.message.text()


def test_clicking_a_point_fills_the_tile_and_a_link_is_handed_on(qtbot, qt_theme_applied, monkeypatch):
    """A clicked embedding point shows its gene; an out-of-range one leaves the tile alone."""
    result = live._DRAW["cluster"](_fake_result("cluster"), _colours())
    spec = result["graphs"][0]
    widget = live._PointGraph(spec, _colours())
    qtbot.addWidget(widget)
    widget.show_point(2)
    assert widget.shown_index == 2 and "G2" in widget.tile.toHtml()
    widget.show_point(99)
    assert widget.shown_index == 2
    opened = []
    from PySide6.QtGui import QDesktopServices

    def fake_open(url) -> bool:
        """Record the link instead of starting a browser."""
        opened.append(url.toString())
        return True

    monkeypatch.setattr(QDesktopServices, "openUrl", fake_open)
    from PySide6.QtCore import QUrl

    live._PointGraph._open(QUrl("https://example.org/gene"))
    assert opened == ["https://example.org/gene"]


def _run(step, form, cancel=None, run_step=None):
    """Run one worker synchronously and return what it emitted."""
    emitted = []
    worker = live._StepWorker(1, step, form, {}, {}, cancel or threading.Event(),
                              run_step=run_step)
    worker.done.connect(lambda token, name, payload, error: emitted.append((payload, error)))
    worker.run()
    return emitted


def test_a_step_worker_reports_success_missing_input_and_failure(qapp):
    """A pass emits its payload, a notice for missing input, or the error text."""
    def good(form, step, cache, cancelled, steps):
        """Return a finished result."""
        return dict(_fake_result(step), seconds=0.5, test_data=True)

    def missing(form, step, cache, cancelled, steps):
        """Say the run is missing."""
        raise ops_live._NotReady("run", path="/x")

    def broken(form, step, cache, cancelled, steps):
        """Fail the way a bad input fails."""
        raise KeyError("boom")

    def stopped(form, step, cache, cancelled, steps):
        """Stop as a cancelled pass does."""
        raise ops_live._Cancelled()

    payload, error = _run("spots", {}, run_step=good)[0]
    assert error == "" and payload["seconds"] == 0.5 and payload["test_data"] is True
    payload, error = _run("spots", {}, run_step=missing)[0]
    assert payload["not_ready"] == "run" and payload["detail"] == {"path": "/x"}
    payload, error = _run("spots", {}, run_step=broken)[0]
    assert payload is None and error.startswith("KeyError")
    assert _run("spots", {}, run_step=stopped) == []
    cancel = threading.Event()
    cancel.set()
    assert _run("spots", {}, cancel=cancel, run_step=good) == []


def test_a_mosaic_worker_hands_back_a_picture_or_none(qapp):
    """A render that fails still answers, with no picture."""
    answers = []

    def draw(window, step):
        """A one-pixel picture."""
        return np.zeros((2, 2, 3), np.uint8)

    def fail(window, step):
        """A render that cannot be drawn."""
        raise OSError("tile missing")

    for render in (draw, fail):
        worker = live._MosaicWorker(3, render, (0.0, 0.0, 4.0, 4.0), 2)
        worker.done.connect(lambda token, picture, window, step: answers.append(picture))
        worker.run()
    assert answers[0].shape == (2, 2, 3) and answers[1] is None


def test_a_mosaic_view_lays_a_finer_picture_over_the_coarse_one(qtbot, qt_theme_applied):
    """Zooming past the base step draws a finer layer; fitting again drops it."""
    drawn = []

    def render(window, step):
        """A flat picture of the window."""
        drawn.append((window, step))
        return np.full((8, 8, 3), 128, np.uint8)

    view = live._MosaicView(render, 8)
    qtbot.addWidget(view)
    view.resize(300, 300)
    view.show()
    assert view.wanted_step() <= 8
    view.refine()
    view._on_rendered(view._token, None, (0, 0, 1, 1), 2)
    assert view.overlay is None
    view._token += 1
    view._on_rendered(view._token, np.full((4, 4, 3), 9, np.uint8), (0.0, 0.0, 4.0, 4.0), 2)
    assert view.overlay_step == 2
    view._drop_overlay()
    assert view.overlay is None
    view.wait()
