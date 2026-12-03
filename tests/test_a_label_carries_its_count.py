"""Beside every label on a graph is how many things it names.

Asked for on 2026-08-17: "beside the label on the graph should be the count
of each label".

IT IS NOT DECORATION. On the real screen `pc` is 3 points and `nc` is 24,
among 1,213. A label that names them without saying so lets a three-point
group be read as a group -- which is the same failure the mark advice exists
to prevent, one step earlier.

The interactive plot and the saved figure are both covered here, because the
two must not disagree about what they show.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

pytestmark = pytest.mark.qt

N = 1213


def _frame(seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "feature": [f"fraction:grna[{i}_1]" for i in range(N)],
        "coefficient": rng.normal(0, .5, N),
        "p_value": rng.uniform(size=N),
        "condition": list(rng.choice(["nc", "pc", "other"], N,
                                     p=[.02, .0025, .9775])),
    })


def _panel(qtbot, frame):
    from spacr.qt.widgets.regression_results import RegressionResultsPanel

    panel = RegressionResultsPanel()
    qtbot.addWidget(panel)
    panel.set_frame(frame)
    return panel


def _tick_labels(plot):
    return [text for _pos, text in plot.plot.getAxis("bottom")._tickLevels[0]]


# --------------------------------------------------------------------------- #
#  The colour-by legend
# --------------------------------------------------------------------------- #

def test_every_legend_entry_carries_its_count(qtbot):
    frame = _frame()
    panel = _panel(qtbot, frame)

    counts = frame["condition"].value_counts().to_dict()
    legend = set(panel.volcano._legend_colours)
    for name, count in counts.items():
        assert f"{name} ({count})" in legend, (name, count, legend)


def test_the_counts_are_the_real_ones(qtbot):
    """A count computed a second way is a count that can drift from the one
    the plot drew."""
    frame = _frame()
    panel = _panel(qtbot, frame)

    total = 0
    for entry in panel.volcano._legend_colours:
        total += int(entry.rsplit("(", 1)[1].rstrip(")"))
    assert total == len(frame)


# --------------------------------------------------------------------------- #
#  The grouped plot
# --------------------------------------------------------------------------- #
#
# Since the shared graph style (commit 9510143823) no text sits on the plot:
# the category axis names the group only, and each group's n is carried by
# the status note beneath it and by the style spec's sample counts, which
# the figure legend is built from. The count still accompanies every label.

def _note(plot):
    return plot._status.text()


def test_the_group_labels_carry_their_n(qtbot):
    """Every group the axis names has its n in the note beneath it."""
    panel = _panel(qtbot, _frame())

    labels = _tick_labels(panel.controls)
    assert labels, "the control panel drew no groups"
    note = _note(panel.controls)
    for label in labels:
        assert f"{label} n=" in note, (label, note)


def test_the_axis_agrees_with_the_note_beneath_it(qtbot):
    """Both are taken from the same `group_sizes`, so they cannot disagree --
    and a test that only checked one would not notice if they did."""
    panel = _panel(qtbot, _frame())

    sizes = panel.controls.group_sizes()
    labels = _tick_labels(panel.controls)
    note = _note(panel.controls)
    for label, size in zip(labels, sizes):
        assert f"{label} n={size} " in note, (label, size, note)
    assert tuple(panel.controls._spacr_style_spec.sample_counts) == \
        tuple(sizes)


def test_a_three_point_group_says_three(qtbot):
    """The specific case that motivated it."""
    frame = _frame()
    panel = _panel(qtbot, frame)

    smallest = min(panel.controls.group_sizes())
    assert smallest < 10, "fixture no longer has a tiny group"
    assert f"n={smallest} " in _note(panel.controls)


# --------------------------------------------------------------------------- #
#  The saved figure says the same thing
# --------------------------------------------------------------------------- #

def _legend_text(figure):
    return " ".join(entry["label"] for entry in
                    getattr(figure.axes[0], "_spacr_legend_entries", ()))


def test_the_saved_panel_carries_the_counts_too():
    import matplotlib.pyplot as plt

    from spacr.figures import build_panel

    figure, _panel = build_panel("controls", _frame())
    try:
        labels = [t.get_text() for t in figure.axes[0].get_xticklabels()]
        assert labels
        legend = _legend_text(figure)
        for label in labels:
            assert f"{label}: n = " in legend, (label, legend)
    finally:
        plt.close(figure)


def test_the_saved_panel_keeps_the_median_in_its_annotation():
    """The axis cannot carry the median, and the median is the number the
    panel is actually comparing -- so it stays in the figure legend."""
    import matplotlib.pyplot as plt

    from spacr.figures import build_panel

    figure, _panel = build_panel("controls", _frame())
    try:
        assert "median" in _legend_text(figure)
    finally:
        plt.close(figure)
