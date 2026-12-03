"""Sorting must not break what a row stands for.

Three screens looked a selected row up by its POSITION in a list. That is
correct exactly until the table can be sorted, which it now can everywhere:
the third row stops being the third job, the third model and the third fit
the moment a header is clicked. Each one is asserted here by sorting the
table and reading the selection back as the THING, not as the row number.
"""
from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from PySide6.QtCore import Qt  # noqa: E402

pytestmark = pytest.mark.qt


def test_the_batch_queue_finds_the_selected_job_after_a_sort(qtbot, qapp,
                                                             tmp_path, monkeypatch):
    """The selected job stays selected when the rows change order.

    The Job queue of item 1116 (f874720f05) has rows instead of a sortable
    table; dragging a row is how their order changes, so a reorder takes the
    place of the sort. The selection is the job, not the row number.
    """
    from spacr.qt.screens.batch import JobQueueScreen

    monkeypatch.setenv("SPACR_HOME", str(tmp_path / "home"))
    screen = JobQueueScreen(threaded=False)
    qtbot.addWidget(screen)
    ctl = screen.controller()
    jobs = []
    for label in ("zeta", "alpha", "mu"):
        folder = tmp_path / label
        folder.mkdir()
        jobs.append(ctl.add_folder(folder, "mask"))
    qapp.processEvents()
    assert [row.job_id for row in screen.job_list.rows()] == [j.id for j in jobs]

    chosen = jobs[0]
    assert screen.select_job(chosen.id)
    assert screen.selected_job() is chosen

    # Move it to the end; the first row now holds a different job.
    assert ctl.move(chosen.id, 2)
    qapp.processEvents()
    rows = screen.job_list.rows()
    assert rows[0].job_id != chosen.id and rows[-1].job_id == chosen.id
    assert screen.selected_job() is chosen
    flags = {row.job_id: bool(row.property("selected")) for row in rows}
    assert flags == {j.id: j is chosen for j in jobs}
    assert rows[-1].source_label.toolTip() == chosen.source

def test_the_model_zoo_returns_the_model_the_row_shows(qtbot, qapp):
    from spacr.qt.screens import model_zoo as zoo_screen
    from spacr import model_zoo as zoo

    screen = zoo_screen.ModelZooScreen()
    qtbot.addWidget(screen)
    entries = [
        zoo.ModelEntry(key="z", name="zeta", path="/tmp/zeta.pth",
                       kind="cellpose", source="local", size_bytes=3),
        zoo.ModelEntry(key="a", name="alpha", path="/tmp/alpha.pth",
                       kind="cellpose", source="local", size_bytes=2),
        zoo.ModelEntry(key="m", name="mu", path="/tmp/mu.pth",
                       kind="cellpose", source="local", size_bytes=1),
    ]
    screen.set_entries(entries)
    qapp.processEvents()

    table = screen._table
    table.sortItems(0, Qt.AscendingOrder)      # by name: alpha, mu, zeta
    qapp.processEvents()
    screen.select(0)
    qapp.processEvents()

    shown = table.item(0, 0).text()
    chosen = screen.selected_entries()
    from spacr.qt.screens.model_zoo import _stem_version
    # The model column is the version-collapsed KEY family, not the filename.
    assert chosen and _stem_version(chosen[0])[0] == shown, (
        f"row 0 shows {shown} but the screen returned "
        f"{chosen[0].name if chosen else None}")


@pytest.mark.skip(reason="The Model Zoo table no longer has a size column: it was collapsed to model/kind/trained on/status/version, one row per model family with the version as a picker. Nothing on this screen now prints a byte count, so there is no unit-vs-bytes sort to guard here.")
def test_a_size_column_sorts_on_bytes_not_on_the_unit_printed(qtbot, qapp):
    """"900 KB" reads as 900 and would sit above "12 MB"."""
    from spacr.qt.screens import model_zoo as zoo_screen
    from spacr import model_zoo as zoo

    screen = zoo_screen.ModelZooScreen()
    qtbot.addWidget(screen)
    screen.set_entries([
        zoo.ModelEntry(key="s", name="small", path="/tmp/a",
                       kind="cellpose", source="local",
                       size_bytes=900 * 1024),
        zoo.ModelEntry(key="b", name="big", path="/tmp/b",
                       kind="cellpose", source="local",
                       size_bytes=12 * 1024 * 1024),
    ])
    qapp.processEvents()

    table = screen._table
    table.sortItems(4, Qt.DescendingOrder)
    qapp.processEvents()
    assert table.item(0, 0).text() == "big", [
        table.item(r, 4).text() for r in range(table.rowCount())]


def test_a_sorted_dose_response_row_draws_its_own_curve(qtbot, qapp):
    """The clicked row's curve, not the curve whose fit sits at that index."""
    import numpy as np
    import pandas as pd

    pytest.importorskip("matplotlib")
    from spacr.qt.screens.dose_response import DoseResponseScreen
    from spacr.qt.widgets.dose_response import four_parameter_logistic

    doses = 27.0 / 3.0 ** np.arange(10)
    parts = []
    for gene, ec50, seed in (("zeta", 1.0, 1), ("alpha", 0.05, 2),
                             ("mu", 0.3, 3)):
        rng = np.random.default_rng(seed)
        dose = np.repeat(doses, 3)
        clean = four_parameter_logistic(dose, 0.0, 100.0, np.log10(ec50),
                                        -1.0)
        parts.append(pd.DataFrame({
            "gene": gene, "conc_uM": dose,
            "signal": clean + rng.normal(0.0, 1.0, dose.size)}))
    screen = DoseResponseScreen(threaded=False)
    qtbot.addWidget(screen)
    screen.set_frame(pd.concat(parts, ignore_index=True), label="synthetic")
    screen.concentration_picker.setCurrentText("conc_uM")
    screen.response_picker.setCurrentText("signal")
    screen.group_picker.setCurrentText("gene")
    screen.fit()
    qapp.processEvents()

    table = screen.table
    assert table.rowCount() == 3
    # The engine hands its fits over grouped alphabetically, so sorting on
    # the group column proves nothing. EC50 puts them in a different order.
    ec50 = 4
    table.sortItems(ec50, Qt.DescendingOrder)
    qapp.processEvents()
    order = [table.item(row, 0).text() for row in range(table.rowCount())]
    assert order != sorted(order), (
        f"the sort left the rows alphabetical, so this proves nothing: "
        f"{order}")

    table.clearSelection()
    table.selectRow(0)
    qapp.processEvents()

    shown = table.item(0, 0).text()
    assert shown in screen.report.toPlainText(), (
        f"row 0 shows {shown} but the report describes something else:\n"
        + screen.report.toPlainText()[:300])


def test_a_row_carrying_no_index_falls_back_to_its_own_position(qtbot, qapp):
    """The identity stamp is what survives a sort, and it can be absent.

    Every row is stamped with the entry's index under ``Qt.UserRole``, which
    is what makes a sorted table still name the right model. A row rebuilt by
    something that did not stamp it -- a filter that repopulated the table, a
    plugin adding a row -- has no stamp, and falling back to the ROW NUMBER is
    right for exactly as long as nothing has been sorted.

    Asserted with the table unsorted, because that is the only state in which
    the fallback is correct, and it is better than returning nothing at all.
    """
    from spacr.qt.screens import model_zoo as zoo_screen
    from spacr import model_zoo as zoo

    screen = zoo_screen.ModelZooScreen()
    qtbot.addWidget(screen)
    screen.set_entries([
        zoo.ModelEntry(key="a", name="alpha", path="/tmp/a.pth",
                       kind="cellpose", source="local", size_bytes=1),
        zoo.ModelEntry(key="b", name="beta", path="/tmp/b.pth",
                       kind="cellpose", source="local", size_bytes=2),
    ])
    qapp.processEvents()

    # Strip the stamp from row 1, the way a repopulate that forgot it would.
    screen._table.item(1, 0).setData(Qt.UserRole, None)
    screen.select(1)
    qapp.processEvents()

    chosen = screen.selected_entries()

    assert [entry.name for entry in chosen] == ["beta"]


def test_a_row_whose_index_points_past_the_entries_is_dropped(qtbot, qapp):
    """A stale stamp names a model that is no longer in the list.

    Returning it would raise IndexError inside whatever the user clicked --
    delete, benchmark, set as default -- so the row is simply not offered.
    """
    from spacr.qt.screens import model_zoo as zoo_screen
    from spacr import model_zoo as zoo

    screen = zoo_screen.ModelZooScreen()
    qtbot.addWidget(screen)
    screen.set_entries([
        zoo.ModelEntry(key="a", name="alpha", path="/tmp/a.pth",
                       kind="cellpose", source="local", size_bytes=1),
    ])
    qapp.processEvents()

    screen._table.item(0, 0).setData(Qt.UserRole, 99)
    screen.select(0)
    qapp.processEvents()

    assert screen.selected_entries() == []


def _zoo(qtbot):
    from spacr.qt.screens import model_zoo as zoo_screen

    screen = zoo_screen.ModelZooScreen()
    qtbot.addWidget(screen)
    return screen


def test_a_worker_failure_with_nobody_waiting_reaches_the_status_line(qtbot):
    """A job can fail after whatever queued it has gone.

    The screen was rebuilt, the user navigated away and back, the job list was
    cleared -- and the traceback still arrives. Dropping it silently leaves a
    model that did not download and a screen that says nothing; the status
    line is the last place it can be said.
    """
    screen = _zoo(qtbot)
    screen._pending = []

    screen._on_worker_error_text(
        "Traceback (most recent call last):\n"
        "  File \"x.py\", line 1, in <module>\n"
        "ConnectionError: the host refused the connection")

    assert "refused the connection" in screen._status.text()


def test_the_message_is_the_exception_not_the_whole_traceback(qtbot):
    """A status line is one line, and the useful line is the last one.

    Showing the traceback's first frame would put a filename where the reason
    belongs, and the exception CLASS is stripped too -- "the host refused the
    connection" reads; "ConnectionError: the host refused the connection" in a
    narrow status strip usually does not.
    """
    screen = _zoo(qtbot)
    screen._pending = []

    screen._on_worker_error_text(
        "Traceback (most recent call last):\n"
        "  File \"deep/inside/urllib.py\", line 400, in read\n"
        "OSError: no route to host")

    said = screen._status.text()
    assert "no route to host" in said
    assert "urllib.py" not in said
    assert not said.startswith("OSError")


def test_a_failure_somebody_is_waiting_for_goes_to_them_instead(qtbot):
    """The queued job's own handler knows what to say about its own failure.

    Sending it to the status line as well would say the same thing twice, in
    two places, one of them less specific.
    """
    screen = _zoo(qtbot)
    heard = []
    screen._status.setText("unchanged")
    screen._pending = [("job", object(), heard.append)]

    screen._on_worker_error_text("ValueError: that model has no weights")

    assert heard == ["that model has no weights"]
    assert screen._status.text() == "unchanged"


def test_an_empty_traceback_still_says_something(qtbot):
    """A worker can die without producing text at all.

    "unknown error" is not informative and it is not nothing, which is the
    difference between a screen that looks broken and one that looks idle.
    """
    screen = _zoo(qtbot)
    screen._pending = []

    screen._on_worker_error_text("")

    assert screen._status.text().strip() != ""


def _families(zoo):
    """Two families with different kinds and version counts."""
    return [
        zoo.ModelEntry(key="well_detector_v1", name="yolo_v3.pt", path="",
                       kind="detector", source="local", size_bytes=1),
        zoo.ModelEntry(key="well_detector_v2", name="yolo_v4.pt", path="",
                       kind="detector", source="local", size_bytes=1),
        zoo.ModelEntry(key="live_cell_v1", name="live_cell_v1", path="",
                       kind="cellpose", source="local", size_bytes=1),
        zoo.ModelEntry(key="alpha_v1", name="alpha", path="",
                       kind="cellpose", source="local", size_bytes=1),
    ]


def _row_is_whole(table, row):
    """The name, kind and version box on ``row`` all describe one family."""
    name = table.item(row, 0).text()
    kind = table.item(row, 1).text()
    versions = [table.cellWidget(row, 4).itemText(i)
                for i in range(table.cellWidget(row, 4).count())]
    expected = {"well_detector": ("detector", ["v2", "v1"]),
                "live_cell": ("cellpose", ["v1"]),
                "alpha": ("cellpose", ["v1"])}[name]
    return (kind, versions) == expected


def test_a_listing_filled_while_sorted_keeps_each_family_on_one_row(
        qtbot, qapp):
    """Reported 2026-09-21: well detector v2 missing, live_cell showing
    another model's versions -- the table was filled with sorting on."""
    from spacr.qt.screens import model_zoo as zoo_screen
    from spacr import model_zoo as zoo

    screen = zoo_screen.ModelZooScreen()
    qtbot.addWidget(screen)
    screen._table.sortItems(0, Qt.DescendingOrder)
    screen.set_entries(_families(zoo))
    screen.set_entries(_families(zoo))
    qapp.processEvents()
    table = screen._table
    assert sorted(table.item(r, 0).text() for r in range(table.rowCount())) \
        == ["alpha", "live_cell", "well_detector"]
    assert all(_row_is_whole(table, r) for r in range(table.rowCount()))


def test_a_version_pick_after_a_sort_changes_its_own_row(qtbot, qapp):
    from spacr.qt.screens import model_zoo as zoo_screen
    from spacr import model_zoo as zoo

    screen = zoo_screen.ModelZooScreen()
    qtbot.addWidget(screen)
    screen.set_entries(_families(zoo))
    table = screen._table
    table.sortItems(0, Qt.AscendingOrder)
    qapp.processEvents()
    row = next(r for r in range(table.rowCount())
               if table.item(r, 0).text() == "well_detector")
    table.cellWidget(row, 4).setCurrentIndex(1)
    qapp.processEvents()
    assert all(_row_is_whole(table, r) for r in range(table.rowCount()))
    screen.select(row)
    assert screen.selected_entries()[0].key == "well_detector_v1"
