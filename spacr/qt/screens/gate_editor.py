"""V2 — Gate Editor: draw a region, name it, and it becomes a filter.

The flow-cytometry gesture, on spaCR measurement tables. Drag a threshold
across a histogram or a polygon round the cloud on a two-parameter scatter, name
it, and the shape becomes a :class:`spacr.selection.DataFilter` clause that
every open view honours — the UMAP, the plate map, the crop grid, the Graph
Builder, Small Multiples.

**What it is for.** Selecting a population by its measurements once Measure
has run: the cells above an intensity threshold, or one cluster in a
two-feature scatter. Gates can sit inside other gates, and each shows its
object count and its percentage of both its parent gate and the whole table.

**What it needs.** A measurement table: one table of a ``measurements.db``,
where the object tables are offered first, or a CSV or TSV file. Several
databases can be loaded as one table; plate identifiers that collide between
them are reported rather than silently pooled. The full backing table is retained;
``sample_fraction`` and ``max_points`` limit only the randomly displayed rows.
Increasing the point limit retains the existing random subset. **Merge tables** beside the table picker opens the same
validated default/custom merge workflow as Graph Builder. Name the result,
inspect row counts, unmatched records and the aggregation preview, then create
it. Multiple child tables are aggregated independently onto composite image,
time and object keys. Saved gates embed the derived-table definition and
reconstruct it against the same source/schema. Export evaluates the full merged
table and writes gates using the original base object's identity. External
tabular merges remain gateable; image annotation/export are unavailable when
image/object provenance cannot be verified.

**What it produces.** Select measurement rows with threshold, rectangle,
ellipse, polygon, or ``wand`` tools. Use box, cylinder, or prism shapes in
the 3D view. Combine existing gates to define additional populations.
Publishing a gate restricts each linked view to its selected population.

Save the selection strategy to a JSON file and load it for another plate.
The default filename is ``gates.json``. Export each gate as a column of the
``filters`` table in the measurements database. Save the graph as PNG or PDF.

Before export, compare the current gates, including unsaved edits, with
analysis locks that contain their saved strategy. Record the verdict for
each gate in ``filter_export_provenance``. A missing lock does not mean
the gates were verified. These records describe only the exported gates.
They do not verify unrecorded merge definitions or unrelated pipeline settings.

**What to do next.** Look at the gated population in the views that follow
the shared filter, such as Image UMAP, Graph Builder and the crop grid, and
load the saved gating strategy on the next plate.

Assembles:

* :class:`spacr.qt.widgets.gate_editor.GateEditorPanel` — the canvas, the gate
  tools and the hierarchy with its percentages;
* :class:`spacr.qt.widgets.data_filter_panel.DataFilterPanel` — the Local Data
  Filter, which the gate composes *onto* rather than replacing;
* :class:`spacr.qt.widgets.formula_editor.FormulaPanel` — so a gate can be
  drawn on a computed column;
* Save / Load, because a gating strategy is the reusable part: the whole point
  of a gate over a lasso is that it re-applies to the next plate.

:func:`register` is not called at import; read its docstring.

**Where annotations go.** Each annotation column is saved as it is made, to
``png_list`` in each plate's ``measurements/measurements.db``, matched by
``prcfo``; that is the only place Classify's annotation mode reads labels
from. Reopening the table brings the columns back. A column that could not be
saved is named beside the chart, **Save annotations** tries again, and
closing the screen asks first.
"""
from __future__ import annotations

from functools import partial
import copy
import json
import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple
from .. import _after

import numpy as np
import pandas as pd
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..app_catalog import declared_app, register_declared
from ..i18n import tr
from ..job_runner import JobRunner
from ..linked_selection import object_database_context
from ..theme import SPACING, page_tabs_qss, register_widget_qss
from ..widgets.collapsible_splitter import EDGE, CollapsibleSplitter
from ..widgets.data_filter_panel import DataFilterPanel
from ..widgets.derived_table_source import DerivedTableSource
from ..widgets.formula_editor import FormulaPanel
from ..widgets.gate_canvas import (
    AXIS_NAMES,
    AxisCutoffs,
    CutoffError,
    apply_cutoffs,
    axis_at,
    axis_menu_items,
    parse_cutoff,
)
from ..widgets.gate_console import GateConsole
from ..widgets.gate_editor import GateEditorPanel
from ..widgets.gate_search_panel import GateSearchPanel
from ..widgets.gate_settings import GateEditorSettings, GateSettingsDialog
from ..widgets.gate_spec import GateError, GateSet
from ..widgets.graph_spec import GraphSpec, plottable_columns
from ..widgets.measurements_example import (
    EXAMPLE_TABLE,
    install_test_data_button,
)
from ..widgets.file_list import _measurement_filter
from ..widgets.table_chip import TableChip
from .app_screen import ModuleHeader
from .graph_builder import (
    _attach_png_list_annotation,
    _PngListAnnotationSaves,
    read_table,
    table_names,
)

LOG = logging.getLogger("spacr.qt.screens.gate_editor")

__all__ = ["GateEditorScreen", "make_gate_editor_screen", "register",
           "APP_KEY", "APP_NAME", "APP_DESCRIPTION", "APP_INTRO",
           "APP_CLI_NOTE", "APP_NAME_TRANSLATIONS", "SIDE_TABS_NAME"]

APP_KEY = "gate_editor"

#: objectName of the Filter/Search tab strip, and the key its QSS block is
#: registered under. The two must stay the same string: the rule is matched by
#: objectName, and a tab strip with no rule falls through to the blanket
#: ``QWidget { background-color: bg }`` -- #000000 on dark -- which is a black
#: slab beside the plot rather than an unstyled one.
SIDE_TABS_NAME = "GateSidePanel"


def _side_tabs_qss(palette: dict, opacity) -> str:
    """QSS for the Filter/Search tab strip, through the theme seam.

    Registered HERE, at import, rather than from `GateEditorScreen.__init__`.
    The screen used to ask the theme for a `register_qss` that has never
    existed -- the name is `register_widget_qss` -- and hand it a one-argument
    lambda where the seam calls ``fn(palette, opacity)``. The ImportError
    landed in the except beside it, whose comment says the styling "is not
    worth taking the screen down for", so the block was never registered and
    nothing said so. Registering at import is also what puts the rule in the
    FIRST stylesheet of a session; see `theme.WIDGET_QSS_MODULES`, which this
    module is now listed in.

    ``replace=True``: this module owns the name, so a reimport re-registers
    rather than raising and leaving the tabs unstyled.
    """
    return page_tabs_qss(SIDE_TABS_NAME, palette, opacity)


register_widget_qss(SIDE_TABS_NAME, _side_tabs_qss, replace=True)

#: Pane names in the screen's body splitter (item 471). The Filter / Search
#: tabs and the console each collapse to the right: a click on the handle
#: beside them hides or shows them, and a drag resizes them. They are EDGE
#: panes rather than headed sections so the tab strip stays level with the
#: graph's one row of settings, which a heading above it would push down.
SIDE_PANE = "Filter and search"
CONSOLE_PANE = "Console"


#: The width the Filter / Search tabs open at before the user drags them.
SIDE_OPEN_WIDTH = 260


class _SideTabs(QTabWidget):
    """The Filter / Search tabs, asking for the width they always opened at.

    The Search page's content is wide, and the tab widget's own size hint
    follows it (about 570 px). The body splitter opens a fixed-width pane at
    its size hint, which would take twice the room the column had before;
    the hint is capped at :data:`SIDE_OPEN_WIDTH` so the column opens as it
    did, and a drag widens it as far as the user wants.
    """

    def sizeHint(self):                                      # noqa: N802
        """The usual hint, no wider than :data:`SIDE_OPEN_WIDTH`."""
        hint = super().sizeHint()
        hint.setWidth(min(hint.width(), SIDE_OPEN_WIDTH))
        return hint


def _start_console_folded(body) -> None:
    """Start the console collapsed, as it always started.

    It used to open at zero width with nothing to say it was there; it is
    now a collapsed pane whose handle carries the arrow that opens it. The
    fold is made on the user's behalf, so it is never stored.

    :param body: the screen's body splitter.
    """
    if not body.is_collapsed(CONSOLE_PANE):
        body.set_collapsed(CONSOLE_PANE, True, by_user=False)


class _AxisCutoffDialog(QDialog):
    """Ask for the lowest and highest value one axis should show.

    Two boxes rather than one range, and a BLANK box is a value: it means
    "let the data decide this end". Cutting a long tail off the bottom while
    leaving the top alone is the common case, and demanding both ends would
    make the user invent a number for the end they did not care about.
    """

    def __init__(self, title: str, column: str, cutoff, parent=None):
        """Ask for one axis's drawing limits.

        :param title: the axis's name, used for the window title.
        :param column: the measurement being limited, named in the
            explanation so the reader knows which numbers to think in.
        :param cutoff: the current ``(low, high)``, either end of which may
            be empty for "let the data decide".
        :param parent: parent widget.

        CUTOFFS CHANGE THE VIEW ONLY. A gate keeps the objects it already
        holds, so nothing chosen here removes data -- which is why both ends
        may be left empty without the dialog refusing.
        """
        super().__init__(parent)
        self.setWindowTitle(f"{title} cutoffs")
        layout = QVBoxLayout(self)
        self._explain = QLabel(
            f"How much of {column} to draw. Leave a box empty to let the "
            f"data decide that end.\n"
            f"Cutoffs change the VIEW only -- a gate keeps the objects it "
            f"already holds.", self)
        self._explain.setWordWrap(True)
        self._explain.installEventFilter(self)
        layout.addWidget(self._explain)
        form = QFormLayout()
        layout.addLayout(form)
        self._low = QLineEdit("" if cutoff.low is None else f"{cutoff.low:g}",
                              self)
        self._low.setPlaceholderText("the smallest value drawn")
        self._high = QLineEdit(
            "" if cutoff.high is None else f"{cutoff.high:g}", self)
        self._high.setPlaceholderText("the largest value drawn")
        form.addRow("Lowest", self._low)
        form.addRow("Highest", self._high)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel,
                                   parent=self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def eventFilter(self, watched, event):
        """Keep the explanation tall enough after width or font changes.

        :param watched: the wrapped explanation label receiving the event.
        :param event: Qt resize, font or style notification; never consumed.
        """
        if watched is self._explain and event.type() in (
                QEvent.Resize, QEvent.FontChange, QEvent.StyleChange):
            height = max(0, self._explain.heightForWidth(self._explain.width()))
            if self._explain.minimumHeight() != height:
                self._explain.setMinimumHeight(height)
        return super().eventFilter(watched, event)

    def values(self) -> Tuple[Optional[float], Optional[float]]:
        """``(low, high)`` as typed, with a blank box meaning ``None``.

        :raises spacr.qt.widgets.gate_canvas.CutoffError: for text that is
            neither blank nor a number.
        """
        return (parse_cutoff(self._low.text()),
                parse_cutoff(self._high.text()))


def _read_merge_with_duplicate_notice(path, tables, policy, reader):
    """Read a working set or return duplicate details with its aggregation rules.

    :param path: source database used to construct the default merge rules.
    :param tables: selected source tables whose aggregation choices are shown.
    :param policy: merge policy used by the reader and rule display.
    :param reader: zero-argument callable performing the actual read.
    :returns: the reader's result, or its duplicate-observation refusal enriched for confirmation.

    Other reader failures propagate unchanged.
    """
    from ...derived_tables import default_definition
    from ...merge_tables import _DuplicateObservations, aggregation_overrides
    from ..widgets.merge_tables_dialog import _rule_rows

    try:
        return reader()
    except _DuplicateObservations as exc:
        definition = default_definition(path, tables, policy=policy)
        overrides = {table: aggregation_overrides(policy, table) for table in tables}
        exc._aggregation_rules = _rule_rows(path, definition, overrides)
        return exc


def _warm_the_print_renderer() -> None:
    """Start the print-render process while the save dialog is open.

    Run on a short-lived thread, so neither the process start nor the
    import of the print renderer lands on the GUI thread.
    """
    from ..widgets.figure_queue import _PRINT_RENDER_PROCESS

    _PRINT_RENDER_PROCESS.warm()


def _render_the_graph(snapshot: bytes, png_path: str, write_pdf: bool) -> bool:
    """Render the pickled gate graph in the print style; no widget is touched.

    The raster is drawn in the warm print-render process
    (:func:`spacr.qt.widgets.figure_queue._render_print_in_a_process`), which
    is handed the snapshot as it is, so the worker holds no long stretch of
    the interpreter lock; when no process can take it, the figure is
    unpickled and drawn here.

    :param snapshot: the graph's figure, pickled on the GUI thread.
    :param png_path: the PNG to write.
    :param write_pdf: write the sibling PDF too.
    :returns: whether the PNG was written.
    """
    import pickle

    from ..widgets.figure_queue import (_render_print_in_a_process,
                                        render_figure_to_png)

    written = _render_print_in_a_process(snapshot, png_path, write_pdf)
    if written is not None:
        return written
    return bool(render_figure_to_png(pickle.loads(snapshot), png_path,
                                     for_print=True, write_pdf=write_pdf))


class GateEditorScreen(DerivedTableSource, _PngListAnnotationSaves, QWidget):
    """A table, two axis pickers, the gating surface, and save/load.

    :param parent: parent widget.
    :param link: the :class:`~spacr.qt.linked_selection.LinkedSelection` this
        screen's views join, so a selection made here reaches the others.
        ``None`` joins the shared one; pass a private one in a test.
    :param threaded: whether the work runs off the GUI thread. False runs it
        inline, which is what makes a test deterministic.
    """

    def __init__(self, parent=None, *, link=None, threaded: bool = True):
        """Build the screen: header, working-set chips, axis pickers, plot and side panels.

        :param parent: parent widget, or ``None``.
        :param link: shared selection link, passed through to the gate panel and
            the filter panel so both answer to the same selection.
        :param threaded: run loads and exports on a worker thread. Set ``False``
            in tests so a load finishes before it returns.
        """
        super().__init__(parent)
        self.setObjectName("GateEditorScreen")
        self._frame: Optional[pd.DataFrame] = None
        self._annotation_base_frame = None
        self._condition_source = None
        self._condition_definition = None
        self._condition_definitions = {}
        self._display_order = np.array([], dtype=int)
        self._display_positions = np.array([], dtype=int)
        self._path: Optional[str] = None
        self._table: Optional[str] = None
        #: The plan for a multi-database load, or None for a single file.
        #: Kept so the screen can say what the merge cost -- which columns
        #: were dropped and which plates were qualified.
        self._gate_strategy_path = ""
        self._gate_edit_last_state = None
        self._gate_edit_lock_notes = []
        self._gate_file_note_suffix = ""
        self._merge_plan = None
        #: The working set: every table whose measurements are on offer.
        self._tables: List[str] = []
        #: The OTHER working set: every database those tables are read from.
        #: A screen acquired as three plates is three databases, and the
        #: comparison uses all three in one gate. One database is not a special
        #: case -- it is a set of one.
        self._paths: List[str] = []
        #: What was decided about the last merge, as recorded. Held so the
        #: screen can say it and a test can read it.
        self._merge_decision = None
        self._settings = GateEditorSettings()
        self._settings_dialog: Optional[GateSettingsDialog] = None
        #: Per-measurement display cutoffs, set by right-clicking an axis.
        #: They narrow what is DRAWN and never which rows a gate holds, so a
        #: population cannot come to depend on how far the plot was cut down.
        self._cutoffs = AxisCutoffs()
        self._jobs = JobRunner(self, threaded=threaded, app_key=APP_KEY)
        self._threaded = bool(threaded)
        self._jobs.job_failed.connect(self._on_load_failed)
        self._init_png_list_saves(threaded, APP_KEY)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(SPACING["md"], SPACING["md"],
                                 SPACING["md"], SPACING["md"])
        outer.setSpacing(SPACING["sm"])

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(SPACING["sm"])
        header = ModuleHeader(
            APP_NAME,
            description=APP_DESCRIPTION,
            instruction="Load a table, choose the axes, then drag a "
                        "threshold or draw a polygon.",
        )
        self._header = header
        head.addWidget(header)

        self._source = QLabel("no table loaded", self)
        self._source.setObjectName("GateSourceLabel")
        head.addWidget(self._source, 1)

        self._table_picker = QComboBox(self)
        self._table_picker.setVisible(False)
        self._table_picker.setToolTip(
            "Adds a table to the working set. Picking nucleus does not switch "
            "to nucleus — it merges nucleus measurements alongside the ones "
            "already loaded, so a gate can put a cell measurement on one axis "
            "and a nuclear one on another.")
        self._table_picker.activated.connect(self._on_table_added)
        head.addWidget(self._table_picker)
        self._install_merge_button(head)

        load = QPushButton("Load table…", self)
        load.setObjectName("PrimaryButton")
        load.clicked.connect(self.choose_table)
        head.addWidget(load)
        install_test_data_button(
            self, head, lambda _folder, db: self.load_path(
                str(db), table=EXAMPLE_TABLE),
            say=self._source.setText)

        self._save_gates = QPushButton("Save gates…", self)
        self._save_gates.setToolTip(
            "Write the gating strategy to a file. It re-applies to any table "
            "carrying the same measurements — which is the whole difference "
            "between a gate and a lasso.")
        self._save_gates.clicked.connect(self.choose_save_gates)
        head.addWidget(self._save_gates)

        self._load_gates = QPushButton("Load gates…", self)
        self._load_gates.clicked.connect(self.choose_load_gates)
        head.addWidget(self._load_gates)

        self._save_filters = QPushButton("Save filters…", self)
        self._save_filters.setToolTip(
            "Write the current filter set to a file, so the same rows can "
            "be selected again on another plate.")
        self._save_filters.clicked.connect(self.choose_save_filters)
        head.addWidget(self._save_filters)

        self._load_filters = QPushButton("Load filters…", self)
        self._load_filters.setToolTip(
            "Apply a saved filter set. Columns this table does not have are "
            "reported rather than skipped silently.")
        self._load_filters.clicked.connect(self.choose_load_filters)
        head.addWidget(self._load_filters)

        self._export = QPushButton("Export gates…", self)
        self._export.setToolTip(
            "Write every gate to the database as a column of the `filters` "
            "table — the gate's name, 1 inside and 0 outside. The gate is "
            "applied to EVERY object, whatever fraction of the table is "
            "loaded, so a gate drawn on a sample still labels everything.")
        self._export.clicked.connect(self.export_gates)
        head.addWidget(self._export)

        save_annotations, annotation_state = self._build_png_list_controls(
            "GateSaveAnnotations", "GateAnnotationState")
        head.addWidget(save_annotations)

        self._save_graph = QPushButton("Save graph\u2026", self)
        self._save_graph.setToolTip(
            "Write the graph as it appears, including the gates drawn on "
            "it. The format follows the figure format in Preferences \u2014 "
            "PNG at the resolution set there, or a real vector PDF whose "
            "text stays selectable and editable \u2014 and you can override "
            "it for one save in the file dialog.")
        self._save_graph.clicked.connect(self.save_graph_in_background)
        head.addWidget(self._save_graph)

        outer.addLayout(head)
        point_bar = QHBoxLayout()
        point_bar.addWidget(QLabel(tr('Max points'), self))
        self._point_limit = QSlider(Qt.Horizontal, self)
        self._point_limit.setObjectName('GatePointLimit')
        self._point_limit.setRange(1, 10000)
        self._point_limit.setValue(self._settings.max_points or 10000)
        self._point_limit.setTracking(False)
        self._point_limit.valueChanged.connect(self._point_limit_changed)
        point_bar.addWidget(self._point_limit, 1)
        self._point_count = QLabel(self)
        point_bar.addWidget(self._point_count)
        point_bar.addWidget(annotation_state, 1)
        outer.addLayout(point_bar)
        self._update_annotation_state()

        self._db_chips = QHBoxLayout()
        self._db_chips.setContentsMargins(0, 0, 0, 0)
        self._db_chips.setSpacing(SPACING["xs"])
        self._db_chips_label = QLabel("Databases", self)
        self._db_chips_label.setObjectName("GateDatabaseChipsLabel")
        self._db_chips_label.setVisible(False)
        self._db_chips.addWidget(self._db_chips_label)
        self._db_chips.addStretch(1)
        outer.addLayout(self._db_chips)

        self._chips = QHBoxLayout()
        self._chips.setContentsMargins(0, 0, 0, 0)
        self._chips.setSpacing(SPACING["xs"])
        self._chips.addSpacing(SPACING["xs"])

        axes = QHBoxLayout()
        axes.setContentsMargins(0, 0, 0, 0)
        axes.setSpacing(SPACING["xs"])
        axes.addWidget(QLabel("X", self))
        self._x = QComboBox(self)
        self._x.setObjectName("GateXPicker")
        self._x.currentTextChanged.connect(self._on_axes_changed)
        axes.addWidget(self._x, 1)
        axes.addWidget(QLabel("Y", self))
        self._y = QComboBox(self)
        self._y.setObjectName("GateYPicker")
        self._y.setToolTip(
            "Leave empty for a one-parameter histogram, which is what a "
            "threshold gate is drawn on.")
        self._y.currentTextChanged.connect(self._on_axes_changed)
        axes.addWidget(self._y, 1)
        self._z_label = QLabel("Z", self)
        axes.addWidget(self._z_label)
        self._z = QComboBox(self)
        self._z.setObjectName("GateZPicker")
        self._z.setToolTip(
            "The third measurement. Gates in 3D are drawn against it; in 2D "
            "it is remembered but not used.")
        self._z.currentTextChanged.connect(self._on_z_changed)
        axes.addWidget(self._z, 1)
        self._set_z_visible(False)

        body = CollapsibleSplitter(Qt.Horizontal, self,
                                   persist_key=f"{APP_KEY}::body")
        self.gates = GateEditorPanel(self, link=link)
        self.gates.gates_changed.connect(self._on_gates_changed)
        self.gates.axes_requested.connect(self._on_axes_requested)
        self.gates.settings_requested.connect(self.open_settings)
        self.gates.mode_requested.connect(self._on_mode_requested)
        self.gates.projection_requested.connect(self._on_projection_toggled)
        self.gates.spin_axis_changed.connect(self.gates.canvas.set_spin_axis)
        self.gates._bind_mode_keys(self)
        self._install_graph_context_menu()
        self.gates.tool_row.insertLayout(0, axes, 3)
        self.gates.tool_row.insertLayout(0, self._chips)
        body.add_pane(self.gates, "Graph and gates", stretch=1, extent=700)

        self.console = GateConsole(self)
        self.console.setToolTip(
            "Ask a question about the table you are gating without leaving "
            "the screen.")

        side_body = QWidget(self)
        side_column = QVBoxLayout(side_body)
        side_column.setContentsMargins(0, 0, 0, 0)
        side_column.setSpacing(SPACING["md"])

        self.filters = DataFilterPanel(self, link=link)
        self.formulas = FormulaPanel(self)
        self.formulas.formulas_changed.connect(self._on_formulas_changed)
        for title, panel in (("Filter", self.filters),
                             ("Columns", self.formulas)):
            heading = QLabel(title, side_body)
            heading.setObjectName("SectionHeading")
            side_column.addWidget(heading)
            side_column.addWidget(panel)
        side_column.addStretch(1)

        filter_scroll = QScrollArea(self)
        filter_scroll.setWidget(side_body)
        filter_scroll.setWidgetResizable(True)
        filter_scroll.viewport().setAutoFillBackground(False)

        self.side_tabs = _SideTabs(self)
        self.side_tabs.setObjectName(SIDE_TABS_NAME)
        self.side_tabs.addTab(filter_scroll, "Filter")
        self.search = GateSearchPanel(self)
        self.search.settings_changed.connect(self._on_search_settings)
        self.search.run_requested.connect(self.gates.run_cluster_in_background)
        search_scroll = QScrollArea(self)
        search_scroll.setWidget(self.search)
        search_scroll.setWidgetResizable(True)
        search_scroll.viewport().setAutoFillBackground(False)
        self.side_tabs.addTab(search_scroll, "Search")

        side = self.side_tabs
        side.setSizePolicy(QSizePolicy.Policy.Preferred,
                           QSizePolicy.Policy.Expanding)
        side.setMinimumWidth(260)
        try:
            from ..theme import make_transparent
            make_transparent(side)
        except Exception:
            pass

        body.add_pane(side, SIDE_PANE, mode=EDGE, stretch=0,
                      extent=SIDE_OPEN_WIDTH,
                      fold_key=f"{APP_KEY}/{SIDE_PANE}")
        body.add_pane(self.console, CONSOLE_PANE, mode=EDGE, stretch=0,
                      extent=self.console.minimumWidth(),
                      fold_key=f"{APP_KEY}/{CONSOLE_PANE}")
        _start_console_folded(body)
        outer.addWidget(body, 1)
        self._body = body
        for watched in (self.gates.body, self.side_tabs):
            watched.installEventFilter(self)
        from ..dnd import install_for
        install_for(self, "gate_editor")
        from .settings_model import retarget_field_tooltips
        retarget_field_tooltips(self)

    def eventFilter(self, watched, event) -> bool:
        """Keep the side panel's page level with the graph as rows come and go.

        :param watched: the graph's splitter or the side tabs.
        :param event: the event.
        :returns: False, so the event is handled as usual.
        """
        from PySide6.QtCore import QEvent

        if event.type() in (QEvent.Move, QEvent.Resize, QEvent.Show):
            _after(0, self, self.align_side_panel)
        return super().eventFilter(watched, event)

    def align_side_panel(self) -> int:
        """Line the Filter / Search page up with the graph and gate table.

        Settings above the graph share one row. The tabs of the panel on
        the right sit level with that row, and the
        containers under both start at the same height. The row is the graph
        panel's own tool row -- the table chips and the X / Y / Z pickers
        were moved into it -- so the tabs already start level with it; what
        differs is where each container begins below its row. The tab page
        is moved down by that difference, measured each time, so whatever
        the row gains (the 3D plane controls under it) the page follows.

        A tab bar given a fixed height does not move the page under it --
        QTabWidget places the page from the bar's size hint -- so the page's
        own offset is what is set.

        :returns: the offset applied to the page, in pixels.
        """
        tabs = getattr(self, "side_tabs", None)
        gates = getattr(self, "gates", None)
        if tabs is None or gates is None or not self.isVisible():
            return 0
        page = tabs.currentWidget()
        if page is None:
            return 0
        applied = int(getattr(self, "_side_page_offset", 0))
        graph_top = gates.body.mapTo(self, gates.body.rect().topLeft()).y()
        page_top = page.mapTo(self, page.rect().topLeft()).y()
        wanted = max(0, applied + graph_top - page_top)
        if wanted != applied:
            self._side_page_offset = wanted
            tabs.setStyleSheet(
                f"QTabWidget#{SIDE_TABS_NAME}::pane {{ top: {wanted}px; }}")
        return wanted

    def set_frame(self, frame: pd.DataFrame, *, label: str = "") -> None:
        """Point the screen at a table to gate.

        :param frame: the rows, or None to clear.
        """
        from ...condition_annotations import annotation_columns, apply_conditions, source_context

        saved = frame.attrs.get('saved_condition_definition')
        if saved:
            frame = frame.drop(columns=annotation_columns(saved), errors='ignore')
            self._condition_definitions.setdefault(json.dumps(saved['source'], sort_keys=True), copy.deepcopy(saved))
        self._annotation_base_frame = frame
        self._condition_source = source_context(self._path, self._table, frame.attrs.get('merge_definition'))
        self._condition_definition = None
        definition = self._condition_definitions.get(json.dumps(self._condition_source, sort_keys=True))
        if definition:
            try:
                frame = apply_conditions(frame, definition, self._condition_source)
                self._condition_definition = copy.deepcopy(definition)
            except ValueError as exc:
                LOG.info('saved conditions not applied: %s', exc)
        self._frame = frame
        self._display_order = np.random.default_rng().permutation(len(frame))
        blocked = self._point_limit.blockSignals(True)
        self._point_limit.setMaximum(max(1, len(frame)))
        self._point_limit.setValue(min(max(1, self._settings.max_points or len(frame)), max(1, len(frame))))
        self._point_limit.blockSignals(blocked)
        self._derived_frame_loaded(frame)
        self.formulas.set_frame(frame)
        self._push_frame()
        self._update_annotation_state()
        self._source.setText(
            label or f"{len(frame):,} rows × {len(frame.columns)} columns")

    def _push_frame(self) -> None:
        """Hand the table plus its computed columns to everything below.

        The spec, the sample and the axis pickers each redrew the graph; the
        canvas holds its renders until all three are in and draws once.
        """
        frame = self.formulas.computed_frame()
        if frame is None:
            return
        canvas = self.gates.canvas
        canvas._hold_renders()
        try:
            self._push_frame_held(frame)
        finally:
            canvas._release_renders()

    def _push_frame_held(self, frame) -> None:
        """:meth:`_push_frame` while the canvas holds its renders.

        :param frame: the computed table being pushed.
        """
        total = len(frame)
        if len(self._display_order) != total:
            self._display_order = np.random.default_rng().permutation(total)
        cap = min(self._point_limit.value(), max(1, int(total * self._settings.sample_fraction)))
        self._display_positions = self._display_order[:cap]
        displayed = frame.iloc[self._display_positions].copy()
        displayed.index = pd.Index(self._display_positions)
        self._classify_from_the_table(frame, displayed)
        from dataclasses import replace
        self.gates.set_spec(replace(self.gates.canvas.spec, point_budget=max(1, len(displayed))))
        self.gates.set_frame(displayed)
        self._point_count.setText(tr('Displayed {shown} of {total} points (maximum {limit}).',
                                    shown=f'{len(displayed):,}', total=f'{total:,}', limit=f'{self._point_limit.value():,}'))
        self.console.set_frame(frame)
        self.filters.set_frame(frame)
        self._refill_axis_pickers(frame)

    def _classify_from_the_table(self, frame, displayed) -> None:
        """Give the computed table and the drawn sample their table's kinds.

        The computed table is a copy of the loaded one plus the formula
        columns, and the sample is a fresh copy on every push; classified
        afresh, each counted every column again on the GUI thread. The
        loaded table's kinds (classified once, on the worker that loaded or
        projected it) are reused, and only formula columns are counted.

        :param frame: the computed table being pushed.
        :param displayed: the random sample of it that is drawn.
        """
        from ..widgets.data_filter_panel import (_classify_columns_uncached,
                                                 _remember_column_kinds,
                                                 classify_columns)

        base = self.formulas.frame()
        if base is not None and base is not frame and \
                len(base) == len(frame):
            made = {f.name for f in self.formulas.formulas().formulas}
            kinds = {name: kind for name, kind in classify_columns(base).items()
                     if name in frame.columns and name not in made}
            fresh = [name for name in frame.columns if name not in kinds]
            if fresh:
                kinds.update(_classify_columns_uncached(frame[fresh]))
            _remember_column_kinds(frame, kinds)
        _remember_column_kinds(displayed, classify_columns(frame))

    def _point_limit_changed(self, value):
        """Store the selected sampling limit and redraw the current frame.

        :param value: maximum number of points to display.
        """
        self._settings = self._settings.replaced(max_points=int(value))
        self._push_frame()

    def _displayed_population(self):
        """Return canvas rows surviving axis, cutoff and logarithmic-domain filters."""
        request = self._displayed_request()
        if request is None:
            return None
        frame, axes, key = request
        cached = self._cached_displayed(frame, key)
        if cached is not None:
            return cached
        displayed = self._narrowed(frame, axes, *self._narrowing_state(axes))
        self._displayed_cache = (frame, key, displayed)
        return displayed

    def _displayed_request(self):
        """The canvas population, its drawn axes and their cache key.

        :returns: ``(frame, axes, key)``, or None when nothing is drawn.
        """
        frame = self.gates.canvas.population()
        if frame is None:
            return None
        axes = [('x', self._x.currentText()), ('y', self._y.currentText())]
        if self.gates.canvas._mode in ('3D', 'xD'):
            axes.append(('z', self._z.currentText()))
        key = (tuple(axes),
               tuple((column, repr(self._cutoffs.get(column)))
                     for _axis, column in axes if column),
               tuple(self._settings.scale_for(axis) for axis in ('x', 'y')))
        return frame, axes, key

    def _cached_displayed(self, frame, key):
        """The narrowed rows already computed for ``frame`` and ``key``, or None.

        :param frame: the canvas population.
        :param key: what :meth:`_displayed_request` returned for it.
        """
        cached = getattr(self, "_displayed_cache", None)
        if cached is not None and cached[0] is frame and cached[1] == key:
            return cached[2]
        return None

    def _narrowing_state(self, axes):
        """The cutoffs and scales that narrow ``axes``, read on the GUI thread.

        :param axes: ``(axis, column)`` pairs for the drawn axes.
        :returns: ``(cutoffs by column, scale by axis)``.
        """
        cutoffs = {column: self._cutoffs.get(column) for _axis, column in axes if column}
        scales = {axis: self._settings.scale_for(axis) for axis in ('x', 'y')}
        return cutoffs, scales

    @staticmethod
    def _narrowed(frame, axes, cutoffs, scales):
        """``frame`` narrowed by ``cutoffs`` and log ``scales``; touches no widget.

        :param frame: the canvas population.
        :param axes: ``(axis, column)`` pairs for the drawn axes.
        :param cutoffs: the cutoff of each drawn column.
        :param scales: the scale of the x and y axes.
        """
        for axis, column in axes:
            if not column or column not in frame:
                continue
            values = pd.to_numeric(frame[column], errors='coerce')
            visible = np.isfinite(values)
            cutoff = cutoffs[column]
            if cutoff.low is not None:
                visible &= values >= cutoff.low
            if cutoff.high is not None:
                visible &= values <= cutoff.high
            if axis in ('x', 'y') and scales.get(axis) == 'log':
                visible &= values > 0
            frame = frame.loc[visible]
        return frame

    def _update_displayed_count(self):
        """Show the visible row count, source total and current point limit.

        Narrowed once per population, cutoffs and scales: a render with the
        same state reuses the cached rows, and a new state is narrowed on a
        worker so a redraw of a large table does not hold the window.
        """
        request = self._displayed_request()
        if request is None:
            self._show_displayed_count(None)
            return
        frame, axes, key = request
        cached = self._cached_displayed(frame, key)
        if cached is not None:
            self._show_displayed_count(cached)
            return
        from ..job_runner import JobRunner

        runner = getattr(self, "_count_runner", None)
        if runner is None:
            runner = JobRunner(self, threaded=self._threaded,
                               app_key="gate displayed count",
                               user_visible=False)
            self._count_runner = runner
        runner.cancel()
        runner.submit(partial(self._narrowed, frame, axes, *self._narrowing_state(axes)),
                      partial(self._displayed_count_done, frame, key))

    def _displayed_count_done(self, frame, key, displayed):
        """Cache and show a worker's narrowed rows if they are still current.

        :param frame: the canvas population they were narrowed from.
        :param key: the axes, cutoffs and scales they were narrowed for.
        :param displayed: the narrowed rows.
        """
        request = self._displayed_request()
        if request is None or request[0] is not frame or request[2] != key:
            return
        self._displayed_cache = (frame, key, displayed)
        self._show_displayed_count(displayed)

    def _show_displayed_count(self, frame):
        """Write the point-count line for the narrowed rows ``frame``.

        :param frame: the narrowed rows, or None when nothing is drawn.
        """
        total = len(self._frame) if self._frame is not None else 0
        self._point_count.setText(tr('Displayed {shown} of {total} points (maximum {limit}).',
                                    shown=f'{len(frame) if frame is not None else 0:,}',
                                    total=f'{total:,}', limit=f'{self._point_limit.value():,}'))

    def _annotate_selection(self):
        """Annotate the active gate's displayed rows using original-table identities."""
        from ...condition_annotations import apply_conditions
        from ..widgets.condition_annotation_dialog import _annotate_selection

        frame = self._displayed_population()
        name = self.gates.tree.active_gate()
        if frame is None or not name or self._annotation_base_frame is None:
            self._source.setText(tr('Select a gate in the hierarchy first.'))
            return
        try:
            selected = frame.loc[self.gates.gates.mask(frame, name)]
            positions = selected.index.to_numpy(dtype=int)
            definition = _annotate_selection(self, self._annotation_base_frame, self._condition_source,
                                             self._condition_definition, positions)
            if definition is not None:
                result = apply_conditions(self._annotation_base_frame, definition, self._condition_source)
                self._condition_definition = copy.deepcopy(definition)
                self._condition_definitions[json.dumps(self._condition_source, sort_keys=True)] = copy.deepcopy(definition)
                self._frame = result
                self._queue_png_list_save(result, definition, self._condition_source,
                                          self._png_list_routes())
                self.formulas.set_frame(result)
                self._push_frame()
        except (ValueError, GateError) as exc:
            self._source.setText(str(exc))

    def _png_list_routes(self):
        """Database path per ``source_database`` label while several are loaded, else None."""
        if len(self._paths) < 2:
            return None
        return dict(zip(self.database_labels(), self._paths))

    def _nothing_to_save_hint(self):
        """The disabled Save annotations tooltip before anything is annotated."""
        return tr("Nothing to save yet. Annotate rows first: select a gate in the hierarchy, "
                  "right-click the plot and choose Annotate…")

    def _save_selected_annotation(self):
        """Offer a new database table for the annotated frame and its rule provenance."""
        from PySide6.QtWidgets import QInputDialog
        from ...condition_annotations import save_annotated_table

        if not self._condition_definition or not self._condition_source.get('path'):
            return
        path = self._condition_source['path']
        if path.lower().endswith(('.csv', '.tsv', '.txt')):
            return
        name, accepted = QInputDialog.getText(self, tr('Save annotated table'),
            tr('New table name (existing tables are preserved)'), text=(self._table or 'table') + '_annotated')
        if accepted and name.strip():
            frame, definition, source = self._frame, copy.deepcopy(self._condition_definition), copy.deepcopy(self._condition_source)
            merge = copy.deepcopy(self._merge_definition)
            self._jobs.submit(lambda: save_annotated_table(path, name.strip(), frame, definition, source,
                                                         merge_definition=merge),
                              partial(self._on_annotated_table_saved, path,
                                      json.dumps(source, sort_keys=True)))

    def _on_annotated_table_saved(self, path, key, saved):
        """Open the saved table; its rows now keep the annotation columns.

        :param path: the database the table was saved in.
        :param key: the source the annotations were made on.
        :param saved: the new table's name.
        """
        from ...condition_annotations import _keyable

        if key in self._unsaved and not _keyable(self._unsaved[key][0].columns):
            self._forget_unsaved(key)
        self.load_path(path, table=saved)

    def _export_selected_annotation(self):
        """Export the annotated frame through the graph table exporter."""
        path, _ = QFileDialog.getSaveFileName(self, tr('Export table'), 'annotated-table.csv', tr('Tables (*.csv)'))
        if path and self._frame is not None:
            from .graph_builder import GraphBuilderScreen
            try:
                GraphBuilderScreen.export_table(self, path)
            except (OSError, ValueError) as exc:
                self._source.setText(str(exc))

    def _refill_axis_pickers(self, frame: pd.DataFrame) -> None:
        """Repopulate X, Y and Z from a frame's plottable columns.

        A pick that still exists in the new frame is kept -- adding a table to
        the working set must not throw away the axes already chosen. Y and Z
        offer a blank entry: an empty Y is the one-parameter histogram a
        threshold gate is drawn on.

        :param frame: the frame whose columns the pickers should offer.
        """
        columns = list(plottable_columns(frame))
        current_z = self._z.currentText()
        self._z.blockSignals(True)
        self._z.clear()
        self._z.addItems([""] + columns)
        if current_z in columns:
            self._z.setCurrentText(current_z)
        self._z.blockSignals(False)
        for box, allow_blank in ((self._x, False), (self._y, True)):
            previous = box.currentText()
            box.blockSignals(True)
            box.clear()
            if allow_blank:
                box.addItem("")
            box.addItems(columns)
            if previous in columns:
                box.setCurrentText(previous)
            box.blockSignals(False)
        self._on_axes_changed()

    def _on_formulas_changed(self) -> None:
        """Recompute derived columns and push the frame back to the plot."""
        self._push_frame()

    def _on_axes_changed(self, *_args) -> None:
        """Send the current X and Y to the gate panel.

        :param _args: whatever the emitting signal passes; ignored, since both
            boxes are re-read either way.
        """
        self.gates.set_spec(GraphSpec(x=self._x.currentText() or None,
                                      y=self._y.currentText() or None,
                                      point_budget=max(1, len(self._display_positions))))

    def _on_axes_requested(self, x_column: str, y_column: str) -> None:
        """Show the measurements a newly selected gate was drawn on.

        Sets the pickers rather than the plot directly, so the change goes
        through the same path a user choosing the axes by hand would take --
        one route to the plot means one behaviour, and the pickers do not end
        up disagreeing with what is drawn.

        A column the current table does not have is ignored: a gate loaded
        from a saved strategy can name a measurement this project never
        produced, and silently blanking the axis would be worse than leaving
        it where it was.
        """
        for box, column in ((self._x, x_column), (self._y, y_column)):
            if not column:
                continue
            index = box.findText(column)
            if index >= 0 and box.currentIndex() != index:
                box.setCurrentIndex(index)

    def _on_gates_changed(self) -> None:
        """Record first-seen live gate edits and replace the displayed gate count.

        The panel emits this after committed threshold/tree/drawing edits, not
        for pointer motion. Checking immediately preserves edit timing relative
        to unblinding. Repeated identical signals reuse their displayed notes;
        unsaved strategies claim no lock coverage. Only the canonical saved
        strategy is compared, without rereading its remote source file.
        """
        base = self._source.text().split(" · gates")[0]
        if self._gate_file_note_suffix and base.endswith(self._gate_file_note_suffix):
            base = base[:-len(self._gate_file_note_suffix)]
        base = base.split("; Analysis lock ")[0]
        text = base + f" · gates: {len(self.gates.gates)}"
        strategy = self._gate_strategy_path
        if not strategy:
            self._source.setText(text)
            return
        state = (strategy, json.dumps(self.gates.gates.to_dict(), sort_keys=True))
        if state != self._gate_edit_last_state:
            try:
                verdicts = _gate_export_lock_verdicts(
                    strategy, self.gates.gates, scope="live_gating_strategy", resolved=True)
                self._gate_edit_lock_notes = [verdict["summary"] for verdict in verdicts]
                self._gate_edit_last_state = state
            except Exception as exc:
                LOG.warning("could not check live gate edit against analysis locks", exc_info=True)
                self._gate_edit_lock_notes = [tr("Gate lock check failed: {error}", error=str(exc))]
        self._source.setText("; ".join([text, *self._gate_edit_lock_notes]))

    def choose_table(self) -> None:
        """Ask which table in the project to gate."""
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Open one or more measurement tables", "",
            _measurement_filter("*.csv", "*.tsv"))
        if len(paths) == 1:
            self.load_path(paths[0])
        elif paths:
            self.load_paths(paths)

    def load_paths(self, paths, table: Optional[str] = None) -> None:
        """Load several measurement databases as one frame.

        Every decision that can go quietly wrong -- plate-id collisions,
        mismatched column sets, provenance -- is delegated to
        :mod:`spacr.multi_database`, so this screen and Image UMAP cannot
        disagree about them.

        A collision is REPORTED, not resolved. Two databases that each hold a
        plate called ``plate1`` are two experiments, and pooling them would
        compute every per-well number over both at once with nothing on screen
        to say so. The user is told which plate ids clash, because they are
        the only one who can say whether they are the same plate.

        :param paths: the SQLite measurement databases to merge, as paths; each
            is converted to ``str``, and an empty list does nothing.
        :param table: the table to read from every database; ``None`` uses the
            first table of the first database.
        """
        from ...multi_database import SOURCE_COLUMN, MergeRefused, describe_merge, read_merged

        paths = [str(p) for p in paths]
        if not paths:
            return
        self._path = paths[0]
        names: List[str] = []
        chosen = table
        try:
            names = table_names(paths[0])
        except Exception as exc:
            self._source.setText(f"could not read {paths[0]}: {exc}")
            return
        if chosen is None:
            chosen = names[0] if names else None
        if not chosen:
            self._source.setText("no table to merge in the chosen files")
            return

        plan = None
        try:
            plan = describe_merge(paths, chosen)
            frame = read_merged(paths, chosen, plan=plan)
        except MergeRefused as exc:
            self._source.setText(str(exc))
            LOG.info("merge refused for %s: %s", paths, exc)
            self._record_merge(plan, "refused", str(exc),
                               paths=paths, table=chosen)
            return
        except Exception as exc:
            self._source.setText(f"could not merge {len(paths)} files: {exc}")
            LOG.info("merge failed for %s", paths, exc_info=True)
            return

        self._merge_plan = plan
        self._paths = paths
        self._table_picker.blockSignals(True)
        self._table_picker.clear()
        self._table_picker.addItems(names)
        self._table_picker.setVisible(bool(names))
        if chosen in names:
            self._table_picker.setCurrentText(chosen)
        self._table_picker.blockSignals(False)
        self._table = chosen
        self._tables = [chosen]
        self._rebuild_chips()
        self._rebuild_database_chips()
        _attach_png_list_annotation(frame, paths[0], chosen)
        self.set_frame(
            frame,
            label=(f"{len(plan.sources)} databases · {chosen} · "
                   f"{len(frame):,} rows × {len(frame.columns)} columns · "
                   f"colour by {SOURCE_COLUMN}"))
        if plan.partial_columns:
            LOG.info("merge kept only shared columns; %d were present in some "
                     "sources only: %s", len(plan.partial_columns),
                     sorted(plan.partial_columns))
        self._record_merge(plan, "merged",
                           f"merged {len(plan.sources)} databases into the "
                           f"Gate Editor")

    def _record_merge(self, plan, outcome: str, resolution: str, *,
                      paths=None, table: str = "") -> None:
        """Persist a merge decision and retain it for the current view.

        The record preserves collision resolutions that cannot be recovered
        from the merged table itself.
        """
        from ...multi_database import MergeDecision, decision_for, record_decision

        try:
            if plan is not None:
                decision = decision_for(plan, outcome=outcome,
                                        resolution=resolution)
            else:
                decision = MergeDecision(
                    table=table, sources=tuple(paths or ()), labels=(),
                    rows={}, columns="common", dropped_columns=(),
                    colliding_plates={}, outcome=outcome,
                    resolution=resolution,
                    when="")
            self._merge_decision = decision
            record_decision(decision)
        except Exception:
            LOG.info("could not record the merge decision", exc_info=True)

    def load_path(self, path: str, table: Optional[str] = None) -> None:
        """Read a CSV or one table of a measurement database, off the GUI
        thread.

        :param path: a CSV, TSV or TXT file (by extension), read as one table;
            any other path is opened as a SQLite measurement database and its
            tables are listed in the picker. It becomes the only database in
            the working set.
        :param table: the database table to read, also selected in the picker
            when the database has it; ``None`` reads the picker's current
            table.
        """
        self._path = path
        if self._paths != [path]:
            self._paths = [path]
            self._rebuild_database_chips()
        names: List[str] = []
        if not str(path).lower().endswith((".csv", ".tsv", ".txt")):
            try:
                names = table_names(path)
            except Exception as exc:
                LOG.info("could not list tables in %s", path, exc_info=True)
                self._source.setText(
                    f"could not read {os.path.basename(path)}: {exc}")
                return
        self._table_picker.blockSignals(True)
        self._table_picker.clear()
        self._table_picker.addItems(names)
        self._table_picker.setVisible(bool(names))
        if table and table in names:
            self._table_picker.setCurrentText(table)
        self._table_picker.blockSignals(False)
        chosen = table or (self._table_picker.currentText() or None)
        self._jobs.cancel()
        self._source.setText(
            f"loading {os.path.basename(path)}"
            + (f" · {chosen}" if chosen else "") + "…")
        self._table = chosen
        from ...derived_tables import load_definitions
        derived = bool(names and chosen in load_definitions(path))
        if chosen and (chosen not in self._tables or derived):
            self._tables = [chosen]
            self._rebuild_chips()
        fraction = 1.0
        cap = None
        self._jobs.submit(
            lambda p=path, t=chosen, f=fraction, c=cap: (t, self._read(p, t, f, c)),
            self._on_frame_loaded)

    @staticmethod
    def _read(path: str, table: Optional[str], fraction: float,
              cap: Optional[int]):
        """Read the table, taking only ``fraction`` of a database table.

        A CSV is read whole: the sampling is done in SQL, and reading the
        whole file only to throw four rows in five away would cost more than
        it saves. The row cap still applies to both.
        """
        if (fraction == 1.0 and cap is None) or str(path).lower().endswith((".csv", ".tsv", ".txt")) or not table:
            return read_table(path, table, limit=cap)
        from ...derived_tables import load_definitions
        if table in load_definitions(path):
            frame = read_table(path, table)
            if cap and len(frame) > cap:
                return frame.iloc[::max(1, len(frame) // int(cap))].head(int(cap))
            if fraction < 1:
                return frame.iloc[::max(2, int(round(1.0 / fraction)))]
            return frame
        from ...filters import read_sampled
        return read_sampled(path, table, fraction=fraction, limit=cap)

    def _on_frame_loaded(self, payload) -> None:
        """Show a freshly loaded frame and label it with what it actually is.

        A merge of three databases is labelled by the count, not by one file
        name -- naming one file after a merge would be the screen saying
        something untrue about the numbers on it.

        :param payload: the worker's ``(table_name, frame)`` pair.
        """
        chosen, frame = payload
        from ...merge_tables import _duplicate_merge_enabled, _DuplicateObservations
        if isinstance(frame, _DuplicateObservations):
            from ..widgets.merge_tables_dialog import _confirm_duplicate_observations
            rules = getattr(frame, '_aggregation_rules', ())
            details = str(frame) + "\n\n" + "\n".join(
                f"{table}.{column}: {method}" for table, column, method, _methods, _fixed in rules)
            if not _confirm_duplicate_observations(self, details):
                return
            tables, paths = list(self._tables), list(self._paths)
            policy = self._merge_policy()
            path = self._path
            fraction, cap = 1.0, None
            labels = self.database_labels() if len(paths) > 1 else []

            def work():
                """Read the captured working set with duplicate merging enabled for this job only.

                :returns: the captured table label and the merged single- or multi-database frame.

                Restore the previous duplicate-merging context even when the read fails.
                """
                token = _duplicate_merge_enabled.set(True)
                try:
                    merged = (self._read_across_databases(paths, labels, tables, cap, policy)
                              if len(paths) > 1 else
                              self._read_working_set(path, tables, fraction, cap, policy))
                    return chosen, merged
                finally:
                    _duplicate_merge_enabled.reset(token)

            self._jobs.submit(work, self._on_frame_loaded)
            return
        path = self._path or ""
        suffix = f" · {chosen}" if chosen else ""
        head = (f"{len(self._paths)} databases" if len(self._paths) > 1
                else os.path.basename(path))
        self.set_frame(
            frame,
            label=f"{head}{suffix} · {len(frame):,} rows "
                  f"× {len(frame.columns)} columns")


    def _install_graph_context_menu(self) -> None:
        """Right-click the plot for the things you can do to it.

        Every action here already exists somewhere on the screen. This is
        discoverability, not capability -- right-clicking a plot is where
        people look for plot actions, and a feature nobody finds is a
        feature nobody has.

        Each item CALLS the existing method rather than reimplementing it,
        so the menu and the buttons cannot drift apart.
        """
        canvas = getattr(self.gates, "canvas", None)
        if canvas is None:
            return
        canvas.setContextMenuPolicy(Qt.CustomContextMenu)
        canvas.customContextMenuRequested.connect(self._show_graph_menu)
        canvas.rendered.connect(self._narrow_to_cutoffs)

    def graph_menu_items(self):
        """The plot menu as data: ``[(label, enabled, callback, why)]``.

        Separated from the QMenu so the CONTENTS can be tested without a
        display. An offscreen Qt cannot grab for a popup, so a test that
        builds a real menu hangs -- which is how this method came to exist.

        Every callback is an EXISTING method. The menu is a second route to
        the same code, never a second implementation.
        """
        canvas = getattr(self.gates, "canvas", None)
        if canvas is None:
            return []
        try:
            has_figure = bool(canvas.figure().get_axes())
        except Exception:
            has_figure = False
        draw_first = "" if has_figure else "Draw a graph first."
        items = [
            ("Save graph\u2026", has_figure, lambda: self.save_graph_in_background(),
             draw_first),
            ("Copy image to clipboard", has_figure,
             self._copy_graph_to_clipboard, draw_first),
            (None, True, None, ""),
            ("Reset view", hasattr(canvas, "reset_view"),
             getattr(canvas, "reset_view", None),
             "" if hasattr(canvas, "reset_view") else "Not available here."),
            ("Graph settings\u2026", True, self.open_settings, ""),
            (None, True, None, ""),
            ("Export gates to the database\u2026", True, self.export_gates, ""),
        ]
        items.extend(self._annotation_menu_items())
        return items

    def _annotation_menu_items(self):
        """Return annotation actions with availability derived from the loaded table."""
        return [
            (tr('Annotate…'), self._frame is not None, self._annotate_selection, ''),
            (tr('Annotate conditions'), self._frame is not None, self.annotate_from_gates, ''),
            (tr('Save annotated table'), bool(self._condition_definition and self._condition_source and
                self._condition_source.get('path') and not self._condition_source['path'].lower().endswith(('.csv', '.tsv', '.txt'))),
                self._save_selected_annotation, ''),
            (tr('Export table'), self._frame is not None, self._export_selected_annotation, ''),
            (tr('Open selection in Annotate'),
             self._frame is not None and self._has_merge_image_provenance(),
             self._open_selection_in_annotate, ''),
        ]

    def _open_selection_in_annotate(self) -> None:
        """Show the selected gate's objects as crops in Annotate.

        The objects are the selected gate's members in the full table, or,
        with no gate selected, the shared selection. They are routed through
        :meth:`~spacr.qt.linked_selection.LinkedView.open_objects`, so this
        screen never imports Annotate: in the main window the route switches
        to Annotate, building it on first use, and the database the table
        came from travels with the request so its crops show at once.
        """
        if not self._has_merge_image_provenance():
            self._source.setText("This merge has no verified image/object provenance.")
            return
        canvas = self.gates.canvas
        name = self.gates.tree.active_gate()
        frame = self.gates._frame
        if name and frame is not None:
            try:
                keys = frame.loc[self.gates.gates.mask(frame, name)]
            except GateError as exc:
                self._source.setText(str(exc))
                return
            reason = f"gate {name} in the Gate Editor"
        else:
            selection = canvas.link.selection
            if not selection.is_active or not len(selection):
                self._source.setText(tr('Select a gate in the hierarchy first.'))
                return
            keys = selection.keys
            reason = "selected in the Gate Editor"
        database = self._path if len(self._paths) <= 1 else None
        try:
            canvas.open_objects(keys, reason=reason,
                                context=object_database_context(database))
        except Exception as exc:
            LOG.info("could not open the gated objects", exc_info=True)
            self._source.setText(f"could not open those objects: {exc}")

    def _append_annotation_actions(self, menu):
        """Append the current annotation actions and enabled states to a menu.

        :param menu: menu receiving the actions and their callbacks.
        """
        menu.addSeparator()
        for label, enabled, callback, _why in self._annotation_menu_items():
            action = menu.addAction(label)
            action.setEnabled(enabled)
            action.triggered.connect(callback)

    def axis_column(self, axis: str) -> str:
        """The measurement drawn on ``"x"`` or ``"y"``, or ``""``.

        :param axis: ``"x"`` or ``"y"``; converted to ``str``, and any other
            value gives ``""``.
        """
        box = {"x": self._x, "y": self._y}.get(str(axis))
        return "" if box is None else box.currentText()

    def axis_under(self, point) -> Optional[str]:
        """Which axis a right-click at ``point`` landed on, or ``None``.

        ``point`` is in the canvas widget's own coordinates, which is what
        Qt hands a custom context menu. Getting from there to the figure
        means two conversions and both are easy to get wrong: the matplotlib
        canvas is a CHILD of the gate canvas rather than the same widget, and
        matplotlib's display coordinates count upward from the BOTTOM while
        Qt counts downward from the top.

        Returns ``None`` for a click inside the plotting rectangle, which is
        where the plot's own menu belongs.

        :param point: the click position as a ``QPoint`` in the gate canvas
            widget's own coordinates.
        """
        canvas = getattr(self.gates, "canvas", None)
        if canvas is None:
            return None
        try:
            figure = canvas.figure()
            axes = figure.get_axes()
            widget = figure.canvas
        except Exception:
            return None
        if not axes or widget is None:
            return None
        local = widget.mapFrom(canvas, point)
        ratio = float(getattr(widget, "device_pixel_ratio", 0)
                      or widget.devicePixelRatioF())
        box = axes[0].bbox
        return axis_at((local.x() * ratio,
                        figure.bbox.height - local.y() * ratio),
                       (box.x0, box.y0, box.x1, box.y1))

    def axis_menu_items(self, axis: str):
        """The axis menu as data, so its CONTENTS can be tested offscreen.

        Separated from the QMenu for the same reason
        :meth:`graph_menu_items` is: an offscreen Qt cannot grab for a popup,
        so a test that builds a real menu hangs.

        :param axis: ``"x"`` or ``"y"``; the menu is built for the measurement
            currently drawn on it.
        """
        column = self.axis_column(axis)
        return axis_menu_items(
            axis, column,
            scale=self._settings.scale_for(axis),
            cutoff=self._cutoffs.get(column),
            positive=self._axis_is_positive(column),
            on_scale=lambda value: self.set_axis_scale(axis, value),
            on_cutoffs=lambda: self.ask_axis_cutoffs(axis),
            on_clear=lambda: self.clear_axis_cutoffs(axis))

    def _axis_is_positive(self, column: str) -> bool:
        """Whether every finite value of ``column`` stays above zero.

        Asked of the canvas, which already answers it for the drawing code,
        so the menu cannot grey a scale the plot would have applied or offer
        one the plot would silently skip.
        """
        canvas = getattr(self.gates, "canvas", None)
        asked = getattr(canvas, "_column_is_positive", None)
        if not column or asked is None:
            return True
        try:
            return bool(asked(column))
        except Exception:
            return True

    def set_axis_scale(self, axis: str, scale: str) -> None:
        """Lay ``axis`` out on ``scale``, from the menu or from the window.

        The menu is a second ROUTE to the scale the settings window already
        holds, never a second copy of it: this writes the same field, so the
        two cannot come to disagree about how the plot is drawn.

        :param axis: ``"x"`` or ``"y"``; it names the ``<axis>_scale`` settings
            field, and a value with no such field does nothing.
        :param scale: a matplotlib axis scale, one of
            :data:`~spacr.qt.widgets.gate_settings.AXIS_SCALES` (``"linear"``,
            ``"log"``, ``"symlog"`` or ``"logit"``).
        """
        field = f"{axis}_scale"
        if not hasattr(self._settings, field):
            return
        self.apply_settings(self._settings.replaced(
            **{field: scale, f"log_{axis}": False}))
        self._show_settings_dialog_scale(axis, scale)

    def _show_settings_dialog_scale(self, axis: str, scale: str) -> None:
        """Keep an open settings window from showing a scale nothing uses.

        The window and the axis menu are two editors of one value. When the
        window has no way of being told, it is rebuilt from the settings that
        are now in force rather than left displaying the old choice -- a
        control that disagrees with the plot is worse than one that blinked.
        """
        dialog = self._settings_dialog
        if dialog is None:
            return
        told = getattr(dialog, "set_scale", None)
        if callable(told):
            told(axis, scale)
            return
        visible = dialog.isVisible()
        dialog.settings_changed.disconnect(self.apply_settings)
        dialog.close()
        dialog.deleteLater()
        self._settings_dialog = None
        if visible:
            self.open_settings()

    def ask_axis_cutoffs(self, axis: str) -> Optional[Tuple]:
        """Ask for the lowest and highest value ``axis`` should show.

        Returns the pair that was applied, or ``None`` when the request was
        cancelled or could not be read.

        :param axis: ``"x"`` or ``"y"``; an axis with no measurement chosen
            returns ``None`` without asking.
        """
        column = self.axis_column(axis)
        if not column:
            return None
        dialog = _AxisCutoffDialog(AXIS_NAMES.get(axis, axis), column,
                                   self._cutoffs.get(column), self)
        if not dialog.exec():
            return None
        try:
            low, high = dialog.values()
        except CutoffError as exc:
            self.console.write(f"Cutoffs not applied: {exc}")
            return None
        try:
            self.set_axis_cutoffs(axis, low, high)
        except CutoffError as exc:
            self.console.write(f"Cutoffs not applied: {exc}")
            return None
        return (low, high)

    def set_axis_cutoffs(self, axis: str, low, high) -> None:
        """Show only ``low`` to ``high`` of the measurement on ``axis``.

        Either end may be ``None``, meaning the data decides it.

        :param axis: ``"x"`` or ``"y"``; an axis with no measurement chosen
            does nothing.
        :param low: the lowest value to show, or ``None``.
        :param high: the highest value to show, or ``None``.
        :raises spacr.qt.widgets.gate_canvas.CutoffError: when the low end is
            not below the high one.
        """
        column = self.axis_column(axis)
        if not column:
            return
        cutoff = self._cutoffs.set(column, low, high)
        self.console.write(
            f"{column} shows {cutoff.describe()}." if cutoff.is_set
            else f"{column} follows the data again.")
        self._redraw_for_cutoffs()

    def clear_axis_cutoffs(self, axis: str) -> bool:
        """Let ``axis`` follow the data again. Returns whether it was cut.

        :param axis: ``"x"`` or ``"y"``; an axis with no measurement chosen, or
            with no cutoffs set, returns False.
        """
        column = self.axis_column(axis)
        if not column or not self._cutoffs.clear(column):
            return False
        self.console.write(f"{column} follows the data again.")
        self._redraw_for_cutoffs()
        return True

    def _redraw_for_cutoffs(self) -> None:
        """Redraw so the new cutoffs take effect."""
        canvas = getattr(self.gates, "canvas", None)
        render = getattr(canvas, "render_now", None)
        if callable(render):
            render()

    def _narrow_to_cutoffs(self, *_args) -> None:
        """Apply the cutoffs to every panel the canvas has just drawn."""
        canvas = getattr(self.gates, "canvas", None)
        if canvas is not None:
            try:
                canvas.figure().canvas._spacr_context_actions = self._append_annotation_actions
            except Exception:
                LOG.debug("annotation actions skipped for unavailable figure", exc_info=True)
            self._update_displayed_count()
        if canvas is None or not self._cutoffs:
            return
        columns = (self.axis_column("x"), self.axis_column("y"))
        try:
            panels = canvas.panel_axes().values()
        except Exception:
            return
        narrowed = False
        for ax in panels:
            narrowed = bool(apply_cutoffs(ax, columns, self._cutoffs)) or narrowed
        if narrowed:
            try:
                canvas.figure().canvas.draw_idle()
            except Exception:
                LOG.debug("cutoff repaint skipped", exc_info=True)

    def _show_axis_menu(self, axis: str, point) -> None:
        """Build and show the menu for one axis at ``point``."""
        from PySide6.QtWidgets import QMenu

        canvas = getattr(self.gates, "canvas", None)
        if canvas is None:
            return
        menu = QMenu(self)
        for item in self.axis_menu_items(axis):
            if item.label is None:
                menu.addSeparator()
                continue
            action = menu.addAction(item.label)
            action.setEnabled(bool(item.enabled))
            if item.checked is not None:
                action.setCheckable(True)
                action.setChecked(bool(item.checked))
            if item.why:
                action.setToolTip(item.why)
            if item.callback is not None and item.enabled:
                action.triggered.connect(
                    lambda _c=False, cb=item.callback: cb())
        menu.exec(canvas.mapToGlobal(point))

    def _show_graph_menu(self, point) -> None:
        """Build and show the plot menu at ``point``.

        A right-click on an AXIS asks a different question from one on the
        plot -- how that measurement is laid out and how much of it to show
        -- so it gets its own menu.
        """
        from PySide6.QtWidgets import QMenu

        canvas = getattr(self.gates, "canvas", None)
        if canvas is None:
            return
        axis = self.axis_under(point)
        if axis is not None:
            self._show_axis_menu(axis, point)
            return
        menu = QMenu(self)
        for label, enabled, callback, why in self.graph_menu_items():
            if label is None:
                menu.addSeparator()
                continue
            action = menu.addAction(label)
            action.setEnabled(bool(enabled))
            if why:
                action.setToolTip(why)
            if callback is not None and enabled:
                action.triggered.connect(lambda _c=False, cb=callback: cb())
        try:
            figure = canvas.figure()
        except Exception:
            figure = None
        if figure is not None:
            from ..widgets.figure_settings import _add_figure_tools
            menu.addSeparator()
            _add_figure_tools(menu, figure, self,
                              lambda **_k: canvas.draw_idle())
        menu.exec(canvas.mapToGlobal(point))

    def _copy_graph_to_clipboard(self) -> None:
        """Put the rendered plot on the clipboard."""
        canvas = getattr(self.gates, "canvas", None)
        if canvas is None:
            return
        try:
            from PySide6.QtWidgets import QApplication
            pixmap = canvas.grab()
            if not pixmap.isNull():
                QApplication.clipboard().setPixmap(pixmap)
                self.console.write("Graph copied to the clipboard.")
        except Exception as exc:
            LOG.debug("clipboard copy failed: %s", exc, exc_info=True)
            self.console.write(f"Could not copy the graph: {exc}")

    def open_settings(self) -> None:
        """Show the settings window.

        Not modal, and not re-created: the gate view stays usable while the
        window is open, so the effect of a change can be seen without closing
        it. The same dialog is raised again so its tab and scroll position
        are kept between openings.
        """
        if self._settings_dialog is None:
            self._settings_dialog = GateSettingsDialog(
                self._settings, self, columns=tuple(self._x.itemText(i)
                                                    for i in range(self._x.count())))
            self._settings_dialog.settings_changed.connect(self.apply_settings)
            self._settings_dialog.aggregation_rules_requested.connect(
                self.show_aggregation_rules)
            from ..dialogs import detach_from_window_manager
            detach_from_window_manager(self._settings_dialog)
        self._settings_dialog.show()
        self._settings_dialog.raise_()

    def _set_z_visible(self, visible: bool) -> None:
        """Show or hide the Z picker and its label.

        Hidden rather than removed in 2D, so the third measurement is remembered
        across a switch to 2D and back.

        :param visible: whether the Z row should be shown.
        """
        self._z_label.setVisible(visible)
        self._z.setVisible(visible)

    def _on_z_changed(self, column: str) -> None:
        """Record the chosen Z measurement, and re-draw if the canvas is in 3D.

        :param column: the newly chosen column, or ``""`` for none.
        """
        self._settings = self._settings.replaced(z_axis=column or "")
        if self._settings.gate_mode == "3D":
            self.gates.canvas.set_mode(self._settings.gate_mode,
                                       z_column=column or "")

    def _on_mode_requested(self, mode: str) -> None:
        """2D or 3D, from the buttons beside Cluster.

        HOW MANY AXES ARE DRAWN, and nothing else. Whether those axes are
        components is `_on_projection_requested`, because the two are
        orthogonal: PC1 vs PC2 in 2D and PC1/PC2/PC3 in 3D are both things
        people want, and one exclusive button group could express neither.

        Routed through `apply_settings` rather than set directly, so the mode
        button and the settings dialog cannot end up disagreeing about which
        mode the editor is in.
        """
        self.apply_settings(self._settings.replaced(gate_mode=mode))
        self._set_z_visible(mode == "3D")
        self.gates.set_spin_controls_visible(mode == "3D")
        self.gates.canvas.set_mode(mode, z_column=self._z.currentText())
        if self._settings_dialog is not None:
            self._settings_dialog.set_mode(mode)

    def _on_projection_toggled(self, on: bool) -> None:
        """The xD button was pressed: project on a worker thread.

        :param on: whether the projection is switched on.
        """
        self._on_projection_requested(on, background=True)

    def _on_projection_requested(self, on: bool, *,
                                 background: bool = False) -> None:
        """Gate on components, or on the measurements themselves.

        Switching it ON projects now. Switching it OFF does NOT undo the
        projection: the components are ordinary columns by then, gates may
        already be drawn on them, and silently dropping the columns those
        gates name would break them. The user chooses different axes, which
        is the same gesture as any other axis change.

        :param on: whether the projection is switched on.
        :param background: project on a worker thread.
        """
        self.apply_settings(self._settings.replaced(xd_projection=bool(on)))
        if on:
            error = (self.reduce_to_components(background=True) if background
                     else self.reduce_to_components())
            if error:
                self.gates.set_projection_active(False)
                self.apply_settings(
                    self._settings.replaced(xd_projection=False))

    def _on_search_settings(self, changed: dict) -> None:
        """Fold a search-panel edit into the screen's settings.

        Through `apply_settings` like every other route, so the panel, the
        Cluster dialog and the settings dialog cannot end up holding three
        different opinions about the same number. An edit that touches only
        the clustering numbers is handed to all three without redrawing:
        nothing on the graph reads them, and each step of a spin box redrew
        the graph and re-sent the table twice over.
        """
        settings = self._settings.replaced(**changed)
        if changed and all(str(name).startswith("cluster_")
                           for name in changed):
            self._settings = settings
            if self._settings_dialog is not None:
                self._settings_dialog._settings = settings
            self.gates._take_cluster_settings(settings)
            return
        self.apply_settings(settings)

    def apply_settings(self, settings: GateEditorSettings) -> None:
        """Apply drawing settings without re-reading the backing table.

        Sample fraction and point limit change only the displayed random subset.
        Increasing its limit retains existing points and adds remaining rows.

        :param settings: the complete new
            :class:`~spacr.qt.widgets.gate_settings.GateEditorSettings`; it
            replaces the current settings and is passed to the gate canvas and
            the search panel.
        """
        canvas = self.gates.canvas
        canvas._hold_renders()
        try:
            self._apply_settings_held(settings)
        finally:
            canvas._release_renders()

    def _apply_settings_held(self, settings: GateEditorSettings) -> None:
        """:meth:`apply_settings` while the canvas holds its renders.

        :param settings: the complete new settings.
        """
        self._settings = settings
        if self._settings_dialog is not None:
            self._settings_dialog._settings = settings
            for control, value, setter in ((self._settings_dialog._anchor_density, settings.anchor_density, 'setValue'), (self._settings_dialog._show_anchors, settings.show_anchors, 'setChecked')):
                blocked = control.blockSignals(True)
                try:
                    getattr(control, setter)(value)
                finally:
                    control.blockSignals(blocked)
        self.gates.apply_settings(settings)
        self.search.apply_settings(settings)
        blocked = self._point_limit.blockSignals(True)
        self._point_limit.setValue(max(1, settings.max_points or self._point_limit.maximum()))
        self._point_limit.blockSignals(blocked)
        self._push_frame()

    def reduce_to_components(self, *, background: bool = False) -> Optional[str]:
        """Project every measurement onto components, and gate on those.

        This is what xD MEANS here. More measurements than can be drawn is not
        a drawing problem to be solved with another axis -- past three there
        is no fourth to add -- so the measurements are projected and the
        projection is gated.

        The components come back as ORDINARY COLUMNS, so every existing tool
        works on them unchanged: the same rectangle, oval, polygon, wand and
        cluster, saved and exported the same way. A gate on PC1 vs PC2 is the
        same kind of object as a gate on area vs intensity.

        :param background: fit the projection on a worker thread and show it
            when it is done; the answer of an older request, or one for a
            table that was replaced meanwhile, is dropped. An error then
            arrives later, through the source line, and ``None`` is returned.
        :returns: an error to show, or None on success.
        """
        request = self._projection_request()
        if isinstance(request, str):
            return request
        if background:
            self._start_projection_job(request)
            return None
        return self._finish_projection(
            request, self._projection_outcome(request))

    def _projection_request(self):
        """Read what a projection needs from the screen, on the GUI thread.

        :returns: an error string, or the dictionary
            :meth:`_projection_outcome` takes.
        """
        frame = self._frame
        if frame is None or frame.empty:
            return "Load a table first."
        settings = self._settings
        return {
            "frame": frame,
            "groups": getattr(settings, "reduction_groups", None) or {},
            "explicit": getattr(settings, "reduction_columns", ()) or (),
            "method": getattr(settings, "reduction", "pca"),
            "components": int(getattr(settings, "components", 3)),
            "n_neighbors": int(getattr(settings, "xd_n_neighbors", 15)),
            "min_dist": float(getattr(settings, "xd_min_dist", 0.1)),
            "perplexity": float(getattr(settings, "xd_perplexity", 30.0)),
        }

    @classmethod
    def _projection_outcome(cls, request):
        """Choose the columns, project and join; touches no widget.

        :param request: what :meth:`_projection_request` returned.
        :returns: ``("error", message)`` or
            ``("ok", components, warning, combined)``.
        """
        from ...column_groups import resolve
        from ...merge_tables import ReductionError, reduce_dimensions

        frame = request["frame"]
        groups, explicit = request["groups"], request["explicit"]
        numeric = [c for c in plottable_columns(frame)
                   if not str(c).startswith(("PC", "UMAP", "tSNE"))]
        columns = resolve(numeric, groups, explicit=explicit) \
            if (groups or explicit) else numeric
        if len(columns) < 2:
            return ("error", "The xD tab selects fewer than two "
                    "measurements; a projection needs two.")
        try:
            components = reduce_dimensions(
                frame, columns,
                method=request["method"], components=request["components"],
                n_neighbors=request["n_neighbors"],
                min_dist=request["min_dist"],
                perplexity=request["perplexity"])
        except ReductionError as exc:
            LOG.info("could not reduce: %s", exc)
            return ("error", str(exc))
        warning = cls._projection_warning(frame, components, columns, groups,
                                          explicit)
        combined = frame.drop(columns=[c for c in components.columns
                                       if c in frame.columns]
                              ).join(components)
        cls._classify_the_projection(frame, components, combined)
        return ("ok", components, warning, combined)

    @staticmethod
    def _classify_the_projection(frame, components, combined) -> None:
        """Classify the projected table's columns where the projection runs.

        The measurement columns keep the kinds of the table they came from,
        so only the components are counted; the GUI thread then finds the
        projected table already classified when it shows it.

        :param frame: the table that was projected.
        :param components: the component columns.
        :param combined: ``frame`` with ``components`` joined.
        """
        from ..widgets.data_filter_panel import (_classify_columns_uncached,
                                                 _remember_column_kinds,
                                                 classify_columns)

        kinds = classify_columns(frame)
        kinds.update(_classify_columns_uncached(components))
        _remember_column_kinds(combined, kinds)

    def _finish_projection(self, request, outcome) -> Optional[str]:
        """Put a projection on the screen, or say why there is none.

        :param request: what :meth:`_projection_request` returned.
        :param outcome: what :meth:`_projection_outcome` returned.
        :returns: an error to show, or None on success.
        """
        if outcome[0] == "error":
            self._source.setText(outcome[1])
            return outcome[1]
        _kind, components, warning, combined = outcome
        variance = components.attrs.get("explained_variance") or []
        label = self._variance_label(components, variance)
        canvas = self.gates.canvas
        canvas._hold_renders()
        try:
            self.set_frame(combined, label=label + warning)
            names = list(components.columns)
            if len(names) >= 2:
                self._x.setCurrentText(names[0])
                self._y.setCurrentText(names[1])
            if len(names) >= 3:
                self._z.setCurrentText(names[2])
        finally:
            canvas._release_renders()
        return None

    def _start_projection_job(self, request) -> None:
        """Fit on a worker and finish on the GUI thread, unless it went stale.

        :param request: what :meth:`_projection_request` returned.
        """
        from ..job_runner import JobRunner

        runner = getattr(self, "_projection_runner", None)
        if runner is None:
            runner = JobRunner(self, app_key="gate projection",
                               user_visible=False)
            self._projection_runner = runner
        runner.cancel()
        self._projection_generation = getattr(
            self, "_projection_generation", 0) + 1
        token = (self._projection_generation, id(self._frame))
        self.setCursor(Qt.BusyCursor)
        runner.submit(partial(self._projection_outcome, request),
                      partial(self._projection_job_done, token, request))

    def _projection_job_done(self, token, request, outcome) -> None:
        """Finish a worker's projection if the table is still the one asked.

        :param token: the generation and table it was started for.
        :param request: what :meth:`_projection_request` returned.
        :param outcome: what :meth:`_projection_outcome` returned.
        """
        self.unsetCursor()
        if token != (getattr(self, "_projection_generation", 0),
                     id(self._frame)):
            return
        error = self._finish_projection(request, outcome)
        if error:
            self.gates.set_projection_active(False)
            self.apply_settings(self._settings.replaced(xd_projection=False))

    @staticmethod
    def _projection_warning(frame, components, columns, groups, explicit) -> str:
        """What the projection is about, and whether it is an artefact.

        Two questions a picture cannot answer on its own, and neither is
        optional once a user is allowed to choose columns:

        WHICH GROUP DRIVES IT. A group can be ticked and carry almost
        nothing, and nobody notices, because a projection always produces a
        picture. Reported only when one group is doing nearly all the work
        or nearly none -- a balanced split is the expected case and saying
        so every time would train the user to ignore the line.

        WHETHER IT SPLIT ON MISSINGNESS. `reduce_dimensions` fills gaps with
        the column median rather than dropping the row, which is right --
        dropping loses every measurement the object DID have -- but it puts
        every uninfected cell on the same point of every pathogen column.
        The projection can then separate infected from uninfected on the
        FACT of measurement, which is real, reproducible, and not a
        phenotype. That is a split someone would otherwise write up.

        Never raises: a diagnostic that takes the projection down with it
        has cost more than it explained.
        """
        from ...column_groups import columns_in
        from ...merge_tables import group_variance_share, missingness_leak

        notes = []
        try:
            if groups or explicit:
                named = {f"{kind}:{name}": columns_in(columns, kind, name)
                         for kind, names in (groups or {}).items()
                         for name in names}
                if explicit:
                    named["picked by hand"] = list(explicit)
                share = group_variance_share(frame, named)
                if len(share) > 1 and not share.empty:
                    worst = share.iloc[-1]
                    if worst["share"] < 0.05 and worst["columns"]:
                        notes.append(
                            f"{share.index[-1]} carries "
                            f"{worst['share']:.0%} of the variance")
        except Exception:
            LOG.debug("variance share failed", exc_info=True)
        try:
            leak = missingness_leak(components, frame, columns)
            if not leak.empty and leak.iloc[0]["severity"] > 0.5:
                row = leak.iloc[0]
                notes.append(
                    f"the projection separates objects by whether "
                    f"{row['column']} was measured "
                    f"({row['missing_fraction']:.0%} missing) — that is not "
                    f"a phenotype")
        except Exception:
            LOG.debug("missingness leak failed", exc_info=True)
        return ("  ·  " + "; ".join(notes)) if notes else ""

    @staticmethod
    def _variance_label(components, variance) -> str:
        """Name each component with how much it explains.

        "PC1" alone says nothing about whether it is the data or the noise,
        and a projection read without that is the commonest way to see
        structure that is not there.
        """
        if not len(variance):
            return f"{len(components.columns)} component(s)"
        parts = [f"{name} {share:.0%}"
                 for name, share in zip(components.columns, variance)]
        return "projected onto " + ", ".join(parts)

    def show_aggregation_rules(self) -> None:
        """The per-column merge rules, for the columns actually loaded."""
        from PySide6.QtWidgets import QMessageBox

        from ..widgets.aggregation_rules import AggregationRulesDialog

        frame = self._frame
        if frame is None or frame.empty:
            QMessageBox.information(
                self, "No table",
                "Load a table first — the rules are per measurement, so there "
                "is nothing to show until there are measurements.")
            return
        dialog = AggregationRulesDialog(
            frame, self, overrides=self._settings.merge_overrides)
        dialog.rules_changed.connect(self._on_aggregation_rules_changed)
        dialog.show()
        self._rules_dialog = dialog

    def _on_aggregation_rules_changed(self, overrides: dict) -> None:
        """Take new rules and re-merge, but only when several tables are up.

        A single table is never aggregated, so re-reading it would be a
        visible pause in exchange for an identical result.
        """
        self._settings = self._settings.replaced(merge_overrides=overrides)
        if len(self._tables) > 1:
            self._reload_working_set()

    def settings(self) -> GateEditorSettings:
        """The screen's settings, in the shape a settings file wants.

        :returns: the settings dict.
        """
        return self._settings


    def save_graph(self, path: str = "", *, background: bool = False) -> str:
        """Write the current graph to a PNG or PDF.

        The format comes from the figure-format PREFERENCE rather than from
        a setting of this screen's own; the design is explicit that a
        second place to answer "am I making PDFs" is one too many. The file
        dialog still lets a single save differ, because "save as" is when a
        user thinks about format.

        Rendering goes through `render_figure_to_png`, the same helper the
        figure queue uses, rather than `savefig`: it applies the figure
        colour, line and text-size preferences, caps the display raster,
        and in PDF mode writes a genuine vector page beside the PNG with
        its fonts embedded as TrueType. Calling matplotlib directly would
        give none of that.

        THE FILE GETS THE PRINT STYLE. Decision 2026-09-25:
        "saved graphs (PDF/PNG) get a WHITE PRINT STYLE (white background,
        dark text/axes/lines) whatever the screen theme". The render passes
        ``for_print=True``, which styles a detached copy white with dark ink,
        so the graph on screen keeps the theme's colours. The extension the
        user picked decides whether the PDF is written, so choosing PDF in
        the dialog under a PNG preference still gives a PDF.

        :param path: destination. Empty opens a file dialog.
        :param background: after the dialog, render on a worker thread and
            report on the console when done (see
            :meth:`save_graph_in_background`).
        :returns: the path written, or "" when cancelled or nothing is
            drawn.
        """
        canvas = getattr(self.gates, "canvas", None)
        figure = canvas.figure() if canvas is not None else None
        if figure is None or not figure.get_axes():
            self.console.write("No graph to save yet.")
            return ""

        from ..preferences import get_figure_format
        prefer_pdf = str(get_figure_format() or "png").lower() == "pdf"
        default_ext = ".pdf" if prefer_pdf else ".png"

        asked_here = not path
        if not path:
            if background:
                import threading

                threading.Thread(target=_warm_the_print_renderer,
                                 name="spacr-print-warm", daemon=True).start()
            filters = ("PDF (*.pdf);;PNG (*.png)" if prefer_pdf
                       else "PNG (*.png);;PDF (*.pdf)")
            path, _chosen = QFileDialog.getSaveFileName(
                self, "Save graph", f"gate_graph{default_ext}", filters)
            if not path:
                return ""

        target = Path(path)
        if not target.suffix:
            target = target.with_suffix(default_ext)

        png_path = target.with_suffix(".png")
        if asked_here and background and self._save_graph_in_background(
                figure, target, png_path):
            return str(target)
        from ..widgets.figure_queue import render_figure_to_png
        try:
            ok = render_figure_to_png(
                figure, str(png_path), for_print=True,
                write_pdf=target.suffix.lower() == ".pdf")
        except Exception as exc:
            LOG.info("saving the gate graph failed: %s", exc, exc_info=True)
            self.console.write(f"Could not save the graph: {exc}")
            return ""
        if not ok:
            self.console.write("Could not save the graph.")
            return ""

        written = target if target.exists() else png_path
        self.console.write(f"Saved the graph to {written}")
        return str(written)

    def save_graph_in_background(self, *_checked) -> str:
        """:meth:`save_graph` with the render on a worker thread.

        What the Save graph button and menu entry call: the print renderer's
        first import and its raster held the window for seconds. The file and
        the console line are the same ones :meth:`save_graph` produces.

        :returns: the path chosen, or "" when cancelled or nothing is drawn.
        """
        return self.save_graph(background=True)

    def _save_graph_in_background(self, figure, target: Path,
                                  png_path: Path) -> bool:
        """Render the saved graph on a worker thread, from a snapshot of the figure.

        The figure is pickled here, on the GUI thread, because a snapshot
        taken from a worker could meet a redraw half way. It is not
        unpickled here: the print-render process takes the bytes as they are
        (it unpickled a copy here and the worker pickled it again, 22-59 ms
        on the GUI thread per save), and only a save the process cannot take
        unpickles it, on the worker. The first-time import of the print
        renderer and the raster itself then run off the GUI thread.

        :param figure: the figure on screen.
        :param target: the file the user chose.
        :param png_path: the PNG written beside it.
        :returns: ``False`` when the figure cannot be copied, and the caller
            saves it here instead.
        """
        import pickle

        from ..job_runner import JobRunner

        try:
            snapshot = pickle.dumps(figure)
        except Exception:                                    # noqa: BLE001
            LOG.debug("the graph could not be pickled", exc_info=True)
            return False
        runner = getattr(self, "_graph_runner", None)
        if runner is None:
            runner = JobRunner(self, app_key="gate graph", user_visible=False)
            runner.job_failed.connect(self._graph_save_failed)
            self._graph_runner = runner
        self.setCursor(Qt.BusyCursor)
        runner.submit(partial(_render_the_graph, snapshot, str(png_path),
                              target.suffix.lower() == ".pdf"),
                      partial(self._graph_saved, target, png_path))
        return True

    def _graph_saved(self, target: Path, png_path: Path, ok) -> None:
        """Say what a background save wrote.

        :param target: the file the user chose.
        :param png_path: the PNG written beside it.
        :param ok: whether the render succeeded.
        """
        self.unsetCursor()
        if not ok:
            self.console.write("Could not save the graph.")
            return
        written = target if target.exists() else png_path
        self.console.write(f"Saved the graph to {written}")

    def _graph_save_failed(self, message: str) -> None:
        """Say why a background save failed.

        :param message: the worker's one-line error.
        """
        self.unsetCursor()
        self.console.write(f"Could not save the graph: {message}")

    def export_gates(self) -> None:
        """Write every gate to the database as a column of ``filters``."""
        from PySide6.QtWidgets import QMessageBox

        if not self._has_merge_image_provenance():
            self._source.setText("This merge has no verified image/object provenance; save the gating strategy for tabular reuse.")
            return
        gates = self.gates.gates
        if gates.is_empty:
            QMessageBox.information(self, "No gates",
                                    "Draw a gate before exporting.")
            return
        path = self._path or ""
        if not path or path.lower().endswith((".csv", ".tsv", ".txt")):
            QMessageBox.information(
                self, "Not a database",
                "Filters are written to the `filters` table of a measurement "
                "database. This table was loaded from a file, which has "
                "nowhere to put them.")
            return
        table = self._table
        if not table:
            QMessageBox.information(
                self, "No table",
                "Choose which table of the database the gates were drawn on.")
            return

        self._source.setText(f"exporting {len(gates)} gate(s)…")
        self._jobs.cancel()
        gate_snapshot = GateSet.from_dict(gates.to_dict())
        self._jobs.submit(
            lambda p=path, t=table, g=gate_snapshot,
                   strategy=self._gate_strategy_path:
                self._write_gates_checked(p, t, g, strategy),
            self._on_exported)

    @staticmethod
    def _write_gates(path: str, table: str, gates: GateSet):
        """Apply every gate to the FULL table and write the columns.

        Off the GUI thread, and reading only the columns each gate needs --
        a handful out of hundreds, which is what keeps this affordable on the
        table that made the module laggy in the first place.

        A gate that cannot be applied is reported by name rather than sinking
        the export: gates are drawn on computed columns too, and one gate on a
        formula the database does not have must not cost the user the other
        five.
        """
        from ...derived_tables import execute, load_definitions
        from ...filters import FilterError, export_gate, gate_mask_over_table
        definition = load_definitions(path).get(table)
        derived_frame = execute(path, definition)[0] if definition else None
        if definition and not derived_frame.attrs.get("image_provenance"):
            return [], [(g.name, "No verified image/object provenance") for g in gates.gates]
        written, failed = [], []
        for gate in gates.gates:
            try:
                if derived_frame is not None:
                    frame = derived_frame
                    mask = gates.mask(frame, gate.name)
                else:
                    frame, mask = gate_mask_over_table(path, table, gates, gate.name)
                column, marked = export_gate(
                    path, frame, mask, gate.name, object_type=definition["base"] if definition else table)
                written.append((column, marked))
            except (FilterError, Exception) as exc:
                LOG.info("could not export gate %r", gate.name, exc_info=True)
                failed.append((gate.name, str(exc)))
        return written, failed

    @staticmethod
    def _write_gates_checked(path: str, table: str, gates: GateSet, strategy: str):
        """Check live gates and record provenance only for successful writes.

        :param path: Destination measurement database.
        :param table: Source table or saved derived-table name.
        :param gates: Snapshot of the live gates actually being exported.
        :param strategy: Saved strategy path used to identify applicable locks.
        :returns: Written columns, failures, and gate-specific lock verdicts.
        """
        verdicts = _gate_export_lock_verdicts(strategy, gates)
        written, failed = GateEditorScreen._write_gates(path, table, gates)
        if written:
            try:
                _record_gate_export_provenance(path, table, gates, strategy, written, verdicts)
            except Exception as exc:
                LOG.exception("gate columns written but export provenance could not be saved")
                failed.append(("export provenance", str(exc)))
        return written, failed, verdicts

    def annotate_from_gates(self) -> None:
        """Label every object from the gates currently shown.

        The SHOWN gates, not all of them: ticking a gate on and off is already
        how the user says which ones count, so asking again in a dialog would
        be asking a question they have already answered.
        """
        from PySide6.QtWidgets import QInputDialog, QMessageBox

        from ...filters import ANNOTATION_MODES, FilterError, annotate_from_gates

        if not self._has_merge_image_provenance():
            self._source.setText("This merge has no verified image/object provenance.")
            return
        names = list(self.gates.canvas.enabled_gates)
        if not names:
            QMessageBox.information(
                self, "No gates shown",
                "Tick the gates to annotate from. An annotation is built from "
                "the gates on screen.")
            return
        frame = self._frame
        if frame is None or frame.empty:
            QMessageBox.information(self, "No table", "Load a table first.")
            return

        mode, ok = QInputDialog.getItem(
            self, "Annotate from gates",
            f"Using {len(names)} gate(s): {', '.join(names)}",
            list(ANNOTATION_MODES), 0, False)
        if not ok:
            return
        column, ok = QInputDialog.getText(
            self, "Name the annotation",
            "The column this is written to in the filters table:")
        if not ok or not column.strip():
            return

        try:
            labels = annotate_from_gates(frame, self.gates.gates, names,
                                         mode=mode)
        except FilterError as exc:
            QMessageBox.warning(
                self, 'Could not annotate',
                tr(
                    "{error}\n\nReview the selected gates and their measurement "
                    "columns, correct the problem named above, then use Annotate from"
                    " gates again.",
                    error=str(exc)))
            return

        counts = labels.value_counts()
        summary = ", ".join(f"{value}: {count:,}"
                            for value, count in counts.head(6).items())
        path = self._path or ""
        if not path or path.lower().endswith((".csv", ".tsv", ".txt")):
            self._source.setText(f"{mode} annotation — {summary} "
                                 f"(not written: this table came from a file)")
            return

        annotation_column = column.strip()
        self._jobs.submit(
            lambda p=path, f=frame, labels_=labels, c=annotation_column,
                   t=(self._merge_definition["base"] if self._merge_definition else self._table or ""):
                self._write_annotation(p, f, labels_, c, t),
            lambda payload: self._source.setText(
                f"wrote {payload[0]} — {summary}"))

    @staticmethod
    def _write_annotation(path: str, frame, labels, column: str,
                          table: str = ""):
        """Write gate labels to an annotation column.

        Static so the job runner can call it off the GUI thread without holding
        a reference to the screen.

        :param path: database to write into.
        :param frame: the frame the labels line up with.
        :param labels: the per-row label values.
        :param column: annotation column to write.
        :param table: object type the rows belong to; ``""`` leaves it unset.
        :returns: whatever :func:`spacr.filters.export_annotation` returns.
        """
        from ...filters import export_annotation

        return export_annotation(path, frame, labels, column,
                                 object_type=table or None)

    def _on_exported(self, payload) -> None:
        """Report which gate columns were written and which were refused.

        :param payload: the worker's ``(written, failed)`` pair -- ``written`` as
            ``(column, n_marked)`` and ``failed`` as ``(name, reason)``.
        """
        written, failed = payload[:2]
        verdicts = payload[2] if len(payload) > 2 else []
        parts = [f"{column} ({marked:,} objects)" for column, marked in written]
        message = ("wrote " + ", ".join(parts)) if parts else "nothing written"
        if failed:
            message += " · could not export " + ", ".join(
                f"{name} ({why})" for name, why in failed)
        if written and verdicts:
            from ..i18n import tr
            message += " · " + "; ".join(tr("Gate export: {summary}", summary=verdict["summary"])
                                         for verdict in verdicts)
        self._source.setText(message)

    def _on_load_failed(self, message: str) -> None:
        """Log and show a failed table load.

        :param message: the failure text from the job runner.
        """
        path = self._path or ""
        LOG.info("could not read %s: %s", path, message)
        self._source.setText(
            f"could not read {os.path.basename(path)}: {message}")

    def _on_table_added(self, _index: int) -> None:
        """Picking a table ADDS it to the working set."""
        name = self._table_picker.currentText()
        from ...derived_tables import load_definitions
        if self._path and name in load_definitions(self._path):
            self._tables = [name]
            self.load_path(self._path, table=name)
            self._rebuild_chips()
            return
        if self._merge_definition and name:
            self._tables = [name]
            self.load_path(self._path, table=name)
            self._rebuild_chips()
            return
        if not name or name in self._tables:
            return
        self._tables.append(name)
        self._rebuild_chips()
        self._reload_working_set()

    def remove_table(self, name: str) -> None:
        """Drop a table from the working set.

        The last one cannot be dropped: a gate editor with no table is a
        screen with nothing on it, and the user's next move would be to load
        the same table again.

        :param name: the table name. A table not in the working set, or the
            last remaining table, does nothing.
        """
        if name not in self._tables or len(self._tables) == 1:
            return
        self._tables.remove(name)
        self._rebuild_chips()
        self._reload_working_set()

    def _rebuild_chips(self) -> None:
        """Rebuild the table chips from the working set.

        The trailing stretch is left in place, and the chips are only removable
        while more than one table is loaded -- removing the last one would leave
        the screen with nothing to plot.
        """
        from ..widgets.flow import _take_item

        while self._chips.count() > 1:
            widget, _nested = _take_item(self._chips, 0)
            if widget is not None:
                widget.deleteLater()
        for index, name in enumerate(self._tables):
            chip = TableChip(name, self, removable=len(self._tables) > 1)
            chip.removed.connect(self.remove_table)
            self._chips.insertWidget(index, chip)

    def database_labels(self) -> List[str]:
        """The name each loaded database carries in the provenance column.

        Asked of :mod:`spacr.multi_database` rather than derived here, so a
        chip and the ``source_database`` value it stands for cannot disagree
        -- a chip reading ``plate1`` beside a legend reading
        ``measurements (2)`` is provenance the user cannot follow.
        """
        from ...multi_database import source_labels

        if not self._paths:
            return []
        try:
            return list(source_labels(self._paths))
        except Exception:
            return [os.path.splitext(os.path.basename(p))[0]
                    for p in self._paths]

    def _rebuild_database_chips(self) -> None:
        """One removable chip per source database.

        Shown only when there is more than one: a single-database session is
        every session this screen has ever had, and a chip strip naming the
        file the header already names is noise.
        """
        from ..widgets.flow import _take_item

        while self._db_chips.count() > 2:
            widget, _nested = _take_item(self._db_chips, 1)
            if widget is not None:
                widget.deleteLater()
        show = len(self._paths) > 1
        self._db_chips_label.setVisible(show)
        if not show:
            return
        for index, (path, label) in enumerate(
                zip(self._paths, self.database_labels())):
            chip = TableChip(label, self, removable=True)
            chip.setToolTip(path)
            chip.removed.connect(self.remove_database)
            self._db_chips.insertWidget(index + 1, chip)

    def remove_database(self, name: str) -> None:
        """Drop one database from the working set and re-merge the rest.

        By its CHIP's label or by its path, because the chip shows the label
        and a caller usually holds the path.

        This is also the resolution the screen offers for a plate-id
        collision, and the reason it does not offer ``on_collision='qualify'``
        instead: qualifying rewrites ``plate1`` to ``runA-plate1``, which
        makes the keys unique by hiding which experiment a plate belongs to
        inside its own id, where nothing can block on it or colour by it.
        Dropping one of the two databases keeps every remaining number
        meaning what it says.

        :param name: the database's chip label or its path. An unknown name, or
            the last remaining database, does nothing.
        """
        labels = self.database_labels()
        target = None
        if name in self._paths:
            target = name
        else:
            for path, label in zip(self._paths, labels):
                if label == name:
                    target = path
                    break
        if target is None or len(self._paths) <= 1:
            return
        remaining = [path for path in self._paths if path != target]
        self._record_merge(self._merge_plan, "resolved",
                           f"removed {name} from the working set",
                           paths=self._paths, table=self._table or "")
        if len(remaining) == 1:
            self._paths = remaining
            self._rebuild_database_chips()
            self.load_path(remaining[0], self._table)
        else:
            self.load_paths(remaining, self._table)

    def _reload_working_set(self) -> None:
        """Re-read the working set: every chosen table, from every database.

        One table is read straight, because merging a table onto itself only
        renames its columns and would make every saved gate on a single-table
        session stop matching.

        Several DATABASES go through
        :func:`spacr.plate_measurements.merge_plate_databases`, which is the
        composition of the two things that already exist -- 41's per-table
        merge rules and 109's per-database stacking -- rather than a third
        set of rules that could disagree with either.
        """
        if not self._path or not self._tables:
            return
        self._jobs.cancel()
        self._source.setText(
            "merging " + ", ".join(self._tables) + "…"
            if len(self._tables) > 1 else f"loading {self._tables[0]}…")
        tables = list(self._tables)
        fraction = 1.0
        cap = None
        policy = self._merge_policy()
        if len(self._paths) > 1:
            paths = list(self._paths)
            labels = self.database_labels()
            self._jobs.submit(
                lambda p=paths, labels_=labels, t=tables, c=cap, m=policy:
                    (t[0], _read_merge_with_duplicate_notice(p[0], t, m,
                        lambda: self._read_across_databases(p, labels_, t, c, m))),
                self._on_frame_loaded)
            return
        self._jobs.submit(
            lambda p=self._path, t=tables, f=fraction, c=cap, m=policy:
                (t[0], _read_merge_with_duplicate_notice(p, t, m,
                    lambda: self._read_working_set(p, t, f, c, m))),
            self._on_frame_loaded)

    @staticmethod
    def _read_across_databases(paths: List[str], labels: List[str],
                               tables: List[str], cap: Optional[int], policy):
        """Every chosen table, from every chosen database, in one frame.

        Off the GUI thread. The frame keeps
        :data:`spacr.multi_database.SOURCE_COLUMN`, so the merged view can
        still be coloured by which database a point came from -- which is the
        single most valuable thing a multi-plate view can show.
        """
        from ...plate_measurements import merge_plate_databases

        merge = merge_plate_databases(
            dict(zip(labels, paths)), tables,
            anchor=tables[0], policy=policy)
        frame = merge.frame
        if cap and len(frame) > int(cap):
            step = max(1, len(frame) // int(cap))
            frame = frame.iloc[::step].head(int(cap)).reset_index(drop=True)
        return frame

    def _merge_policy(self):
        """Build the merge policy for the current working set.

        :returns: a ``MergePolicy`` whose primary table is the settings' choice,
            falling back to the first loaded table and then to ``"cell"``.
        """
        from ...merge_tables import MergePolicy

        primary = self._tables[0] if self._tables else "cell"
        return MergePolicy(
            primary=getattr(self._settings, "merge_primary", None) or primary,
            na=getattr(self._settings, "merge_na", "keep"),
            overrides=getattr(self._settings, "merge_overrides", None))

    @staticmethod
    def _read_working_set(path: str, tables: List[str], fraction: float,
                          cap: Optional[int], policy):
        """Read one table, or merge several, off the GUI thread."""
        from ...merge_tables import merge_tables

        if len(tables) == 1:
            return GateEditorScreen._read(path, tables[0], fraction, cap)
        merged = merge_tables(path, tables, policy=policy)
        if cap and len(merged) > cap:
            step = max(1, len(merged) // int(cap))
            merged = merged.iloc[::step].head(int(cap)).reset_index(drop=True)
        elif fraction < 1:
            step = max(2, int(round(1.0 / fraction)))
            merged = merged.iloc[::step].reset_index(drop=True)
        return merged

    def active_jobs(self) -> int:
        """How many background jobs this screen is running.

        :returns: the job count.
        """
        return self._jobs.active_jobs()

    def is_busy(self) -> bool:
        """Whether anything is still running.

        What the window asks before closing: a gate applied to a table that
        is still loading would be applied to half of it.

        :returns: True while work is outstanding.
        """
        return self._jobs.is_busy()


    def choose_save_filters(self) -> None:
        """Ask where to save the current filters."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Save the filter set", "filters.json",
            "Filter sets (*.json);;All files (*)")
        if path:
            self.save_filters(path)

    def save_filters(self, path: str) -> str:
        """Write the current filter set to ``path``.

        :param path: the file to write the current filter set to, as JSON; an
            existing file is overwritten.
        """
        self.filters.save(path)
        self._source.setText(f"filters saved to {os.path.basename(path)}")
        return path

    def choose_load_filters(self) -> None:
        """Ask which saved filters to load."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Load a filter set", "",
            "Filter sets (*.json);;All files (*)")
        if path:
            self.load_filters(path)

    def load_filters(self, path: str) -> List[str]:
        """Apply a saved filter set. Reports columns this table does not have.

        Saying so matters more here than it looks. A filter set saved against
        one plate and loaded against another is an ordinary thing to do, and
        a set that half-applies selects the wrong rows while looking like it
        worked.

        :param path: a JSON filter-set file written by :meth:`save_filters`. A
            file that cannot be read is reported on the source line and gives
            an empty list.
        """
        try:
            missing = self.filters.load(path)
        except Exception as exc:
            LOG.exception("could not load the filter set %s", path)
            self._source.setText(f"could not load that filter set: {exc}")
            return []
        name = os.path.basename(path)
        if missing:
            self._source.setText(
                f"{name} loaded; this table has no "
                f"{', '.join(sorted(missing))}")
        else:
            self._source.setText(f"filters loaded from {name}")
        return missing

    def choose_save_gates(self) -> None:
        """Ask where to save the current gates."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Save the gating strategy", "gates.json",
            "Gates (*.json);;All files (*)")
        if path:
            self.save_gates(path)

    def save_gates(self, path: str) -> str:
        """Write the gating strategy to ``path``.

        Edited volume vertices and surfaces are saved with the anchor density
        and visibility controls; display settings do not approximate membership.

        :param path: the file to write the gating strategy to, as JSON; an
            existing file is overwritten.
        """
        payload = self.gates.gates.to_dict()
        payload['editor_controls'] = {'anchor_density': self._settings.anchor_density, 'show_anchors': self._settings.show_anchors}
        if self._merge_definition:
            payload["merge_definition"] = self._merge_definition
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._gate_strategy_path = str(Path(path).resolve())
        text = f"gates saved to {os.path.basename(path)}"
        noted = _with_lock_notes(text, path)
        self._gate_file_note_suffix = noted[len(text):]
        self._source.setText(noted)
        return path

    def choose_load_gates(self) -> None:
        """Ask which saved gates to load."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Load a gating strategy", "",
            "Gates (*.json);;All files (*)")
        if path:
            self.load_gates(path)

    def load_gates(self, path: str) -> bool:
        """Read a gating strategy and apply it to the loaded table.

        A strategy naming a measurement this table does not carry loads anyway
        and reports the problem: the gates are still there to look at and fix,
        which is more use than refusing the file.

        Saved anchor density and visibility are restored without resampling
        any edited boundary. Older files keep the current editor controls.

        :param path: a JSON gate file written by :meth:`save_gates`. A file
            that cannot be read is reported on the source line and gives False.
        """
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            definition = payload.get("merge_definition")
            loaded_gates = GateSet.from_dict(payload)
            controls = payload.get('editor_controls', {})
            if not isinstance(controls, dict) or set(controls) - {'anchor_density', 'show_anchors'}:
                raise GateError(tr("Saved anchor controls are invalid."))
            edited_settings = self._settings.replaced(**controls)
            if definition:
                from ...derived_tables import execute, save_definition
                if not self._path:
                    raise ValueError("Open the strategy's source database before loading its merged table.")
                frame, _report = execute(self._path, definition)
                save_definition(self._path, definition)
                self._jobs.cancel()
                self._table = definition["name"]
                self._tables = [self._table]
                self._table_picker.blockSignals(True)
                if self._table_picker.findText(self._table) < 0:
                    self._table_picker.addItem(self._table)
                self._table_picker.setCurrentText(self._table)
                self._table_picker.blockSignals(False)
                self._rebuild_chips()
                self.set_frame(frame)
            previous_strategy = self._gate_strategy_path
            self._gate_strategy_path = str(Path(path).resolve())
            try:
                self.gates.set_gates(loaded_gates)
                self.apply_settings(edited_settings)
            except Exception:
                self._gate_strategy_path = previous_strategy
                raise
        except (GateError, OSError, ValueError) as exc:
            LOG.info("could not load gates from %s: %s", path, exc)
            self._source.setText(f"could not load those gates: {exc}")
            return False
        text = f"{len(self.gates.gates)} gate(s) from {os.path.basename(path)}"
        noted = _with_lock_notes(text, path)
        self._gate_file_note_suffix = noted[len(text):]
        self._source.setText(noted)
        return True

    def save_annotations(self):
        """Save every unsaved annotation column to png_list now.

        Annotations are saved on their own as they are made; this retries the
        ones that could not be, for example while a database was in use. When
        no plate database was found for labelled rows, the project folder
        holding the plate folders is asked for first.
        """
        self._retry_png_list_saves()

    def closeEvent(self, event):  # noqa: N802 - Qt name
        """Let the panel close first, so it can unlink its canvas.

        While annotation columns are unsaved and the window is on screen, the
        user is asked first to save them, close without them, or stay.

        :param event: the Qt close event; ignored when the user stays or the
            save did not complete.
        """
        if not self._close_with_unsaved_allowed():
            event.ignore()
            return
        self._jobs.shutdown()
        self._saves.shutdown()
        counter = getattr(self, "_count_runner", None)
        if counter is not None:
            counter.shutdown()
        self.gates.close()
        super().closeEvent(event)


def _gate_export_lock_verdicts(strategy: str, gates: GateSet, *,
                              scope="exported_gating_strategy", resolved=False) -> list:
    """Compare a live strategy against locks holding its saved path.

    This checks gating-strategy coverage, not unrelated pipeline settings or
    unrecorded merge definitions. Existing journal helpers retain lock digest,
    first-seen edit timing and post-hoc semantics. No applicable lock produces
    no verification claim.

    :param strategy: Last successfully saved or loaded strategy path.
    :param gates: Live gates, including unsaved edits.
    :param scope: Whether this check describes an edit or an exported strategy.
    :param resolved: Strategy path was already canonicalized at save/load time;
        avoid touching a potentially remote filesystem during live edits.
    :returns: Gate-specific verdicts for every applicable analysis lock.

    Gate comparison is restricted before the journal helper is called, so
    another locked strategy on a remote filesystem is never opened by this
    edit.
    """
    if not strategy:
        return []
    from ...run_journal import _gate_deviations, _lock_verdict, _locks_root
    label = str(strategy) if resolved else str(Path(strategy).resolve())
    verdicts = []
    for lock_path in sorted(_locks_root().glob("*.json")):
        try:
            record = json.loads(lock_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            LOG.warning("could not read analysis lock %s during gate export", lock_path)
            continue
        if not isinstance(record, dict) or label not in (record.get("gates") or {}):
            continue
        target = {**record, "gates": {label: record["gates"][label]}}
        deviations = _gate_deviations(target, {label: gates})
        verdict = _lock_verdict(record, deviations)
        verdict["scope"] = scope
        verdicts.append(verdict)
    return verdicts


def _record_gate_export_provenance(path: str, table: str, gates: GateSet,
                                   strategy: str, written: list, verdicts: list) -> None:
    """Attach an atomic provenance receipt for successfully written gate columns.

    Filters are written by the established writer before this separate receipt
    transaction. Failed gate writes never receive a receipt; a receipt failure
    is reported to the user without claiming the successful filter writes failed.

    :param path: Destination measurement database.
    :param table: Physical or derived source name.
    :param gates: Exact gate definitions used for export.
    :param strategy: Saved strategy path, or empty for unsaved gates.
    :param written: Successfully exported column/count pairs.
    :param verdicts: Applicable gate-specific analysis lock verdicts.
    """
    from ... import store
    from ...derived_tables import load_definitions
    from ...run_journal import _utc_now
    receipt = {"schema": 1, "exported_utc": _utc_now(), "source_table": table,
               "strategy_path": strategy or None, "gates": gates.to_dict(),
               "merge_definition": load_definitions(path).get(table),
               "analysis_locks": verdicts,
               "lock_coverage": "checked" if verdicts else "no_applicable_strategy_lock",
               "written": [{"column": column, "marked_objects": count} for column, count in written]}
    store.append_rows(
        path, "filter_export_provenance",
        [{"exported_utc": receipt["exported_utc"], "source_table": table,
          "gate_column": column,
          "receipt_json": json.dumps(receipt, sort_keys=True)}
         for column, _count in written],
        columns=("exported_utc", "source_table", "gate_column",
                 "receipt_json"),
        ddl="CREATE TABLE IF NOT EXISTS filter_export_provenance "
            "(exported_utc TEXT NOT NULL, source_table TEXT NOT NULL, "
            "gate_column TEXT NOT NULL, receipt_json TEXT NOT NULL)",
        timeout=30.0)


def _with_lock_notes(text: str, path: str) -> str:
    """``text``, followed by how the gate file stands against analysis locks.

    A gate file an analysis lock (item 573) holds is compared with the lock
    whenever it is saved or loaded, so moving a locked gate is seen here and
    not first in the report. A file no lock holds adds nothing.

    :param text: what the source line says about the save or load.
    :param path: the gate file.
    :returns: the source line text.
    """
    try:
        from ...run_journal import _gate_file_lock_notes
        notes = _gate_file_lock_notes(path)
    except Exception:
        LOG.debug("could not compare %s with the analysis locks", path,
                  exc_info=True)
        notes = []
    return "; ".join([text, *notes])


def make_gate_editor_screen(app_key: Optional[str] = None) -> QWidget:
    """Factory handed to :func:`spacr.qt.app.register_app`."""
    return GateEditorScreen()


_ROW = declared_app(APP_KEY)
APP_NAME = _ROW.name
APP_DESCRIPTION = _ROW.desc
APP_INTRO = _ROW.intro
APP_CLI_NOTE = _ROW.cli_note
APP_NAME_TRANSLATIONS = _ROW.translations


def register() -> bool:
    """Put the Gate Editor in the app registry. Idempotent.

    The row itself -- the key, the name, the blurb, the section, the "no
    headless run" sentence, the API doc link and the nine translations of the
    display name -- is declared in :mod:`spacr.qt.app_catalog`.
    :func:`spacr.qt.app.register_app` distributes those into the four tables
    each used to need a hand-edit in, and this function's whole job is to name
    which row. That is what lets the app be registered without importing this
    module at all: the launch reads the table, and the screen is imported when
    somebody opens it.

    :returns: ``True`` if this call is what registered it.
    """
    return register_declared(__name__) is not None
