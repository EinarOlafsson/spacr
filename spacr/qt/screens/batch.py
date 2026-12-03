"""Job queue — run modules on source folders one after another while you keep adding jobs.

Drop a source folder anywhere on this screen and it becomes one job. Each job
is a module, a source folder and the settings the module runs with; the jobs
run one at a time, each in its own process, and the queue keeps accepting more
while it runs.

The queue itself lives on the main window
(:class:`spacr.qt.job_queue.JobQueueController`); this screen only draws it, so
rebuilding the screen (font scale, language) loses nothing and "Add job" works
while the screen has never been built. Everything the queue knows comes from
:mod:`spacr.batch`, which is headless and tested without Qt.

Three decisions are visible to the user:

* **A job is added first and checked when you run it.** A folder you drop has
  no channel chosen yet, so refusing it would refuse every drop. The row says
  "Needs settings" and Run lists every problem in the console.
* **No modal dialogs, ever.** Every message lands in the console, and every
  popup (Table, Delta, Import template) opens without blocking. A
  ``QMessageBox`` hangs a headless run (it did, in ``MakeMasksScreen``).
* **A running job is locked.** Its module, settings, position and removal are
  disabled until it finishes, so a run never reads half-edited settings.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

from PySide6.QtCore import QMimeData, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QDrag, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ... import batch as bt
from ..i18n import tr
from ..job_queue import (EDITABLE_STATUSES, LOCKED_TIP, JobQueueController,
                         module_label)
from ..theme import SPACING, active_palette, register_widget_qss
from ..widgets.collapsible_splitter import CollapsibleSplitter
from ..widgets.eliding import ElidingLabel
from ..widgets.sortable_table import install_sorting, table_item

__all__ = ["JobQueueScreen", "BatchScreen", "JobRow", "JobList", "DragHandle",
           "JobSettingsTableDialog", "TemplateImportDialog", "JOB_MIME",
           "STATUS_WORDS"]

#: the mime type of a job row being dragged to a new place
JOB_MIME = "application/x-spacr-job-id"

#: What the status label says for each job status.
STATUS_WORDS: Dict[str, str] = {
    bt.STATUS_PENDING: "",
    bt.STATUS_RUNNING: "Running",
    bt.STATUS_SUCCESS: "Done",
    bt.STATUS_FAILED: "Failed",
    bt.STATUS_SKIPPED: "Skipped",
    bt.STATUS_NOT_RUN: "Not run",
}

_LOG_TAIL_BYTES = 200_000


def _job_row_qss(palette, opacity=None) -> str:
    """The Job queue row: a rounded blue band with white text.

    White on ``accent_lo`` reaches about 4:1; ``accent`` only about 2.9:1.

    :param palette: the active palette.
    :param opacity: the page opacity; unused, the rows are solid.
    :returns: the QSS.
    """
    lo, hi = palette["accent_lo"], palette["accent_hi"]
    # The ink of the band in every theme, not the dark theme's ``fg`` (which
    # happens to be the same hex): named so no theme sweep mistakes it for one.
    white = "white"
    return f"""
    QFrame#JobQueueRow {{
        background: {lo};
        border: 1px solid {lo};
        border-radius: 8px;
    }}
    QFrame#JobQueueRow[running="true"] {{ border: 2px solid {hi}; }}
    QFrame#JobQueueRow[selected="true"] {{ border: 1px solid {white}; }}
    QFrame#JobQueueRow[selected="true"][running="true"] {{ border: 2px solid {hi}; }}
    QFrame#JobQueueRow QLabel {{ color: {white}; background: transparent; }}
    QFrame#JobQueueRow QLabel#JobQueueBang {{
        color: {lo}; background: {white}; border-radius: 8px;
        padding: 0px 6px; font-weight: bold;
    }}
    QFrame#JobQueueRow QPushButton, QFrame#JobQueueRow QToolButton,
    QFrame#JobQueueRow QComboBox {{
        color: {white};
        background: rgba(255, 255, 255, 36);
        border: 1px solid rgba(255, 255, 255, 110);
        border-radius: 4px;
        padding: 2px 8px;
    }}
    QFrame#JobQueueRow QPushButton:hover, QFrame#JobQueueRow QToolButton:hover,
    QFrame#JobQueueRow QComboBox:hover {{
        background: rgba(255, 255, 255, 70);
    }}
    QFrame#JobQueueRow QPushButton:disabled, QFrame#JobQueueRow QToolButton:disabled,
    QFrame#JobQueueRow QComboBox:disabled {{
        color: rgba(255, 255, 255, 140);
        background: rgba(255, 255, 255, 14);
        border: 1px solid rgba(255, 255, 255, 50);
    }}
    QFrame#JobQueueRow QComboBox QAbstractItemView {{
        color: {palette['fg']}; background: {palette['surface_hi']};
        selection-background-color: {lo}; selection-color: {white};
    }}
    """


register_widget_qss("JobQueueRow", _job_row_qss, replace=True)


class DragHandle(QWidget):
    """Three short white bars at the left of a row; drag them to move the job.

    :param job_id: the job the handle belongs to.
    :param parent: the row.
    """

    def __init__(self, job_id: str, parent=None):
        """Draw the three bars, 10 px long, 2 px thick, 3 px apart."""
        super().__init__(parent)
        self._job_id = job_id
        self._press: Optional[QPoint] = None
        self.setFixedSize(14, 12)
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip(tr("Drag to move this job."))

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt name
        """Paint the bars, dimmed while the handle is disabled.

        :param _event: the Qt paint event (unused).
        """
        painter = QPainter(self)
        colour = QColor("#FFFFFF")
        colour.setAlphaF(1.0 if self.isEnabled() else 0.4)
        painter.setPen(Qt.NoPen)
        painter.setBrush(colour)
        for n in range(3):
            painter.drawRect(2, n * 5, 10, 2)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt name
        """Remember where the press began.

        :param event: the Qt mouse event.
        """
        if event.button() == Qt.LeftButton and self.isEnabled():
            self._press = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt name
        """Start a drag once the pointer has moved far enough.

        :param event: the Qt mouse event.
        """
        from PySide6.QtWidgets import QApplication

        if (self._press is None or not (event.buttons() & Qt.LeftButton)
                or (event.position().toPoint() - self._press).manhattanLength()
                < QApplication.startDragDistance()):
            return
        self._press = None
        self.start_drag()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt name
        """End a press that never became a drag.

        :param event: the Qt mouse event.
        """
        self._press = None
        self.setCursor(Qt.OpenHandCursor)
        super().mouseReleaseEvent(event)

    def start_drag(self) -> None:
        """Drag this job's row; the drop is handled by :class:`JobList`."""
        row = self.parent()
        mime = QMimeData()
        mime.setData(JOB_MIME, self._job_id.encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        if row is not None:
            drag.setPixmap(row.grab().scaledToWidth(
                min(row.width(), 420), Qt.SmoothTransformation))
        drag.exec(Qt.MoveAction)
        self.setCursor(Qt.OpenHandCursor)


class JobRow(QFrame):
    """One job: a blue rounded band with its module, source, status and buttons.

    :param controller: the Job queue.
    :param job: the job it draws.
    :param parent: the list.
    """

    clicked = Signal(str)

    def __init__(self, controller: JobQueueController, job: bt.Job, parent=None):
        """Build the row for ``job``; :meth:`refresh` fills it in."""
        super().__init__(parent)
        self._controller = controller
        self.job_id = job.id
        self.setObjectName("JobQueueRow")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setProperty("running", False)
        self.setProperty("selected", False)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(SPACING["md"], SPACING["sm"], SPACING["md"], SPACING["sm"])
        layout.setSpacing(SPACING["md"])

        self.handle = DragHandle(job.id, self)
        layout.addWidget(self.handle, 0, Qt.AlignVCenter)

        self.module_combo = QComboBox(self)
        for key in bt.runnable_modules():
            self.module_combo.addItem(module_label(key), key)
            self.module_combo.setItemData(
                self.module_combo.count() - 1, _summary(key), Qt.ToolTipRole)
        self.module_combo.activated.connect(self._on_module_chosen)
        layout.addWidget(self.module_combo)

        self.source_label = ElidingLabel("", self)
        layout.addWidget(self.source_label, 1)

        self.bang = QLabel("!", self)
        self.bang.setObjectName("JobQueueBang")
        self.bang.hide()
        layout.addWidget(self.bang)
        self.status_label = QLabel("", self)
        layout.addWidget(self.status_label)

        self.delta_button = QPushButton(tr("Delta"), self)
        self.delta_button.clicked.connect(self._on_delta)
        layout.addWidget(self.delta_button)

        self.settings_button = QToolButton(self)
        self.settings_button.setText(tr("Settings"))
        self.settings_button.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self.settings_button)
        self.act_import = menu.addAction(tr("Import…"))
        self.act_table = menu.addAction(tr("Table…"))
        self.act_module = menu.addAction(tr("Module"))
        self.act_import.triggered.connect(self._on_import)
        self.act_table.triggered.connect(self._on_table)
        self.act_module.triggered.connect(self._on_module)
        self.settings_button.setMenu(menu)
        layout.addWidget(self.settings_button)

        self.run_button = QToolButton(self)
        self.run_button.setText(tr("Run"))
        self.run_button.setPopupMode(QToolButton.MenuButtonPopup)
        run_menu = QMenu(self.run_button)
        self.act_duplicate = run_menu.addAction(tr("Duplicate"))
        self.act_run_below = run_menu.addAction(tr("Run this and every job below"))
        self.act_remove = run_menu.addAction(tr("Remove"))
        self.act_duplicate.triggered.connect(
            lambda: self._controller.duplicate(self.job_id))
        self.act_run_below.triggered.connect(
            lambda: self._controller.request_run_from(self.job_id))
        self.act_remove.triggered.connect(
            lambda: self._controller.remove(self.job_id))
        self.run_button.setMenu(run_menu)
        self.run_button.clicked.connect(self._on_run_clicked)
        layout.addWidget(self.run_button)
        self.refresh(job)

    # --------------------------------------------------------------- drawing

    def refresh(self, job: bt.Job, selected: Optional[bool] = None) -> None:
        """Draw the current state of ``job``.

        :param job: the job.
        :param selected: whether this row is the selected one, or None to keep.
        """
        ctl = self._controller
        running = ctl.running_id() == job.id
        waiting = job.id in ctl.waiting()
        locked = running or waiting
        editable = job.status in EDITABLE_STATUSES and not locked
        index = self.module_combo.findData(job.module)
        if index >= 0 and index != self.module_combo.currentIndex():
            self.module_combo.setCurrentIndex(index)
        self.source_label.setText(job.source or tr("(no source folder)"))
        self.source_label.setToolTip(job.source or "")
        self._set_flag("running", running)
        if selected is not None:
            self._set_flag("selected", selected)

        self.bang.setVisible(job.status == bt.STATUS_FAILED)
        self.bang.setToolTip(job.error)
        self.status_label.setText(self.status_text(job, running, waiting))
        self.status_label.setToolTip(job.error)

        movable = (job.status in EDITABLE_STATUSES) and not locked
        self.handle.setEnabled(movable)
        self.handle.setCursor(Qt.OpenHandCursor if movable else Qt.ArrowCursor)
        can_retarget = editable and job.status in (bt.STATUS_PENDING, bt.STATUS_NOT_RUN)
        self.module_combo.setEnabled(can_retarget)
        self.module_combo.setToolTip(LOCKED_TIP if locked else tr(
            "The module this job runs. To run the folder with another module, "
            "use Duplicate."))
        self.settings_button.setEnabled(not locked)
        self.settings_button.setToolTip(LOCKED_TIP if locked else tr(
            "Change the settings of this job."))
        self.act_import.setEnabled(editable)
        self.act_remove.setEnabled(not locked)
        self.act_run_below.setEnabled(not locked)
        self.run_button.setText(tr("Stop") if locked else tr("Run"))
        self.run_button.setToolTip(
            tr("Stop this job.") if running else
            tr("Take this job off the run list.") if waiting else
            tr("Run this job when nothing else is running."))
        has_delta = bool(ctl.settings_delta(job.id))
        self.delta_button.setEnabled(has_delta)
        self.delta_button.setToolTip(
            tr("Settings before and after your changes") if has_delta
            else tr("No changes"))

    def status_text(self, job: bt.Job, running: bool, waiting: bool) -> str:
        """The words in the status label for ``job``.

        :param job: the job the row shows.
        :param running: whether this job is the one running.
        :param waiting: whether the queue is waiting to start it.
        """
        if running:
            return tr("Running") + " " + bt.fmt_duration(job.elapsed_s)
        if waiting:
            return tr("Waiting")
        if job.status == bt.STATUS_SUCCESS:
            word = tr("Done")
            if job.is_partial:
                word = tr("Done (partial)")
            return f"{word} {bt.fmt_duration(job.duration_s)}".strip()
        if job.status == bt.STATUS_PENDING:
            return tr("Needs settings") if self._needs_settings(job) else ""
        return tr(STATUS_WORDS.get(job.status, job.status))

    def _needs_settings(self, job: bt.Job) -> bool:
        """True when running the job now would be refused."""
        try:
            return any(p.is_error for p in bt.validate_job(job, self._controller.queue()))
        except Exception:  # noqa: BLE001 - a row must always draw
            return False

    def _set_flag(self, name: str, value: bool) -> None:
        """Set a dynamic property the stylesheet selects on, and repolish."""
        if bool(self.property(name)) == bool(value):
            return
        self.setProperty(name, bool(value))
        self.style().unpolish(self)
        self.style().polish(self)

    def tick(self, job: bt.Job) -> None:
        """Update the elapsed time of a running job, and only that label.

        :param job: the running job.
        """
        if self._controller.running_id() == job.id:
            self.status_label.setText(self.status_text(job, True, False))

    # --------------------------------------------------------------- actions

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt name
        """Select this row.

        :param event: the Qt mouse event.
        """
        self.clicked.emit(self.job_id)
        super().mousePressEvent(event)

    def _on_module_chosen(self, _index: int) -> None:
        """Retarget the job to the chosen module."""
        key = self.module_combo.currentData()
        if key:
            self._controller.set_module(self.job_id, str(key))
            job = self._controller.queue().find(self.job_id)
            if job is not None:
                self.refresh(job)

    def _on_run_clicked(self) -> None:
        """Run, or stop, this job."""
        if self._controller.is_locked(self.job_id):
            self._controller.stop(self.job_id)
        else:
            self._controller.request_run(self.job_id)

    def _screen(self):
        """The Job queue screen this row is on."""
        widget = self.parent()
        while widget is not None and not isinstance(widget, JobQueueScreen):
            widget = widget.parent()
        return widget

    def _on_delta(self) -> None:
        """Open the before/after popup."""
        screen = self._screen()
        if screen is not None:
            screen.open_delta(self.job_id)

    def _on_table(self) -> None:
        """Open the settings table popup."""
        screen = self._screen()
        if screen is not None:
            screen.open_table(self.job_id)

    def _on_import(self) -> None:
        """Choose an analysed project and copy its settings into the job."""
        path = QFileDialog.getExistingDirectory(
            self, tr("Choose an analysed spaCR project"), "")
        if path:
            self._controller.import_settings(self.job_id, path)

    def _on_module(self) -> None:
        """Edit the job on its module screen."""
        self._controller.open_job_editor(self.job_id)


def _summary(key: str) -> str:
    """The one-line summary of module ``key``, for the combo tooltip."""
    from ...cli import MODULES

    module = MODULES.get(key)
    return str(getattr(module, "summary", "") or "")


class JobList(QScrollArea):
    """The rows, top to bottom, and the place they are dropped to reorder.

    Only a job being dragged by its handle is accepted here. Every other drag,
    in particular files and folders from the file manager, is ignored so that
    it reaches the screen-wide dropzone.

    :param controller: the Job queue.
    :param parent: the screen.
    """

    def __init__(self, controller: JobQueueController, parent=None):
        """Create the empty list."""
        super().__init__(parent)
        self._controller = controller
        self._rows: Dict[str, JobRow] = {}
        self._drop_index = -1
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setAcceptDrops(True)
        body = QWidget()
        body.setObjectName("JobQueueBody")
        self._layout = QVBoxLayout(body)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(6)
        self._layout.addStretch(1)
        self.setWidget(body)

    def rows(self) -> List[JobRow]:
        """The rows in queue order."""
        return [self._rows[j.id] for j in self._controller.queue().jobs
                if j.id in self._rows]

    def row(self, job_id: str) -> Optional[JobRow]:
        """The row for ``job_id``, or None.

        :param job_id: the job.
        """
        return self._rows.get(job_id)

    def rebuild(self, selected: str = "") -> None:
        """Make the rows match the queue, keeping the rows that still apply."""
        jobs = self._controller.queue().jobs
        wanted = {j.id for j in jobs}
        for job_id in [i for i in self._rows if i not in wanted]:
            row = self._rows.pop(job_id)
            row.hide()
            row.deleteLater()
        from ..widgets.flow import _take_item

        while self._layout.count() > 1:
            _take_item(self._layout, 0)
        for position, job in enumerate(jobs):
            row = self._rows.get(job.id)
            if row is None:
                row = self._rows[job.id] = JobRow(self._controller, job, self.widget())
                row.clicked.connect(self._forward_click)
            self._layout.insertWidget(position, row)
            row.show()
            row.refresh(job, selected=(job.id == selected))

    #: forwarded to the screen
    row_clicked = Signal(str)

    def _forward_click(self, job_id: str) -> None:
        """Tell the screen which row was clicked."""
        self.row_clicked.emit(job_id)

    # ----------------------------------------------------------- dragging

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt name
        """Accept a job being moved; ignore everything else.

        :param event: the Qt drag event.
        """
        if event.mimeData().hasFormat(JOB_MIME):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802 - Qt name
        """Follow a job being moved; ignore everything else.

        :param event: the Qt drag event.
        """
        if event.mimeData().hasFormat(JOB_MIME):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802 - Qt name
        """Forget the drop marker.

        :param event: the Qt drag event.
        """
        self._drop_index = -1
        super().dragLeaveEvent(event)

    def drop_index_at(self, y: int, dragged: str) -> int:
        """Where a job dropped at height ``y`` ends up, among the other jobs.

        :param y: the height in the list's body.
        :param dragged: the id of the job being moved.
        """
        index = 0
        for job in self._controller.queue().jobs:
            row = self._rows.get(job.id)
            if job.id == dragged or row is None:
                continue
            if row.geometry().center().y() < y:
                index += 1
        return index

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt name
        """Move the dragged job; anything but a job is ignored.

        :param event: the Qt drop event.
        """
        mime = event.mimeData()
        if not mime.hasFormat(JOB_MIME):
            event.ignore()
            return
        job_id = bytes(mime.data(JOB_MIME)).decode("utf-8")
        body_y = self.widget().mapFrom(self, event.position().toPoint()).y()
        self._controller.move(job_id, self.drop_index_at(body_y, job_id))
        event.acceptProposedAction()


class JobSettingsTableDialog(QDialog):
    """Every setting of one job in a table; edited values are saved by Apply.

    A typed value is checked at once (a bad value is marked and refused);
    Apply writes the accepted edits to the job, Close closes the table and
    drops edits not yet applied. Opens without blocking, like every popup
    of the Job queue.

    :param controller: the Job queue.
    :param job_id: the job.
    :param parent: the screen.
    """

    def __init__(self, controller: JobQueueController, job_id: str, parent=None):
        """Build the table from the job file and the module defaults."""
        super().__init__(parent)
        self._controller = controller
        self.job_id = job_id
        self.setObjectName("JobSettingsTable")
        self.setWindowTitle(tr("Settings of {job}", job=job_id))
        self.setMinimumSize(640, 420)
        layout = QVBoxLayout(self)
        self.table = QTableWidget(0, 3, self)
        install_sorting(self.table)
        self.table.setHorizontalHeaderLabels(
            [tr("Setting"), tr("Value"), tr("Default")])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.DoubleClicked
                                   | QAbstractItemView.EditKeyPressed)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)
        self._pending: Dict[str, Any] = {}
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.apply_button = QPushButton(tr("Apply"), self)
        self.apply_button.setObjectName("JobSettingsTableApply")
        self.apply_button.setEnabled(False)
        self.apply_button.clicked.connect(self.apply)
        self.close_button = QPushButton(tr("Close"), self)
        self.close_button.setObjectName("JobSettingsTableClose")
        self.close_button.clicked.connect(self.close)
        buttons.addWidget(self.apply_button)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)
        self._loading = False
        self._fill()
        self.table.itemChanged.connect(self._on_item_changed)

    @staticmethod
    def _show(value: Any) -> str:
        """A settings value as the text a person would type."""
        if isinstance(value, str):
            return value
        if isinstance(value, (list, tuple, dict)):
            return json.dumps(value, default=str)
        return str(value)

    def _fill(self) -> None:
        """Fill the rows: every key in the job file or in the module defaults."""
        from ...cli import module_defaults, resolve_module

        job = self._controller.queue().find(self.job_id)
        if job is None:
            return
        module = resolve_module(job.module)
        defaults = module_defaults(module) if module is not None else {}
        stored = bt._read_job_settings(job)
        keys = sorted(k for k in set(stored) | set(defaults) if not str(k).startswith("_"))
        locked = self._controller.is_locked(self.job_id)
        self._loading = True
        self.table.setRowCount(len(keys))
        for row, key in enumerate(keys):
            name = table_item(key)
            name.setFlags(name.flags() & ~Qt.ItemIsEditable)
            value = table_item(self._show(stored[key] if key in stored else defaults.get(key)))
            if locked:
                value.setFlags(value.flags() & ~Qt.ItemIsEditable)
            default = table_item(self._show(defaults[key]) if key in defaults else "")
            default.setFlags(default.flags() & ~Qt.ItemIsEditable)
            for col, item in enumerate((name, value, default)):
                self.table.setItem(row, col, item)
        self.table.resizeColumnToContents(0)
        self._loading = False

    def row_of(self, key: str) -> int:
        """The table row of setting ``key``, or -1.

        :param key: the setting name.
        """
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).text() == key:
                return row
        return -1

    def apply(self) -> bool:
        """Write the accepted, not yet applied edits to the job (the Apply button).

        :returns: True when there was something to save and it was saved.
        """
        job = self._controller.queue().find(self.job_id)
        if not self._pending or job is None or self._controller.is_locked(self.job_id):
            return False
        try:
            bt._save_job_settings(job, dict(self._pending))
        except OSError as exc:
            self._controller.console_text.emit(self.job_id, str(exc), True)
            return False
        self._pending.clear()
        self.apply_button.setEnabled(False)
        self._controller.job_edited(self.job_id)
        return True

    def edit(self, key: str, text: str) -> bool:
        """Type ``text`` into the value cell of ``key``, as a person would.

        :param key: the setting to edit.
        :param text: the text typed into its cell.
        :returns: True when the value was accepted (it is saved by :meth:`apply`).
        """
        row = self.row_of(key)
        if row < 0:
            return False
        item = self.table.item(row, 1)
        item.setText(text)
        return not bool(item.data(Qt.UserRole + 7))

    def _on_item_changed(self, item) -> None:
        """Coerce a typed value like ``spacr-run --set`` and save it, or refuse it."""
        if self._loading or item.column() != 1:
            return
        from ...cli import SettingsError, apply_overrides, module_defaults, resolve_module

        job = self._controller.queue().find(self.job_id)
        if job is None or self._controller.is_locked(self.job_id):
            return
        key = self.table.item(item.row(), 0).text()
        text = item.text()
        module = resolve_module(job.module)
        try:
            probe = module_defaults(module)
            apply_overrides(probe, [f"{key}={text}"], module)
            coerced = probe[key]
        except (SettingsError, ValueError, KeyError) as exc:
            self._pending.pop(key, None)
            self.apply_button.setEnabled(bool(self._pending))
            item.setData(Qt.UserRole + 7, True)
            item.setBackground(QColor(active_palette()["error"]))
            item.setToolTip(str(exc).splitlines()[0] if str(exc) else "")
            self._controller.console_text.emit(
                self.job_id, tr("{key}: {error}", key=key,
                                error=str(exc).splitlines()[0] if str(exc) else text), True)
            return
        item.setData(Qt.UserRole + 7, False)
        item.setData(Qt.BackgroundRole, None)
        item.setToolTip("")
        self._loading = True
        item.setText(self._show(coerced))
        self._loading = False
        self._pending[key] = coerced
        self.apply_button.setEnabled(True)


class TemplateImportDialog(QDialog):
    """Pick a source folder and an analysed project; one job per module is made.

    Opens without blocking. Both boxes take a folder drop.

    :param controller: the Job queue.
    :param parent: the screen.
    """

    def __init__(self, controller: JobQueueController, parent=None):
        """Build the two rows and the Create jobs button."""
        super().__init__(parent)
        self._controller = controller
        self.setObjectName("JobQueueTemplateDialog")
        self.setWindowTitle(tr("Import template"))
        self.setMinimumWidth(560)
        layout = QVBoxLayout(self)
        intro = QLabel(tr(
            "Copy the settings of an analysed spaCR project onto a new source "
            "folder. One job is made for every module the project ran."), self)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.source_edit = self._row(layout, tr("Source folder"),
                                     tr("Choose a source folder"))
        self.project_edit = self._row(layout, tr("Analysed spaCR project"),
                                      tr("Choose an analysed spaCR project"))
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.create_button = QPushButton(tr("Create jobs"), self)
        self.create_button.setEnabled(False)
        self.create_button.clicked.connect(self._create)
        buttons.addWidget(self.create_button)
        layout.addLayout(buttons)
        self.source_edit.textChanged.connect(self._update)
        self.project_edit.textChanged.connect(self._update)

    def _row(self, layout, label: str, title: str) -> QLineEdit:
        """One labelled line edit with a Choose… button and a folder dropzone."""
        from ..dnd import install_dropzone
        from ..dnd_handlers import FolderLineDropHandler

        row = QHBoxLayout()
        caption = QLabel(label, self)
        caption.setMinimumWidth(160)
        row.addWidget(caption)
        edit = QLineEdit(self)
        edit.setClearButtonEnabled(True)
        install_dropzone(edit, FolderLineDropHandler(), edit)
        row.addWidget(edit, 1)
        button = QPushButton(tr("Choose…"), self)
        button.clicked.connect(lambda: self._choose(edit, title))
        row.addWidget(button)
        layout.addLayout(row)
        return edit

    def _choose(self, edit: QLineEdit, title: str) -> None:
        """Ask for a folder and put it in ``edit``."""
        path = QFileDialog.getExistingDirectory(self, title, edit.text())
        if path:
            edit.setText(path)

    def _update(self) -> None:
        """Enable Create jobs when both folders are named."""
        self.create_button.setEnabled(bool(self.source_edit.text().strip()
                                           and self.project_edit.text().strip()))

    def _create(self) -> None:
        """Make the jobs and close; a refusal stays in the console."""
        jobs = self._controller.add_template(self.source_edit.text().strip(),
                                             self.project_edit.text().strip())
        if jobs:
            self.accept()


class JobQueueScreen(QWidget):
    """The Job queue: the rows, the console and the log of the selected job.

    :param parent: parent widget.
    :param threaded: run jobs on a worker thread; used only when the screen
        makes its own controller (tests pass False).
    :param runner: ``(job, settings_path, log_path) -> exit_code`` for a screen
        that makes its own controller; tests inject a fake.
    :param controller: the window's Job queue; one is made when None.
    :ivar last_error: text of the most recent problem, ``""`` when the last
        message was not one.
    """

    def __init__(self, parent=None, threaded: bool = True, runner=None,
                 controller: Optional[JobQueueController] = None):
        """Build the screen and connect it to the Job queue."""
        super().__init__(parent)
        self.setObjectName("JobQueueScreen")
        self.app_key = "batch"
        #: a screen that made its own queue stops it when it closes; the
        #: window's queue outlives the screen and keeps running
        self._owns_controller = controller is None
        self._controller = controller or JobQueueController(
            self, threaded=threaded, runner=runner)
        self._selected = ""
        self.last_error = ""
        self._popups: List[QDialog] = []
        self._build_ui()
        self._wire()
        from ..dnd import install_dropzone
        from ..dnd_handlers import get_handler
        install_dropzone(self, get_handler("batch"), self)
        self._tick = QTimer(self)
        self._tick.setInterval(1000)
        self._tick.timeout.connect(self._on_tick)
        self._tick.start()
        self._refresh()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt name
        """Open the console the first time the screen shows.

        Every message of the queue (refusals, problems, job output) goes to the
        console, so it must not start folded away.

        :param event: the Qt show event.
        """
        super().showEvent(event)
        if not getattr(self, "_console_opened", False):
            self._console_opened = True
            QTimer.singleShot(0, self._open_console)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt name
        """Drain the run of a queue this screen made itself.

        Its worker thread belongs to the controller, a child of this screen;
        deleting the screen while that thread runs would destroy a running
        ``QThread``. A queue handed in by the window is left running.

        :param event: the Qt close event.
        """
        if self._owns_controller:
            self._controller.shutdown()
        super().closeEvent(event)

    def _open_console(self) -> None:
        """Unfold the console pane without remembering it as the user's choice."""
        try:
            if self._body.is_collapsed("Console"):
                self._body.set_collapsed("Console", False, by_user=False)
        except RuntimeError:  # the screen was closed meanwhile
            pass

    # ------------------------------------------------------------ layout ---

    def _build_ui(self) -> None:
        """Lay out the header, the job list, the console and the job log."""
        outer = QVBoxLayout(self)
        outer.setContentsMargins(SPACING["lg"], SPACING["lg"], SPACING["lg"], SPACING["lg"])
        outer.setSpacing(SPACING["md"])

        header = QHBoxLayout()
        title = QLabel(tr("Job queue"), self)
        title.setObjectName("DisplayHeading")
        header.addWidget(title)
        header.addStretch(1)
        self.import_template_button = QPushButton(tr("Import template"), self)
        self.import_template_button.setToolTip(tr(
            "Copy the settings of an analysed spaCR project onto a new source "
            "folder, one job per module."))
        self.import_template_button.clicked.connect(self.open_template_dialog)
        header.addWidget(self.import_template_button)
        self.import_button = QPushButton(tr("Import"), self)
        self.import_button.setToolTip(tr(
            "Add a source folder, a settings file or a saved queue as jobs. "
            "You can also drop them anywhere on this screen."))
        menu = QMenu(self.import_button)
        menu.addAction(tr("Source folder…")).triggered.connect(self._pick_folder)
        menu.addAction(tr("Settings file or saved queue…")).triggered.connect(self._pick_file)
        self.import_button.setMenu(menu)
        header.addWidget(self.import_button)
        outer.addLayout(header)

        self._body = CollapsibleSplitter(Qt.Vertical, self, persist_key="batch::body")
        self.job_list = JobList(self._controller, self)
        self.job_list.row_clicked.connect(self.select_job)
        self._body.add_section(self.job_list, "Jobs", persist_key="batch/Jobs",
                               stretch=3, extent=260)
        from ..widgets.console_panel import ConsolePanel

        self.console = ConsolePanel(active_app_label=tr("Job queue"), parent=self,
                                    persist_key="batch", follow_log=False, chat=False)
        self.console.setMinimumHeight(160)
        self._body.add_section(self.console, "Console", persist_key="batch/Console",
                               stretch=2, extent=200)
        self._log_view = QPlainTextEdit()
        self._log_view.setReadOnly(True)
        self._log_view.setPlaceholderText(tr(
            "Click a job to read its own log. Every job writes its own log "
            "file, so the logs of different jobs are not interleaved."))
        self._body.add_section(self._log_view, "Job log", persist_key="batch/Job log",
                               stretch=2)
        outer.addWidget(self._body, 1)
        self._body_splitter = self._body

    def _wire(self) -> None:
        """Connect the Job queue's signals to this screen."""
        ctl = self._controller
        ctl.jobs_changed.connect(self._refresh)
        ctl.job_changed.connect(self._on_job_changed)
        ctl.console_text.connect(self._on_console_text)
        ctl.notice.connect(self._on_notice)
        ctl.problem.connect(self._on_problem)
        ctl.topic.connect(self._on_topic)
        ctl.running_changed.connect(self._on_running_changed)

    # ----------------------------------------------------------- queue API ---

    def controller(self) -> JobQueueController:
        """The Job queue this screen draws."""
        return self._controller

    def queue(self) -> bt.Queue:
        """The live :class:`spacr.batch.Queue`."""
        return self._controller.queue()

    def set_runner(self, runner) -> None:
        """Replace the per-job runner; None restores the subprocess default.

        :param runner: ``(job, settings_path, log_path) -> exit_code``.
        """
        self._controller.set_runner(runner)

    def select_job(self, job_id: str) -> bool:
        """Select a row and show its log.

        :param job_id: the job.
        :returns: False when no row shows it.
        """
        if self.job_list.row(job_id) is None:
            return False
        self._selected = job_id
        for row in self.job_list.rows():
            row.refresh(self._job(row.job_id), selected=(row.job_id == job_id))
        self._load_log(self._job(job_id))
        return True

    def selected_job(self) -> Optional[bt.Job]:
        """The selected job, or None."""
        return self._job(self._selected)

    def _job(self, job_id: str) -> Optional[bt.Job]:
        """The job with ``job_id``, or None."""
        return self._controller.queue().find(job_id) if job_id else None

    # ------------------------------------------------------------ updates ---

    def _refresh(self) -> None:
        """Redraw the rows after the list changed."""
        self.job_list.rebuild(self._selected)

    def _on_job_changed(self, job_id: str) -> None:
        """Redraw one row."""
        job = self._job(job_id)
        row = self.job_list.row(job_id)
        if job is None:
            return
        if row is None:
            self._refresh()
            return
        row.refresh(job)
        if job_id == self._selected:
            self._load_log(job)

    def _on_tick(self) -> None:
        """Tick the running row and keep the selected log fresh."""
        running = self._controller.running_id()
        job = self._job(running)
        row = self.job_list.row(running) if running else None
        if job is not None and row is not None:
            row.tick(job)
            if running == self._selected:
                self._load_log(job)

    def _on_running_changed(self, job_id: str) -> None:
        """Select the job that just started."""
        if job_id:
            self.select_job(job_id)

    def _on_topic(self, _job_id: str, title: str) -> None:
        """Start a console topic for a job."""
        self.console.begin_topic(title)

    def _on_console_text(self, job_id: str, text: str, is_error: bool) -> None:
        """Show job output, problems and failures in the console."""
        if not text:
            return
        if not is_error:
            self.console.append_stdout(text)
            return
        job = self._job(job_id)
        if job is not None and job.status == bt.STATUS_FAILED and job.error == text:
            self.console.append_error(text)
        else:
            self.console.append_warning(text)
            self.last_error = text

    def _on_notice(self, source: str, values: object) -> None:
        """Show one translated sentence in the console."""
        self.console.append_notice(source, **dict(values or {}))

    def _on_problem(self, source: str, values: object) -> None:
        """Show one translated problem in the console, as a warning."""
        text = tr(source, **dict(values or {}))
        self.last_error = text
        self.console.append_warning(text)

    def console_text(self) -> str:
        """Everything the console shows (test/introspection helper)."""
        return self.console.as_text()

    # ---------------------------------------------------------------- log ---

    def _load_log(self, job: Optional[bt.Job]) -> None:
        """Show this job's own log file - never a queue-wide interleaved one."""
        if job is None:
            self._log_view.setPlainText("")
            return
        if not job.log_path or not os.path.isfile(job.log_path):
            self._log_view.setPlainText("" if not job.log_path else tr(
                "(no log yet at {path})", path=job.log_path))
            return
        try:
            with open(job.log_path, "rb") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                handle.seek(-min(size, _LOG_TAIL_BYTES), os.SEEK_END)
                text = handle.read(_LOG_TAIL_BYTES).decode("utf-8", errors="replace")
                text = text.replace("\r\n", "\n").replace("\r", "\n")
        except OSError as exc:
            text = tr("(could not read {path}: {error})", path=job.log_path, error=exc)
        if self._log_view.toPlainText() != text:
            self._log_view.setPlainText(text)
            bar = self._log_view.verticalScrollBar()
            bar.setValue(bar.maximum())

    def log_text(self) -> str:
        """The job log pane (test/introspection helper)."""
        return self._log_view.toPlainText()

    # ------------------------------------------------------------- popups ---

    def _keep(self, dialog: QDialog) -> QDialog:
        """Show a popup without blocking, and keep it alive until it closes."""
        self._popups.append(dialog)
        dialog.setAttribute(Qt.WA_DeleteOnClose, True)
        dialog.finished.connect(lambda *_a, d=dialog: self._popups.remove(d)
                                if d in self._popups else None)
        dialog.setWindowModality(Qt.NonModal)   # open() would block the window
        dialog.show()
        return dialog

    def open_delta(self, job_id: str) -> Optional[QDialog]:
        """Open the before/after popup of a job.

        :param job_id: the job.
        """
        from ..settings_diff import SettingsDiffDialog

        sides = self._controller.delta_sides(job_id)
        if sides is None:
            return None
        before, after = sides
        dialog = SettingsDiffDialog(before, after, self, tr("Before"), tr("After"),
                                    arrow=True)
        dialog.setObjectName("JobQueueDelta")
        return self._keep(dialog)

    def open_table(self, job_id: str) -> Optional[QDialog]:
        """Open the settings table of a job.

        :param job_id: the job.
        """
        if self._job(job_id) is None:
            return None
        return self._keep(JobSettingsTableDialog(self._controller, job_id, self))

    def open_template_dialog(self) -> QDialog:
        """Open the Import template popup."""
        return self._keep(TemplateImportDialog(self._controller, self))

    def _pick_folder(self) -> None:
        """Choose a source folder and add it as a job."""
        path = QFileDialog.getExistingDirectory(self, tr("Choose a source folder"), "")
        if path:
            self._controller.add_folder(path)

    def _pick_file(self) -> None:
        """Choose a settings file or a saved queue and add it."""
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Choose a settings file or a saved queue"), "",
            "Settings or queue (*.csv *.json *.yaml *.yml);;All files (*)")
        if path:
            self._controller.add_path(path)


#: The internal key is still ``batch``; the old class name stays importable.
BatchScreen = JobQueueScreen


def _split_list(text: str) -> List[str]:
    """Split a comma-separated input box into stripped, non-empty parts."""
    return [part.strip() for part in str(text or "").split(",") if part.strip()]


class _JobEditor:
    """Saves the edits made on one module screen to one Job queue job.

    Held by the main window as ``_batch_job_editor``; the module screen calls
    :meth:`setting_committed` for every completed edit, so a change is on
    disk as soon as it is made. A job that is waiting or running refuses the
    edit.

    :param controller: the Job queue that owns the job.
    :param job_id: the job being edited.
    :param app_key: the module screen it is edited on.
    """

    def __init__(self, controller: JobQueueController, job_id: str, app_key: str):
        """Remember which job and which screen belong together."""
        self.controller = controller
        self.job_id = job_id
        self.app_key = app_key

    def job(self) -> Optional[bt.Job]:
        """The job, or None when it has left the queue."""
        try:
            return self.controller.queue().find(self.job_id)
        except RuntimeError:
            return None

    def setting_committed(self, screen, key: Optional[str]) -> bool:
        """Save one completed edit on ``screen`` to the job.

        :param screen: the module screen the edit was made on.
        :param key: the setting that changed, or None for the whole form.
        :returns: True when the job settings file changed.
        """
        if str(getattr(screen, "app_key", "")) != self.app_key:
            return False
        job = self.job()
        model = getattr(screen, "_settings_model", None)
        if job is None or model is None:
            return False
        if self.controller.is_locked(self.job_id):
            self.controller.console_text.emit(
                self.job_id, tr(LOCKED_TIP), True)
            return False
        self.show_on(screen)
        try:
            if key:
                values = {key: model._valid_committed_value(key)}
            else:
                values = dict(model.collect())
        except (TypeError, ValueError, RuntimeError):
            return False
        try:
            changed = bt._save_job_settings(job, values)
        except Exception as exc:  # noqa: BLE001 - reported in the console
            self.controller.console_text.emit(
                self.job_id, tr("Could not save the change to {job}: {error}",
                                job=self.job_id, error=exc), True)
            return False
        if changed:
            self.controller.job_edited(self.job_id)
        return changed

    def show_on(self, screen) -> None:
        """Put the editing strip under the module heading of ``screen``, once."""
        if getattr(screen, "_batch_job_bar", None) is not None:
            screen._batch_job_bar.set_editor(self)
            return
        layout = screen.layout()
        header = getattr(screen, "_header", None)
        if layout is None:
            return
        index = layout.indexOf(header) if header is not None else -1
        bar = _JobEditingBar(self, screen)
        layout.insertWidget(index + 1 if index >= 0 else 0, bar)
        screen._batch_job_bar = bar

    def stop(self, window=None) -> None:
        """Stop saving edits to the job and remove the strip.

        :param window: the main window; found from the strip when None.
        """
        window = window or self.controller.parent()
        if getattr(window, "_batch_job_editor", None) is self:
            window._batch_job_editor = None
        screens = getattr(window, "_screens", {}) or {}
        screen = screens.get(self.app_key)
        bar = getattr(screen, "_batch_job_bar", None) if screen is not None else None
        if bar is not None:
            screen._batch_job_bar = None
            bar.hide()
            bar.deleteLater()


class _JobEditingBar(QFrame):
    """The strip on a module screen that says its edits go to a queued job.

    :param editor: the job editor.
    :param parent: the module screen.
    """

    def __init__(self, editor: _JobEditor, parent=None):
        """Build the sentence and the two buttons."""
        super().__init__(parent)
        self.setObjectName("BatchJobEditingBar")
        self._editor = editor
        layout = QHBoxLayout(self)
        layout.setContentsMargins(SPACING["sm"], SPACING["xs"],
                                  SPACING["sm"], SPACING["xs"])
        layout.setSpacing(SPACING["sm"])
        self._label = QLabel(self)
        self._label.setWordWrap(True)
        layout.addWidget(self._label, 1)
        back = QPushButton(tr("Back to the job queue"), self)
        back.clicked.connect(self._back)
        layout.addWidget(back)
        done = QPushButton(tr("Stop editing the job"), self)
        done.setToolTip(tr("Changes on this screen are no longer saved to the job."))
        done.clicked.connect(self._stop)
        layout.addWidget(done)
        palette = active_palette()
        self.setStyleSheet(
            f"#BatchJobEditingBar {{ border: 1px solid {palette['info']}; "
            f"border-radius: 6px; }}")
        self.set_editor(editor)

    def set_editor(self, editor: _JobEditor) -> None:
        """Show which job the edits on this screen are saved to.

        :param editor: the job editor.
        """
        self._editor = editor
        job = editor.job()
        label = job.label if job is not None else editor.job_id
        self._label.setText(tr(
            "Editing job {job} ({label}) of the job queue. Every change is saved "
            "to the job.", job=editor.job_id, label=label))

    def text(self) -> str:
        """The sentence the strip shows."""
        return self._label.text()

    def _back(self) -> None:
        """Go back to the Job queue."""
        window = self.window()
        opener = getattr(window, "open_module", None)
        if callable(opener):
            opener("batch")

    def _stop(self) -> None:
        """Stop saving edits to the job."""
        self._editor.stop(self.window())
