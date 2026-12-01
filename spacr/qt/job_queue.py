"""Job queue controller: the queue, its file and the one running job.

The Job queue screen is rebuilt whenever the font scale or the language
changes, and "Add job" has to work while the screen has never been built, so
the queue lives here, on the main window, and the screen only draws it.

The rules:

* **One job at a time.** Jobs compete for one GPU, so a run request goes to a
  first-in-first-out list, and the next job starts when the running one
  settles. Each job is its own process (``spacr.batch.subprocess_runner``).
* **The queue keeps accepting while it runs.** The worker thread touches only
  the :class:`spacr.batch.Job` it runs; drops, duplicates, edits of other jobs
  and template imports all go on.
* **The queue file is written on the GUI thread only.** The worker reports
  through a queued signal and this object saves.
* **Nothing starts on its own after a restart.** The run list is held in
  memory only; a job that was running when spaCR closed comes back as
  ``not_run``.
"""
from __future__ import annotations

import json
import os
import socket
from typing import Any, Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal

from .. import batch as bt
from ..progress_parse import PROGRESS_RE
from .i18n import tr

__all__ = ["JobQueueController", "module_label", "LOCKED_TIP", "EDITABLE_STATUSES"]

#: The tooltip of every control that a waiting or running job locks.
LOCKED_TIP = "This job is running; its settings are locked."

#: Statuses of a job that may be dragged, edited and re-targeted.
EDITABLE_STATUSES = (bt.STATUS_PENDING, bt.STATUS_NOT_RUN, bt.STATUS_FAILED,
                     bt.STATUS_SKIPPED)

_MAX_FAILURES_IN_A_ROW = 3
_RESTART_NOTE = "spaCR closed while this job ran; run it again to resume"


def module_label(key: str) -> str:
    """The name the Job queue shows for module ``key``.

    :param key: a module key such as ``"measure"``.
    """
    from .screens.app_screen import APP_TITLES

    if key == "ops":
        return "OPS"
    return tr(APP_TITLES.get(key) or key.replace("_", " ").capitalize())


class JobQueueController(QObject):
    """The Job queue: a :class:`spacr.batch.Queue` plus the one running job.

    :param parent: the owner (the main window).
    :param threaded: run jobs on a worker thread (the default); tests pass
        False for synchronous, deterministic behaviour.
    :param runner: ``(job, settings_path, log_path) -> exit_code``;
        :func:`spacr.batch.subprocess_runner` when None.
    :param path: the queue file; ``~/.spacr/batch/job_queue.json`` when None.
    :param log_root: the folder of the job logs; ``~/.spacr/batch/logs`` when None.
    :param job_dir: the folder of the job settings files; the template job
        folder when None.
    """

    #: the job list changed (added, removed, moved, retargeted)
    jobs_changed = Signal()
    #: one job changed (status, settings, module)
    job_changed = Signal(str)
    #: ``(job id, text, is_error)`` for the console; the text is already final
    console_text = Signal(str, str, bool)
    #: ``(untranslated sentence, values)`` for the console
    notice = Signal(str, object)
    #: ``(untranslated sentence, values)`` for the console, as a warning
    problem = Signal(str, object)
    #: ``(job id, title)`` when a new subject starts in the console
    topic = Signal(str, str)
    #: the id of the running job, ``""`` when idle
    running_changed = Signal(str)

    _progress_relayed = Signal(object)

    def __init__(self, parent=None, *, threaded: bool = True,
                 runner: Optional[Callable[[Any, str, str], int]] = None,
                 path: Optional[str] = None, log_root: Optional[str] = None,
                 job_dir: Optional[str] = None):
        """Create the controller and read the saved queue, if there is one."""
        super().__init__(parent)
        self._threaded = bool(threaded)
        self._runner = runner
        self._path = str(path) if path else ""
        self._log_root = str(log_root) if log_root else ""
        self._job_dir = str(job_dir) if job_dir else None
        self._queue = bt.Queue(name="job queue")
        self._fifo: List[Tuple[str, int]] = []
        self._group = 0
        self._running = ""
        self._running_group = 0
        self._thread = None
        self._worker = None
        self._box: Dict[str, Any] = {}
        self._offsets: Dict[str, int] = {}
        self._worker_error = ""
        self._consecutive = 0
        self._closing = False
        self._session_done = 0
        self._session_total = 0
        self._jobs: List[tuple] = []
        self._ledger = None
        self._paused = False
        self._pause_job = ""
        self._phase: Dict[str, Tuple[int, int, str]] = {}
        self._lock = None
        #: every sentence said so far, in English (test/introspection helper)
        self.notices: List[str] = []
        self.settled_thread: Optional[QThread] = None
        self._progress_relayed.connect(self._on_progress, Qt.QueuedConnection)
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self.poll_log)
        self._timer.start()
        self.load()

    # ------------------------------------------------------------ paths ---

    def path(self) -> str:
        """The queue file."""
        if not self._path:
            from ..logging_util import _spacr_home

            self._path = str(_spacr_home() / "batch" / "job_queue.json")
        return self._path

    def log_root(self) -> str:
        """The folder the job logs go to."""
        if not self._log_root:
            from ..logging_util import _spacr_home

            self._log_root = str(_spacr_home() / "batch" / "logs")
        return self._log_root

    def set_runner(self, runner: Optional[Callable[[Any, str, str], int]]) -> None:
        """Replace the per-job runner; None restores the subprocess default.

        :param runner: ``(job, settings_path, log_path) -> exit_code``.
        """
        self._runner = runner

    # ------------------------------------------------------- persistence ---

    def queue(self) -> bt.Queue:
        """The live queue."""
        return self._queue

    def load(self) -> None:
        """Read the saved queue. A job that was running comes back as not run."""
        path = self.path()
        if not os.path.isfile(path):
            return
        try:
            queue = bt.load_queue(path)
        except bt.QueueError as exc:
            self._say("Could not read the saved job queue: {error}", problem=True,
                      error=str(exc).splitlines()[0])
            return
        for job in queue.jobs:
            if job.status == bt.STATUS_RUNNING:
                job.status = bt.STATUS_NOT_RUN
                job.error = _RESTART_NOTE
            self._adopt(job)
        self._queue = queue
        self.jobs_changed.emit()

    def _adopt(self, job: bt.Job) -> None:
        """Give a loaded job a settings file of its own; keep it when it cannot."""
        try:
            bt._adopt_job_file(job, self._job_dir)
        except Exception as exc:  # noqa: BLE001 - the job stays, with its error
            job.error = job.error or str(exc).splitlines()[0]

    def save(self) -> None:
        """Write the queue file. GUI thread only."""
        try:
            bt.save_queue(self._queue, self.path())
        except (OSError, bt.QueueError) as exc:
            self._say("Could not save the job queue: {error}", problem=True,
                      error=str(exc))

    # --------------------------------------------------------- messages ---

    def _say(self, source: str, *, problem: bool = False, **values: Any) -> None:
        """Tell the console one translatable sentence."""
        try:
            self.notices.append(source.format(**values))
        except (KeyError, IndexError, ValueError):
            self.notices.append(source)
        (self.problem if problem else self.notice).emit(source, dict(values))

    # ------------------------------------------------------------ state ---

    def running_id(self) -> str:
        """The id of the running job, ``""`` when idle."""
        return self._running

    def waiting(self) -> List[str]:
        """The ids waiting to run, in the order they will start."""
        return [jid for jid, _group in self._fifo]

    @property
    def paused(self) -> bool:
        """True while the run list is held (see :meth:`pause`)."""
        return self._paused

    def is_locked(self, job_id: str) -> bool:
        """True while ``job_id`` runs or waits to run.

        :param job_id: the job.
        """
        return job_id == self._running or job_id in self.waiting()

    def is_editable(self, job_id: str) -> bool:
        """True when ``job_id`` may be edited, moved or retargeted.

        :param job_id: the job.
        """
        job = self._queue.find(job_id)
        return (job is not None and not self.is_locked(job_id)
                and job.status in EDITABLE_STATUSES)

    # -------------------------------------------------------- adding jobs ---

    def _append(self, job: bt.Job) -> bt.Job:
        """Add ``job`` without a validity check; that happens at Run."""
        self._queue.add(job, validate=False)
        return job

    def add_folder(self, path: Any, module: Optional[str] = None) -> Optional[bt.Job]:
        """Add one job for a source folder, whatever it holds.

        ``.../Plate/orig`` becomes the job for ``.../Plate``. The settings are
        not checked now; Run says what is missing.

        :param path: the folder, or one of its image files.
        :param module: the module key; chosen from the folder when None.
        :returns: the job, or None when ``path`` is not a folder.
        """
        text = os.path.expanduser(str(path))
        if os.path.isfile(text):
            text = os.path.dirname(text)
        if not os.path.isdir(text):
            self._say("{path} is not a folder.", problem=True, path=text)
            return None
        root = bt._normalised_source(text)
        key = module or bt.suggested_module(root)
        try:
            job = bt._new_job_for_folder(key, root, self._job_dir)
        except (bt.QueueError, OSError) as exc:
            self._say("{folder} was not added: {error}", problem=True,
                      folder=root, error=str(exc).splitlines()[0])
            return None
        self._append(job)
        if bt._snapshot_files(root):
            self._say("This folder was analysed before; use Import template "
                      "to copy its settings.")
        self._changed(job.id)
        return job

    def add_from_screen(self, screen: Any) -> Optional[bt.Job]:
        """Add the module on ``screen``, with its current settings, as a job.

        :param screen: a module screen with a settings model.
        :returns: the job, or None when the screen is not a runnable module.
        """
        from ..chaining import source_key
        from ..cli import INTERACTIVE_ONLY, resolve_module

        module = resolve_module(str(getattr(screen, "app_key", "")))
        model = getattr(screen, "_settings_model", None)
        if module is None or module.key in INTERACTIVE_ONLY or model is None:
            self._say("This screen has no module that a job can run.", problem=True)
            return None
        values = dict(model.collect())
        value = values.get(source_key(module.key))
        first = value[0] if isinstance(value, (list, tuple)) and value else value
        root = bt._normalised_source(first) if first else ""
        if root:
            values[source_key(module.key)] = [root] if isinstance(value, list) else root
        settings_path, base_path = bt._write_job_pair(
            module.key, root or "job", values, self._job_dir)
        name = os.path.basename(root) if root else ""
        job = bt.Job(module=module.key, settings=settings_path, base_settings=base_path,
                     source=root, origin="module",
                     label=f"{module.key} {name}".strip())
        self._append(job)
        self._changed(job.id)
        return job

    def add_template(self, source: Any, project: Any) -> List[bt.Job]:
        """Add one job per module of an analysed project, for a new source.

        :param source: the new source folder; ``.../Plate/orig`` means ``.../Plate``.
        :param project: the analysed spaCR project whose settings are copied.
        :returns: the added jobs, in run order; empty when it was refused (the
            console says why, one line per difference).
        """
        try:
            template = bt._read_template_run(project)
            notes: List[str] = []
            jobs = bt._add_template_jobs(self._queue, template, source,
                                         directory=self._job_dir, notes=notes)
        except bt._TemplateError as exc:
            self._say("{folder} was not added:", problem=True,
                      folder=os.path.basename(str(source).rstrip("/")) or str(source))
            for line in str(exc).splitlines():
                self.console_text.emit("", "  - " + line, True)
            return []
        root = bt._normalised_source(source)
        for job in jobs:
            job.source = root
            job.origin = "template"
            job.base_settings = self._freeze(job)
        for line in notes:
            self.console_text.emit("", line, True)
        self.save()
        self.jobs_changed.emit()
        for job in jobs:
            self.job_changed.emit(job.id)
        return jobs

    def _freeze(self, job: bt.Job) -> str:
        """Copy the job settings file to a ``.base.json`` next to it; return it."""
        path = job.settings_path
        if not path:
            return ""
        base = os.path.splitext(path)[0] + ".base.json"
        try:
            bt._write_template_job_settings(base, bt._read_job_settings(job))
        except Exception:  # noqa: BLE001 - Delta then has no before side
            return ""
        return base

    def add_path(self, path: Any) -> List[bt.Job]:
        """Add what a dropped path means: a queue file, a settings file or a folder.

        :param path: the dropped path.
        :returns: the jobs added.
        """
        text = os.path.expanduser(str(path))
        suffix = os.path.splitext(text)[1].lower()
        if os.path.isfile(text) and suffix in (".json", ".yaml", ".yml"):
            return self.add_queue_file(text)
        if os.path.isfile(text) and suffix == ".csv":
            job = self.add_settings_file(text)
            return [job] if job else []
        job = self.add_folder(text)
        return [job] if job else []

    def add_settings_file(self, path: str, module: Optional[str] = None) -> Optional[bt.Job]:
        """Add one job that runs with a settings file; the settings are copied.

        :param path: a settings CSV or JSON.
        :param module: the module key; read from the file name when None.
        """
        key = module or bt._module_for_snapshot(path)
        job = bt.Job(module=key, settings=str(path), origin="file")
        try:
            bt._adopt_job_file(job, self._job_dir)
            job.label = job.default_label()
            self._append(job)
        except Exception as exc:  # noqa: BLE001 - reported in the console
            self._say("{path} was not added: {error}", problem=True,
                      path=str(path), error=str(exc).splitlines()[0])
            return None
        self._changed(job.id)
        return job

    def add_queue_file(self, path: str) -> List[bt.Job]:
        """Append the jobs of a saved queue file; nothing already queued is replaced.

        :param path: a queue JSON or YAML file.
        """
        try:
            loaded = bt.load_queue(path)
        except bt.QueueError as exc:
            self._say("{path} was not loaded: {error}", problem=True,
                      path=str(path), error=str(exc).splitlines()[0])
            return []
        renamed: Dict[str, str] = {}
        added: List[bt.Job] = []
        for job in loaded.jobs:
            old = job.id
            if self._queue.find(old) is not None:
                job.id = ""
            job.depends_on = [renamed.get(d, d) for d in job.depends_on]
            self._adopt(job)
            self._queue.add(job, validate=False)
            renamed[old] = job.id
            added.append(job)
        self._changed()
        return added

    def duplicate(self, job_id: str) -> Optional[bt.Job]:
        """Copy a job to just below it, never run, with a settings file of its own.

        :param job_id: the job to copy.
        """
        job = self._queue.find(job_id)
        if job is None:
            return None
        clone = job.copy()
        clone.origin = "duplicate"
        clone.label = f"{job.label} (copy)"
        if job.settings_path:
            clone.settings, clone.base_settings = bt._write_job_pair(
                job.module, job.source or "job", bt._read_job_settings(job),
                self._job_dir)
        self._queue.insert(clone, self._queue.index(job_id) + 1, validate=False)
        self._changed(clone.id)
        return clone

    def remove(self, job_id: str) -> bool:
        """Take a job off the queue. A running or waiting job cannot be removed.

        :param job_id: the job.
        """
        job = self._queue.find(job_id)
        if job is None:
            return False
        if self.is_locked(job_id):
            self._say(LOCKED_TIP, problem=True)
            return False
        self._queue.remove(job_id)
        folder = self._job_dir or bt._template_job_folder()
        for file in (job.settings_path, job.base_settings):
            if (file and bt._within(os.path.abspath(file), folder)
                    and not any(file in (o.settings_path, o.base_settings)
                                for o in self._queue.jobs)):
                try:
                    os.remove(file)
                except OSError:
                    pass
        self._changed()
        return True

    # --------------------------------------------------------- reordering ---

    def _closure(self, job_id: str, forward: bool) -> List[str]:
        """The jobs ``job_id`` waits for (or that wait for it), transitively."""
        found: List[str] = []
        todo = [job_id]
        while todo:
            current = todo.pop()
            if forward:
                linked = [o.id for o in self._queue.jobs if current in o.depends_on]
            else:
                job = self._queue.find(current)
                linked = list(job.depends_on) if job is not None else []
            for other in linked:
                if other not in found:
                    found.append(other)
                    todo.append(other)
        return found

    def move(self, job_id: str, new_index: int) -> bool:
        """Move a job to ``new_index``, never ahead of a job it depends on.

        :param job_id: the job.
        :param new_index: the position it should end at.
        :returns: True when the job moved (or already stood there).
        """
        job = self._queue.find(job_id)
        if job is None:
            return False
        if not self.is_editable(job_id):
            self._say(LOCKED_TIP, problem=True)
            return False
        order = [j.id for j in self._queue.jobs]
        order.remove(job_id)
        order.insert(max(0, min(len(order), int(new_index))), job_id)
        position = {jid: n for n, jid in enumerate(order)}
        for dep in self._closure(job_id, forward=False):
            if position.get(dep, -1) > position[job_id]:
                self._say("{first} must run before {second}.", problem=True,
                          first=dep, second=job_id)
                return False
        for after in self._closure(job_id, forward=True):
            if position[after] < position[job_id]:
                self._say("{first} must run before {second}.", problem=True,
                          first=job_id, second=after)
                return False
        if order == [j.id for j in self._queue.jobs]:
            return True
        self._queue.jobs.sort(key=lambda j: position[j.id])
        self._changed()
        return True

    # ----------------------------------------------------------- editing ---

    def set_module(self, job_id: str, key: str) -> bool:
        """Change the module of a job that has not run, keeping its source.

        The settings of one module do not apply to another, so the job gets a
        fresh settings file holding only the source.

        :param job_id: the job.
        :param key: the new module key.
        """
        job = self._queue.find(job_id)
        if job is None or not self.is_editable(job_id):
            return False
        if job.status not in (bt.STATUS_PENDING, bt.STATUS_NOT_RUN):
            self._say("Duplicate the job to run it with another module.", problem=True)
            return False
        fresh = bt._new_job_for_folder(key, job.source or os.getcwd(), self._job_dir,
                                       origin=job.origin or "module")
        job.module = fresh.module
        job.settings = fresh.settings
        job.base_settings = fresh.base_settings
        job.label = fresh.label
        job.error = ""
        self._say("{job} now runs {module}; its settings start from the defaults.",
                  job=job.id, module=module_label(job.module))
        self._changed(job.id)
        return True

    def job_edited(self, job_id: str) -> None:
        """A job settings file changed on a module screen or in the table.

        :param job_id: the job.
        """
        if self._queue.find(job_id) is None:
            return
        self.save()
        self.job_changed.emit(job_id)

    def import_settings(self, job_id: str, project: Any) -> bool:
        """Copy the settings of one module from an analysed project into a job.

        The job keeps its own source folder; paths under the project move to it.

        :param job_id: the job.
        :param project: the analysed spaCR project.
        """
        job = self._queue.find(job_id)
        if job is None or not self.is_editable(job_id):
            return False
        try:
            template = bt._read_template_run(project)
        except bt._TemplateError as exc:
            for line in str(exc).splitlines():
                self.console_text.emit(job_id, line, True)
            return False
        key = job.module
        if key not in template.settings:
            self._say("{folder} has no settings for {module}.", problem=True,
                      folder=os.path.basename(str(project).rstrip("/")),
                      module=module_label(key))
            return False
        from ..settings import SETTINGS_SCHEMA_VERSION, SETTINGS_VERSION_KEY

        values = bt._template_job_settings(template, key, job.source or str(project))
        values.setdefault(SETTINGS_VERSION_KEY, SETTINGS_SCHEMA_VERSION)
        bt._write_template_job_settings(job.settings_path, values)
        for line in bt._missing_paths(key, values, job.source):
            self.console_text.emit(job_id, line, True)
        self._say("Imported the {module} settings of {folder} into {job}.",
                  module=module_label(key), job=job.id,
                  folder=os.path.basename(str(project).rstrip("/")))
        self.job_edited(job_id)
        return True

    def delta_sides(self, job_id: str) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """The resolved settings a job was made with and has now, or None.

        Both sides go through :func:`spacr.batch.resolve_job_settings`, so a
        key the file does not name compares as its default.

        :param job_id: the job.
        """
        job = self._queue.find(job_id)
        if job is None or not job.base_settings or not os.path.isfile(job.base_settings):
            return None
        try:
            before = bt.resolve_job_settings(
                bt.Job(module=job.module, settings=job.base_settings))
            return before, bt.resolve_job_settings(job)
        except Exception:  # noqa: BLE001 - nothing to compare
            return None

    def settings_delta(self, job_id: str) -> List[Any]:
        """The settings that changed since the job was made, as diff rows.

        :param job_id: the job.
        """
        from .settings_diff import diff_settings

        sides = self.delta_sides(job_id)
        return diff_settings(*sides) if sides is not None else []

    def open_job_editor(self, job_id: str):
        """Open a job on its module screen, loaded with the job settings.

        Every change made there is saved to the job settings file as it is
        made, until another job is opened or editing is stopped.

        :param job_id: the job.
        :returns: the module screen, or None when it could not be opened.
        """
        from .screens.batch import _JobEditor

        job = self._queue.find(job_id)
        if job is None or not job.settings_path:
            self._say("That job has no settings file to edit.", problem=True)
            return None
        window = self.parent()
        open_module = getattr(window, "open_module", None)
        screens = getattr(window, "_screens", None)
        if not callable(open_module) or screens is None:
            self._say("A job is edited on its module screen, which needs the "
                      "main spaCR window.", problem=True)
            return None
        try:
            settings = bt._read_job_settings(job)
        except Exception as exc:  # noqa: BLE001 - reported in the console
            self._say("Could not read the job settings: {error}", problem=True,
                      error=str(exc).splitlines()[0])
            return None
        previous = getattr(window, "_batch_job_editor", None)
        if previous is not None:
            previous.stop(window)
        target = open_module(job.module)
        screen = screens.get(target)
        if screen is None or not hasattr(screen, "apply_settings_dict"):
            self._say("The {module} screen could not be opened.", problem=True,
                      module=module_label(job.module))
            return None
        screen.apply_settings_dict(settings)
        screen = screens.get(target, screen)
        editor = _JobEditor(self, job.id, str(getattr(screen, "app_key", target)))
        window._batch_job_editor = editor
        editor.show_on(screen)
        return screen

    # ----------------------------------------------------------- running ---

    def _validate(self, job: bt.Job) -> List[bt.Problem]:
        """Check a job now; the full problem list goes to the console."""
        problems = bt.validate_job(job, self._queue)
        if problems:
            self.console_text.emit(
                job.id, bt.format_problems(problems, title="job check"),
                any(p.is_error for p in problems))
        return [p for p in problems if p.is_error]

    def request_run(self, job_id: str, _group: Optional[int] = None) -> bool:
        """Put a job on the run list; it starts as soon as nothing else runs.

        :param job_id: the job.
        :returns: False when the job is unknown, already waiting, or cannot run
            yet (the console then lists every problem).
        """
        job = self._queue.find(job_id)
        if job is None or self.is_locked(job_id):
            return False
        if self._validate(job):
            self._say("{job} was not started: it needs settings. Every problem "
                      "is listed in the console.", problem=True, job=job_id)
            return False
        if _group is None:
            self._group += 1
            _group = self._group
        self._fifo.append((job_id, _group))
        self._session_total += 1
        self.job_changed.emit(job_id)
        self._pump()
        return True

    def request_run_from(self, job_id: str) -> int:
        """Run this job and every job below it, in order.

        :param job_id: the first job.
        :returns: how many jobs were put on the run list.
        """
        ids = [j.id for j in self._queue.jobs]
        if job_id not in ids:
            return 0
        self._group += 1
        group = self._group
        count = 0
        for jid in ids[ids.index(job_id):]:
            if not self.is_locked(jid) and self.request_run(jid, _group=group):
                count += 1
        return count

    def stop(self, job_id: str) -> bool:
        """Stop a running job, or take a waiting one off the run list.

        Stopping the running job also takes the jobs that were put on the run
        list by the same request off it.

        :param job_id: the job.
        """
        if job_id == self._running:
            for entry in list(self._fifo):
                if entry[1] == self._running_group:
                    self._fifo.remove(entry)
                    self.job_changed.emit(entry[0])
            if self._worker is not None:
                self._worker.request_cancel()
            return True
        for entry in list(self._fifo):
            if entry[0] == job_id:
                self._fifo.remove(entry)
                self.job_changed.emit(job_id)
                return True
        return False

    def pause(self) -> bool:
        """Hold the run list and stop the running job at its next safe point.

        The running job is cancelled safely, so it resumes from its checkpoint
        when it is run again; :meth:`resume` puts it first on the run list.

        :returns: False when already paused or there is nothing to hold.
        """
        if self._paused or not (self._running or self._fifo):
            return False
        self._paused = True
        self._pause_job = self._running
        if self._running and self._worker is not None:
            self._worker.request_cancel("paused")
        self._say("The queue is paused; {job} stops at its next safe point.",
                  job=self._running or "nothing")
        self.jobs_changed.emit()
        return True

    def resume(self) -> bool:
        """Let the held run list go on; the job that was paused starts first.

        :returns: False when the queue was not paused.
        """
        if not self._paused:
            return False
        self._paused = False
        self._pause_job = ""
        self._say("The queue goes on.")
        self.jobs_changed.emit()
        self._pump()
        return True

    def phase(self, job_id: str) -> Dict[str, Any]:
        """The newest ``Progress: n/total`` the job printed.

        :param job_id: the job.
        """
        done, total, text = self._phase.get(job_id, (0, 0, ""))
        return {"done": done, "total": total, "text": text}

    def snapshot(self) -> Dict[str, Any]:
        """The whole queue as plain JSON-serialisable data (for the dashboard).

        Source folders are given by their last name only.
        """
        from .. import __version__ as version

        jobs = []
        for job in self._queue.jobs:
            elapsed = job.elapsed_s
            jobs.append({
                "id": job.id, "label": job.label, "module": job.module,
                "module_label": module_label(job.module),
                "status": job.status,
                "source": os.path.basename(str(job.source).rstrip("/\\")) if job.source else "",
                "started": job.started, "finished": job.finished,
                "elapsed_s": None if elapsed is None else round(float(elapsed), 1),
                "exit_code": job.exit_code, "error": job.error,
                "phase": self.phase(job.id),
                "editable": self.is_editable(job.id),
                "locked": self.is_locked(job.id),
                "waiting": job.id in self.waiting(),
            })
        counts: Dict[str, int] = {}
        for entry in jobs:
            counts[entry["status"]] = counts.get(entry["status"], 0) + 1
        return {"machine": socket.gethostname(), "version": str(version), "seq": 0,
                "running_id": self._running, "paused": self._paused,
                "waiting": self.waiting(), "counts": counts, "jobs": jobs}

    def edit_settings(self, job_id: str, values: Dict[str, Any]) -> List[bt.Problem]:
        """Change settings of an editable job, through the one settings writer.

        Keys must exist for the job module; values are coerced like
        ``spacr-run --set``. Nothing is written when a key or a value is
        wrong. After a write the job is checked and every problem returned
        (the settings stay saved; Run repeats the check).

        :param job_id: the job.
        :param values: ``{setting: value}``; text is coerced to the setting type.
        :returns: the problems; an empty list means all is well.
        """
        from ..cli import SettingsError, coerce_value, resolve_module
        from ..settings import expected_types

        job = self._queue.find(job_id)
        if job is None:
            return [bt.Problem(job_id, bt.ERROR, f"no job {job_id!r}.", "Pick a job in the list.")]
        if not self.is_editable(job_id) or not job.settings_path:
            return [bt.Problem(job_id, bt.ERROR, tr(LOCKED_TIP),
                               "Use Run again to change a finished job.")]
        try:
            current = bt.resolve_job_settings(job)
        except Exception as exc:  # noqa: BLE001 - reported as a problem
            return [bt.Problem(job_id, bt.ERROR, str(exc).splitlines()[0], "Fix the settings file.")]
        module = resolve_module(job.module)
        problems: List[bt.Problem] = []
        coerced: Dict[str, Any] = {}
        for key, raw in dict(values or {}).items():
            if key not in current:
                problems.append(bt.Problem(
                    job_id, bt.ERROR, f"{key!r} is not a setting of {job.module}.",
                    "Use a name from the settings list.", setting=str(key)))
                continue
            if isinstance(raw, str):
                text = raw
            elif isinstance(raw, (list, tuple, dict)):
                text = repr(raw if not isinstance(raw, tuple) else list(raw))
            else:
                text = "none" if raw is None else str(raw)
            try:
                coerced[key] = coerce_value(key, text, current.get(key), expected_types,
                                            module.key if module is not None else "")
            except SettingsError as exc:
                problems.append(bt.Problem(job_id, bt.ERROR, str(exc).splitlines()[0],
                                           "Enter a value of the right type.", setting=str(key)))
        if problems:
            return problems
        if bt._save_job_settings(job, coerced):
            self.job_edited(job_id)
        return list(bt.validate_job(job, self._queue))

    def _pump(self) -> None:
        """Start the next waiting job when nothing runs."""
        while (not self._running and self._fifo and not self._closing
               and not self._paused):
            job_id, group = self._fifo.pop(0)
            job = self._queue.find(job_id)
            if job is None:
                continue
            self._launch(job, group)
            if self._threaded:
                break

    def _launch(self, job: bt.Job, group: int) -> None:
        """Run ``job`` on a worker thread (or here, unthreaded)."""
        from ..errors import RunLedger

        job.reset()
        self._acquire_lock()
        self._running = job.id
        self._running_group = group
        self._offsets[job.id] = 0
        self._worker_error = ""
        self._box = {}
        if self._ledger is None:
            self._ledger = RunLedger("queue:job queue", logger=bt.LOG)
        source = os.path.basename(job.source) if job.source else ""
        self.topic.emit(job.id, f"{job.id} · {module_label(job.module)}"
                                + (f" · {source}" if source else ""))
        self.running_changed.emit(job.id)
        self.job_changed.emit(job.id)
        total = len(self._queue)

        def _work(payload: Dict[str, Any]) -> None:
            """Run one job. Off the GUI thread."""
            payload["reason"] = bt.run_job(
                job, self._queue, index=self._queue.index(job.id) + 1, total=total,
                log_root=self.log_root(), runner=self._runner or bt.subprocess_runner,
                ledger=self._ledger, on_progress=self._relay_progress,
                persist=lambda: None)

        if not self._threaded:
            ok = True
            try:
                _work(self._box)
            except Exception as exc:  # noqa: BLE001 - reported in the console
                self._worker_error = str(exc)
                ok = False
            self._on_job_settled(ok)
            return
        from .bridge import make_thread

        thread, worker = make_thread(_work, self._box, app_key="batch")
        self._jobs.append((thread, worker))
        self._thread, self._worker = thread, worker
        worker.error.connect(self._on_worker_error_text, Qt.QueuedConnection)
        worker.finished.connect(self._on_job_settled, Qt.QueuedConnection)
        thread.finished.connect(self._retire_finished)
        thread.start()

    def _relay_progress(self, progress: "bt.Progress") -> None:
        """Hop a progress report onto the GUI thread."""
        if QThread.currentThread() is self.thread():
            self._on_progress(progress)
        else:
            self._progress_relayed.emit(progress)

    def _on_progress(self, progress: "bt.Progress") -> None:
        """One transition of the running job. GUI thread: save and tell the screen."""
        self.save()
        if progress.job_id:
            self.job_changed.emit(progress.job_id)
        self._report_to_jobs_window(progress)

    def _report_to_jobs_window(self, progress: "bt.Progress") -> None:
        """Show the run list on the batch row of the Jobs window."""
        from .bridge import _registered_handle

        handle = _registered_handle(self._worker)
        if handle is None:
            return
        done = self._session_done
        handle.progress = (int(done), int(max(self._session_total, done + 1)))
        if progress.message:
            handle.last_line = str(progress.message).strip()[:200]
        handle.changed.emit()

    def _on_worker_error_text(self, text: str) -> None:
        """Keep the last line of a worker failure for the settle step."""
        self._worker_error = (text or "").strip().splitlines()[-1] if text else "unknown error"

    def _on_job_settled(self, ok: bool = True) -> None:
        """Finish the job that ran. Always on the GUI thread."""
        self.settled_thread = QThread.currentThread()
        job = self._queue.find(self._running) if self._running else None
        self.poll_log()
        if job is not None:
            if job.status == bt.STATUS_RUNNING:
                if self._worker_error:
                    job.status = bt.STATUS_FAILED
                    job.error = self._worker_error
                else:
                    job.status = bt.STATUS_NOT_RUN
                    job.error = "cancelled safely; run this job again to resume"
            self._session_done += 1
            if job.status == bt.STATUS_FAILED:
                self.console_text.emit(job.id, job.error or "failed", True)
                self._consecutive += 1
            elif job.status == bt.STATUS_SUCCESS:
                self._consecutive = 0
                self._say("{job} finished in {time}.", job=job.id,
                          time=bt.fmt_duration(job.duration_s))
                if job.is_partial:
                    self.console_text.emit(job.id, "PARTIAL: " + job.error, True)
            elif job.status == bt.STATUS_SKIPPED:
                self.console_text.emit(job.id, job.error, True)
            elif job.status == bt.STATUS_NOT_RUN:
                self._say("{job} stopped; run it again to resume.", job=job.id)
        finished = self._running
        if (self._paused and finished == self._pause_job and job is not None
                and job.status == bt.STATUS_NOT_RUN):
            self._fifo.insert(0, (finished, self._running_group))
            self._session_done = max(0, self._session_done - 1)
        self._pause_job = ""
        self._offsets.pop(finished, None)
        self._running = ""
        self._running_group = 0
        if self._consecutive >= _MAX_FAILURES_IN_A_ROW and self._fifo:
            self._fifo.clear()
            self._say("{count} jobs failed in a row, so the waiting jobs were "
                      "taken off the run list.", problem=True, count=self._consecutive)
            self._consecutive = 0
        if not self._fifo:
            self._session_done = self._session_total = 0
        if not self._fifo and not self._paused:
            self._release_lock()
        self.save()
        self.running_changed.emit("")
        self.job_changed.emit(finished)
        if not self._closing:
            self._pump()

    def poll_log(self) -> None:
        """Send the new text of the running job's log to the console."""
        job = self._queue.find(self._running) if self._running else None
        if job is None or not job.log_path or not os.path.isfile(job.log_path):
            return
        start = self._offsets.get(job.id, 0)
        try:
            with open(job.log_path, "rb") as handle:
                handle.seek(start)
                raw = handle.read()
        except OSError:
            return
        if not raw:
            return
        self._offsets[job.id] = start + len(raw)
        text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        for match in PROGRESS_RE.finditer(text):
            line_end = text.find("\n", match.end())
            line = text[text.rfind("\n", 0, match.start()) + 1:
                        len(text) if line_end < 0 else line_end]
            self._phase[job.id] = (int(match.group(1)), int(match.group(2)), line.strip()[:200])
        self.console_text.emit(job.id, text, False)

    def lock_path(self) -> str:
        """The lock file the process that runs jobs holds."""
        return os.path.join(os.path.dirname(self.path()), "job_queue.lock")

    def _acquire_lock(self) -> None:
        """Hold the queue lock while jobs run, so other spaCR processes can see it."""
        if self._lock is not None:
            return
        from ..queue_lock import QueueLock

        lock = QueueLock(self.lock_path())
        if lock.acquire():
            self._lock = lock
        else:
            self._say("Another spaCR is running the queue (process {pid}).",
                      problem=True, pid=lock.owner_pid())

    def _release_lock(self) -> None:
        """Let go of the queue lock."""
        if self._lock is not None:
            self._lock.release()
            self._lock = None

    def _retire_finished(self) -> None:
        """Release the threads that have stopped. A bound method, on purpose."""
        from .bridge import thread_has_stopped

        self._jobs = [(t, w) for (t, w) in self._jobs if not thread_has_stopped(t)]
        if self._thread is not None and thread_has_stopped(self._thread):
            self._thread = None
            self._worker = None

    def active_threads(self) -> int:
        """How many worker threads are still winding down."""
        return len(self._jobs)

    def shutdown(self) -> None:
        """Stop what runs, forget what waits and write the queue. Never terminates."""
        from .bridge import drain_thread

        self._closing = True
        self._fifo.clear()
        if self._worker is not None:
            try:
                self._worker.request_cancel("spaCR is closing")
            except RuntimeError:
                pass
        for thread, worker in list(self._jobs):
            try:
                drain_thread(thread, worker, timeout_ms=1500)
            except (AttributeError, RuntimeError):
                continue
        self._jobs.clear()
        self._thread = self._worker = None
        job = self._queue.find(self._running) if self._running else None
        if job is not None and job.status == bt.STATUS_RUNNING:
            job.status = bt.STATUS_NOT_RUN
            job.error = _RESTART_NOTE
        self._running = ""
        self._timer.stop()
        self._release_lock()
        self.save()

    def _changed(self, job_id: str = "") -> None:
        """Save, then tell the screen the list (and one job) changed."""
        self.save()
        self.jobs_changed.emit()
        if job_id:
            self.job_changed.emit(job_id)
