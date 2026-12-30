"""``spacr.batch`` — stack arbitrary module+settings jobs into one queue and
run them unattended.

The Plate Queue (:mod:`spacr.qt.plate_queue`) chains *plates* through *one*
pipeline with *one* settings dict.

This module is the other axis. It holds a queue of arbitrary ``(module,
settings)`` jobs in any order: ``Mask → Measure → Classify (CV) → Classify
(ML)``, then the same four again with a different diameter, then a fifth
plate's Mask.

A queued job **is** a ``spacr-run`` invocation. Nothing here re-implements
module dispatch or settings loading: :mod:`spacr.cli` owns the module registry,
the settings loader, the ``--set`` coercion and the exit-code contract (0 ok, 1
the module raised, 2 bad arguments or settings), and this module drives it. The
queue's own result is a :class:`spacr.errors.RunLedger`, stamped next to the
queue file, and each job's :func:`spacr.errors.read_run_status` stamp is read
back so a job that exited 0 having silently skipped 40 fields is reported as
*partial* rather than as a success.

Behaviour for unattended runs:

* **Every job is validated when it is added, not when it runs.**
  :func:`validate_queue` reports *all* problems at once and :func:`run_queue`
  refuses to start while any of them is an error.
* **State is persisted after every transition, atomically.** A machine that
  reboots mid-queue is resumed with :func:`resume_queue`, not restarted. The
  file is written to a temp name and ``os.replace``\\ d, so a crash cannot
  leave a truncated queue file.
* **A job whose dependency failed is skipped, not run.** Measure after a failed
  Mask produces a database that looks like a real result. ``skipped``
  (deliberately not run), ``failed`` and ``not_run`` (the queue halted before
  reaching it) are three different things and stay that way.
* **Repeated failures halt the queue.** Under continue-on-error,
  ``max_consecutive_failures`` (3 by default) halts the queue after that many
  failures in a row and records the reason.
* **Per-job logs go to their own file** — one interleaved log from twelve
  overnight jobs is unreadable — and the path is on the job record.

Template runs: a finished run folder records the settings of every module that
ran on it in ``<run>/settings/``. :func:`_read_template_run` reads them as a
template; :func:`_add_template_jobs` turns a new image folder into one job per
template module, with the template settings unchanged except the source folder
and every output path that lay inside the template run, and a later module
(Measure) chained to the output of the earlier one (Mask) through the port
bindings of :mod:`spacr.chaining`. A folder becomes jobs only when
:func:`_check_template_folder` finds no difference from the template: file
names, channels, z planes, image size and pixel type, and every error
:func:`spacr.validate.validate_settings` reports. These helpers serve the
Job queue and are not part of the public API.

Concurrency: jobs run **strictly one at a time**. They compete for one GPU, and
two Cellpose jobs on one card can run out of CUDA memory. There is no
``max_workers`` option; to use two cards, run two queues in two processes.

Import cost: this module imports only the standard library plus
:mod:`spacr.cli`, :mod:`spacr.errors` and :mod:`spacr.validate`, all of which
are torch-free. A queue file can be read, validated and planned on a login
node without a GPU stack — the pipeline itself is only imported inside the
subprocess that runs a job.

Typical use::

    from spacr.batch import Job, Queue, run_queue, save_queue

    q = Queue(name='overnight')
    q.add(Job(module='mask',    settings='/data/p1/settings/mask.csv'))
    q.add(Job(module='measure', settings='/data/p1/settings/measure.csv',
              depends_on=['mask-1']))
    save_queue(q, '/data/overnight.queue.json')
    result = run_queue(q, path='/data/overnight.queue.json')
    print(result.summary())
"""
from __future__ import annotations

import json
import logging
import os
from .project_layout import merged_dir as _layout_merged_dir
import re
import subprocess
import sys
import tempfile
import uuid
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .cancellation import (
    PipelineCancelled,
    current_token,
)
from .cancellation import (
    checkpoint as cancellation_checkpoint,
)
from .cli import (
    EXIT_OK,
    EXIT_USAGE,
    EXIT_WAITING,
    INTERACTIVE_ONLY,
    SettingsError,
    _in_its_own_era,
    _record_overrides,
    apply_overrides,
    load_settings_file,
    module_defaults,
    resolve_module,
)
from .errors import DB_SUFFIXES, RUN_STATUS_SUFFIX, RunLedger, SpacrError, read_run_status
from .validate import ERROR, WARNING, validate_settings

__all__ = [
    'QUEUE_FORMAT',
    'STATUS_PENDING',
    'STATUS_RUNNING',
    'STATUS_SUCCESS',
    'STATUS_FAILED',
    'STATUS_SKIPPED',
    'STATUS_NOT_RUN',
    'ALL_STATUSES',
    'RESUMABLE_STATUSES',
    'ON_ERROR_CHOICES',
    'QueueError',
    'fmt_duration',
    'classify_failure',
    'Problem',
    'format_problems',
    'Job',
    'Queue',
    'Progress',
    'QueueResult',
    'load_queue',
    'save_queue',
    'validate_job',
    'validate_queue',
    'plan',
    'resolve_job_settings',
    'job_command',
    'subprocess_runner',
    'inprocess_runner',
    'run_queue',
    'run_job',
    'runnable_modules',
    'suggested_module',
    'resume_queue',
]

LOG = logging.getLogger('spacr.batch')

#: On-disk format version of the queue file. Bumped only for a breaking
#: change; :func:`load_queue` refuses a newer one rather than guessing.
QUEUE_FORMAT = 1


#: Never attempted; still runnable.
STATUS_PENDING = 'pending'
#: Currently executing. Persisted, so a crash leaves evidence of where.
STATUS_RUNNING = 'running'
#: Exited 0. May still be *partial* — see :attr:`Job.run_status`.
STATUS_SUCCESS = 'success'
#: Ran and failed.
STATUS_FAILED = 'failed'
#: Deliberately not run because something it depends on did not succeed.
STATUS_SKIPPED = 'skipped'
#: The queue halted before reaching it. Distinct from ``skipped``: nothing is
#: wrong with this job, it simply never got its turn.
STATUS_NOT_RUN = 'not_run'

ALL_STATUSES: Tuple[str, ...] = (
    STATUS_PENDING, STATUS_RUNNING, STATUS_SUCCESS,
    STATUS_FAILED, STATUS_SKIPPED, STATUS_NOT_RUN,
)

#: Statuses :func:`resume_queue` will pick up and run.
RESUMABLE_STATUSES: Tuple[str, ...] = (STATUS_PENDING, STATUS_NOT_RUN)

ON_ERROR_CHOICES: Tuple[str, ...] = ('continue', 'stop')

_RULE = '=' * 78


class QueueError(SpacrError):
    """The queue itself is wrong — a bad job, a cycle, a refused start.

    A subclass of :class:`spacr.errors.SpacrError` so ``except SpacrError``
    catches it alongside everything else spaCR raises deliberately.
    """


def _now_iso() -> str:
    """Current UTC time as an ISO-8601 string, microseconds kept.

    Seconds resolution (what :mod:`spacr.errors` uses for its stamps) would
    round a 0.4 s job to a 0 s job, and per-job durations are part of the
    deliverable here.
    """
    return datetime.now(timezone.utc).isoformat()


def _parse_iso(text: Any) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp written by :func:`_now_iso`, or None."""
    if not isinstance(text, str) or not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _elapsed_s(started: Any, finished: Any) -> Optional[float]:
    """Seconds between two :func:`_now_iso` stamps, or None if either is missing."""
    start, end = _parse_iso(started), _parse_iso(finished)
    if start is None or end is None:
        return None
    return (end - start).total_seconds()


def fmt_duration(seconds: Optional[float]) -> str:
    """Format a duration in seconds as a short string.

    :param seconds: elapsed seconds, or None when the job never finished.
    :returns: ``'—'``, ``'42.1s'``, ``'7m 12s'`` or ``'7h 41m'``.
    """
    if seconds is None:
        return '—'
    seconds = float(seconds)
    if seconds < 60:
        return f'{seconds:.1f}s'
    if seconds < 3600:
        return f'{int(seconds // 60)}m {int(seconds % 60):02d}s'
    return f'{int(seconds // 3600)}h {int((seconds % 3600) // 60):02d}m'




@dataclass(frozen=True)
class Problem:
    """One thing wrong with a job or with the queue.

    Deliberately the same shape as :class:`spacr.validate.Problem` — severity,
    message, fix — plus the ``job_id`` needed to say *which* of twelve jobs is
    at fault. Problems produced by :func:`spacr.validate.validate_settings`
    are wrapped into this, not re-invented.

    :param job_id: id of the offending job; ``''`` for a queue-level problem.
    :param severity: ``'error'`` (the queue must not start) or ``'warning'``.
    :param message: what is wrong, in the user's terms.
    :param fix: the corrective action.
    :param setting: the settings key at fault, when there is one.
    """

    job_id: str
    severity: str
    message: str
    fix: str
    setting: str = ''

    @property
    def is_error(self) -> bool:
        """True when this problem must stop the queue from starting."""
        return self.severity == ERROR

    def __str__(self) -> str:
        """Render the problem message followed by its corrective action."""
        where = f'{self.job_id}: ' if self.job_id else ''
        key = f'[{self.setting}] ' if self.setting else ''
        return f'{where}{key}{self.message}\n    fix: {self.fix}'


def format_problems(problems: Sequence[Problem], title: str = 'queue check') -> str:
    """Render every problem at once, errors first.

    All problems are listed, not only the first.

    :param problems: what :func:`validate_queue` returned.
    :param title: heading for the block.
    :returns: the report as one string, no trailing newline.
    """
    errors = [p for p in problems if p.is_error]
    warnings = [p for p in problems if not p.is_error]
    lines = [f'{title}: {len(errors)} error(s), {len(warnings)} warning(s)']
    if not problems:
        return f'{title}: no problems found — every job is runnable.'
    if errors:
        lines.append('')
        lines.append('ERRORS — the queue will not start until these are fixed:')
        for problem in errors:
            lines.append(f'  {problem}')
    if warnings:
        lines.append('')
        lines.append('WARNINGS — the queue will run, but check these:')
        for problem in warnings:
            lines.append(f'  {problem}')
    return '\n'.join(lines)




@dataclass
class Job:
    """One ``spacr-run`` invocation, with its place in the queue's history.

    :param module: module key or alias understood by
        :func:`spacr.cli.resolve_module` — ``'mask'``, ``'measure'``,
        ``'ml_analyze'``, ...
    :param settings: path to a settings CSV/JSON (what ``spacr-run
        --settings`` takes), or an inline settings dict for a job that has no
        file of its own.
    :param id: unique, human-typable identifier. Left empty,
        :meth:`Queue.add` assigns one like ``'mask-1'``.
    :param label: what to show a human; defaults to ``module @ src``.
    :param overrides: ``key=value`` strings applied on top of ``settings``,
        exactly like ``spacr-run --set``. This is how "the same four jobs
        again with a different diameter" is written without copying four
        settings files. A mapping is accepted and normalised.
    :param depends_on: ids of jobs that must succeed first. A job whose
        dependency failed is *skipped*, never run.
    :param status: one of :data:`ALL_STATUSES`.
    :param started: ISO-8601 UTC start time, or ``''``.
    :param finished: ISO-8601 UTC end time, or ``''``.
    :param exit_code: the process exit code — 0 ok, 1 the module raised,
        2 bad settings (:mod:`spacr.cli`'s contract).
    :param error: one-line explanation of a failure or a skip.
    :param log_path: this job's own log file.
    :param run_status: the job's :func:`spacr.errors.read_run_status` verdict,
        summarised — ``None`` when the job stamped nothing.
    :param source: the source folder (project root) the job runs on; shown on
        the Job queue row. ``''`` for a job that never named one.
    :param base_settings: path to the frozen settings the job was made with,
        the "before" side of the Job queue Delta.
    :param origin: how the job was made: ``'folder'``, ``'template'``,
        ``'module'``, ``'duplicate'`` or ``'file'``. Display only.
    """

    module: str
    settings: Union[str, Dict[str, Any]] = ''
    id: str = ''
    label: str = ''
    overrides: Union[List[str], Dict[str, Any]] = field(default_factory=list)
    depends_on: List[str] = field(default_factory=list)
    status: str = STATUS_PENDING
    started: str = ''
    finished: str = ''
    exit_code: Optional[int] = None
    error: str = ''
    log_path: str = ''
    run_status: Optional[Dict[str, Any]] = None
    source: str = ''
    base_settings: str = ''
    origin: str = ''


    @property
    def override_args(self) -> List[str]:
        """``overrides`` normalised to the ``key=value`` strings ``--set`` takes."""
        if isinstance(self.overrides, dict):
            return [f'{k}={v}' for k, v in self.overrides.items()]
        return [str(item) for item in (self.overrides or [])]

    @property
    def settings_path(self) -> str:
        """The settings file path, or ``''`` when the job carries a dict."""
        return self.settings if isinstance(self.settings, str) else ''

    @property
    def duration_s(self) -> Optional[float]:
        """Wall-clock seconds the job took, or None if it never finished."""
        return _elapsed_s(self.started, self.finished)

    @property
    def elapsed_s(self) -> Optional[float]:
        """Seconds the job has taken, counting up while it is still running.

        :returns: :attr:`duration_s` once it has finished, the time since it
            started while it is running, else None.
        """
        if self.duration_s is not None:
            return self.duration_s
        start = _parse_iso(self.started)
        if self.status == STATUS_RUNNING and start is not None:
            now = datetime.now(timezone.utc)
            return max(0.0, (now - start).total_seconds())
        return None

    @property
    def is_partial(self) -> bool:
        """True when the job exited 0 but its own ledger says items failed.

        Example: a Measure run that processed 344 of 384 wells exits 0.
        """
        if not isinstance(self.run_status, dict):
            return False
        return int(self.run_status.get('n_failed', 0) or 0) > 0

    def default_label(self) -> str:
        """A readable label derived from the module and its ``src``."""
        target = ''
        if isinstance(self.settings, dict):
            src = self.settings.get('src')
            target = str(src) if src else ''
        elif self.settings:
            target = os.path.basename(str(self.settings))
        return f'{self.module} {target}'.strip()


    def to_dict(self) -> Dict[str, Any]:
        """Return the job as a JSON-serialisable dict, in a stable key order."""
        return OrderedDict((
            ('id', self.id),
            ('module', self.module),
            ('label', self.label),
            ('source', self.source),
            ('base_settings', self.base_settings),
            ('origin', self.origin),
            ('settings', self.settings),
            ('overrides', self.override_args),
            ('depends_on', list(self.depends_on)),
            ('status', self.status),
            ('started', self.started),
            ('finished', self.finished),
            ('exit_code', self.exit_code),
            ('error', self.error),
            ('log_path', self.log_path),
            ('run_status', self.run_status),
        ))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'Job':
        """Rebuild a job from :meth:`to_dict`, tolerating a hand-edited file.

        Every field has a default and unknown keys are ignored, so a user can
        delete the bookkeeping (``status``, ``started``, ...) from a queue file
        and still have it load.

        :param data: one entry of the queue file's ``jobs`` list.
        :raises QueueError: when ``data`` is not a mapping with a ``module``.
        """
        if not isinstance(data, Mapping):
            raise QueueError(
                f'a job entry is a {type(data).__name__}, not an object.\n'
                f'  Each entry of "jobs" must be {{"module": ..., "settings": ...}}.')
        module = data.get('module')
        if not isinstance(module, str) or not module.strip():
            raise QueueError(
                f'a job entry has no "module": {dict(data)!r}\n'
                f'  Every job needs a module key, e.g. "module": "mask".')
        status = data.get('status') or STATUS_PENDING
        if status not in ALL_STATUSES:
            raise QueueError(
                f'job {data.get("id", "?")!r} has status {status!r}, which is not one of '
                f'{", ".join(ALL_STATUSES)}.')
        depends = data.get('depends_on') or []
        if isinstance(depends, str):
            depends = [depends]
        overrides = data.get('overrides') or []
        return cls(
            module=module.strip(),
            settings=data.get('settings') or '',
            id=str(data.get('id') or ''),
            label=str(data.get('label') or ''),
            source=str(data.get('source') or ''),
            base_settings=str(data.get('base_settings') or ''),
            origin=str(data.get('origin') or ''),
            overrides=overrides if isinstance(overrides, (list, dict)) else [str(overrides)],
            depends_on=[str(d) for d in depends],
            status=status,
            started=str(data.get('started') or ''),
            finished=str(data.get('finished') or ''),
            exit_code=data.get('exit_code'),
            error=str(data.get('error') or ''),
            log_path=str(data.get('log_path') or ''),
            run_status=data.get('run_status') if isinstance(data.get('run_status'), dict) else None,
        )

    def reset(self) -> 'Job':
        """Clear the bookkeeping so the job can run again. Returns ``self``."""
        self.status = STATUS_PENDING
        self.started = ''
        self.finished = ''
        self.exit_code = None
        self.error = ''
        self.run_status = None
        return self

    def copy(self, **changes: Any) -> 'Job':
        """Return a fresh, never-run copy of this job with ``changes`` applied.

        Used by the GUI's "Duplicate" button.
        """
        data = dict(self.to_dict())
        data.update(changes)
        clone = Job.from_dict(data)
        clone.reset()
        if 'id' not in changes:
            clone.id = ''
        return clone


@dataclass
class Queue:
    """An ordered list of :class:`Job`\\ s, run one at a time, top to bottom.

    :param jobs: the jobs, in the order they will run.
    :param created: ISO-8601 UTC creation time.
    :param name: what to call this queue in the summary and log folder.
    """

    jobs: List[Job] = field(default_factory=list)
    created: str = field(default_factory=_now_iso)
    name: str = 'queue'


    def __len__(self) -> int:
        """Return the number of jobs currently in the queue."""
        return len(self.jobs)

    def __iter__(self):
        """Iterate over the jobs in queue order."""
        return iter(self.jobs)

    @property
    def ids(self) -> List[str]:
        """Every job id, in run order."""
        return [job.id for job in self.jobs]

    def find(self, job_id: str) -> Optional[Job]:
        """Return the job with ``job_id``, or None.

        :param job_id: unique queue job identifier to find.
        """
        for job in self.jobs:
            if job.id == job_id:
                return job
        return None

    def index(self, job_id: str) -> int:
        """Position of ``job_id`` in run order, or ``-1``.

        :param job_id: unique queue job identifier to locate.
        """
        for i, job in enumerate(self.jobs):
            if job.id == job_id:
                return i
        return -1


    def mint_id(self, module: str) -> str:
        """Return an unused, human-typable id for a job of ``module``.

        :param module: module name used as the identifier's readable stem.
        """
        base = re.sub(r'[^a-z0-9_]+', '-', str(module).strip().lower()) or 'job'
        n = 1
        taken = set(self.ids)
        while f'{base}-{n}' in taken:
            n += 1
        return f'{base}-{n}'

    def add(self, job: Job, validate: bool = True) -> Job:
        """Validate ``job`` and append it to the queue.

        :param job: the job to add; its ``id`` and ``label`` are filled in
            when empty.
        :param validate: set False only when deliberately building an invalid
            queue (loading a hand-edited file, for instance, which reports its
            problems through :func:`validate_queue` instead of raising).
        :returns: the job, now owned by this queue.
        :raises QueueError: when the job cannot run — an unknown or GUI-only
            module, an unreadable settings file, a bad override, a duplicate
            id, or a dependency that is not already in the queue.
        """
        if not job.id:
            job.id = self.mint_id(job.module)
        elif self.find(job.id) is not None:
            raise QueueError(
                f'a job with id {job.id!r} is already in this queue.\n'
                f'  Job ids must be unique — they are how depends_on refers to a job.')
        if not job.label:
            job.label = job.default_label()
        if validate:
            problems = validate_job(job, self)
            errors = [p for p in problems if p.is_error]
            if errors:
                raise QueueError(
                    f'job {job.id!r} cannot be added:\n' +
                    '\n'.join(f'  {p}' for p in errors))
        self.jobs.append(job)
        return job

    def insert(self, job: Job, index: int, validate: bool = True) -> Job:
        """Add ``job`` like :meth:`add`, but at position ``index``.

        :param job: the job to add.
        :param index: where it goes; clamped to the queue.
        :param validate: as for :meth:`add`.
        :returns: the job, now owned by this queue.
        """
        self.add(job, validate=validate)
        self.jobs.remove(job)
        self.jobs.insert(max(0, min(len(self.jobs), int(index))), job)
        return job

    def remove(self, job_id: str) -> bool:
        """Remove ``job_id`` and drop it from every other job's ``depends_on``.

        :param job_id: unique identifier of the job to remove.

        Leaving a dangling dependency behind would silently skip the jobs that
        referred to it, so the reference is cleaned up here.

        :returns: True when a job was removed.
        """
        job = self.find(job_id)
        if job is None:
            return False
        self.jobs.remove(job)
        for other in self.jobs:
            if job_id in other.depends_on:
                other.depends_on = [d for d in other.depends_on if d != job_id]
        return True

    def move(self, job_id: str, offset: int) -> int:
        """Move ``job_id`` ``offset`` places (negative is earlier).

        :param job_id: unique identifier of the job to reposition.
        :param offset: relative number of queue positions to move.
        :returns: the job's new index, or ``-1`` when it is not in the queue.
        """
        i = self.index(job_id)
        if i < 0:
            return -1
        j = max(0, min(len(self.jobs) - 1, i + int(offset)))
        if i != j:
            self.jobs.insert(j, self.jobs.pop(i))
        return j

    def reset(self) -> 'Queue':
        """Clear every job's bookkeeping so the whole queue runs again."""
        for job in self.jobs:
            job.reset()
        return self

    def counts(self) -> "OrderedDict[str, int]":
        """Jobs per status, in :data:`ALL_STATUSES` order."""
        out: "OrderedDict[str, int]" = OrderedDict((s, 0) for s in ALL_STATUSES)
        for job in self.jobs:
            out[job.status] = out.get(job.status, 0) + 1
        return out


    def to_dict(self) -> Dict[str, Any]:
        """Return the whole queue as a JSON-serialisable dict."""
        return OrderedDict((
            ('spacr_queue', QUEUE_FORMAT),
            ('name', self.name),
            ('created', self.created),
            ('jobs', [job.to_dict() for job in self.jobs]),
        ))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'Queue':
        """Rebuild a queue from :meth:`to_dict` or from a hand-written file.

        :param data: serialized or hand-written queue mapping to rebuild.
        :raises QueueError: when the document is not a queue, is a format from
            the future, or holds a job entry that cannot be read.
        """
        if not isinstance(data, Mapping):
            raise QueueError(
                f'a queue file must hold an object, not a {type(data).__name__}.')
        version = data.get('spacr_queue', QUEUE_FORMAT)
        try:
            version = int(version)
        except (TypeError, ValueError):
            raise QueueError(
                f'"spacr_queue" must be a version number, got {version!r}.'
            ) from None
        if version > QUEUE_FORMAT:
            raise QueueError(
                f'this queue file is format {version}, but this spaCR version reads '
                f'format {QUEUE_FORMAT}.\n  Upgrade spaCR, or write the queue again '
                f'from this version.')
        raw_jobs = data.get('jobs')
        if raw_jobs is None:
            raw_jobs = []
        if not isinstance(raw_jobs, (list, tuple)):
            raise QueueError('"jobs" must be a list of job objects.')
        queue = cls(jobs=[], created=str(data.get('created') or _now_iso()),
                    name=str(data.get('name') or 'queue'))
        for entry in raw_jobs:
            job = Job.from_dict(entry)
            if not job.id:
                job.id = queue.mint_id(job.module)
            if not job.label:
                job.label = job.default_label()
            queue.jobs.append(job)
        return queue




def _atomic_write(path: Union[str, os.PathLike], text: str) -> Path:
    """Write ``text`` to ``path`` so a crash can never truncate the target.

    The bytes go to a sibling temp file, are flushed and ``fsync``\\ ed, and
    only then replace the target with :func:`os.replace`, which is atomic on
    every platform spaCR runs on. A machine that dies at any point leaves the
    *previous* queue file intact — a half-written one would lose the record of
    which of twelve jobs had already run, which is worse than losing nothing.

    :param path: destination file.
    :returns: the written path.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f'{target.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}')
    try:
        with open(tmp, 'w', encoding='utf-8') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
    return target


def save_queue(queue: Queue, path: Union[str, os.PathLike]) -> Path:
    """Write ``queue`` to ``path`` atomically, as indented JSON.

    JSON rather than a bespoke format because it is stdlib (no PyYAML on a
    compute node), because :mod:`spacr.errors` already persists its stamps this
    way, and because indented JSON can be edited in a text editor.

    :param queue: the queue to persist.
    :param path: destination file.
    :returns: the written path.
    """
    return _atomic_write(path, json.dumps(queue.to_dict(), indent=2) + '\n')


def load_queue(path: Union[str, os.PathLike]) -> Queue:
    """Read a queue file written by :func:`save_queue`, or hand-written.

    :param path: the queue file.
    :returns: the :class:`Queue`.
    :raises QueueError: when the file is missing or is not a queue; the message
        is one sentence.
    """
    target = Path(path)
    if not target.exists():
        raise QueueError(f'queue file not found: {target}')
    if target.is_dir():
        raise QueueError(f'{target} is a folder, not a queue file.')
    try:
        text = target.read_text(encoding='utf-8')
    except OSError as exc:
        raise QueueError(f'could not read {target}: {exc}') from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise QueueError(
            f'{target} is not valid JSON: {exc}\n'
            f'  A queue file looks like {{"spacr_queue": 1, "jobs": [...]}}.') from exc
    return Queue.from_dict(data)




def _src_values(settings: Mapping[str, Any]) -> List[str]:
    """``src`` normalised to a list of strings.

    Read by ``spacr.portable_paths._parse_path_list``, the same reader
    :func:`spacr.validate._src_values` and ``spacr.utils.normalize_src_path``
    use, so a pasted list of plates is split the same way everywhere.
    """
    from .portable_paths import _parse_path_list

    src = settings.get('src')
    if isinstance(src, (list, tuple)):
        src = [v for v in src if isinstance(v, (str, os.PathLike))]
    elif not isinstance(src, str):
        return []
    return [str(v) for v in _parse_path_list(src)]


def _within(path: str, root: str) -> bool:
    """True when ``path`` is ``root`` or lives underneath it."""
    try:
        p = os.path.normpath(os.path.abspath(str(path)))
        r = os.path.normpath(os.path.abspath(str(root)))
    except (TypeError, ValueError):
        return False
    return p == r or p.startswith(r + os.sep)


def _looks_like_path(value: Any) -> bool:
    """True when a settings value is plausibly a filesystem path.

    Keeps ``cell_mask_dim='4'`` (a real type error) from being mistaken for a
    path that some upstream job might create.
    """
    if not isinstance(value, str) or not value.strip():
        return False
    return (os.sep in value or bool(os.altsep and os.altsep in value)
            or value.startswith('~')
            or bool(os.path.splitext(value)[1]))


def resolve_job_settings(job: Job) -> Dict[str, Any]:
    """Build the settings dict this job's module will actually receive.

    Layered exactly as ``spacr-run`` layers them — module defaults, then the
    settings file (or the inline dict) read under today's setting names, then
    the ``--set`` overrides — using :mod:`spacr.cli`'s own loader, migration
    and coercion so a value the CLI accepts is a value the queue accepts.

    :param job: the job.
    :returns: the resolved settings.
    :raises SettingsError: on an unknown module, an unreadable settings file,
        an unknown override key or an uncoercible override value.
    """
    module = resolve_module(job.module)
    if module is None:
        raise SettingsError(f'unknown module {job.module!r}.')
    resolved = module_defaults(module)
    if isinstance(job.settings, Mapping):
        resolved.update(_in_its_own_era(deepcopy(dict(job.settings)),
                                        resolved))
    elif isinstance(job.settings, str) and job.settings.strip():
        resolved.update(_in_its_own_era(load_settings_file(job.settings),
                                        resolved))
    apply_overrides(resolved, job.override_args, module)
    _record_overrides(resolved, job.override_args)
    return resolved


def _upstream_roots(job: Job, queue: Optional[Queue]) -> List[str]:
    """Folders an upstream job of ``job`` writes into.

    Used to tell "this input does not exist *yet*" from "this path is
    misspelled". Transitive, because Measure→Classify(CV)→Classify(ML) chains
    three deep and the folder is created by the job at the top.
    """
    if queue is None or not job.depends_on:
        return []
    roots: List[str] = []
    seen = set()
    frontier = list(job.depends_on)
    while frontier:
        dep_id = frontier.pop()
        if dep_id in seen:
            continue
        seen.add(dep_id)
        dep = queue.find(dep_id)
        if dep is None:
            continue
        frontier.extend(dep.depends_on)
        try:
            dep_settings = resolve_job_settings(dep)
        except SettingsError:
            continue
        roots.extend(_src_values(dep_settings))
    return roots


def _deferrable(problem: Any, settings: Mapping[str, Any],
                upstream_roots: Sequence[str]) -> bool:
    """True when a settings error is only "not there *yet*".

    The rule, and it is deliberately the only rule: a data error is deferred
    when the path it is about lies inside a folder an upstream job in this
    queue writes into. So a Measure job chained behind a Mask job on the same
    plate is addable before ``merged/`` exists, while job 9's misspelled
    ``/data/plaet9`` — which no upstream job produces — stays an error and is
    caught tonight rather than at 3 a.m.

    Type, name and range errors are never deferred: ``cell_mask_dim='4'`` is
    wrong now and will still be wrong in six hours.
    """
    if not upstream_roots:
        return False
    setting = getattr(problem, 'setting', '')
    if setting in ('', 'src'):
        targets = _src_values(settings)
    else:
        value = settings.get(setting)
        targets = [value] if _looks_like_path(value) else []
    if not targets:
        return False
    return all(any(_within(t, root) for root in upstream_roots) for t in targets)


def validate_job(job: Job, queue: Optional[Queue] = None) -> List[Problem]:
    """Check one job the way ``spacr-run --dry-run`` would, plus queue rules.

    Every check that can be made without running anything is made here, so it
    is made when the job is *added*:

    * the module resolves, and is not one of the GUI-only apps
      (:data:`spacr.cli.INTERACTIVE_ONLY`) that has no headless callable;
    * the settings file exists, parses, and the overrides name real settings
      with coercible values;
    * :func:`spacr.validate.validate_settings` agrees the settings are
      runnable against the data on disk — with data that an upstream job in
      this queue has not produced yet deferred to a warning (see
      :func:`_deferrable`);
    * dependencies exist and come earlier in the queue.

    :param job: the job to check.
    :param queue: the queue it belongs to, needed for the dependency rules.
    :returns: every problem found, errors and warnings mixed. Never raises.
    """
    problems: List[Problem] = []
    jid = job.id or job.default_label()

    module = resolve_module(job.module)
    if module is None:
        key = str(job.module).strip().lower().replace('-', '_')
        if key in INTERACTIVE_ONLY:
            problems.append(Problem(
                jid, ERROR,
                f"'{job.module}' is a GUI-only module and cannot run in a queue: "
                f'{INTERACTIVE_ONLY[key]}',
                'Remove this job, or replace it with a module that runs headless '
                "(spacr-run --list)."))
        else:
            problems.append(Problem(
                jid, ERROR, f'unknown module {job.module!r}.',
                "Use a module key from 'spacr-run --list'."))
        return problems + _dependency_problems(job, queue)

    if not isinstance(job.settings, (str, Mapping)):
        problems.append(Problem(
            jid, ERROR,
            f'settings is a {type(job.settings).__name__}; a job takes a settings '
            f'file path or an inline settings object.',
            'Point settings at the CSV the GUI wrote into <src>/settings/.'))
        return problems + _dependency_problems(job, queue)

    if isinstance(job.settings, str) and not job.settings.strip():
        problems.append(Problem(
            jid, WARNING,
            f"no settings file — job '{jid}' would run {module.key} on its "
            f'defaults alone.',
            'Give it the settings CSV for this plate, or an inline settings object.'))

    try:
        settings = resolve_job_settings(job)
    except SettingsError as exc:
        problems.append(Problem(
            jid, ERROR, str(exc).splitlines()[0],
            'Fix the settings file or the override, then add the job again.'))
        return problems + _dependency_problems(job, queue)

    roots = _upstream_roots(job, queue)
    for found in validate_settings(dict(settings), module.validate_key):
        deferred = found.is_error and _deferrable(found, settings, roots)
        severity = WARNING if deferred else found.severity
        message = str(found.message)
        if deferred:
            message = (f'{message} (deferred — an earlier job in this queue writes '
                       f'there; re-checked when this job starts)')
        problems.append(Problem(jid, severity, message, found.fix,
                                setting=getattr(found, 'setting', '')))

    return problems + _dependency_problems(job, queue)


def _dependency_problems(job: Job, queue: Optional[Queue]) -> List[Problem]:
    """Dependency rules: known, earlier, not itself."""
    if queue is None:
        return []
    problems: List[Problem] = []
    jid = job.id or job.default_label()
    here = queue.index(job.id)
    for dep_id in job.depends_on:
        if dep_id == job.id:
            problems.append(Problem(
                jid, ERROR, f'job {jid!r} depends on itself.',
                'Remove the self-reference from depends_on.'))
            continue
        dep = queue.find(dep_id)
        if dep is None:
            problems.append(Problem(
                jid, ERROR,
                f'depends_on names {dep_id!r}, which is not a job in this queue.',
                f'Use one of: {", ".join(queue.ids) or "(no other jobs)"}.'))
            continue
        there = queue.index(dep_id)
        if here >= 0 and there >= 0 and there > here:
            problems.append(Problem(
                jid, ERROR,
                f'depends_on names {dep_id!r}, which comes *later* in the queue — '
                f'this job would always be skipped.',
                f'Move {dep_id!r} above {jid!r}, or drop the dependency.'))
    return problems


def _cycle_problems(queue: Queue) -> List[Problem]:
    """Report dependency cycles, which no run order can satisfy."""
    problems: List[Problem] = []
    by_id = {job.id: job for job in queue.jobs}
    state: Dict[str, int] = {}

    def walk(job_id: str, trail: List[str]) -> None:
        """Depth-first search one captured dependency subgraph for cycles.

        :param job_id: queue job whose known dependencies should be visited.
        :param trail: active ancestor IDs used to reconstruct a back-edge cycle.
        :returns: None. Captured state records active and completed jobs, and a
            back edge appends one problem; missing dependency IDs are ignored
            here because ordinary dependency validation reports those typos.
        """
        if state.get(job_id) == 2:
            return
        if state.get(job_id) == 1:
            start = trail.index(job_id) if job_id in trail else 0
            cycle = trail[start:] + [job_id]
            problems.append(Problem(
                job_id, ERROR,
                'dependency cycle: ' + ' -> '.join(cycle),
                'Break the cycle — a queue runs top to bottom and cannot satisfy it.'))
            return
        state[job_id] = 1
        for dep in (by_id[job_id].depends_on if job_id in by_id else []):
            if dep in by_id:
                walk(dep, trail + [job_id])
        state[job_id] = 2

    for job in queue.jobs:
        walk(job.id, [])
    return problems


def validate_queue(queue: Queue) -> List[Problem]:
    """Validate every job, and the queue's own structure, all at once.

    All problems are returned at once: duplicate ids, cycles, unknown
    dependencies, and each job's own settings problems.

    :param queue: the queue to check.
    :returns: every problem found. ``[p for p in problems if p.is_error]``
        being empty is exactly the condition :func:`run_queue` requires.
    """
    problems: List[Problem] = []
    if not queue.jobs:
        return [Problem('', WARNING, 'the queue is empty — nothing would run.',
                        'Add a job before running the queue.')]

    seen: Dict[str, int] = {}
    for job in queue.jobs:
        if not job.id:
            problems.append(Problem(
                '', ERROR, f'a {job.module} job has no id.',
                'Give every job a unique id; depends_on refers to jobs by id.'))
            continue
        seen[job.id] = seen.get(job.id, 0) + 1
    for job_id, n in seen.items():
        if n > 1:
            problems.append(Problem(
                job_id, ERROR, f'{n} jobs share the id {job_id!r}.',
                'Job ids must be unique — rename all but one.'))

    problems.extend(_cycle_problems(queue))
    for job in queue.jobs:
        problems.extend(validate_job(job, queue))
    return problems


def plan(queue: Queue, detail: bool = False) -> str:
    """Describe what the queue would do, without doing any of it.

    :param queue: the queue.
    :param detail: also render :func:`spacr.validate.describe_plan` for every
        job — the full per-job plan. Off by default because it lists
        directories, which is slow over NFS.
    :returns: the plan as one string.
    """
    lines = [_RULE, f' spaCR batch queue: {queue.name} — {len(queue.jobs)} job(s)', _RULE,
             ' Jobs run one at a time, in this order. They compete for one GPU;',
             ' nothing here ever runs two of them at once.', '']
    width = max((len(job.id) for job in queue.jobs), default=2)
    for i, job in enumerate(queue.jobs, start=1):
        module = resolve_module(job.module)
        entry = (f'{module.module_name}.{module.func_name}()' if module
                 else f'?? unknown module {job.module!r}')
        deps = f'  after {", ".join(job.depends_on)}' if job.depends_on else ''
        lines.append(f' {i:>3}. {job.id.ljust(width)}  {job.label}{deps}')
        lines.append(f'      {entry}')
        src = ''
        try:
            src = ', '.join(_src_values(resolve_job_settings(job)))
        except SettingsError as exc:
            src = f'(settings unreadable: {str(exc).splitlines()[0]})'
        if src:
            lines.append(f'      src {src}')
        if job.override_args:
            lines.append(f'      --set {" --set ".join(job.override_args)}')
        if job.status != STATUS_PENDING:
            lines.append(f'      status {job.status}')
        if detail and module is not None:
            try:
                from .validate import describe_plan
                text = describe_plan(dict(resolve_job_settings(job)), module.validate_key)
                lines.extend('      ' + line for line in text.splitlines())
            except (SettingsError, OSError) as exc:
                lines.append(f'      (plan unavailable: {exc})')
        lines.append('')

    problems = validate_queue(queue)
    lines.append(format_problems(problems, title=' pre-flight'))
    lines.append(_RULE)
    return '\n'.join(lines)




@dataclass(frozen=True)
class Progress:
    """One incremental progress report, handed to ``on_progress``.

    Every transition emits one of these, so a GUI can show progress while the
    queue runs.

    :param event: ``'queue_started'``, ``'job_started'``, ``'job_finished'``,
        ``'job_skipped'``, ``'queue_stopped'`` or ``'queue_finished'``.
    :param job_id: the job this is about, or ``''`` for queue-level events.
    :param index: 1-based position of the job in the queue, ``0`` when N/A.
    :param total: number of jobs in the queue.
    :param status: the job's status at the moment of the event.
    :param message: one line fit to put in a status bar.
    """

    event: str
    job_id: str = ''
    index: int = 0
    total: int = 0
    status: str = ''
    message: str = ''


@dataclass
class QueueResult:
    """Outcome of a queue run: job states, timings and ledger.

    :param queue: the queue, with every job's final status on it.
    :param log_dir: folder holding the per-job logs.
    :param started: ISO-8601 UTC start of the whole queue.
    :param finished: ISO-8601 UTC end of the whole queue.
    :param stopped_reason: why the queue halted early, or ``''``.
    :param ledger: the queue's own :class:`spacr.errors.RunLedger` — one
        recorded item per job, which is what groups identical failures and
        what gets stamped next to the queue file.
    :param path: the queue file that was kept up to date, or ``''``.
    """

    queue: Queue
    log_dir: str = ''
    started: str = ''
    finished: str = ''
    stopped_reason: str = ''
    ledger: RunLedger = field(default_factory=lambda: RunLedger('queue'))
    path: str = ''


    def jobs_with(self, status: str) -> List[Job]:
        """Every job that ended in ``status``.

        :param status: job status value to select.
        """
        return [job for job in self.queue.jobs if job.status == status]

    @property
    def succeeded(self) -> List[Job]:
        """Jobs that exited 0 — including the ones that are only partial."""
        return self.jobs_with(STATUS_SUCCESS)

    @property
    def failed(self) -> List[Job]:
        """Jobs that ran and failed."""
        return self.jobs_with(STATUS_FAILED)

    @property
    def skipped(self) -> List[Job]:
        """Jobs deliberately not run because an upstream job did not succeed."""
        return self.jobs_with(STATUS_SKIPPED)

    @property
    def not_run(self) -> List[Job]:
        """Jobs the queue halted before reaching."""
        return self.jobs_with(STATUS_NOT_RUN) + self.jobs_with(STATUS_PENDING)

    @property
    def partial(self) -> List[Job]:
        """Jobs that exited 0 but whose own ledger recorded failed items."""
        return [job for job in self.queue.jobs if job.is_partial]

    @property
    def ok(self) -> bool:
        """True when everything ran, nothing failed and nothing is partial."""
        return not (self.failed or self.skipped or self.not_run or self.partial)

    @property
    def duration_s(self) -> Optional[float]:
        """Wall-clock seconds the queue took."""
        return _elapsed_s(self.started, self.finished)


    def summary(self) -> str:
        """Render the end-of-queue report.

        What ran, what failed and why (identical failures grouped), what was
        skipped and because of which upstream job, what is only partial, and
        how long each took.
        """
        counts = self.queue.counts()
        head = (f'{counts[STATUS_SUCCESS]} ok, {counts[STATUS_FAILED]} failed, '
                f'{counts[STATUS_SKIPPED]} skipped, '
                f'{counts[STATUS_NOT_RUN] + counts[STATUS_PENDING]} not run')
        lines = [_RULE,
                 f' spaCR batch queue — {self.queue.name}: {len(self.queue.jobs)} job(s), {head}',
                 _RULE,
                 f' started   {self.started or "—"}',
                 f' finished  {self.finished or "—"}   ({fmt_duration(self.duration_s)})']
        if self.log_dir:
            lines.append(f' logs      {self.log_dir}')
        if self.path:
            lines.append(f' queue     {self.path}')
        lines.append('')

        width = max((len(job.id) for job in self.queue.jobs), default=2)
        for i, job in enumerate(self.queue.jobs, start=1):
            mark = job.status
            if job.status == STATUS_SUCCESS and job.is_partial:
                mark = 'success (PARTIAL)'
            lines.append(f' {i:>3}. {job.id.ljust(width)}  {mark.ljust(18)} '
                         f'{fmt_duration(job.duration_s).rjust(8)}  {job.label}')
        lines.append('')

        failures = self.ledger.grouped_failures()
        if failures:
            lines.append(' Failures, grouped — identical failures are one problem, not many:')
            for exc_type, group in failures.items():
                lines.append(f'   {exc_type} x{len(group)}')
                by_message: "OrderedDict[str, List[Any]]" = OrderedDict()
                for failure in group:
                    by_message.setdefault(failure.message, []).append(failure)
                for message, same in by_message.items():
                    suffix = f'  (x{len(same)}: {", ".join(f.item for f in same)})' \
                        if len(same) > 1 else f'  ({same[0].item})'
                    lines.append(f'     {message}{suffix}')
            lines.append('')
            for job in self.failed:
                if job.log_path:
                    lines.append(f'   {job.id}: full log {job.log_path}')
            lines.append('')

        if self.skipped:
            lines.append(' Skipped — NOT a success and NOT a failure; these never ran:')
            for job in self.skipped:
                lines.append(f'   {job.id} ({job.label}) — {job.error}')
            lines.append('')

        if self.partial:
            lines.append(' PARTIAL results — these exited 0 but their own run_status '
                         'says items failed:')
            for job in self.partial:
                status = job.run_status or {}
                lines.append(
                    f'   {job.id} ({job.label}) — {status.get("n_succeeded", "?")} of '
                    f'{status.get("n_attempted", "?")} items; '
                    f'{status.get("n_failed", "?")} failed. Artifacts: '
                    f'{", ".join(status.get("artifacts") or []) or "see log"}')
            lines.append(' Anything computed downstream from those artifacts covers a subset.')
            lines.append('')

        not_run = self.not_run
        if not_run:
            lines.append(f' Not run — the queue halted before reaching {len(not_run)} job(s): '
                         f'{", ".join(job.id for job in not_run)}')
            lines.append('')

        if self.stopped_reason:
            lines.append(f' STOPPED: {self.stopped_reason}')
            lines.append('')

        if self.ok:
            lines.append(' Every job completed and every artifact is stamped complete.')
        lines.append(_RULE)
        return '\n'.join(lines)




def job_command(job: Job, settings_path: str,
                python: Optional[str] = None) -> List[str]:
    """Return the exact ``spacr-run`` command line for ``job``.

    Spelled as ``<this python> -m spacr.cli ...`` rather than the ``spacr-run``
    console script so the job runs in the interpreter the queue is running in —
    the environment spaCR is installed in — even when ``PATH`` says otherwise.

    :param job: the job.
    :param settings_path: settings file the job will be given.
    :param python: interpreter to use; ``sys.executable`` by default.
    :returns: the argv list.
    """
    module = resolve_module(job.module)
    key = module.key if module is not None else str(job.module)
    cmd = [python or sys.executable, '-m', 'spacr.cli', key]
    if settings_path:
        cmd += ['--settings', settings_path]
    for item in job.override_args:
        cmd += ['--set', item]
    return cmd


def subprocess_runner(job: Job, settings_path: str, log_path: str) -> int:
    """Run one job as its own ``spacr-run`` process. **The default runner.**

    A separate process isolates failures: cellpose segfaulting or the CUDA
    driver wedging kills that job, not the other eleven and not the GUI. The
    exit code comes straight from :mod:`spacr.cli` — 0 ok, 1 the module raised,
    2 bad settings — and stdout+stderr go to this job's own log file.

    :param job: the job to run.
    :param settings_path: settings file to pass to ``--settings``.
    :param log_path: file to write this job's output to.
    :returns: the process exit code.
    """
    cmd = job_command(job, settings_path)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'w', encoding='utf-8', errors='replace') as handle:
        handle.write(f'# spaCR queue job {job.id} ({job.label})\n')
        handle.write(f'# started {_now_iso()}\n')
        handle.write(f'# {" ".join([os.path.basename(cmd[0]), *cmd[1:]])}\n\n')
        handle.flush()
        process = None
        try:
            process = subprocess.Popen(
                cmd, stdout=handle, stderr=subprocess.STDOUT)
            token = current_token()
            if token is None:
                code = int(process.wait())
            else:
                while process.poll() is None:
                    try:
                        process.wait(timeout=0.1)
                    except subprocess.TimeoutExpired:
                        cancellation_checkpoint()
                code = int(process.returncode)
        except PipelineCancelled:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            handle.write(
                f'\n# cancelled safely {_now_iso()}; child process stopped\n')
            handle.flush()
            raise
        except OSError as exc:
            handle.write(f'\n# could not start the job process: {exc}\n')
            return EXIT_USAGE
        handle.write(f'\n# finished {_now_iso()} with exit code {code}\n')
    return code


def inprocess_runner(job: Job, settings_path: str, log_path: str) -> int:
    """Run one job in this interpreter, with its output tee'd to its log.

    :param job: queue job whose module and overrides are executed.
    :param settings_path: resolved settings file supplied to the job command.
    :param log_path: destination file for redirected output.

    Same argv, same exit-code contract as :func:`subprocess_runner` — it calls
    :func:`spacr.cli.main` directly — but with none of the isolation: a
    segfault here takes the queue with it. Use it only where spawning is not
    possible (a frozen single-file build), and never from the GUI.

    :returns: the exit code :func:`spacr.cli.main` returned.
    """
    import contextlib

    from .cli import main as cli_main

    argv = job_command(job, settings_path)[3:]
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'w', encoding='utf-8', errors='replace') as handle:
        handle.write(f'# spaCR queue job {job.id} ({job.label}) — in-process\n')
        handle.write(f'# spacr-run {" ".join(argv)}\n\n')
        handle.flush()
        with contextlib.redirect_stdout(handle), contextlib.redirect_stderr(handle):
            try:
                code = int(cli_main(argv))
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 1
    return code




def _status_artifacts(settings: Mapping[str, Any]) -> List[Path]:
    """Paths under ``src`` that a spaCR run may have stamped.

    Bounded on purpose: the top level of ``src`` and its ``measurements``
    folder. Walking a plate folder with 100 000 PNGs to find a sidecar would
    cost more than the job.
    """
    out: List[Path] = []
    for src in _src_values(settings):
        root = Path(src)
        for folder in (root, root / 'measurements'):
            if not folder.is_dir():
                continue
            for entry in sorted(folder.iterdir()):
                if entry.suffix.lower() in DB_SUFFIXES:
                    out.append(entry)
                elif entry.name.endswith(RUN_STATUS_SUFFIX):
                    out.append(entry)
    return out


def _status_snapshot(settings: Mapping[str, Any]) -> Dict[str, int]:
    """How many stamps each artifact already had, before this job ran.

    A ``measurements.db`` accumulates one ``run_status`` row per stage, so
    "what did *this* job record" is the difference, not the total.
    """
    snapshot: Dict[str, int] = {}
    for artifact in _status_artifacts(settings):
        try:
            snapshot[str(artifact)] = len(read_run_status(artifact))
        except Exception:
            snapshot[str(artifact)] = 0
    return snapshot


def _collect_run_status(settings: Mapping[str, Any],
                        before: Mapping[str, int]) -> Optional[Dict[str, Any]]:
    """Read back the stamps this job added, and summarise them.

    :param settings: the job's resolved settings, for locating its artifacts.
    :param before: :func:`_status_snapshot` taken before the job ran.
    :returns: ``{'status', 'n_attempted', 'n_succeeded', 'n_failed',
        'artifacts', 'records', 'unreadable'}``, or None when the job stamped
        nothing (which means "no information", not "clean" — see
        :func:`spacr.errors.run_is_complete`).

    An artifact whose stamp cannot be read is recorded in ``unreadable`` and
    downgrades the verdict to ``'partial'``. It used to be skipped outright,
    which left the verdict resting on the artifacts that *did* open: a job
    over two plates where one database was locked or truncated reported
    'complete' off the other plate's clean stamp, and 'complete' is the word
    the queue uses to decide there is nothing to re-run.
    """
    attempted = succeeded = failed = 0
    artifacts: List[str] = []
    unreadable: List[str] = []
    records = 0
    for artifact in _status_artifacts(settings):
        key = str(artifact)
        try:
            stamps = read_run_status(artifact)
        except Exception as exc:
            LOG.warning(
                "could not read the run status of %s (%s); this job cannot "
                "be reported complete.", key, exc)
            unreadable.append(key)
            continue
        fresh = stamps[int(before.get(key, 0)):]
        if not fresh:
            continue
        artifacts.append(key)
        for stamp in fresh:
            records += 1
            attempted += int(stamp.get('n_attempted', 0) or 0)
            succeeded += int(stamp.get('n_succeeded', 0) or 0)
            failed += int(stamp.get('n_failed', 0) or 0)
    if not records:
        return None
    if failed or unreadable:
        status = 'partial'
    elif attempted:
        status = 'complete'
    else:
        status = 'empty'
    return {
        'status': status,
        'n_attempted': attempted,
        'n_succeeded': succeeded,
        'n_failed': failed,
        'records': records,
        'artifacts': artifacts,
        'unreadable': unreadable,
    }



_EXC_LINE = re.compile(r'^(?P<type>[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Interrupt))'
                       r'(?::\s*(?P<msg>.*))?$')

_FAILURE_TYPES: Dict[str, type] = {}


def _failure_class(name: str) -> type:
    """Return (and cache) an exception class called ``name``.

    :class:`spacr.errors.RunLedger` groups failures by ``type(exc).__name__``.
    A queue's failures arrive as an exit code and a log tail rather than as a
    live exception, so the kind is reconstituted into a real class here and
    the ledger's grouping — and its whole summary shape — is reused as is.
    """
    key = re.sub(r'[^A-Za-z0-9_]', '', name) or 'JobFailure'
    if key not in _FAILURE_TYPES:
        _FAILURE_TYPES[key] = type(key, (SpacrError,), {})
    return _FAILURE_TYPES[key]


def _log_tail(log_path: str, max_lines: int = 40) -> List[str]:
    """Last few non-empty lines of a job log, for the failure message."""
    try:
        text = Path(log_path).read_text(encoding='utf-8', errors='replace')
    except OSError:
        return []
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    return lines[-max_lines:]


def classify_failure(exit_code: int, log_path: str) -> Tuple[str, str]:
    """Turn an exit code plus a log into ``(kind, one-line message)``.

    The kind is what groups identical failures: twelve jobs that all died on
    the same missing share are one problem worth one line, not twelve.

    :param exit_code: the runner's exit code.
    :param log_path: the job's log file.
    :returns: ``(kind, message)``.
    """
    tail = _log_tail(log_path)
    for line in reversed(tail):
        match = _EXC_LINE.match(line.strip())
        if match:
            kind = match.group('type').rsplit('.', 1)[-1]
            return kind, (match.group('msg') or kind).strip()
        stripped = line.strip()
        if stripped.startswith('error: '):
            return ('ConfigurationError' if exit_code == EXIT_USAGE else 'JobFailure',
                    stripped[len('error: '):])
    if exit_code == EXIT_USAGE:
        return 'ConfigurationError', 'bad settings or arguments (exit code 2)'
    last = tail[-1] if tail else ''
    return 'JobFailure', (last or f'exited with code {exit_code}')




def _default_log_dir(queue: Queue, path: Optional[Union[str, os.PathLike]]) -> Path:
    """Where per-job logs go when the caller does not say.

    Next to the queue file, so the record and the evidence travel together.
    With no queue file there is nowhere obvious, so a temp folder is used and
    its path is reported in the summary.
    """
    if path:
        target = Path(path)
        return target.parent / f'{target.name.split(".")[0]}_logs'
    return Path(tempfile.mkdtemp(prefix='spacr_queue_'))


def _safe(fn: Optional[Callable[..., Any]], *args: Any) -> None:
    """Call a user callback without letting it take the queue down with it."""
    if fn is None:
        return
    try:
        fn(*args)
    except Exception:
        LOG.exception('batch: progress callback raised; the queue continues')


def _materialize_settings(job: Job, settings: Mapping[str, Any],
                          log_dir: Path) -> str:
    """Return a settings file path for ``job``, writing one when it has none.

    An inline settings dict is written next to the job's log as
    ``<id>.settings.json`` — which doubles as provenance: exactly what this
    job was given, beside exactly what it printed.
    """
    if isinstance(job.settings, str) and job.settings.strip():
        return job.settings
    path = log_dir / f'{job.id}.settings.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(settings), indent=2, default=str), encoding='utf-8')
    return str(path)


def _run_job_body(job: Job, queue: Queue, *, index: int, total: int,
                  log_root: Path, runner: Callable[[Job, str, str], int],
                  ledger: RunLedger,
                  on_progress: Optional[Callable[[Progress], None]],
                  persist: Callable[[], None]) -> Tuple[str, bool]:
    """Run one job. Returns ``(stop reason or '', settings could not be read)``.

    The one runner both :func:`run_queue` and the Job queue screen use. A job
    whose dependency did not succeed is skipped, a job whose settings cannot be
    read fails, anything else runs through ``runner``.
    """
    i = index
    blocker = _blocking_dependency(job, queue)
    if blocker is not None:
        job.status = STATUS_SKIPPED
        job.error = (f'skipped: it depends on {blocker.id} ({blocker.label}), '
                     f'which is {blocker.status}. Running it anyway would '
                     f'produce a result computed from a missing or partial input.')
        job.finished = _now_iso()
        LOG.error((
            'batch: SKIPPED %s — %s. Resolve the dependency problem shown '
            'above, then run that dependency successfully before this job.'), job.id, job.error)
        persist()
        _safe(on_progress, Progress('job_skipped', job.id, i, total,
                                    job.status, job.error))
        return '', False

    try:
        settings = resolve_job_settings(job)
    except SettingsError as exc:
        job.status = STATUS_FAILED
        job.exit_code = EXIT_USAGE
        job.error = str(exc).splitlines()[0]
        job.started = job.finished = _now_iso()
        ledger.record_failure(job.id, stage=job.module,
                              exc=_failure_class('ConfigurationError')(job.error))
        persist()
        _safe(on_progress, Progress('job_finished', job.id, i, total,
                                    job.status, job.error))
        return '', True

    settings_path = _materialize_settings(job, settings, log_root)
    log_path = str(log_root / f'{i:02d}_{job.id}.log')
    job.log_path = log_path
    job.status = STATUS_RUNNING
    job.started = _now_iso()
    job.finished = ''
    job.exit_code = None
    job.error = ''
    job.run_status = None
    persist()
    LOG.info('batch: [%d/%d] %s — %s', i, total, job.id, job.label)
    _safe(on_progress, Progress('job_started', job.id, i, total, job.status,
                                f'[{i}/{total}] {job.label}'))

    before = _status_snapshot(settings)
    interrupted = False
    try:
        code = int(runner(job, settings_path, log_path))
    except PipelineCancelled:
        job.status = STATUS_NOT_RUN
        job.finished = _now_iso()
        job.exit_code = None
        job.error = "cancelled safely; run this job again to resume"
        persist()
        _safe(
            on_progress,
            Progress(
                'queue_stopped', job.id, i, total, job.status, job.error),
        )
        raise
    except KeyboardInterrupt:
        code = 1
        interrupted = True
    except Exception as exc:
        code = 1
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, 'a', encoding='utf-8') as handle:
            handle.write(f'\n# the queue runner raised: {type(exc).__name__}: {exc}\n')

    job.exit_code = code
    job.finished = _now_iso()
    job.run_status = _collect_run_status(settings, before)

    if code == EXIT_OK:
        job.status = STATUS_SUCCESS
        ledger.record_success(job.id, stage=job.module)
        if job.is_partial:
            status = job.run_status or {}
            job.error = (f'exited 0 but its run_status says {status.get("n_failed")} '
                         f'of {status.get("n_attempted")} items failed — the '
                         f'artifacts cover a subset')
            LOG.error((
                'batch: %s is PARTIAL — %s. Read the failed-item list in the run '
                'report. Resolve those failures and rerun the affected items '
                'before using the artifacts as a complete result.'), job.id, job.error)
        LOG.info('batch: %s finished in %s', job.id, fmt_duration(job.duration_s))
    elif code == EXIT_WAITING and not interrupted:
        job.status = STATUS_NOT_RUN
        job.error = ('segmented, waiting for other wells of the plate before it measures; '
                     f'nothing failed. Run it again once they are segmented (log {log_path})')
        LOG.info('batch: %s is %s', job.id, job.error)
    else:
        kind, message = classify_failure(code, log_path)
        if interrupted:
            kind, message = 'KeyboardInterrupt', 'interrupted by the user'
        job.status = STATUS_FAILED
        job.error = f'{message} (exit code {code}; log {log_path})'
        ledger.record_failure(job.id, stage=job.module,
                              exc=_failure_class(kind)(message))

    persist()
    _safe(on_progress, Progress('job_finished', job.id, i, total, job.status,
                                job.error or f'{job.label} finished'))
    cancellation_checkpoint()
    if interrupted:
        return 'interrupted by the user (Ctrl-C) — the remaining jobs were not run.', False
    return '', False


def run_job(job: Job, queue: Queue, *, index: int, total: int, log_root: Union[str, os.PathLike],
            runner: Optional[Callable[[Job, str, str], int]] = None,
            ledger: Optional[RunLedger] = None,
            on_progress: Optional[Callable[[Progress], None]] = None,
            persist: Optional[Callable[[], None]] = None) -> str:
    """Run one job of ``queue``, the way :func:`run_queue` runs each of its jobs.

    :param job: the job; its status, times, exit code and log path are filled in.
    :param queue: the queue it belongs to, for ``depends_on``.
    :param index: its position in the run, for the log name and progress.
    :param total: how many jobs the run holds.
    :param log_root: folder for the job log.
    :param runner: ``(job, settings_path, log_path) -> exit_code``;
        :func:`subprocess_runner` when None.
    :param ledger: the run ledger; a new one when None.
    :param on_progress: called with a :class:`Progress` on every transition.
    :param persist: called after every transition.
    :returns: ``''`` when the job ended normally (ok, failed or skipped), else
        the reason the run must stop.
    :raises PipelineCancelled: when the run was cancelled; the job is then
        ``not_run``.
    """
    root = Path(log_root)
    root.mkdir(parents=True, exist_ok=True)
    reason, _settings_failed = _run_job_body(
        job, queue, index=index, total=total, log_root=root,
        runner=runner or subprocess_runner,
        ledger=ledger or RunLedger(f'queue:{queue.name}', logger=LOG),
        on_progress=on_progress, persist=persist or (lambda: None))
    return reason


def run_queue(queue: Queue,
              path: Optional[Union[str, os.PathLike]] = None,
              on_error: str = 'continue',
              log_dir: Optional[Union[str, os.PathLike]] = None,
              max_consecutive_failures: Optional[int] = 3,
              on_progress: Optional[Callable[[Progress], None]] = None,
              runner: Optional[Callable[[Job, str, str], int]] = None,
              stop_flag: Optional[Callable[[], bool]] = None,
              force: bool = False,
              echo: bool = True) -> QueueResult:
    """Run the queue, one job at a time, and report on all of it.

    Jobs run **sequentially and only sequentially** — they compete for one
    GPU. The queue is validated in full before the first job starts, its state
    is written to ``path`` after every transition, and a job whose dependency
    did not succeed is skipped rather than run against a half-written input.

    :param queue: the queue to run. Mutated in place: each job's status,
        timestamps, exit code, log path and run_status are filled in.
    :param path: queue file kept up to date after every transition. Without it
        the run cannot be resumed.
    :param on_error: ``'continue'`` (default) runs the jobs that do not depend
        on the failed one; ``'stop'`` halts the queue immediately.
    :param log_dir: folder for per-job logs; defaults to ``<queue file>_logs``
        or a temp folder.
    :param max_consecutive_failures: halt after this many failures in a row.
        ``None`` or ``0`` disables the check.
    :param on_progress: called with a :class:`Progress` on every transition,
        so a GUI can show the queue moving. Exceptions from it are logged and
        swallowed.
    :param runner: ``(job, settings_path, log_path) -> exit_code``;
        :func:`subprocess_runner` by default. Injected by the tests, and by
        anyone who wants to submit jobs to a scheduler instead.
    :param stop_flag: polled between jobs; return True to stop the queue after
        the running job finishes (the GUI's Stop button).
    :param force: run even though validation found errors. Use it only when a
        validation error does not apply to your data.
    :param echo: print the summary at the end. Always logged either way.
    :returns: the :class:`QueueResult`.
    :raises QueueError: when validation found errors and ``force`` is False —
        with *every* problem in the message, not just the first.
    """
    if on_error not in ON_ERROR_CHOICES:
        raise ValueError(
            f'on_error must be one of {ON_ERROR_CHOICES}, got {on_error!r}.')

    problems = validate_queue(queue)
    errors = [p for p in problems if p.is_error]
    if errors and not force:
        raise QueueError(
            f'refusing to start: {len(errors)} job(s) in this queue cannot run.\n'
            f'Everything wrong with the queue is listed here so it can be fixed in '
            f'one pass, rather than discovered one job at a time overnight.\n\n'
            + format_problems(problems, title='queue check'))
    if errors:
        LOG.warning('batch: starting with %d validation error(s) — force=True', len(errors))

    log_root = Path(log_dir) if log_dir else _default_log_dir(queue, path)
    log_root.mkdir(parents=True, exist_ok=True)

    ledger = RunLedger(f'queue:{queue.name}', logger=LOG)
    result = QueueResult(queue=queue, log_dir=str(log_root), started=_now_iso(),
                         ledger=ledger, path=str(path) if path else '')

    def persist() -> None:
        """Write the queue after a transition. Never fatal."""
        if not path:
            return
        try:
            save_queue(queue, path)
        except Exception as exc:
            LOG.error((
                'batch: could not persist queue state to %s: %s — the run '
                'continues but could not be resumed from here. Check write '
                'permission and free space at the queue-state path, then save the'
                ' queue before relying on resume.'), path, exc)

    total = len(queue.jobs)
    runner = runner or subprocess_runner
    consecutive = 0
    stopped = ''

    _safe(on_progress, Progress('queue_started', '', 0, total, '',
                                f'{queue.name}: {total} job(s), one at a time'))
    LOG.info('batch: queue %r starting — %d job(s), logs in %s',
             queue.name, total, log_root)
    persist()

    for i, job in enumerate(queue.jobs, start=1):
        cancellation_checkpoint()
        if stopped:
            if job.status in RESUMABLE_STATUSES:
                job.status = STATUS_NOT_RUN
            continue
        if job.status in (STATUS_SUCCESS, STATUS_FAILED, STATUS_SKIPPED):
            continue

        interrupted_reason, settings_failed = _run_job_body(
            job, queue, index=i, total=total, log_root=log_root, runner=runner,
            ledger=ledger, on_progress=on_progress, persist=persist)
        if job.status == STATUS_SKIPPED:
            continue
        if job.status == STATUS_SUCCESS:
            consecutive = 0
        elif job.status == STATUS_FAILED:
            consecutive += 1

        if settings_failed:
            if on_error == 'stop':
                stopped = (f'job {job.id} failed and on_error="stop", so the '
                           f'remaining jobs were not run: {job.error}')
            elif _too_many(consecutive, max_consecutive_failures):
                stopped = _systematic_message(consecutive, queue)
            continue

        if interrupted_reason:
            stopped = interrupted_reason
            continue
        if job.status == STATUS_FAILED and on_error == 'stop':
            stopped = (f'job {job.id} failed and on_error="stop", so the remaining '
                       f'jobs were not run: {job.error}')
            continue
        if job.status == STATUS_FAILED and _too_many(consecutive, max_consecutive_failures):
            stopped = _systematic_message(consecutive, queue)
            continue
        if stop_flag is not None and stop_flag():
            stopped = f'stopped by request after job {job.id}.'
            continue

    for job in queue.jobs:
        if job.status in (STATUS_PENDING, STATUS_RUNNING) and stopped:
            job.status = STATUS_NOT_RUN

    result.finished = _now_iso()
    result.stopped_reason = stopped
    persist()

    if stopped:
        _safe(on_progress, Progress('queue_stopped', '', total, total, '', stopped))
        LOG.error((
            'batch: queue stopped — %s. Read the stop reason above. If a job '
            'failed, resolve that failure before resuming the remaining jobs.'), stopped)
    text = result.summary()
    if path:
        try:
            ledger.stamp(path)
        except Exception as exc:
            LOG.error((
                'batch: could not stamp the queue file: %s. Check write '
                'permission and free space in the queue folder. Keep the run log '
                'because the saved queue has no updated run-status report.'), exc)
    if echo:
        print(text)
    LOG.info('batch: queue %r finished — %s ok, %s failed, %s skipped, %s not run',
             queue.name, len(result.succeeded), len(result.failed),
             len(result.skipped), len(result.not_run))
    _safe(on_progress, Progress('queue_finished', '', total, total, '',
                                f'{len(result.succeeded)} ok, {len(result.failed)} failed, '
                                f'{len(result.skipped)} skipped'))
    return result


def _too_many(consecutive: int, threshold: Optional[int]) -> bool:
    """True when the consecutive-failure threshold has been reached."""
    if not threshold or int(threshold) <= 0:
        return False
    return consecutive >= int(threshold)


def _systematic_message(consecutive: int, queue: Queue) -> str:
    """Explain a stop-on-systematic-failure, which is a kindness, not a giving-up."""
    return (f'{consecutive} jobs failed in a row. That is a systematic problem — a '
            f'missing share, a broken environment, a wrong path root — not {consecutive} '
            f'unrelated accidents, and the remaining jobs would fail the same way. '
            f'The queue stopped so the night is spent fixing it rather than repeating '
            f'it. Raise max_consecutive_failures (or set it to 0) to run on regardless.')


def _blocking_dependency(job: Job, queue: Queue) -> Optional[Job]:
    """Return the first dependency that did not succeed, or None.

    A dependency that is missing, failed, was itself skipped, or never ran all
    block: in each case the input this job needs was not produced.
    """
    for dep_id in job.depends_on:
        dep = queue.find(dep_id)
        if dep is None:
            continue
        if dep.status != STATUS_SUCCESS:
            return dep
    return None


def resume_queue(path: Union[str, os.PathLike],
                 retry_failed: bool = False,
                 **kwargs: Any) -> QueueResult:
    """Pick a queue up where a crash, a reboot or a Stop left it.

    Jobs that already succeeded are left alone. Jobs that were ``not_run``
    (the queue halted before reaching them) or still ``pending`` are run. A
    job that was ``running`` when the machine went down is reset and run
    again. For Mask, Measure, and Format Converter jobs the rerun receives
    ``resume=True`` automatically, so their verified field checkpoints are
    reused instead of repeating the whole plate. Failed and skipped jobs stay
    as they are unless ``retry_failed`` is set.

    :param path: the queue file :func:`run_queue` was persisting to.
    :param retry_failed: also re-run jobs that failed, and un-skip the jobs
        that were skipped because of them.
    :param kwargs: forwarded to :func:`run_queue`.
    :returns: the :class:`QueueResult` for the resumed run.
    """
    queue = load_queue(path)
    for job in queue.jobs:
        if job.status == STATUS_RUNNING:
            LOG.warning('batch: %s was still running when the queue stopped; its '
                        'output will be checked at the last safe boundary and '
                        'then resumed', job.id)
            _enable_field_resume(job)
            job.reset()
        elif job.status == STATUS_NOT_RUN:
            job.status = STATUS_PENDING
        elif retry_failed and job.status in (STATUS_FAILED, STATUS_SKIPPED):
            _enable_field_resume(job)
            job.reset()
    kwargs.setdefault('path', path)
    return run_queue(queue, **kwargs)


def _enable_field_resume(job: Job) -> None:
    """Add ``resume=True`` to workflows with verified field checkpoints.

    An override works for both inline dictionaries and external settings files,
    and keeps the archived source settings untouched. Existing ``resume=...``
    overrides are replaced rather than duplicated.
    """
    module = str(job.module).strip().lower().replace('-', '_')
    if module not in {
            'mask', 'measure', 'convert', 'format_convert',
            'format_converter'}:
        return
    if isinstance(job.overrides, dict):
        job.overrides = dict(job.overrides)
        job.overrides['resume'] = True
        return
    overrides = [
        value for value in job.override_args
        if value.split('=', 1)[0].strip() != 'resume'
    ]
    overrides.append('resume=True')
    job.overrides = overrides


_TEMPLATE_SNAPSHOT_SUFFIXES: Tuple[str, ...] = (".json", ".csv")

_SNAPSHOT_MODULES: Tuple[Tuple[str, str], ...] = (
    ("measure_crop", "measure"),
    ("crop_measure", "measure"),
    ("gen_masks", "mask"),
    ("gen_mask", "mask"),
    ("train_test", "classify"),
    ("ml_analyze", "ml_analyze"),
    ("map_barcodes", "map_barcodes"),
    ("regression", "regression"),
    ("recruitment", "recruitment"),
    ("annotate", "annotate"),
    ("classify", "classify"),
    ("measure", "measure"),
    ("mask", "mask"),
)


class _TemplateError(ValueError):
    """A folder that cannot be used as a template run."""


@dataclass
class _TemplateRun:
    """The module settings one finished run recorded.

    :param root: the run folder, the project root its outputs lie in.
    :param settings: ``{module: settings}`` in the order the modules run,
        without the run bookkeeping keys that start with ``_``.
    :param files: ``{module: snapshot path}`` the settings were read from.
    :param skipped: snapshot names that could not be read.
    """

    root: str
    settings: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    files: Dict[str, str] = field(default_factory=dict)
    skipped: List[str] = field(default_factory=list)

    @property
    def modules(self) -> Tuple[str, ...]:
        """The template modules, in the order their jobs run."""
        return tuple(self.settings)


def _snapshot_files(path: Any, suffixes: Sequence[str] = _TEMPLATE_SNAPSHOT_SUFFIXES) -> List[str]:
    """The settings snapshots of a run folder, from ``settings/`` and the folder.

    A file counts when its name holds ``setting`` and ends in one of
    ``suffixes``. When a run wrote the same snapshot as JSON and CSV, only
    the file whose suffix comes first in ``suffixes`` is listed.

    :param path: the run folder.
    :param suffixes: the accepted endings, the preferred one first.
    :returns: absolute paths, the ``settings/`` folder first, sorted by name.
    """
    root = str(path)
    if not os.path.isdir(root):
        return []
    wanted = tuple(s.lower() for s in suffixes)
    found: List[str] = []
    for folder in (os.path.join(root, "settings"), root):
        if not os.path.isdir(folder):
            continue
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            continue
        chosen: Dict[str, Tuple[int, str]] = {}
        for name in names:
            stem, suffix = os.path.splitext(name)
            full = os.path.join(folder, name)
            if (suffix.lower() not in wanted or "setting" not in name.lower()
                    or not os.path.isfile(full)):
                continue
            rank = wanted.index(suffix.lower())
            if stem not in chosen or rank < chosen[stem][0]:
                chosen[stem] = (rank, full)
        found.extend(full for _rank, full in sorted(
            chosen.values(), key=lambda item: os.path.basename(item[1])))
    return list(dict.fromkeys(os.path.abspath(p) for p in found))


def _module_for_snapshot(path: Any, default: str = "mask") -> str:
    """The module a settings snapshot belongs to, read from its file name.

    :param path: the snapshot path, for example ``gen_mask_settings.json``.
    :param default: the answer when no module name is in the file name.
    :returns: a module key such as ``"mask"`` or ``"measure"``.
    """
    stem = os.path.splitext(os.path.basename(str(path)))[0].lower()
    for token, module in _SNAPSHOT_MODULES:
        if token in stem:
            return module
    return default


def _ports_of(module: str):
    """The declared ports of ``module``, or None when it declares none."""
    from . import ports as _ports

    try:
        return _ports.module_ports(module)
    except _ports.UnknownModule:
        return None


def _upstream_port(module: str, earlier: Sequence[str]):
    """The nearest earlier module whose output ``module`` reads, and the port.

    :param module: the consuming module.
    :param earlier: the modules that run before it, in run order.
    :returns: ``(upstream module, consumed port)`` or ``(None, None)``.
    """
    spec = _ports_of(module)
    if spec is None:
        return None, None
    for upstream in reversed(list(earlier)):
        produced = _ports_of(upstream)
        if produced is None:
            continue
        kinds = {port.kind for port in produced.produces}
        for port in spec.consumes:
            if port.kind in kinds:
                return upstream, port
    return None, None


def _run_order(modules: Sequence[str],
               ranks: Optional[Mapping[str, Any]] = None) -> List[str]:
    """``modules`` with every producer before the modules that read its output.

    Modules that do not depend on each other keep the order the analysed
    project ran them in: the age of their settings snapshot, oldest first.

    :param modules: module keys in the order their snapshots were found.
    :param ranks: ``{module: sort key}``, the snapshot age then its name; the
        order of ``modules`` is kept when None.
    """
    remaining = list(modules)
    if ranks:
        remaining.sort(key=lambda m: ranks.get(m, (float("inf"), m)))
    ordered: List[str] = []
    while remaining:
        for module in remaining:
            others = [m for m in remaining if m != module]
            upstream, _port = _upstream_port(module, others)
            if upstream is None:
                break
        else:
            module = remaining[0]
        ordered.append(module)
        remaining.remove(module)
    return ordered


def _read_template_run(path: Any) -> _TemplateRun:
    """Read every module settings snapshot a finished run recorded.

    :param path: the run folder, or its ``settings/`` folder.
    :returns: the template, its modules in run order.
    :raises _TemplateError: when the folder holds no readable module snapshot.
    """
    root = os.path.abspath(os.path.expanduser(str(path)))
    if os.path.basename(os.path.normpath(root)) == "settings":
        root = os.path.dirname(os.path.normpath(root))
    if not os.path.isdir(root):
        raise _TemplateError(_tr("{folder} is not a folder.", folder=root))
    template = _TemplateRun(root=root)
    found: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for snapshot in _snapshot_files(root):
        module = _module_for_snapshot(snapshot, default="")
        if not module or resolve_module(module) is None or module in found:
            continue
        try:
            values = load_settings_file(snapshot)
        except SettingsError:
            template.skipped.append(os.path.basename(snapshot))
            continue
        found[module] = (snapshot, {k: v for k, v in values.items()
                                    if not str(k).startswith("_")})
    if not found:
        raise _TemplateError(_tr(
            "No module settings were found in {path}. A finished run keeps "
            "them in its settings folder, for example "
            "settings/gen_mask_settings.json.", path=os.path.join(root, "settings")))
    ranks: Dict[str, Tuple[float, str]] = {}
    for module, (snapshot, _values) in found.items():
        try:
            age = os.path.getmtime(snapshot)
        except OSError:
            age = 0.0
        ranks[module] = (age, os.path.basename(snapshot))
    for module in _run_order(list(found), ranks):
        snapshot, values = found[module]
        template.files[module] = snapshot
        template.settings[module] = values
    return template


def _rebased(value: Any, old_root: str, new_root: str) -> Any:
    """``value`` with every path inside ``old_root`` moved under ``new_root``."""
    if isinstance(value, str) and os.path.isabs(value) and _within(value, old_root):
        relative = os.path.relpath(os.path.normpath(value), os.path.normpath(old_root))
        return new_root if relative == "." else os.path.join(new_root, relative)
    if isinstance(value, list):
        return [_rebased(item, old_root, new_root) for item in value]
    if isinstance(value, tuple):
        return tuple(_rebased(item, old_root, new_root) for item in value)
    return value


def _normalised_source(path: Any) -> str:
    """The project root a source folder belongs to, as an absolute path.

    ``.../Plate/orig`` is the raw-image folder of the project ``.../Plate``,
    and every module reads its inputs from the project, so the project is the
    source. A folder that is not inside a project layout folder is unchanged.

    :param path: the dropped or chosen source folder.
    """
    from .chaining import project_root_of

    return project_root_of(os.path.expanduser(str(path))) if str(path).strip() else ""


def _template_roots(template: _TemplateRun) -> List[str]:
    """Every folder the template paths may lie under, longest first.

    The run folder, and the project root of each module recorded source. They
    differ when the analysed project was moved or remounted after it ran.

    :param template: the imported template.
    """
    from .chaining import source_key

    roots = [os.path.abspath(template.root)]
    for module, values in template.settings.items():
        recorded = values.get(source_key(module))
        for item in (recorded if isinstance(recorded, (list, tuple)) else [recorded]):
            if isinstance(item, str) and os.path.isabs(item):
                roots.append(_normalised_source(item))
    return sorted(dict.fromkeys(os.path.normpath(r) for r in roots if r),
                  key=lambda r: (-len(r), r))


def _rebased_any(value: Any, roots: Sequence[str], new_root: str) -> Any:
    """``value`` moved from the first of ``roots`` that holds it to ``new_root``."""
    if isinstance(value, str):
        for root in roots:
            if os.path.isabs(value) and _within(value, root):
                return _rebased(value, root, new_root)
        return value
    if isinstance(value, list):
        return [_rebased_any(item, roots, new_root) for item in value]
    if isinstance(value, tuple):
        return tuple(_rebased_any(item, roots, new_root) for item in value)
    return value


def _template_job_settings(template: _TemplateRun, module: str, folder: Any) -> Dict[str, Any]:
    """The settings of ``module`` for a new folder, from the template.

    The template settings, with the source folder set to the project root of
    ``folder`` and every path that lay inside the template project moved to
    the same place in the new one. Paths outside every old root stay.

    :param template: the imported template.
    :param module: one of ``template.modules``.
    :param folder: the new source folder; ``.../Plate/orig`` means ``.../Plate``.
    :returns: a new settings dict.
    """
    from .chaining import source_key

    new_root = _normalised_source(folder) or os.path.abspath(os.path.expanduser(str(folder)))
    roots = _template_roots(template)
    values = {key: _rebased_any(deepcopy(value), roots, new_root)
              for key, value in template.settings[module].items()}
    key = source_key(module)
    values[key] = [new_root] if isinstance(values.get(key), list) else new_root
    return values


def _missing_paths(module: str, settings: Mapping[str, Any], new_root: str) -> List[str]:
    """Plain sentences for absolute paths of ``settings`` that do not exist.

    Paths inside the new project are skipped: an earlier job writes them.

    :param module: the module key, named in the sentence.
    :param settings: the job settings.
    :param new_root: the project root the job reads and writes.
    """
    found: List[str] = []
    for key, value in settings.items():
        for item in (value if isinstance(value, (list, tuple)) else [value]):
            if (_looks_like_path(item) and os.path.isabs(str(item))
                    and not _within(str(item), new_root)
                    and not os.path.exists(str(item))):
                found.append(_tr("{module}: {key} points to {path}, which does not exist.",
                                 module=module, key=key, path=item))
    return found


def _chained_input(template: _TemplateRun, module: str,
                  upstream_settings: Mapping[str, Any]) -> Tuple[str, str, Any]:
    """The input ``module`` reads from an earlier job of the same folder.

    The binding comes from :func:`spacr.chaining.binding_for`, the same table
    the module screens chain through: the setting the consumed port fills, and
    whether it takes the project root or the output path itself.

    :param template: the imported template.
    :param module: the consuming module.
    :param upstream_settings: the settings of the earlier job.
    :returns: ``(upstream module, setting, value)``, or ``("", "", None)``
        when no earlier template module produces what ``module`` reads.
    """
    from . import ports as _ports
    from .chaining import PATH, binding_for

    earlier = template.modules[:template.modules.index(module)]
    upstream, port = _upstream_port(module, earlier)
    if upstream is None:
        return "", "", None
    binding = binding_for(module, port)
    root = _ports.project_root(dict(upstream_settings), upstream)
    value: Any = root
    if binding.form == PATH:
        produced = _ports_of(upstream)
        match = next(p for p in produced.produces if p.kind == port.kind)
        value = _ports.resolve_port(match, root).target
    return upstream, binding.setting, value


def _tr(text: str, **values: Any) -> str:
    """Translate one sentence of this module through the GUI catalog."""
    from .qt.i18n import tr

    return tr(text, **values)


def _image_header(path: str) -> Tuple[Optional[Tuple[int, ...]], str]:
    """``(shape, dtype)`` of one raw image from its header, no pixels read.

    :returns: the shape with single axes dropped, and the dtype name, which
        is ``""`` when the format does not say it without reading pixels.
    """
    if path.lower().endswith((".tif", ".tiff", ".npy")):
        try:
            from .align import _read_header

            shape, dtype = _read_header(path)
            return tuple(n for n in shape if n != 1) or (1,), str(dtype)
        except Exception:
            return None, ""
    from .channel_sorting import image_shape

    return image_shape(path), ""


def _reads_raw_images(module: str) -> bool:
    """True when ``module`` reads raw microscope images."""
    from .ports import RAW_IMAGES

    spec = _ports_of(module)
    return spec is not None and any(p.kind == RAW_IMAGES for p in spec.consumes)


def _pattern_for(settings: Mapping[str, Any]) -> Tuple[str, List[str]]:
    """The template file-name pattern: its name and the regexes it stands for."""
    from .validate import _candidate_patterns

    candidates = _candidate_patterns(dict(settings))
    if not candidates:
        return "", []
    label = candidates[0][0]
    if label.startswith("custom_regex"):
        return "custom_regex", [p for name, p in candidates
                                if name.startswith("custom_regex")]
    return label, [candidates[0][1]]


def _best_parse(names: Sequence[str], patterns: Sequence[str]):
    """The parse of ``names`` by whichever of ``patterns`` reads the most."""
    from .validate import _parse_raw_names

    best = None
    for pattern in patterns:
        parsed = _parse_raw_names(names, pattern)
        if parsed is not None and (best is None or parsed.hits > best.hits):
            best = parsed
    return best


def _listing(values: Sequence[str]) -> str:
    """``values`` as one short comma-separated phrase."""
    return ", ".join(str(v) for v in values) if values else "-"


def _raw_mismatches(template: _TemplateRun, module: str, folder: str) -> List[str]:
    """Differences between the raw images of ``folder`` and of the template."""
    from .validate import _raw_image_names

    settings = template.settings[module]
    label, patterns = _pattern_for(settings)
    directory, names = _raw_image_names(folder)
    if not names:
        return [_tr("No image files were found in {folder}, its orig folder or "
                    "its consolidated folder.", folder=folder)]
    problems: List[str] = []
    new = _best_parse(names, patterns)
    unread = [n for n in names if new is None or n not in new.matched]
    if unread:
        problems.append(_tr(
            "{count} of {total} image files do not follow the file-name pattern "
            "of the template ({pattern}), for example {name}.",
            count=len(unread), total=len(names), pattern=label or "?",
            name=sorted(unread)[0]))
    if new is None or not new.hits:
        return problems
    _old_dir, old_names = _raw_image_names(template.root)
    old = _best_parse(old_names, patterns) if old_names else None
    if old is None or not old.hits:
        return problems
    if old.channels != new.channels:
        problems.append(_tr(
            "The channels differ: the template has {template}, this folder has "
            "{folder}.", template=_listing(old.channels), folder=_listing(new.channels)))
    if old.planes != new.planes:
        problems.append(_tr(
            "The z planes differ: the template has {template}, this folder has "
            "{folder}.", template=len(old.planes) or 1, folder=len(new.planes) or 1))
    old_shape, old_dtype = _image_header(
        os.path.join(_old_dir, sorted(old.matched)[0]))
    new_shape, new_dtype = _image_header(
        os.path.join(directory, sorted(new.matched)[0]))
    if old_shape and new_shape and old_shape != new_shape:
        problems.append(_tr(
            "The image size differs: the template images are {template} pixels, "
            "these are {folder}.", template=" x ".join(map(str, old_shape)),
            folder=" x ".join(map(str, new_shape))))
    if old_dtype and new_dtype and old_dtype != new_dtype:
        problems.append(_tr(
            "The pixel type differs: the template images are {template}, these "
            "are {folder}.", template=old_dtype, folder=new_dtype))
    return problems


def _check_template_folder(template: _TemplateRun, folder: Any) -> List[str]:
    """Every way a new folder differs from what the template assumes.

    :param template: the imported template.
    :param folder: the new source folder.
    :returns: one plain sentence per difference; empty when the folder can
        become jobs.
    """
    path = _normalised_source(folder)
    if not os.path.isdir(path):
        return [_tr("{folder} is not a folder.", folder=path)]
    if os.path.normpath(path) == os.path.normpath(template.root):
        return [_tr("{folder} is the template run itself.", folder=path)]
    first = template.modules[0]
    problems: List[str] = []
    if _reads_raw_images(first):
        problems.extend(_raw_mismatches(template, first, path))
        if problems:
            return problems
    try:
        settings = resolve_job_settings(Job(
            module=first, settings=_template_job_settings(template, first, path)))
    except SettingsError as exc:
        return [str(exc).splitlines()[0]]
    module = resolve_module(first)
    key = module.validate_key if module is not None else first
    for found in validate_settings(dict(settings), key):
        if found.severity == ERROR:
            problems.append(str(found.message).splitlines()[0])
    return problems


def _write_template_job_settings(path: str, settings: Mapping[str, Any]) -> None:
    """Write one job settings file atomically, as indented JSON."""
    from .batch import _atomic_write

    _atomic_write(path, json.dumps(dict(settings), indent=2, default=str) + "\n")


def _template_job_folder() -> str:
    """Where the settings files of template jobs are kept."""
    from .logging_util import _spacr_home

    return str(_spacr_home() / "batch" / "template_jobs")


def _add_template_jobs(queue, template: _TemplateRun, folder: Any,
                    directory: Optional[str] = None,
                    notes: Optional[List[str]] = None) -> List[Any]:
    """Add one job per template module for a new folder, chained in order.

    Nothing is added when the folder does not match the template, and a
    folder whose jobs cannot all be added leaves the queue as it was.

    :param queue: the :class:`spacr.batch.Queue` to add to.
    :param template: the imported template.
    :param folder: the new source folder.
    :param directory: where the job settings files go; :func:`_template_job_folder`
        when None.
    :param notes: a list that receives one sentence per absolute path the new
        jobs point to that does not exist; the jobs are added anyway.
    :returns: the added :class:`spacr.batch.Job` objects, in run order.
    :raises _TemplateError: listing every mismatch, or why a job could not be
        added.
    """
    problems = _check_template_folder(template, folder)
    if problems:
        raise _TemplateError("\n".join(problems))
    path = _normalised_source(folder)
    target = directory or _template_job_folder()
    name = os.path.basename(os.path.normpath(path)) or "plate"
    tag = uuid.uuid4().hex[:6]
    added: List[Any] = []
    written: Dict[str, Tuple[Any, Dict[str, Any]]] = {}
    files: List[str] = []
    try:
        for index, module in enumerate(template.modules):
            settings = _template_job_settings(template, module, path)
            depends: List[str] = []
            upstream, _port = _upstream_port(module, template.modules[:index])
            if upstream in written:
                _module, setting, value = _chained_input(
                    template, module, written[upstream][1])
                settings[setting] = ([value] if isinstance(settings.get(setting), list)
                                     else value)
                depends.append(written[upstream][0].id)
            settings_path = os.path.join(target, f"{name}_{module}_{tag}.json")
            _write_template_job_settings(settings_path, settings)
            files.append(settings_path)
            if notes is not None:
                notes.extend(_missing_paths(module, settings, path))
            job = Job(module=module, settings=settings_path,
                      label=f"{module} {name}", depends_on=depends)
            queue.add(job)
            added.append(job)
            written[module] = (job, settings)
    except QueueError as exc:
        for job in added:
            queue.remove(job.id)
        for written_file in files:
            try:
                os.remove(written_file)
            except OSError:
                pass
        raise _TemplateError(str(exc)) from exc
    return added


def _save_job_settings(job, values: Mapping[str, Any]) -> bool:
    """Merge ``values`` into a template job settings file, on disk at once.

    :param job: a :class:`spacr.batch.Job` whose settings is a file.
    :param values: the settings to write over the stored ones.
    :returns: True when the file changed.
    """
    path = job.settings_path
    if not path:
        return False
    stored = load_settings_file(path)
    module = resolve_module(job.module)
    if module is not None:
        from .settings import (_DECOY_SEED_NAMES, UNREAD_DECOY_SEED_KEY, _reads_a_preset,
                               _with_edit_record)

        if _reads_a_preset(module_defaults(module)):
            values = _with_edit_record(stored, values)
            if _DECOY_SEED_NAMES & set(values):
                for key in (*_DECOY_SEED_NAMES, UNREAD_DECOY_SEED_KEY):
                    if key not in values:
                        stored.pop(key, None)
    changed = {k: v for k, v in values.items() if stored.get(k, object()) != v}
    if not changed:
        return False
    stored.update(changed)
    _write_template_job_settings(path, stored)
    return True


def _read_job_settings(job) -> Dict[str, Any]:
    """The settings stored for a template job.

    :param job: a :class:`spacr.batch.Job` whose settings is a file.
    """
    return dict(load_settings_file(job.settings_path))


def _is_template_job(job, directory: Optional[str] = None) -> bool:
    """True when ``job`` keeps its settings in the template job folder.

    :param job: a :class:`spacr.batch.Job`.
    :param directory: the template job folder; :func:`_template_job_folder` when None.
    """
    path = job.settings_path
    return bool(path) and _within(os.path.abspath(path), directory or _template_job_folder())



def runnable_modules() -> List[str]:
    """The module keys a job can run: every module but the interactive-only ones."""
    from .cli import MODULES

    return sorted(k for k in MODULES if k not in INTERACTIVE_ONLY)


def _job_source(job: Job) -> str:
    """The project root ``job`` reads, from its resolved settings; ``''`` if none."""
    from .chaining import source_key

    module = resolve_module(job.module)
    try:
        values = _src_values({'src': resolve_job_settings(job).get(
            source_key(module.key if module is not None else job.module))})
    except (SettingsError, OSError):
        return ''
    return _normalised_source(values[0]) if values else ''


def _job_file_names(module: str, root: str, directory: Optional[str]) -> Tuple[str, str]:
    """A fresh ``(job file, base file)`` pair in the job folder."""
    target = directory or _template_job_folder()
    name = os.path.basename(os.path.normpath(root)) or 'plate'
    stem = os.path.join(target, f'{name}_{module}_{uuid.uuid4().hex[:6]}')
    return stem + '.json', stem + '.base.json'


def _write_job_pair(module: str, root: str, values: Mapping[str, Any],
                    directory: Optional[str]) -> Tuple[str, str]:
    """Write a job settings file and its frozen base copy; return both paths."""
    from .settings import SETTINGS_SCHEMA_VERSION, SETTINGS_VERSION_KEY

    stamped = dict(values)
    stamped.setdefault(SETTINGS_VERSION_KEY, SETTINGS_SCHEMA_VERSION)
    settings_path, base_path = _job_file_names(module, root, directory)
    _write_template_job_settings(settings_path, stamped)
    _write_template_job_settings(base_path, stamped)
    return settings_path, base_path


def suggested_module(folder: Any) -> str:
    """The module a dropped folder most likely wants.

    ``mask`` when the folder holds raw images, otherwise ``measure`` when
    ``merged`` exists, ``classify`` when the measurements database exists,
    and ``mask`` when nothing is recognised.

    :param folder: the source folder, or its ``orig`` folder.
    """
    from .validate import _raw_image_names

    root = _normalised_source(folder)
    if _raw_image_names(root)[1]:
        return 'mask'
    if os.path.isdir(_layout_merged_dir(root)):
        return 'measure'
    from .ports import measurements_db_path

    if os.path.isfile(measurements_db_path(root)):
        return 'classify'
    return 'mask'


def _new_job_for_folder(module: str, folder: Any, directory: Optional[str] = None,
                        origin: str = 'folder') -> Job:
    """A job of ``module`` for a source folder, with its own settings files.

    The settings file holds the source and the settings version stamp only;
    the module defaults fill the rest when it runs. The frozen base copy next
    to it is what Delta compares against. The job is not validated or added.

    :param module: a runnable module key.
    :param folder: the source folder; ``.../Plate/orig`` means ``.../Plate``.
    :param directory: where the files go; :func:`_template_job_folder` when None.
    :param origin: the job origin.
    :raises QueueError: for an unknown or interactive-only module.
    """
    from .chaining import source_key

    resolved = resolve_module(module)
    if resolved is None or resolved.key in INTERACTIVE_ONLY:
        raise QueueError(f'{module!r} is not a module a job can run.')
    root = _normalised_source(folder)
    settings_path, base_path = _write_job_pair(
        resolved.key, root, {source_key(resolved.key): root}, directory)
    name = os.path.basename(os.path.normpath(root)) or root
    return Job(module=resolved.key, settings=settings_path, base_settings=base_path,
               source=root, origin=origin, label=f'{resolved.key} {name}')


def _adopt_job_file(job: Job, directory: Optional[str] = None) -> Job:
    """Give ``job`` a settings file of its own in the job folder.

    A job loaded from an old queue file may hold an inline settings dict, or a
    path outside the job folder. Its settings are copied into a job file, so
    Settings and Delta work on it; the original file is never written.

    :param job: the job; changed in place.
    :param directory: the job folder; :func:`_template_job_folder` when None.
    :returns: ``job``.
    :raises SettingsError: when its settings cannot be read.
    """
    if not job.source:
        job.source = _job_source(job)
    if _is_template_job(job, directory):
        return job
    if isinstance(job.settings, Mapping):
        values = deepcopy(dict(job.settings))
    elif isinstance(job.settings, str) and job.settings.strip():
        values = dict(load_settings_file(job.settings))
    else:
        values = {}
    settings_path, base_path = _write_job_pair(
        job.module, job.source or 'job', values, directory)
    job.settings = settings_path
    job.base_settings = job.base_settings or base_path
    job.origin = job.origin or 'file'
    return job
