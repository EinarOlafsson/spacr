"""The whitelist of things the page may ask for, each with its argument checks.

Pure Python (no Qt): every operation takes the Job queue controller and calls
it, nothing else. There is no second runner and no second settings loader.
The page cannot name a path except a folder to add as a job, and that folder
(and every path-like setting value) must lie inside the allowed roots.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional

__all__ = ["OPERATIONS", "Operation", "ServiceError", "ServiceContext",
           "allowed_roots", "path_allowed", "validate_args", "FORBIDDEN_KEYS"]

_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,99}$")
#: job fields and settings keys the page may never write
FORBIDDEN_KEYS = frozenset({"overrides", "settings", "depends_on", "runner",
                            "model_metadata", "base_settings", "log_path"})


class ServiceError(Exception):
    """A refused request: ``status`` is the HTTP status, ``message`` for the person.

    :param message: the reason, shown to the person.
    """

    def __init__(self, message: str, status: int = 400, problems: Optional[list] = None):
        """Remember the status and the problem list."""
        super().__init__(message)
        self.status = status
        self.message = message
        self.problems = problems or []


@dataclass
class ServiceContext:
    """What an operation needs besides the controller.

    :param extra_roots: folders the machine owner allowed (``dashboard/allowed_roots``).
    :param actor: who asks, for the console line ("phone 192.168.1.23").
    """

    extra_roots: List[str] = field(default_factory=list)
    actor: str = ""


@dataclass(frozen=True)
class Operation:
    """One whitelisted operation.

    :param name: the operation name the client sends.
    :param validate: checks and normalises the arguments, raising :class:`ServiceError`.
    :param run: performs it on the controller with the validated arguments and context.
    """

    name: str
    validate: Callable[[Mapping[str, Any]], Dict[str, Any]]
    run: Callable[[Any, Dict[str, Any], ServiceContext], Any]
    mutating: bool = False


# ------------------------------------------------------------- helpers ---

def _job_id(args: Mapping[str, Any]) -> str:
    """The checked ``id`` argument."""
    value = args.get("id")
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise ServiceError("Not a valid job id.", 400)
    return value


def _real(path: str) -> str:
    """The real path with ``~`` expanded."""
    return os.path.realpath(os.path.expanduser(path))


def allowed_roots(ctl: Any, ctx: ServiceContext) -> List[str]:
    """Folders the page may use: sources of jobs in the queue + the owner list.

    ``/`` and the home folder itself are never roots.

    :param ctl: the Job queue controller.
    :param ctx: the context.
    """
    never = {os.path.realpath(os.sep), os.path.realpath(os.path.expanduser("~"))}
    roots: List[str] = []
    candidates = [job.source for job in ctl.queue().jobs if job.source]
    candidates += list(ctx.extra_roots or [])
    for item in candidates:
        if not item or not str(item).strip():
            continue
        real = _real(str(item))
        if real not in never and real not in roots:
            roots.append(real)
    return roots


def path_allowed(path: str, roots: List[str]) -> bool:
    """True when the real path lies inside one of ``roots`` (symlinks resolved).

    :param path: the path to check.
    :param roots: real root folders.
    """
    real = _real(path)
    return any(real == r or real.startswith(r.rstrip(os.sep) + os.sep) for r in roots)


def _scalar_ok(value: Any) -> bool:
    """True for a JSON scalar the page may send."""
    if isinstance(value, str):
        return len(value) <= 4096 and "\x00" not in value
    return value is None or isinstance(value, (bool, int, float))


def _check_values(values: Any) -> Dict[str, Any]:
    """The checked ``values`` of an edit: scalars or lists of scalars only."""
    if not isinstance(values, dict) or not values or len(values) > 200:
        raise ServiceError("Send between 1 and 200 settings.", 400)
    clean: Dict[str, Any] = {}
    for key, value in values.items():
        if not isinstance(key, str) or not _KEY_RE.match(key):
            raise ServiceError("Not a valid setting name.", 400)
        if key in FORBIDDEN_KEYS:
            raise ServiceError(f"{key} cannot be changed from the page.", 403)
        if isinstance(value, list):
            if len(value) > 1000 or not all(_scalar_ok(v) for v in value):
                raise ServiceError(f"{key}: a list may hold plain values only.", 400)
        elif not _scalar_ok(value):
            raise ServiceError(f"{key}: not a plain value.", 400)
        clean[key] = value
    return clean


def _jsonable(value: Any) -> Any:
    """``value`` as JSON-safe data (text for anything exotic)."""
    return json.loads(json.dumps(value, default=str))


def _say(ctl: Any, ctx: ServiceContext, what: str, **values: Any) -> None:
    """One console line about what the page did."""
    ctl._say("Dashboard {who}: {what}", who=ctx.actor or "?",
             what=what.format(**values))


def _find(ctl: Any, job_id: str) -> Any:
    """The job, or a 404."""
    job = ctl.queue().find(job_id)
    if job is None:
        raise ServiceError("No such job.", 404)
    return job


def _problems(problems: List[Any]) -> List[Dict[str, Any]]:
    """Problems as JSON data."""
    return [{"job": p.job_id, "severity": p.severity, "message": p.message,
             "fix": p.fix, "setting": p.setting} for p in problems]


# ----------------------------------------------------------- operations ---

def _v_none(args: Mapping[str, Any]) -> Dict[str, Any]:
    """No arguments."""
    return {}


def _v_id(args: Mapping[str, Any]) -> Dict[str, Any]:
    """One job id."""
    return {"id": _job_id(args)}


def _run_snapshot(ctl: Any, args: Dict[str, Any], ctx: ServiceContext) -> Any:
    """The queue as data."""
    return _jsonable(ctl.snapshot())


def _run_modules(ctl: Any, args: Dict[str, Any], ctx: ServiceContext) -> Any:
    """The modules a job can run, with the names the dock shows."""
    from .. import batch as bt
    from ..qt.job_queue import module_label

    return [{"key": key, "label": module_label(key)} for key in bt.runnable_modules()]


def _run_settings(ctl: Any, args: Dict[str, Any], ctx: ServiceContext) -> Any:
    """The resolved settings of a job, path values relative to its folder."""
    from .. import batch as bt

    job = _find(ctl, args["id"])
    try:
        resolved = bt.resolve_job_settings(job)
    except Exception as exc:  # noqa: BLE001 - shown as the reason
        raise ServiceError(str(exc).splitlines()[0], 422) from exc
    source = os.path.realpath(job.source) if job.source else ""
    values: Dict[str, Any] = {}
    for key in sorted(resolved):
        if key in FORBIDDEN_KEYS:
            continue
        value = _jsonable(resolved[key])
        if isinstance(value, str) and source and bt._looks_like_path(value):
            real = os.path.realpath(os.path.expanduser(value))
            if real == source or real.startswith(source + os.sep):
                value = "./" + os.path.relpath(real, source) if real != source else "."
        values[key] = value
    return {"id": job.id, "module": job.module, "editable": ctl.is_editable(job.id),
            "values": values}


def _v_add(args: Mapping[str, Any]) -> Dict[str, Any]:
    """Module + folder of a new job."""
    from .. import batch as bt

    module, folder = args.get("module"), args.get("folder")
    if not isinstance(module, str) or module not in bt.runnable_modules():
        raise ServiceError("That module cannot run as a job.", 400)
    if not isinstance(folder, str) or not folder.strip() or len(folder) > 4096 or "\x00" in folder:
        raise ServiceError("Give the folder to analyse.", 400)
    return {"module": module, "folder": folder}


def _run_add(ctl: Any, args: Dict[str, Any], ctx: ServiceContext) -> Any:
    """Add a job for a folder inside the allowed roots."""
    roots = allowed_roots(ctl, ctx)
    if not path_allowed(args["folder"], roots):
        raise ServiceError(
            "That folder is not one this page may use. Add it in spaCR on this "
            "computer, or list it in the dashboard folders setting.", 403)
    job = ctl.add_folder(_real(args["folder"]), args["module"])
    if job is None:
        raise ServiceError("That is not a folder.", 400)
    _say(ctl, ctx, "added {job}", job=job.id)
    return {"ok": True, "id": job.id}


def _run_duplicate(ctl: Any, args: Dict[str, Any], ctx: ServiceContext) -> Any:
    """Copy a job."""
    _find(ctl, args["id"])
    clone = ctl.duplicate(args["id"])
    if clone is None:
        raise ServiceError("Could not copy the job.", 409)
    _say(ctl, ctx, "copied {job}", job=args["id"])
    return {"ok": True, "id": clone.id}


def _run_remove(ctl: Any, args: Dict[str, Any], ctx: ServiceContext) -> Any:
    """Remove a job that is neither running nor waiting."""
    _find(ctl, args["id"])
    if not ctl.remove(args["id"]):
        raise ServiceError("A running or waiting job cannot be removed.", 409)
    _say(ctl, ctx, "removed {job}", job=args["id"])
    return {"ok": True}


def _v_move(args: Mapping[str, Any]) -> Dict[str, Any]:
    """Job id + new index."""
    index = args.get("index")
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index <= 10000:
        raise ServiceError("Not a valid position.", 400)
    return {"id": _job_id(args), "index": index}


def _run_move(ctl: Any, args: Dict[str, Any], ctx: ServiceContext) -> Any:
    """Move a job."""
    _find(ctl, args["id"])
    if not ctl.move(args["id"], args["index"]):
        raise ServiceError("That job cannot be moved there.", 409)
    _say(ctl, ctx, "moved {job}", job=args["id"])
    return {"ok": True}


def _v_edit(args: Mapping[str, Any]) -> Dict[str, Any]:
    """Job id + values."""
    return {"id": _job_id(args), "values": _check_values(args.get("values"))}


def _run_edit(ctl: Any, args: Dict[str, Any], ctx: ServiceContext) -> Any:
    """Edit settings; path-like values must stay inside the allowed roots."""
    from .. import batch as bt

    job = _find(ctl, args["id"])
    roots = allowed_roots(ctl, ctx)
    base = job.source or ""
    for key, value in args["values"].items():
        for item in (value if isinstance(value, list) else [value]):
            if isinstance(item, str) and bt._looks_like_path(item):
                full = item if os.path.isabs(os.path.expanduser(item)) else os.path.join(base, item)
                if not path_allowed(full, roots):
                    raise ServiceError(f"{key}: that path is outside the folders this page may use.", 403)
    problems = ctl.edit_settings(args["id"], args["values"])
    errors = [p for p in problems if p.is_error]
    if errors:
        raise ServiceError("Some settings were not accepted.", 422, _problems(problems))
    _say(ctl, ctx, "changed settings of {job}", job=args["id"])
    return {"ok": True, "problems": _problems(problems)}


def _run_run(ctl: Any, args: Dict[str, Any], ctx: ServiceContext) -> Any:
    """Put a job on the run list."""
    _find(ctl, args["id"])
    if not ctl.request_run(args["id"]):
        raise ServiceError("The job was not started; the console lists why.", 409)
    _say(ctl, ctx, "started {job}", job=args["id"])
    return {"ok": True}


def _run_run_from(ctl: Any, args: Dict[str, Any], ctx: ServiceContext) -> Any:
    """Run a job and every job below it."""
    _find(ctl, args["id"])
    count = ctl.request_run_from(args["id"])
    if not count:
        raise ServiceError("Nothing was started; the console lists why.", 409)
    _say(ctl, ctx, "started {count} jobs from {job}", count=count, job=args["id"])
    return {"ok": True, "count": count}


def _run_rerun(ctl: Any, args: Dict[str, Any], ctx: ServiceContext) -> Any:
    """Run again: a copy of the job (finished jobs are locked), then run it."""
    _find(ctl, args["id"])
    clone = ctl.duplicate(args["id"])
    if clone is None:
        raise ServiceError("Could not copy the job.", 409)
    if not ctl.request_run(clone.id):
        raise ServiceError("The copy was not started; the console lists why.", 409)
    _say(ctl, ctx, "ran {job} again as {new}", job=args["id"], new=clone.id)
    return {"ok": True, "id": clone.id}


def _run_stop(ctl: Any, args: Dict[str, Any], ctx: ServiceContext) -> Any:
    """Stop a job."""
    _find(ctl, args["id"])
    if not ctl.stop(args["id"]):
        raise ServiceError("That job is not running or waiting.", 409)
    _say(ctl, ctx, "stopped {job}", job=args["id"])
    return {"ok": True}


def _run_pause(ctl: Any, args: Dict[str, Any], ctx: ServiceContext) -> Any:
    """Hold the queue."""
    if not ctl.pause():
        raise ServiceError("Nothing to pause.", 409)
    _say(ctl, ctx, "paused the queue")
    return {"ok": True}


def _run_resume(ctl: Any, args: Dict[str, Any], ctx: ServiceContext) -> Any:
    """Let the queue go on."""
    if not ctl.resume():
        raise ServiceError("The queue is not paused.", 409)
    _say(ctl, ctx, "resumed the queue")
    return {"ok": True}


def _run_job_info(ctl: Any, args: Dict[str, Any], ctx: ServiceContext) -> Any:
    """What the server needs to read a log or list figures (controller data only)."""
    job = _find(ctl, args["id"])
    return {"id": job.id, "log_path": job.log_path, "source": job.source,
            "started": job.started, "finished": job.finished, "status": job.status}


OPERATIONS: Dict[str, Operation] = {op.name: op for op in (
    Operation("snapshot", _v_none, _run_snapshot),
    Operation("modules", _v_none, _run_modules),
    Operation("settings", _v_id, _run_settings),
    Operation("job_info", _v_id, _run_job_info),
    Operation("add_job", _v_add, _run_add, True),
    Operation("duplicate", _v_id, _run_duplicate, True),
    Operation("remove", _v_id, _run_remove, True),
    Operation("move", _v_move, _run_move, True),
    Operation("edit_settings", _v_edit, _run_edit, True),
    Operation("run", _v_id, _run_run, True),
    Operation("run_from", _v_id, _run_run_from, True),
    Operation("rerun", _v_id, _run_rerun, True),
    Operation("stop", _v_id, _run_stop, True),
    Operation("pause", _v_none, _run_pause, True),
    Operation("resume", _v_none, _run_resume, True),
)}


def validate_args(op: str, args: Mapping[str, Any]) -> Dict[str, Any]:
    """Check ``args`` for operation ``op`` before it goes anywhere near the controller.

    :param op: the operation name; must be in :data:`OPERATIONS`.
    :param args: what the page sent.
    :raises ServiceError: 404 for an unlisted operation, 400/403 for bad arguments.
    """
    operation = OPERATIONS.get(op)
    if operation is None:
        raise ServiceError("Unknown operation.", 404)
    return operation.validate(dict(args or {}))
