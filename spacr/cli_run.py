"""``spacr run``: the Job queue from the command line (item 1118).

Every subcommand goes through :class:`spacr.qt.job_queue.JobQueueController`,
the same object the Job queue screen and the run dashboard use, so there is one
loader, one validator and one runner. Nothing edits the queue file directly.

``spacr run list|add|move|edit|duplicate|remove|start|stop|dashboard``.
Unknown arguments exit with status 2; a change is refused (status 3) while
another spaCR holds the queue lock.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Callable, List, Optional

__all__ = ["main", "build_parser"]

EXIT_LOCKED = 3


def build_parser() -> argparse.ArgumentParser:
    """Build the ``spacr run`` parser.

    :returns: the parser with its subcommands.
    """
    from .qt.i18n import tr

    parser = argparse.ArgumentParser(
        prog="spacr run", description=tr("Run and manage the Job queue."))
    cmds = parser.add_subparsers(dest="command", required=True)
    lst = cmds.add_parser("list", help=tr("show the queue"))
    lst.add_argument("--json", action="store_true", help=tr("print one JSON document"))
    add = cmds.add_parser("add", help=tr("add a job for a folder, a settings file or a queue file"))
    add.add_argument("folder", nargs="?", help=tr("the folder to analyse"))
    add.add_argument("--settings", help=tr("a settings CSV or JSON to run"))
    add.add_argument("--queue", help=tr("a saved queue file to append"))
    add.add_argument("--module", help=tr("the module key"))
    move = cmds.add_parser("move", help=tr("move a job to a position (0 is first)"))
    move.add_argument("id")
    move.add_argument("index", type=int)
    edit = cmds.add_parser("edit", help=tr("change settings of a job: KEY=VALUE ..."))
    edit.add_argument("id")
    edit.add_argument("values", nargs="+", metavar="KEY=VALUE")
    dup = cmds.add_parser("duplicate", help=tr("copy a job"))
    dup.add_argument("id")
    rem = cmds.add_parser("remove", help=tr("take a job off the queue"))
    rem.add_argument("id")
    start = cmds.add_parser("start", help=tr("run jobs and wait until they are done"))
    start.add_argument("id", nargs="?", help=tr("run only this job"))
    start.add_argument("--from", dest="from_id", help=tr("run this job and every job below it"))
    start.add_argument("--no-dashboard", action="store_true", help=tr("do not serve the run dashboard"))
    stop = cmds.add_parser("stop", help=tr("stop a job"))
    stop.add_argument("id", nargs="?")
    dash = cmds.add_parser("dashboard", help=tr("the run dashboard of this computer"))
    group = dash.add_mutually_exclusive_group(required=True)
    group.add_argument("--status", action="store_true", help=tr("show the dashboards on this computer"))
    group.add_argument("--revoke", action="store_true",
                       help=tr("set a new password and sign every device out"))
    group.add_argument("--purge", action="store_true", help=tr("delete every dashboard session now"))
    return parser


def _err(text: str) -> None:
    """Print one line on stderr."""
    print(text, file=sys.stderr)


def _make_controller(threaded: bool, runner: Any = None) -> Any:
    """A Job queue controller in a Qt core application (no windows)."""
    from PySide6.QtCore import QCoreApplication

    if QCoreApplication.instance() is None:
        QCoreApplication(sys.argv[:1])
    from .qt.job_queue import JobQueueController

    return JobQueueController(threaded=threaded, runner=runner)


def _mirror(ctl: Any) -> None:
    """Print the controller console lines on stderr, as the GUI console would show them."""
    def show(source: str, values: Any) -> None:
        """One sentence."""
        try:
            print(source.format(**(values or {})), file=sys.stderr)
        except (KeyError, IndexError, ValueError):
            print(source, file=sys.stderr)

    ctl.notice.connect(show)
    ctl.problem.connect(show)


def _refuse_if_locked(ctl: Any) -> bool:
    """True (and a message) when another spaCR holds the queue lock."""
    from .queue_lock import QueueLock

    path = ctl.lock_path()
    if QueueLock.held_by_other(path):
        pid = QueueLock(path).owner_pid()
        _err(f"The queue is running in another spaCR (process {pid}); change it there "
             "or on its dashboard.")
        return True
    return False


def _cmd_list(ctl: Any, args: argparse.Namespace) -> int:
    """``spacr run list``."""
    from . import batch as bt

    if args.json:
        print(json.dumps(ctl.snapshot()["jobs"], indent=1))
    else:
        text = bt.plan(ctl.queue())
        print(text)
    return 0


def _cmd_add(ctl: Any, args: argparse.Namespace) -> int:
    """``spacr run add``."""
    given = [x for x in (args.folder, args.settings, args.queue) if x]
    if len(given) != 1:
        _err("Give exactly one of: a folder, --settings FILE or --queue FILE.")
        return 2
    if args.queue:
        jobs = ctl.add_queue_file(args.queue)
    elif args.settings:
        job = ctl.add_settings_file(args.settings, args.module)
        jobs = [job] if job else []
    else:
        job = ctl.add_folder(args.folder, args.module)
        jobs = [job] if job else []
    for job in jobs:
        print(job.id)
    ctl.save()
    return 0 if jobs else 1


def _cmd_edit(ctl: Any, args: argparse.Namespace) -> int:
    """``spacr run edit ID KEY=VALUE ...`` through the same validator as the page."""
    values = {}
    for item in args.values:
        if "=" not in item:
            _err(f"{item!r} is not KEY=VALUE.")
            return 2
        key, _, text = item.partition("=")
        values[key.strip()] = text
    problems = ctl.edit_settings(args.id, values)
    for problem in problems:
        _err(str(problem))
    ctl.save()
    return 1 if any(p.is_error for p in problems) else 0


def _cmd_start(ctl: Any, args: argparse.Namespace, pump: Callable[[], None]) -> int:
    """``spacr run start``: queue the jobs and wait until the queue is idle."""
    from . import batch as bt
    from .qt.job_queue import EDITABLE_STATUSES

    if args.id and args.from_id:
        _err("Give a job id or --from, not both.")
        return 2
    if args.id:
        started = 1 if ctl.request_run(args.id) else 0
    elif args.from_id:
        started = ctl.request_run_from(args.from_id)
    else:
        started = sum(1 for job in list(ctl.queue().jobs)
                      if job.status in EDITABLE_STATUSES and ctl.request_run(job.id))
    if not started:
        _err("Nothing was started.")
        return 1
    try:
        while ctl.running_id() or ctl.waiting():
            pump()
            time.sleep(0.05)
        pump()
    except KeyboardInterrupt:
        _err("Stopping at the next safe point...")
        ctl.shutdown()
        return 130
    failed = [j.id for j in ctl.queue().jobs if j.status == bt.STATUS_FAILED]
    for job in ctl.queue().jobs:
        print(f"{job.id}\t{job.status}")
    return 1 if failed else 0


def _dashboard_sessions() -> List[Any]:
    """Every dashboard session folder on this computer."""
    from .run_dashboard.config import state_root
    from .run_dashboard.session import DashboardSession

    root = state_root()
    found = []
    if root.is_dir():
        for folder in sorted(root.iterdir()):
            sess = DashboardSession.load(folder) if folder.is_dir() else None
            if sess is not None:
                found.append(sess)
    return found


def _cmd_dashboard(args: argparse.Namespace) -> int:
    """``spacr run dashboard --status|--revoke|--purge`` (works on the session files)."""
    from .run_dashboard import auth, session

    sessions = _dashboard_sessions()
    if args.status:
        if not sessions:
            print("No run dashboard on this computer.")
        for sess in sessions:
            print(f"{sess.machine}  name {sess.username}  {sess.mode}  port {sess.port}  "
                  f"expires {sess.expires or 'when the run ends + 24 h'}"
                  + (f"  {sess.public_url}" if sess.public_url else ""))
        return 0
    if args.revoke:
        if not sessions:
            _err("No run dashboard on this computer.")
            return 1
        for sess in sessions:
            password = auth.new_password()
            sess.password_hash = auth.hash_password(password)
            sess.save()
            print(f"{sess.machine}  name {sess.username}  new password {password}")
        return 0
    from .run_dashboard.config import state_root

    removed = []
    for sess in sessions:
        if sess.tunnel and sess.tunnel.get("kind") == "cloudflared":
            session._kill_cloudflared(sess.tunnel.get("pid"))
        sess.delete()
        removed.append(sess.session_id)
    removed += session.purge_expired(state_root())
    print(f"Removed {len(removed)} dashboard session(s).")
    return 0


def main(argv: Optional[List[str]] = None, *, threaded: bool = True,
         runner: Any = None) -> int:
    """Run ``spacr run``.

    :param argv: the arguments after ``run``; the process arguments when None.
    :param threaded: run jobs on a worker thread (tests pass False).
    :param runner: a per-job runner replacing the subprocess one (tests).
    :returns: 0 on success, 1 on failure, 2 for bad arguments, 3 when another
        spaCR holds the queue lock.
    :raises SystemExit: status 2 for arguments argparse rejects.
    """
    args = build_parser().parse_args(argv)
    if args.command == "dashboard":
        return _cmd_dashboard(args)
    ctl = _make_controller(threaded and args.command == "start", runner)
    _mirror(ctl)
    try:
        if args.command == "list":
            return _cmd_list(ctl, args)
        if args.command == "stop":
            if _refuse_if_locked(ctl):
                return EXIT_LOCKED
            _err("Nothing is running here.")
            return 1
        if _refuse_if_locked(ctl):
            return EXIT_LOCKED
        if args.command == "add":
            return _cmd_add(ctl, args)
        if args.command == "move":
            ok = ctl.move(args.id, args.index)
            ctl.save()
            return 0 if ok else 1
        if args.command == "edit":
            return _cmd_edit(ctl, args)
        if args.command == "duplicate":
            clone = ctl.duplicate(args.id)
            if clone is not None:
                print(clone.id)
            ctl.save()
            return 0 if clone is not None else 1
        if args.command == "remove":
            ok = ctl.remove(args.id)
            ctl.save()
            return 0 if ok else 1
        if args.command == "start":
            from PySide6.QtCore import QCoreApplication

            manager = None
            if not args.no_dashboard:
                from .run_dashboard.config import load_settings

                settings = load_settings()
                if settings.enabled:
                    from .run_dashboard.manager import DashboardManager

                    manager = DashboardManager(ctl, settings, echo=_err)
            try:
                return _cmd_start(ctl, args, QCoreApplication.processEvents)
            finally:
                if manager is not None:
                    manager.stop()
        return 2
    finally:
        if args.command == "start":
            ctl.shutdown()
        ctl.deleteLater()
