"""The only door from the web thread to the Job queue controller.

The controller is a QObject on the main thread and is not thread-safe, so the
server thread never touches it: it posts ``(operation, arguments)`` here, a
queued signal runs the operation on the controller thread, and the result
comes back through a :class:`concurrent.futures.Future`. Only operations in
:data:`spacr.run_dashboard.service.OPERATIONS` exist; arguments are validated
before anything is posted.
"""
from __future__ import annotations

import concurrent.futures
from typing import Any, Dict, Optional

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from . import service
from .events import EventHub

__all__ = ["QueueBridge"]

_MAX_CONSOLE_CHUNK = 64 * 1024


class QueueBridge(QObject):
    """Run whitelisted operations on the controller thread and publish its signals.

    :param controller: the Job queue controller (the bridge lives in its thread).
    :param hub: where events for the page go.
    :param extra_roots: folders the machine owner allowed.
    """

    _invoke = Signal(object)

    def __init__(self, controller: Any, hub: EventHub, extra_roots: Optional[list] = None):
        """Connect to the controller; nothing is published until it changes."""
        super().__init__(controller)
        self._ctl = controller
        self._hub = hub
        self._extra_roots = list(extra_roots or [])
        self._closed = False
        self._invoke.connect(self._run, Qt.QueuedConnection)
        self._dirty = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._flush_state)
        controller.jobs_changed.connect(self._mark_dirty)
        controller.job_changed.connect(self._mark_dirty)
        controller.running_changed.connect(self._mark_dirty)
        controller.console_text.connect(self._on_console)
        controller.notice.connect(lambda s, v: self._on_notice(s, v, False))
        controller.problem.connect(lambda s, v: self._on_notice(s, v, True))

    # ----------------------------------------------------- web -> Qt ---

    def call(self, op: str, ctx: Optional[service.ServiceContext] = None,
             **args: Any) -> "concurrent.futures.Future":
        """Run ``op`` on the controller thread. Callable from any thread.

        :param op: an operation name from the whitelist.
        :param ctx: who asks (for the console line).
        :param args: the operation arguments; validated first.
        :returns: a future with the result, or a :class:`service.ServiceError`.
        :raises service.ServiceError: at once, when the operation is unknown or
            the arguments are not valid.
        """
        clean = service.validate_args(op, args)
        future: concurrent.futures.Future = concurrent.futures.Future()
        if self._closed:
            future.set_exception(service.ServiceError("The dashboard is closed.", 503))
            return future
        context = service.ServiceContext(extra_roots=list(self._extra_roots),
                                         actor=(ctx.actor if ctx else ""))
        self._invoke.emit((op, clean, context, future))
        return future

    def _run(self, item: Any) -> None:
        """Controller thread: execute one posted operation."""
        op, args, context, future = item
        if not future.set_running_or_notify_cancel():
            return
        try:
            operation = service.OPERATIONS[op]
            future.set_result(operation.run(self._ctl, args, context))
        except service.ServiceError as exc:
            future.set_exception(exc)
        except Exception as exc:  # noqa: BLE001 - never kill the GUI for a bad request
            future.set_exception(service.ServiceError(f"Failed: {type(exc).__name__}", 500))

    def close(self) -> None:
        """Refuse further calls."""
        self._closed = True

    # ----------------------------------------------------- Qt -> web ---

    def _mark_dirty(self, *_args: Any) -> None:
        """Something changed; send one state event soon, not one per change."""
        self._dirty = True
        if not self._timer.isActive():
            self._timer.start()

    def _flush_state(self) -> None:
        """Publish the whole queue state."""
        if not self._dirty or self._closed:
            return
        self._dirty = False
        data: Dict[str, Any] = service._jsonable(self._ctl.snapshot())
        data["seq"] = self._hub.publish("state", data)

    def publish_now(self) -> None:
        """Publish the state without waiting for the timer."""
        self._dirty = True
        self._flush_state()

    def _on_console(self, job_id: str, text: str, is_error: bool) -> None:
        """Console text of a job goes to the page."""
        if self._closed or not text:
            return
        for start in range(0, len(text), _MAX_CONSOLE_CHUNK):
            self._hub.publish("console", {"job": job_id, "error": bool(is_error),
                                          "text": text[start:start + _MAX_CONSOLE_CHUNK]})

    def _on_notice(self, source: str, values: Any, problem: bool) -> None:
        """A console sentence goes to the page, in English."""
        if self._closed:
            return
        try:
            text = source.format(**(values or {}))
        except (KeyError, IndexError, ValueError):
            text = source
        self._hub.publish("notice", {"text": text, "problem": problem})
