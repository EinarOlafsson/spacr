"""One background-job lifecycle for the screens that run a job at a time.

The Agreement, Align, Convert, Foreign, Image import, Model compare and Report
screens each carried their own copy of the same lifecycle: start a worker,
hand its result to a completion handler on the GUI thread, retire the thread
once its event loop has exited, and stop running threads when the screen
closes. :class:`ScreenJobs` and :class:`StopJobsOnClose` are that lifecycle,
once.

The host provides ``_threaded``, ``_jobs`` (a list of ``(thread, worker)``),
``_pending``, ``_busy``, ``_thread``, ``_worker``, the ``_job_settled`` and
``job_finished`` signals, ``_update_controls``, ``_on_job_error`` and
``_on_worker_error_text``.
"""
from __future__ import annotations

from functools import partial
from typing import Any, Callable, Dict

from ..bridge import _wait_serving_the_interface, make_thread, thread_has_stopped

__all__ = ["ScreenJobs", "StopJobsOnClose"]


class ScreenJobs:
    """Run one callable at a time off the GUI thread, for a QWidget screen."""

    def _run_job(self, fn: Callable[[], Any],
                 on_done: Callable[[Any], None]) -> bool:
        """Run ``fn`` off the GUI thread and hand its result to ``on_done``.

        ``PipelineWorker.finished`` is emitted *in the worker thread*, and
        PySide6 invokes a plain closure connected to it directly, on that same
        thread; a completion handler that fills a widget would then build Qt
        objects off the GUI thread, which is undefined behaviour. So
        ``finished`` is chained through the ``_job_settled`` signal into a
        *bound method* of the widget, which has GUI-thread affinity -- Qt then
        queues the call and the handler runs where every other widget call
        runs.

        The worker is deliberately **not** scheduled for deletion; see
        :func:`spacr.qt.bridge.make_thread` for the segfault that caused.

        With ``threaded=False`` the call runs inline and the same signals
        fire, so both paths behave identically from outside.

        :param fn: the work, called with no arguments.
        :param on_done: called on the GUI thread with what ``fn`` returned.
        :returns: True once the job is started (threaded) or succeeded (inline).
        """
        if not self._threaded:
            ok = True
            try:
                on_done(fn())
            except Exception as e:
                self._on_job_error(e)
                ok = False
            self._update_controls()
            self.job_finished.emit(ok)
            return ok

        box: Dict[str, Any] = {}
        thread, worker = make_thread(partial(self._capture, fn), box)
        self._jobs.append((thread, worker))
        self._thread, self._worker = thread, worker
        self._pending.append((box, on_done))
        worker.error.connect(self._on_worker_error_text)
        worker.finished.connect(self._job_settled)
        thread.finished.connect(self._retire_finished_jobs)
        self._busy = True
        self._update_controls()
        thread.start()
        return True

    @staticmethod
    def _capture(fn: Callable[[], Any], payload: Dict[str, Any]) -> None:
        """Run ``fn`` in the worker thread and stash its result in ``payload``.

        The payload is how a value crosses back from the worker: a return
        would be swallowed by the runner. A named method rather than a
        closure, so the body can be tested without running a thread.

        :param fn: the work.
        :param payload: the dictionary the result is stored in, as ``"result"``.
        """
        payload["result"] = fn()

    def _on_job_settled(self, ok: bool) -> None:
        """Finish the oldest in-flight job. Always on the GUI thread.

        :param ok: whether the worker finished without an error.
        """
        self._busy = False
        box, on_done = self._pending.pop(0) if self._pending else ({}, None)
        ok = bool(ok)
        if ok and on_done is not None:
            try:
                on_done(box.get("result"))
            except Exception as e:
                self._on_job_error(e)
                ok = False
        self._update_controls()
        self.job_finished.emit(ok)

    def _retire_finished_jobs(self) -> None:
        """Retire every job whose QThread has stopped. GUI thread only.

        A BOUND METHOD, not a closure: with a closure PySide6 makes the
        QThread itself the receiver, and ``make_thread`` connects
        ``thread.finished -> thread.deleteLater`` first; slots run in
        connection order, so the deferred delete is posted ahead of the
        closure and Qt discards queued events for a destroyed receiver. The
        job was then never retired and ``active_jobs()`` never returned to
        zero.

        It sweeps rather than naming a sender for the same reason: by the
        time this runs, the emitter may be exactly what is gone, and
        ``QObject.sender()`` is null for a queued call whose emitter was
        destroyed.
        """
        for thread, _worker in list(self._jobs):
            if thread_has_stopped(thread):
                self._retire_job(thread)

    def _retire_job(self, thread) -> None:
        """Release *this* job's references once its own event loop has exited.

        :param thread: the QThread to forget.
        """
        self._jobs = [(t, w) for (t, w) in self._jobs if t is not thread]
        if self._thread is thread:
            self._thread = None
            self._worker = None

    def active_jobs(self) -> int:
        """How many compute threads are still winding down."""
        return len(self._jobs)


class StopJobsOnClose:
    """Stop the screen's running job threads before the widget closes."""

    def closeEvent(self, event):  # noqa: N802
        """Let every in-flight compute thread finish before the widget dies.

        :param event: the close event, passed on to the base class once each
            running job thread has been asked to quit and waited on (up to
            five seconds each).
        """
        for thread, _worker in list(self._jobs):
            try:
                if thread.isRunning():
                    thread.quit()
                    _wait_serving_the_interface(thread, 5000)
            except RuntimeError:
                pass
        super().closeEvent(event)
