"""Run dashboard (1118) step 4: the Qt bridge."""
from __future__ import annotations

import threading

import pytest
from PySide6.QtCore import QThread

from spacr.run_dashboard import service
from spacr.run_dashboard.events import EventHub
from spacr.run_dashboard.qt_bridge import QueueBridge
from tests.qt.test_job_queue_1116 import make_controller, _spacr_home, _ready_job, FakeRunner  # noqa: F401


def _wait(qtbot, future, timeout=5000):
    qtbot.waitUntil(future.done, timeout=timeout)
    return future


def test_bridge_call_from_other_thread_runs_on_controller_thread(make_controller, qtbot, monkeypatch):
    ctl = make_controller()
    bridge = QueueBridge(ctl, EventHub())
    seen = {}

    def probe(c, args, ctx):
        seen["thread"] = QThread.currentThread()
        return {"ok": True}

    monkeypatch.setitem(service.OPERATIONS, "snapshot",
                        service.Operation("snapshot", service._v_none, probe))
    holder = {}
    worker = threading.Thread(target=lambda: holder.setdefault("f", bridge.call("snapshot")))
    worker.start()
    worker.join()
    assert _wait(qtbot, holder["f"]).result() == {"ok": True}
    assert seen["thread"] is ctl.thread()
    assert seen["thread"] is not None and threading.current_thread() is not worker


def test_bridge_rejects_unlisted_operation(make_controller):
    ctl = make_controller()
    bridge = QueueBridge(ctl, EventHub())
    with pytest.raises(service.ServiceError) as err:
        bridge.call("shell", cmd="rm -rf /")
    assert err.value.status == 404
    with pytest.raises(service.ServiceError):
        bridge.call("stop", id="../etc")


def test_bridge_publishes_state_and_console(make_controller, qtbot, tmp_path):
    ctl = make_controller()
    hub = EventHub()
    bridge = QueueBridge(ctl, hub)
    job = _ready_job(ctl, tmp_path)
    qtbot.waitUntil(lambda: any(e["kind"] == "state" for e in hub.since(0)), timeout=3000)
    state = [e for e in hub.since(0) if e["kind"] == "state"][-1]["data"]
    assert state["jobs"][0]["id"] == job.id
    ctl.console_text.emit(job.id, "hello", False)
    assert hub.since(0)[-1] == {"seq": hub.seq, "kind": "console",
                                "data": {"job": job.id, "error": False, "text": "hello"}}


def test_bridge_error_in_operation_is_a_500_not_a_crash(make_controller, qtbot, monkeypatch):
    ctl = make_controller()
    bridge = QueueBridge(ctl, EventHub())

    def boom(c, a, x):
        raise RuntimeError("secret path /etc/shadow")

    monkeypatch.setitem(service.OPERATIONS, "snapshot",
                        service.Operation("snapshot", service._v_none, boom))
    future = _wait(qtbot, bridge.call("snapshot"))
    exc = future.exception()
    assert exc.status == 500 and "shadow" not in exc.message
