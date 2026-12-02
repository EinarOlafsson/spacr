"""Run dashboard (1118) step 1: pause/resume, snapshot, edit_settings, queue lock."""
from __future__ import annotations

import json
import threading
import time

import pytest

from spacr import batch as bt
from spacr import cancellation
from tests.qt.test_job_queue_1116 import FakeRunner, _plate, _ready_job  # noqa: F401
from tests.qt.test_job_queue_1116 import make_controller, _spacr_home  # noqa: F401


class CancellableRunner(FakeRunner):
    """Runs until the cooperative cancel arrives (like a real module)."""

    def __call__(self, job, settings_path, log_path):
        self.calls.append((job.id, job.module))
        from pathlib import Path
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text("Progress: 3/10\n", encoding="utf-8")
        end = time.monotonic() + (self.delay or 0.0)
        while time.monotonic() < end:
            cancellation.checkpoint()
            time.sleep(0.02)
        return 0


def test_pause_holds_queue_and_resume_requeues(make_controller, qtbot, tmp_path):
    runner = CancellableRunner(delay=6.0)
    ctl = make_controller(threaded=True, runner=runner)
    one = _ready_job(ctl, tmp_path, "P1")
    two = _ready_job(ctl, tmp_path, "P2")
    ctl.request_run(one.id)
    ctl.request_run(two.id)
    qtbot.waitUntil(lambda: ctl.running_id() == one.id and bool(runner.calls), timeout=8000)
    assert ctl.pause() and ctl.paused
    qtbot.waitUntil(lambda: ctl.running_id() == "", timeout=15000)
    assert one.status == bt.STATUS_NOT_RUN and "resume" in one.error
    assert runner.calls == [(one.id, "mask")]          # job 2 never started
    assert ctl.waiting() == [one.id, two.id]           # job 1 is first again
    runner.delay = 0.0
    assert ctl.resume() and not ctl.paused
    qtbot.waitUntil(lambda: two.status == bt.STATUS_SUCCESS, timeout=20000)
    assert [c[0] for c in runner.calls] == [one.id, one.id, two.id]
    qtbot.waitUntil(lambda: ctl.active_threads() == 0, timeout=15000)


def test_pause_without_work_is_refused(make_controller):
    ctl = make_controller()
    assert not ctl.pause() and not ctl.resume()


def test_edit_settings_rejects_unknown_key_and_bad_type(make_controller, tmp_path):
    ctl = make_controller()
    job = _ready_job(ctl, tmp_path)
    before = bt._read_job_settings(job)
    bad_key = ctl.edit_settings(job.id, {"no_such_setting_x": 1})
    assert bad_key and bad_key[0].is_error and bad_key[0].setting == "no_such_setting_x"
    bad_type = ctl.edit_settings(job.id, {"nucleus_channel": "not-a-number"})
    assert bad_type and bad_type[0].is_error
    assert bt._read_job_settings(job) == before          # nothing was written


def test_edit_settings_writes_through_save_job_settings(make_controller, tmp_path, monkeypatch):
    ctl = make_controller()
    job = _ready_job(ctl, tmp_path)
    calls = []
    real = bt._save_job_settings

    def spy(j, values):
        calls.append(dict(values))
        return real(j, values)

    monkeypatch.setattr(bt, "_save_job_settings", spy)
    ctl.edit_settings(job.id, {"nucleus_channel": "1"})
    assert calls == [{"nucleus_channel": 1}]
    assert bt._read_job_settings(job)["nucleus_channel"] == 1


def test_edit_settings_refuses_a_locked_job(make_controller, tmp_path):
    ctl = make_controller()
    job = _ready_job(ctl, tmp_path)
    job.status = bt.STATUS_SUCCESS
    problems = ctl.edit_settings(job.id, {"nucleus_channel": 1})
    assert problems and problems[0].is_error


def test_snapshot_is_json_serialisable_and_has_machine(make_controller, tmp_path):
    import socket

    ctl = make_controller()
    job = _ready_job(ctl, tmp_path, "PlateOne")
    snap = json.loads(json.dumps(ctl.snapshot()))
    assert snap["machine"] == socket.gethostname()
    assert snap["jobs"][0]["id"] == job.id
    assert snap["jobs"][0]["source"] == "PlateOne"       # basename only
    assert str(tmp_path) not in json.dumps(snap)
    assert snap["paused"] is False and snap["running_id"] == ""


def test_phase_is_read_from_the_log(make_controller, qtbot, tmp_path):
    ctl = make_controller(threaded=True, runner=CancellableRunner(delay=1.0))
    job = _ready_job(ctl, tmp_path)
    ctl.request_run(job.id)
    qtbot.waitUntil(lambda: ctl.phase(job.id)["total"] == 10, timeout=10000)
    assert ctl.phase(job.id)["done"] == 3
    qtbot.waitUntil(lambda: ctl.active_threads() == 0 and not ctl.running_id(), timeout=15000)


def test_queue_lock_is_held_while_running(make_controller, qtbot, tmp_path):
    from spacr.queue_lock import QueueLock

    ctl = make_controller(threaded=True, runner=CancellableRunner(delay=1.0))
    job = _ready_job(ctl, tmp_path)
    ctl.request_run(job.id)
    qtbot.waitUntil(lambda: ctl.running_id() == job.id, timeout=8000)
    assert QueueLock.held_by_other(ctl.lock_path())
    qtbot.waitUntil(lambda: ctl.running_id() == "", timeout=15000)
    assert not QueueLock.held_by_other(ctl.lock_path())
    qtbot.waitUntil(lambda: ctl.active_threads() == 0, timeout=15000)
