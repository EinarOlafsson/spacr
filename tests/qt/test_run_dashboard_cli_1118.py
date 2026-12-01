"""Run dashboard (1118) step 11: ``spacr run`` over the same controller."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from spacr import batch as bt
from spacr import cli_run
from spacr.queue_lock import QueueLock
from tests.qt.test_job_queue_1116 import FakeRunner, _plate, _spacr_home, jobdir  # noqa: F401


@pytest.fixture
def plate(tmp_path, jobdir, qtbot):  # noqa: F811
    return _plate(tmp_path, "PlateCli")


def run(argv, **kw):
    return cli_run.main(argv, threaded=False, **kw)


def _ids(capsys):
    return capsys.readouterr().out.split()


def test_cli_run_add_list_move_duplicate_remove_roundtrip(plate, capsys):
    assert run(["add", str(plate), "--module", "mask"]) == 0
    first = _ids(capsys)[0]
    assert run(["duplicate", first]) == 0
    second = _ids(capsys)[0]
    assert run(["list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert [j["id"] for j in listed] == [first, second]
    assert run(["move", second, "0"]) == 0
    assert run(["list", "--json"]) == 0
    assert [j["id"] for j in json.loads(capsys.readouterr().out)] == [second, first]
    assert run(["list"]) == 0 and first in capsys.readouterr().out
    assert run(["remove", second]) == 0
    assert run(["list", "--json"]) == 0
    assert [j["id"] for j in json.loads(capsys.readouterr().out)] == [first]
    assert run(["remove", "nope-9"]) == 1
    saved = json.loads(Path(os.environ["SPACR_HOME"], "batch", "job_queue.json").read_text())
    assert len(saved["jobs"]) == 1                          # the file follows every change


def test_cli_run_edit_uses_same_validator(plate, capsys, monkeypatch):
    assert run(["add", str(plate), "--module", "mask"]) == 0
    jid = _ids(capsys)[0]
    spy = []
    real = bt._save_job_settings
    monkeypatch.setattr(bt, "_save_job_settings", lambda j, v: spy.append(dict(v)) or real(j, v))
    assert run(["edit", jid, "no_such_setting=1"]) == 1
    assert "no_such_setting" in capsys.readouterr().err and spy == []
    assert run(["edit", jid, "nucleus_channel=not-a-number"]) == 1
    assert run(["edit", jid, "nucleus_channel=1", "metadata_type=cq1"]) in (0, 1)  # 1 = other problems listed
    assert spy and spy[0]["nucleus_channel"] == 1
    assert run(["edit", jid, "oops"]) == 2


def test_cli_rejects_unknown_argument_exit_2(plate):
    for argv in (["list", "--bogus"], ["frobnicate"], ["move", "x"], ["start", "--bogus"],
                 ["dashboard"], ["edit", "x"]):
        with pytest.raises(SystemExit) as err:
            run(argv)
        assert err.value.code == 2, argv
    assert run(["add", "a", "--queue", "b"]) == 2 and run(["add"]) == 2


def test_cli_mutation_refused_while_locked(plate, capsys):
    from spacr.qt.job_queue import JobQueueController

    assert run(["add", str(plate), "--module", "mask"]) == 0
    jid = _ids(capsys)[0]
    lock = QueueLock(str(Path(os.environ["SPACR_HOME"]) / "batch" / "job_queue.lock"))
    assert lock.acquire()
    try:
        for argv in (["add", str(plate)], ["remove", jid], ["duplicate", jid], ["move", jid, "0"],
                     ["edit", jid, "nucleus_channel=1"], ["start"], ["stop"]):
            assert run(argv) == cli_run.EXIT_LOCKED, argv
        err = capsys.readouterr().err
        assert "another spaCR" in err and str(os.getpid()) in err
        assert run(["list"]) == 0                           # reading is always fine
    finally:
        lock.release()
    assert run(["remove", jid]) == 0


def test_cli_start_runs_pending_jobs_through_the_controller(plate, capsys):
    assert run(["add", str(plate), "--module", "mask"]) == 0
    jid = _ids(capsys)[0]
    assert run(["edit", jid, "nucleus_channel=0", "metadata_type=cq1"]) == 0
    runner = FakeRunner()
    assert run(["start", "--no-dashboard"], runner=runner) == 0
    assert [c[0] for c in runner.calls] == [jid]
    assert f"{jid}\tsuccess" in capsys.readouterr().out
    assert run(["start"], runner=runner) == 1               # nothing pending any more


def test_cli_dashboard_status_revoke_purge(tmp_path, monkeypatch, capsys):
    from spacr.run_dashboard import auth, session

    monkeypatch.setenv("SPACR_DASHBOARD_HOME", str(tmp_path / "dash"))
    assert run(["dashboard", "--status"]) == 0 and "No run dashboard" in capsys.readouterr().out
    assert run(["dashboard", "--revoke"]) == 1
    sess = session.new_session(tmp_path / "dash", machine="m9")
    sess.password_hash = auth.hash_password("old")
    sess.save()
    assert run(["dashboard", "--status"]) == 0 and sess.username in capsys.readouterr().out
    assert run(["dashboard", "--revoke"]) == 0
    new = capsys.readouterr().out.split("new password ")[1].strip()
    reread = session.DashboardSession.load(sess.directory)
    assert auth.verify_password(new, reread.password_hash) and not auth.verify_password("old", reread.password_hash)
    assert run(["dashboard", "--purge"]) == 0 and not sess.directory.exists()


def test_run_is_dispatched_before_any_gui_import():
    from spacr.qt import run as qt_run
    from spacr import __main__ as entry

    assert qt_run(["run", "dashboard", "--status"]) == 0
    assert entry.main(["run", "dashboard", "--status"]) == 0
