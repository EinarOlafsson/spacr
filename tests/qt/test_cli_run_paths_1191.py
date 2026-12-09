"""Item 1191: ``spacr run`` on the paths the first command-line tests do not walk.

Real Job queue controller and real files; the only stand-in is the per-job runner the
controller already takes (nothing is run).
"""
from __future__ import annotations

import dataclasses
import json
import os
import threading
from pathlib import Path

import pytest

from spacr import cli_run
from spacr.run_dashboard import config, session
from tests.qt.test_job_queue_1116 import FakeRunner, _plate, _spacr_home, jobdir  # noqa: F401


@pytest.fixture
def plate(tmp_path, jobdir, qtbot):  # noqa: F811
    """A small plate folder; the queue lives under the test home."""
    return _plate(tmp_path, "PlateCli1191")


def run(argv, **kw):
    """Run ``spacr run`` on this thread."""
    return cli_run.main(argv, threaded=False, **kw)


def _first_id(capsys) -> str:
    """The job id the last command printed."""
    return capsys.readouterr().out.split()[0]


class HoldRunner:
    """A runner that waits until released, so the queue stays busy."""

    def __init__(self):
        self.release = threading.Event()
        self.started = threading.Event()
        self.calls = []

    def __call__(self, job, settings_path, log_path):
        """Wait for the release and report success."""
        self.calls.append(job.id)
        self.started.set()
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text("held\n", encoding="utf-8")
        self.release.wait(20)
        return 0


def test_a_saved_queue_file_is_appended_and_a_missing_one_adds_nothing(plate, capsys):
    assert run(["add", str(plate), "--module", "mask"]) == 0
    first = _first_id(capsys)
    saved = Path(os.environ["SPACR_HOME"], "batch", "job_queue.json")
    assert run(["add", "--queue", str(saved)]) == 0
    copy = _first_id(capsys)
    assert copy and copy != first
    assert run(["list", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 2
    assert run(["add", "--queue", str(saved.with_name("absent.json"))]) == 1
    assert "was not loaded" in capsys.readouterr().err


def test_a_settings_file_that_is_missing_adds_no_job(plate, tmp_path, capsys):
    assert run(["add", "--settings", str(tmp_path / "absent.csv"), "--module", "mask"]) == 1
    captured = capsys.readouterr()
    assert "was not added" in captured.err and captured.out == ""


def test_console_lines_with_a_bad_placeholder_are_printed_as_they_are(plate, capsys):
    ctl = cli_run._make_controller(False)
    try:
        cli_run._mirror(ctl)
        ctl.notice.emit("kept {missing}", {})
        ctl.notice.emit("shown {name}", {"name": "text"})
    finally:
        ctl.deleteLater()
    lines = capsys.readouterr().err.splitlines()
    assert lines == ["kept {missing}", "shown text"]


def test_stop_and_duplicate_report_what_could_not_be_done(plate, capsys):
    assert run(["stop"]) == 1
    assert "Nothing is running here." in capsys.readouterr().err
    assert run(["duplicate", "no-such-job"]) == 1
    assert capsys.readouterr().out == ""


def test_start_takes_one_job_or_everything_below_one(plate, capsys):
    assert run(["add", str(plate), "--module", "mask"]) == 0
    first = _first_id(capsys)
    assert run(["duplicate", first]) == 0
    second = _first_id(capsys)
    for jid in (first, second):
        assert run(["edit", jid, "nucleus_channel=0", "metadata_type=cq1"]) == 0
    capsys.readouterr()
    assert run(["start", first, "--from", second]) == 2
    assert "not both" in capsys.readouterr().err
    one = FakeRunner()
    assert run(["start", "--no-dashboard", second], runner=one) == 0
    assert [c[0] for c in one.calls] == [second]
    assert f"{second}\tsuccess" in capsys.readouterr().out
    below = FakeRunner()
    assert run(["start", "--no-dashboard", "--from", first], runner=below) == 0
    assert first in [c[0] for c in below.calls]
    assert run(["start", "--no-dashboard", "nope-1"], runner=FakeRunner()) == 1
    assert "Nothing was started." in capsys.readouterr().err


def test_an_interrupt_while_waiting_stops_at_a_safe_point_with_status_130(plate, capsys):
    assert run(["add", str(plate), "--module", "mask"]) == 0
    jid = _first_id(capsys)
    assert run(["edit", jid, "nucleus_channel=0", "metadata_type=cq1"]) == 0
    capsys.readouterr()
    holder = HoldRunner()
    ctl = cli_run._make_controller(True, holder)
    pumped = []

    def pump() -> None:
        """Let the first wait pass, free the job, then press Ctrl-C."""
        pumped.append(1)
        assert holder.started.wait(20)
        if len(pumped) == 2:
            holder.release.set()
            raise KeyboardInterrupt

    args = cli_run.build_parser().parse_args(["start", jid])
    try:
        assert cli_run._cmd_start(ctl, args, pump) == 130
    finally:
        holder.release.set()
        ctl.shutdown()
        ctl.deleteLater()
    assert len(pumped) == 2 and holder.calls == [jid]
    assert "Stopping at the next safe point" in capsys.readouterr().err


def test_start_serves_the_dashboard_when_it_is_switched_on(plate, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SPACR_DASHBOARD_HOME", str(tmp_path / "dash"))
    on = dataclasses.replace(config.load_settings({}), enabled=True)
    monkeypatch.setattr(config, "load_settings", lambda values=None: on)
    assert run(["add", str(plate), "--module", "mask"]) == 0
    jid = _first_id(capsys)
    assert run(["edit", jid, "nucleus_channel=0", "metadata_type=cq1"]) == 0
    capsys.readouterr()
    assert run(["start"], runner=FakeRunner()) == 0
    assert f"{jid}\tsuccess" in capsys.readouterr().out


def test_dashboard_purge_stops_a_recorded_tunnel_and_skips_stray_files(tmp_path, monkeypatch, capsys):
    root = tmp_path / "dash"
    monkeypatch.setenv("SPACR_DASHBOARD_HOME", str(root))
    sess = session.new_session(root, machine="m1191")
    sess.tunnel = {"kind": "cloudflared", "pid": 2 ** 31 - 2}
    sess.public_url = "https://example.invalid/x"
    sess.save()
    (root / "stray.txt").write_text("not a session")
    assert run(["dashboard", "--status"]) == 0
    assert "https://example.invalid/x" in capsys.readouterr().out
    assert run(["dashboard", "--purge"]) == 0
    assert "Removed 1 dashboard session(s)." in capsys.readouterr().out
    assert not sess.directory.exists() and (root / "stray.txt").exists()
