"""Item 1191: the Job queue controller's paths for refusals, restarts, pauses and failed jobs.

The jobs run on a recording runner (nothing real starts); everything else is
the real controller, real queue files and real settings files in a temp folder.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from spacr import batch as bt
from tests.qt.test_job_queue_1116 import (  # noqa: F401  (fixtures and helpers)
    FakeRunner,
    _plate,
    _ready_job,
    _spacr_home,
    _template,
    jobdir,
    make_controller,
    window,
)

pytestmark = pytest.mark.qt


class FailingRunner(FakeRunner):
    """A runner whose job raises, as a worker that crashed would."""

    def __call__(self, job, settings_path, log_path):
        """Record the call, then fail."""
        super().__call__(job, settings_path, log_path)
        raise RuntimeError("worker crashed\nsecond line")


class CancellableRunner(FakeRunner):
    """A runner that honours a stop request, as a real job does between its steps."""

    def __call__(self, job, settings_path, log_path):
        """Wait up to the delay, checking for a stop every few milliseconds."""
        import time

        from spacr.cancellation import checkpoint

        self.calls.append((job.id, job.module))
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text("started\n", encoding="utf-8")
        end = time.monotonic() + self.delay
        while time.monotonic() < end:
            checkpoint()
            time.sleep(0.02)
        return 0


def test_the_default_files_live_under_the_spacr_home(make_controller, _spacr_home):
    """Without explicit paths the queue, logs and lock sit in the batch folder of the home."""
    ctl = make_controller()
    assert Path(ctl.path()) == _spacr_home / "batch" / "job_queue.json"
    assert Path(ctl.log_root()) == _spacr_home / "batch" / "logs"
    assert Path(ctl.lock_path()).name == "job_queue.lock"


def test_the_runner_can_be_replaced_after_the_queue_is_built(make_controller, tmp_path):
    """A job runs on whichever runner is set when it starts."""
    first, second = FakeRunner(), FakeRunner()
    ctl = make_controller(runner=first)
    ctl.set_runner(second)
    job = _ready_job(ctl, tmp_path)
    assert ctl.request_run(job.id)
    assert second.calls and not first.calls


def test_an_unreadable_saved_queue_is_reported_and_the_queue_starts_empty(make_controller, _spacr_home):
    """A damaged queue file says so in the console and does not stop spaCR."""
    path = _spacr_home / "batch" / "job_queue.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    ctl = make_controller()
    assert len(ctl.queue()) == 0
    assert any("Could not read the saved job queue" in n for n in ctl.notices)


def test_a_failed_save_is_reported(make_controller, tmp_path):
    """A queue file that cannot be written is a console problem, not a crash."""
    blocker = tmp_path / "file"
    blocker.write_text("x")
    ctl = make_controller(path=str(blocker / "queue.json"))
    ctl.save()
    assert any("Could not save the job queue" in n for n in ctl.notices)


def test_add_folder_refuses_what_is_not_a_folder_and_reads_a_file_as_its_folder(make_controller, tmp_path):
    """A missing path is refused; an image file stands for the folder it sits in."""
    ctl = make_controller()
    assert ctl.add_folder(tmp_path / "nothing") is None
    assert any("is not a folder" in n for n in ctl.notices)
    plate = _plate(tmp_path, "P")
    job = ctl.add_folder(next(plate.glob("*.tif")))
    assert job is not None and job.source == str(plate)


def test_add_folder_reports_a_folder_it_could_not_turn_into_a_job(make_controller, tmp_path, monkeypatch):
    """An engine refusal is named with the folder and the first line of the reason."""
    def refuse(*args, **kwargs):
        """Stand in for a settings file that cannot be written."""
        raise bt.QueueError("cannot write\nmore detail")

    monkeypatch.setattr(bt, "_new_job_for_folder", refuse)
    ctl = make_controller()
    assert ctl.add_folder(_plate(tmp_path, "P")) is None
    assert any("was not added: cannot write" in n for n in ctl.notices)


def test_a_folder_analysed_before_points_to_import_template(make_controller, tmp_path, jobdir):
    """The console suggests Import template when the folder holds earlier settings."""
    ctl = make_controller()
    ctl.add_folder(_template(tmp_path, "A"), "measure")
    assert any("analysed before" in n for n in ctl.notices)


class _Model:
    """The settings model of a module screen."""

    def __init__(self, values):
        """Hold the values the screen would collect."""
        self._values = values

    def collect(self):
        """Return the screen settings."""
        return dict(self._values)


class _Screen:
    """A module screen with a settings model."""

    def __init__(self, key, values):
        """Name the module and hold its settings."""
        self.app_key = key
        self._settings_model = _Model(values)


def test_a_module_screen_becomes_a_job_with_its_current_settings(make_controller, tmp_path):
    """The screen settings, with the source made absolute, are written as the job file."""
    ctl = make_controller()
    plate = _plate(tmp_path, "P")
    job = ctl.add_from_screen(_Screen("mask", {"src": [str(plate)], "nucleus_channel": 0}))
    assert job.module == "mask" and job.origin == "module" and job.source == str(plate)
    assert bt._read_job_settings(job)["nucleus_channel"] == 0
    bare = ctl.add_from_screen(_Screen("mask", {"nucleus_channel": 1}))
    assert bare.source == "" and bare.label == "mask"
    text = ctl.add_from_screen(_Screen("mask", {"src": str(plate)}))
    assert bt._read_job_settings(text)["src"] == str(plate)


def test_a_screen_that_is_not_a_runnable_module_is_refused(make_controller):
    """No module, an interactive-only module, or no settings model add nothing."""
    ctl = make_controller()
    assert ctl.add_from_screen(_Screen("no_such_module", {})) is None
    assert ctl.add_from_screen(object()) is None
    assert any("no module that a job can run" in n for n in ctl.notices)


def test_a_template_that_does_not_fit_is_refused_with_one_line_per_difference(make_controller, tmp_path, jobdir):
    """An empty folder gives no template; the console lists the reasons."""
    ctl = make_controller()
    lines = []
    ctl.console_text.connect(lambda jid, text, err: lines.append(text))
    assert ctl.add_template(_plate(tmp_path, "B"), tmp_path / "empty") == []
    assert any("was not added" in n for n in ctl.notices) and any(l.startswith("  - ") for l in lines)
    assert len(ctl.queue()) == 0


def test_a_template_adds_its_modules_in_run_order_and_freezes_their_start(make_controller, tmp_path, jobdir):
    """Each template job keeps a base settings file so the Delta can compare to it."""
    ctl = make_controller()
    jobs = ctl.add_template(_plate(tmp_path, "B"), _template(tmp_path, "A"))
    assert [j.module for j in jobs] == ["mask", "measure"]
    assert all(j.origin == "template" and Path(j.base_settings).is_file() for j in jobs)
    assert ctl.settings_delta(jobs[0].id) == []
    assert ctl.delta_sides("missing") is None
    jobs[0].base_settings = ""
    assert ctl.delta_sides(jobs[0].id) is None and ctl.settings_delta(jobs[0].id) == []
    jobs[1].settings = ""
    assert ctl._freeze(jobs[1]) == ""


def test_a_dropped_path_is_a_queue_file_a_settings_file_or_a_folder(make_controller, tmp_path, jobdir):
    """The suffix decides what a dropped file means; a bad one adds nothing."""
    ctl = make_controller()
    plate = _plate(tmp_path, "P")
    saved = tmp_path / "queue.json"
    other = make_controller(path=str(saved))
    one = _ready_job(other, tmp_path, "Q1")
    two = _ready_job(other, tmp_path, "Q2")
    two.depends_on = [one.id]
    other.save()
    added = ctl.add_path(saved)
    assert len(added) == 2 and added[1].depends_on == [added[0].id]
    again = ctl.add_path(saved)
    assert all(job.id not in (one.id, two.id) for job in again)
    assert again[1].depends_on == [again[0].id]
    (folder_job,) = ctl.add_path(plate)
    assert folder_job.source == str(plate)
    assert ctl.add_path(tmp_path / "gone.txt") == []
    broken = tmp_path / "broken.json"
    broken.write_text("{nope")
    assert ctl.add_path(broken) == []
    assert any("was not loaded" in n for n in ctl.notices)


def test_a_settings_file_becomes_a_job_with_its_own_copy(make_controller, tmp_path, jobdir):
    """The file is copied; a file that cannot be read is named in the console."""
    ctl = make_controller()
    settings = tmp_path / "mask_settings.json"
    settings.write_text(json.dumps({"src": str(_plate(tmp_path, "P")), "nucleus_channel": 0}))
    job = ctl.add_settings_file(str(settings))
    assert job.module == "mask" and job.origin == "file" and job.settings != str(settings)
    assert ctl.add_settings_file(str(tmp_path / "absent_settings.json")) is None
    assert any("was not added" in n for n in ctl.notices)
    csv = tmp_path / "mask_settings.csv"
    csv.write_text("Key,Value\nnucleus_channel,0\n")
    assert ctl.add_path(csv)


def test_a_job_that_cannot_be_adopted_keeps_its_error(make_controller, tmp_path, monkeypatch):
    """A job whose settings file cannot be copied stays in the list with the reason."""
    ctl = make_controller()
    job = bt.Job(module="mask", settings=str(tmp_path / "absent.json"))

    def refuse(*args):
        """Stand in for a copy that fails."""
        raise OSError("disk full\nsecond")

    monkeypatch.setattr(bt, "_adopt_job_file", refuse)
    ctl._adopt(job)
    assert job.error == "disk full"


def test_removing_a_job_deletes_only_its_own_settings_files(make_controller, tmp_path, jobdir):
    """Its files go; a file another job still names stays, and an unknown job is refused."""
    ctl = make_controller(job_dir=str(jobdir))
    one = _ready_job(ctl, tmp_path, "P1")
    two = ctl.duplicate(one.id)
    two.settings, two.base_settings = one.settings, one.base_settings
    assert ctl.remove(one.id) and Path(one.settings).is_file()
    assert ctl.remove(two.id) and not Path(one.settings).exists()
    assert ctl.remove("missing") is False
    outside = tmp_path / "keep_settings.json"
    outside.write_text("{}")
    kept = ctl.add_settings_file(str(outside))
    kept.settings = str(outside)
    ctl.remove(kept.id)
    assert outside.is_file()


def test_a_waiting_job_cannot_be_removed_moved_or_retargeted(make_controller, tmp_path):
    """Waiting counts as locked, and the console says so."""
    ctl = make_controller()
    ctl.pause() or ctl._fifo.append(("x", 0))
    job = _ready_job(ctl, tmp_path)
    ctl._fifo.append((job.id, 1))
    assert not ctl.remove(job.id) and not ctl.move(job.id, 0) and not ctl.set_module(job.id, "measure")
    assert ctl.move("missing", 0) is False and ctl.set_module("missing", "measure") is False
    assert any("settings are locked" in n for n in ctl.notices)


def test_a_finished_job_cannot_change_module_and_a_move_to_the_same_place_is_a_no_op(make_controller, tmp_path):
    """Only a job that has not run can change module; moving where it already is succeeds."""
    ctl = make_controller()
    one = _ready_job(ctl, tmp_path, "P1")
    two = _ready_job(ctl, tmp_path, "P2")
    assert ctl.move(one.id, 0)
    assert ctl.move(two.id, 99) and ctl.queue().jobs[-1] is two
    one.status = bt.STATUS_FAILED
    assert not ctl.set_module(one.id, "measure")
    assert any("Duplicate the job" in n for n in ctl.notices)


def test_a_move_may_not_cross_the_job_that_waits_for_it(make_controller, tmp_path):
    """A job cannot be moved below one that depends on it."""
    ctl = make_controller()
    first = _ready_job(ctl, tmp_path, "P1")
    second = _ready_job(ctl, tmp_path, "P2")
    second.depends_on = [first.id]
    assert not ctl.move(first.id, 1)
    assert any("must run before" in n for n in ctl.notices)


def test_an_edit_of_an_unknown_job_changes_nothing(make_controller):
    """Nothing is saved or announced for a job that is not in the queue."""
    ctl = make_controller()
    seen = []
    ctl.job_changed.connect(seen.append)
    ctl.job_edited("missing")
    assert seen == []


def test_import_settings_says_why_it_refuses(make_controller, tmp_path, jobdir):
    """An unknown job, a folder with no analysis and a module the project lacks are each refused."""
    ctl = make_controller()
    lines = []
    ctl.console_text.connect(lambda jid, text, err: lines.append(text))
    job = _ready_job(ctl, tmp_path, "P")
    assert ctl.import_settings("missing", tmp_path) is False
    assert ctl.import_settings(job.id, tmp_path / "empty") is False and lines
    template = _template(tmp_path, "A")
    other = ctl.add_folder(_plate(tmp_path, "Q"), "umap")
    assert ctl.import_settings(other.id, template) is False
    assert any("has no settings for" in n for n in ctl.notices)


def test_import_settings_copies_one_module_and_moves_its_paths(make_controller, tmp_path, jobdir):
    """The imported values land in the job file with paths moved to the job source."""
    ctl = make_controller()
    template = _template(tmp_path, "A")
    job = ctl.add_folder(_plate(tmp_path, "B"), "measure")
    assert ctl.import_settings(job.id, template)
    values = bt._read_job_settings(job)
    assert values["src"] == job.source and values["psf_path"] == "/models/psf.tif"
    assert any("Imported the" in n for n in ctl.notices)


def test_open_job_editor_needs_settings_and_the_main_window(make_controller, tmp_path):
    """Without a settings file or a main window the editor is refused with a reason."""
    ctl = make_controller()
    job = _ready_job(ctl, tmp_path)
    assert ctl.open_job_editor("missing") is None
    assert ctl.open_job_editor(job.id) is None
    assert any("needs the main spaCR window" in n for n in ctl.notices)
    blank = ctl.add_folder(_plate(tmp_path, "Q"))
    blank.settings = ""
    assert ctl.open_job_editor(blank.id) is None
    assert any("no settings file to edit" in n for n in ctl.notices)


def test_open_job_editor_shows_the_job_on_its_module_screen(window, qtbot, tmp_path):
    """The module screen opens loaded with the job values and an editor is attached to the window."""
    ctl = window.job_queue()
    job = _ready_job(ctl, tmp_path)
    screen = ctl.open_job_editor(job.id)
    assert screen is not None and window._batch_job_editor is not None
    again = ctl.open_job_editor(job.id)
    assert again is not None
    Path(job.settings_path).write_text("{broken", encoding="utf-8")
    assert ctl.open_job_editor(job.id) is None
    assert any("Could not read the job settings" in n for n in ctl.notices)


def test_run_requests_for_unknown_locked_and_unready_jobs_are_refused(make_controller, tmp_path):
    """Only a ready job that is neither running nor waiting goes on the run list."""
    ctl = make_controller()
    assert ctl.request_run("missing") is False and ctl.request_run_from("missing") == 0
    bare = ctl.add_folder(_plate(tmp_path, "P"))
    assert ctl.request_run(bare.id) is False
    assert any("was not started" in n for n in ctl.notices)
    ready = _ready_job(ctl, tmp_path, "Q")
    ctl._fifo.append((ready.id, 9))
    assert ctl.request_run(ready.id) is False


def test_stop_takes_a_waiting_job_off_the_list_and_ignores_an_idle_one(make_controller, tmp_path):
    """A waiting job is removed from the run list; an unknown id changes nothing."""
    ctl = make_controller()
    job = _ready_job(ctl, tmp_path)
    ctl._fifo.append((job.id, 1))
    assert ctl.stop(job.id) is True and ctl.waiting() == []
    assert ctl.stop(job.id) is False


def test_pause_holds_the_list_and_resume_starts_it_again(make_controller, tmp_path):
    """While paused nothing starts; resume runs what was waiting."""
    runner = FakeRunner()
    ctl = make_controller(runner=runner)
    assert ctl.pause() is False and ctl.resume() is False
    job = _ready_job(ctl, tmp_path)
    ctl._fifo.append((job.id, 1))
    assert ctl.pause() is True and ctl.paused and ctl.pause() is False
    ctl._pump()
    assert runner.calls == []
    assert ctl.resume() is True and not ctl.paused
    assert runner.calls and job.status == bt.STATUS_SUCCESS


def test_a_crashed_job_fails_with_its_last_line_and_three_failures_clear_the_list(make_controller, tmp_path):
    """The failure text is the error line; after three in a row the waiting jobs are dropped."""
    ctl = make_controller(runner=FailingRunner())
    texts = []
    ctl.console_text.connect(lambda jid, text, err: texts.append((jid, text, err)))
    jobs = [_ready_job(ctl, tmp_path, f"P{n}") for n in range(5)]
    ctl._paused = True
    ctl.request_run_from(jobs[0].id)
    ctl.resume()
    assert [j.status for j in jobs[:3]] == [bt.STATUS_FAILED] * 3
    assert jobs[3].status == bt.STATUS_PENDING and ctl.waiting() == []
    assert any("3 jobs failed in a row" in n for n in ctl.notices)
    assert any(err for _j, text, err in texts)
    assert ctl.snapshot()["counts"][bt.STATUS_FAILED] == 3


def test_a_job_that_prints_progress_reports_its_phase(make_controller, tmp_path):
    """The newest Progress line of the log is the phase, and a finished job is announced."""
    class Progressing(FakeRunner):
        """A runner whose log holds progress lines."""

        def __call__(self, job, settings_path, log_path):
            """Write two progress lines and succeed."""
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text("Progress: 1/4 start\nProgress: 3/4 nearly\n", encoding="utf-8")
            self.calls.append((job.id, job.module))
            return 0

    ctl = make_controller(runner=Progressing())
    seen = []
    ctl.console_text.connect(lambda jid, text, err: seen.append(text))
    job = _ready_job(ctl, tmp_path)
    ctl.request_run(job.id)
    assert job.status == bt.STATUS_SUCCESS and any("finished in" in n for n in ctl.notices)
    assert ctl.phase(job.id) == {"done": 3, "total": 4, "text": "Progress: 3/4 nearly"}
    assert ctl.phase("other") == {"done": 0, "total": 0, "text": ""}
    ctl._running = job.id
    ctl.poll_log()
    ctl.poll_log()
    ctl._running = ""
    ctl.poll_log()
    assert any("Progress: 3/4" in text for text in seen)


def test_poll_log_survives_a_log_that_cannot_be_read(make_controller, tmp_path, monkeypatch):
    """A log that disappears or is unreadable is skipped quietly."""
    ctl = make_controller()
    job = _ready_job(ctl, tmp_path)
    log = tmp_path / "job.log"
    log.write_text("text\n")
    job.log_path = str(log)
    ctl._running = job.id
    import builtins
    real = builtins.open

    def refuse(path, *args, **kwargs):
        """Fail for the log only."""
        if str(path) == str(log):
            raise PermissionError("no")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", refuse)
    ctl.poll_log()
    monkeypatch.undo()
    ctl._running = ""
    assert ctl.phase(job.id)["total"] == 0


def test_the_snapshot_describes_every_job_for_the_dashboard(make_controller, tmp_path):
    """Each job has its status, source name, lock flags and phase."""
    ctl = make_controller()
    job = _ready_job(ctl, tmp_path)
    snap = ctl.snapshot()
    (row,) = snap["jobs"]
    assert row["id"] == job.id and row["source"] == "P" and row["editable"] and not row["locked"]
    assert snap["running_id"] == "" and snap["paused"] is False and snap["counts"] == {bt.STATUS_PENDING: 1}


def test_edit_settings_checks_names_and_types_before_writing(make_controller, tmp_path):
    """A wrong key or value changes nothing; a right one is saved and checked."""
    ctl = make_controller()
    job = _ready_job(ctl, tmp_path)
    before = Path(job.settings_path).read_text()
    assert ctl.edit_settings("missing", {"x": 1})[0].message.startswith("no job")
    unknown = ctl.edit_settings(job.id, {"no_such_setting": 1})
    assert "is not a setting" in unknown[0].message
    wrong = ctl.edit_settings(job.id, {"nucleus_channel": "not a number"})
    assert wrong and wrong[0].setting == "nucleus_channel"
    assert Path(job.settings_path).read_text() == before
    ok = ctl.edit_settings(job.id, {"nucleus_channel": 1})
    assert not any(p.setting == "nucleus_channel" for p in ok)
    assert bt._read_job_settings(job)["nucleus_channel"] == 1
    ctl.edit_settings(job.id, {"cell_channel": [1, 2], "timelapse": None, "n_jobs": 2.0})
    ctl._fifo.append((job.id, 1))
    assert ctl.edit_settings(job.id, {"nucleus_channel": 2})
    ctl._fifo.clear()
    Path(job.settings_path).write_text("{broken")
    assert ctl.edit_settings(job.id, {"nucleus_channel": 2})


def test_another_process_holding_the_queue_lock_is_named(make_controller, tmp_path, monkeypatch):
    """When the lock cannot be taken the console says which process holds it."""
    from spacr import queue_lock

    monkeypatch.setattr(queue_lock.QueueLock, "acquire", lambda self: False)
    monkeypatch.setattr(queue_lock.QueueLock, "owner_pid", lambda self: 4242)
    ctl = make_controller()
    job = _ready_job(ctl, tmp_path)
    ctl.request_run(job.id)
    assert any("Another spaCR is running the queue (process 4242)" in n for n in ctl.notices)


def test_stopping_the_running_job_takes_its_group_off_the_list(make_controller, qtbot, tmp_path):
    """Stopping the running job cancels it, and the jobs requested with it do not start."""
    ctl = make_controller(threaded=True, runner=FakeRunner(delay=1.5))
    jobs = [_ready_job(ctl, tmp_path, f"P{n}") for n in range(3)]
    assert ctl.request_run_from(jobs[0].id) == 3
    qtbot.waitUntil(lambda: ctl.running_id() == jobs[0].id, timeout=5000)
    assert ctl.stop(jobs[0].id) is True and ctl.waiting() == []
    qtbot.waitUntil(lambda: ctl.running_id() == "" and not ctl.active_threads(), timeout=15000)
    assert jobs[1].status == bt.STATUS_PENDING and jobs[2].status == bt.STATUS_PENDING


def test_pausing_a_running_job_puts_it_first_again(make_controller, qtbot, tmp_path):
    """The paused job stops at a safe point and runs first when the queue resumes."""
    ctl = make_controller(threaded=True, runner=CancellableRunner(delay=5.0))
    first = _ready_job(ctl, tmp_path, "P1")
    second = _ready_job(ctl, tmp_path, "P2")
    ctl.request_run(first.id)
    ctl.request_run(second.id)
    qtbot.waitUntil(lambda: first.status == bt.STATUS_RUNNING, timeout=5000)
    assert ctl.pause()
    qtbot.waitUntil(lambda: ctl.running_id() == "" and not ctl.active_threads(), timeout=15000)
    assert first.status == bt.STATUS_NOT_RUN and ctl.waiting()[0] == first.id
    ctl.set_runner(FakeRunner())
    assert ctl.resume()
    qtbot.waitUntil(lambda: second.status == bt.STATUS_SUCCESS and ctl.running_id() == ""
                    and not ctl.active_threads(), timeout=30000)
    assert first.status == bt.STATUS_SUCCESS


def test_shutdown_stops_a_running_job_and_marks_it_not_run(make_controller, qtbot, tmp_path):
    """Closing during a run cancels it; the job returns as not run with the restart note."""
    ctl = make_controller(threaded=True, runner=CancellableRunner(delay=5.0))
    job = _ready_job(ctl, tmp_path)
    ctl.request_run(job.id)
    qtbot.waitUntil(lambda: job.status == bt.STATUS_RUNNING, timeout=5000)
    ctl.shutdown()
    assert ctl.running_id() == "" and job.status == bt.STATUS_NOT_RUN
    again = make_controller()
    assert again.queue().find(job.id).status == bt.STATUS_NOT_RUN
