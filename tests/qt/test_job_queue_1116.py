"""Job queue (item 1116): the Batch Runner reborn as a queue you keep adding to.

Engine tests first (no widgets), then the controller, the drop handler, the
screen and the menus. Nothing real is run: the queue uses a fake runner, and
nothing is ever written under /nas_mnt.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import tifffile

from spacr import batch as bt
from spacr.settings import SETTINGS_SCHEMA_VERSION, SETTINGS_VERSION_KEY

TRIGGER = Path("/nas_mnt/carruthers/Veronica/20261120T153947_iSAVU-tEBU/Projection/orig")


class FakeRunner:
    """Records the order jobs run in and when; runs nothing."""

    def __init__(self, delay=0.0, text="hello"):
        self.calls = []
        self.spans = []
        self.delay = delay
        self.text = text

    def __call__(self, job, settings_path, log_path):
        start = time.monotonic()
        self.calls.append((job.id, job.module))
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(f"{self.text} {job.id}\n", encoding="utf-8")
        if self.delay:
            time.sleep(self.delay)
        self.spans.append((start, time.monotonic()))
        return 0


def _plate(root, name, channels=(1, 2, 3), sub="", shape=(16, 16)):
    folder = Path(root) / name / sub if sub else Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    for well in ("0001", "0002"):
        for channel in channels:
            tifffile.imwrite(folder / f"W{well}F0001T0001Z000C{channel}.tif",
                             np.zeros(shape, np.uint16))
    return folder


def _template(root, name="A", recorded_src=None, order=("gen_mask", "measure_crop")):
    run = _plate(root, name)
    settings = run / "settings"
    settings.mkdir()
    src = recorded_src or str(run)
    mask = {"src": src, "metadata_type": "cq1", "nucleus_channel": 0,
            "pathogen_channel": 2, SETTINGS_VERSION_KEY: SETTINGS_SCHEMA_VERSION}
    measure = {"src": src, "nucleus_mask_dim": 3,
               "cell_label_folder": str(Path(src) / "masks" / "cell"),
               "psf_path": "/models/psf.tif",
               SETTINGS_VERSION_KEY: SETTINGS_SCHEMA_VERSION}
    base = time.time() - 100
    for n, token in enumerate(order):
        path = settings / f"{token}_settings.json"
        path.write_text(json.dumps(mask if token == "gen_mask" else measure),
                        encoding="utf-8")
        os.utime(path, (base + n, base + n))
    return run


@pytest.fixture
def jobdir(tmp_path, monkeypatch):
    folder = tmp_path / "home" / "batch" / "template_jobs"
    monkeypatch.setattr(bt, "_template_job_folder", lambda: str(folder))
    return folder


# ---------------------------------------------------------------- engine ---

def test_template_import_maps_measure_to_the_new_plate(tmp_path, jobdir):
    template = bt._read_template_run(_template(tmp_path, "A"))
    new = _plate(tmp_path, "B", sub="orig").parent
    queue = bt.Queue()
    notes = []
    jobs = bt._add_template_jobs(queue, template, new / "orig", notes=notes)
    assert [j.module for j in jobs] == ["mask", "measure"]
    mask, measure = jobs
    values = bt._read_job_settings(measure)
    assert values["src"] == str(new)
    assert values["cell_label_folder"] == str(new / "masks" / "cell")
    assert values["psf_path"] == "/models/psf.tif"
    assert measure.depends_on == [mask.id]
    assert bt._read_job_settings(mask)["src"] == str(new)
    assert any("psf_path points to /models/psf.tif" in n for n in notes)


def test_template_roots_include_the_recorded_source(tmp_path, jobdir):
    template = bt._read_template_run(_template(tmp_path, "A", recorded_src="/gone/A"))
    assert "/gone/A" in bt._template_roots(template)
    new = _plate(tmp_path, "B")
    values = bt._template_job_settings(template, "measure", new)
    assert values["cell_label_folder"] == str(new / "masks" / "cell")
    assert values["src"] == str(new)


def test_run_order_falls_back_to_snapshot_age():
    ranks = {"umap": (5.0, "umap_settings.json"), "regression": (1.0, "regression_settings.json")}
    assert bt._run_order(["regression", "umap"], ranks) == ["regression", "umap"]
    assert bt._run_order(["umap", "regression"], ranks) == ["regression", "umap"]
    assert bt._run_order(["umap", "regression"]) == ["umap", "regression"]


def test_a_template_run_order_follows_the_snapshot_age(tmp_path):
    run = _template(tmp_path, "A", order=("measure_crop", "gen_mask"))
    # measure was written first, but mask produces what measure reads
    assert bt._read_template_run(run).modules == ("mask", "measure")


def test_job_fields_round_trip_and_old_files_load():
    job = bt.Job(module="mask", settings="/x.json", source="/p", base_settings="/b.json",
                 origin="folder")
    again = bt.Job.from_dict(job.to_dict())
    assert (again.source, again.base_settings, again.origin) == ("/p", "/b.json", "folder")
    assert bt.Job.from_dict({"module": "mask"}).source == ""
    assert job.copy().source == "/p"


def test_queue_insert_lands_at_the_index():
    queue = bt.Queue()
    for m in ("mask", "measure"):
        queue.add(bt.Job(module=m, settings={}), validate=False)
    queue.insert(bt.Job(module="mask", settings={}), 1, validate=False)
    assert [j.id for j in queue.jobs] == ["mask-1", "mask-2", "measure-1"]


def test_a_new_folder_job_has_a_stamped_file_and_a_base(tmp_path, jobdir):
    plate = _plate(tmp_path, "P", sub="orig").parent
    job = bt._new_job_for_folder("mask", plate / "orig")
    assert job.source == str(plate)
    stored = bt._read_job_settings(job)
    assert stored["src"] == str(plate)
    assert stored[SETTINGS_VERSION_KEY] == SETTINGS_SCHEMA_VERSION
    assert Path(job.base_settings).is_file()
    assert bt._is_template_job(job)
    assert "mask" in bt.runnable_modules() and "make_masks" not in bt.runnable_modules()
    assert bt.suggested_module(plate / "orig") == "mask"
    assert bt.suggested_module(tmp_path) == "mask"


def test_an_old_queue_job_is_adopted_into_a_job_file(tmp_path, jobdir):
    plate = _plate(tmp_path, "P")
    original = tmp_path / "old.json"
    original.write_text(json.dumps({"src": str(plate), "nucleus_channel": 1}), encoding="utf-8")
    inline = bt.Job(module="mask", settings={"src": str(plate)})
    from_file = bt.Job(module="mask", settings=str(original))
    before = original.read_text()
    for job in (inline, from_file):
        bt._adopt_job_file(job)
        assert bt._is_template_job(job)
        assert job.source == str(plate)
        assert bt._read_job_settings(job)["src"] == str(plate)
    assert original.read_text() == before


def test_run_job_runs_one_job_like_run_queue(tmp_path, jobdir):
    plate = _plate(tmp_path, "P")
    queue = bt.Queue()
    job = bt._new_job_for_folder("mask", plate)
    queue.add(job, validate=False)
    runner = FakeRunner()
    reason = bt.run_job(job, queue, index=1, total=1, log_root=tmp_path / "logs",
                        runner=runner)
    assert reason == "" and job.status == bt.STATUS_SUCCESS
    assert runner.calls == [(job.id, "mask")]
    assert Path(job.log_path).read_text().startswith("hello")


# ------------------------------------------------------------ controller ---

@pytest.fixture(autouse=True)
def _spacr_home(tmp_path, monkeypatch):
    """Everything the Job queue writes lands in the test folder."""
    monkeypatch.setenv("SPACR_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def make_controller(qtbot, tmp_path):
    from spacr.qt.job_queue import JobQueueController

    made = []

    def make(threaded=False, runner=None, **kw):
        ctl = JobQueueController(threaded=threaded, runner=runner or FakeRunner(), **kw)
        made.append(ctl)
        return ctl

    yield make
    for ctl in made:
        ctl.shutdown()


def _ready_job(ctl, tmp_path, name="P", module="mask"):
    """A job that passes validation: a plate with images and a channel set."""
    plate = _plate(tmp_path, name)
    job = ctl.add_folder(plate, module)
    bt._save_job_settings(job, {"nucleus_channel": 0, "metadata_type": "cq1"})
    return job


def test_an_image_folder_is_one_job_without_a_validity_check(make_controller, tmp_path):
    ctl = make_controller()
    plate = _plate(tmp_path, "P", sub="orig").parent
    job = ctl.add_folder(plate / "orig")
    assert (job.module, job.source, job.origin) == ("mask", str(plate), "folder")
    assert len(ctl.queue()) == 1
    assert Path(ctl.path()).is_file()


def test_a_new_job_with_missing_settings_is_added_and_flagged(make_controller, tmp_path):
    ctl = make_controller()
    texts = []
    ctl.console_text.connect(lambda jid, text, err: texts.append((jid, text, err)))
    job = ctl.add_folder(_plate(tmp_path, "P"))
    assert not ctl.request_run(job.id)
    assert ctl.waiting() == [] and job.status == bt.STATUS_PENDING
    assert any(err and "channel" in text.lower() for _j, text, err in texts)


def test_jobs_run_one_at_a_time_and_the_queue_keeps_accepting(make_controller, qtbot, tmp_path):
    runner = FakeRunner(delay=0.4)
    ctl = make_controller(threaded=True, runner=runner)
    one = _ready_job(ctl, tmp_path, "P1")
    two = _ready_job(ctl, tmp_path, "P2")
    assert ctl.request_run(one.id)
    assert ctl.request_run(two.id)
    qtbot.waitUntil(lambda: ctl.running_id() == one.id, timeout=5000)
    assert ctl.waiting() == [two.id]
    extra = ctl.add_folder(_plate(tmp_path, "P3"))
    assert extra is not None and len(ctl.queue()) == 3
    qtbot.waitUntil(lambda: one.status == bt.STATUS_SUCCESS
                    and two.status == bt.STATUS_SUCCESS, timeout=15000)
    qtbot.waitUntil(lambda: ctl.running_id() == "" and not ctl.active_threads(), timeout=5000)
    (a0, a1), (b0, b1) = runner.spans
    assert a1 <= b0
    assert [c[0] for c in runner.calls] == [one.id, two.id]


def test_a_running_job_cannot_be_edited(make_controller, qtbot, tmp_path):
    ctl = make_controller(threaded=True, runner=FakeRunner(delay=0.6))
    job = _ready_job(ctl, tmp_path)
    ctl.request_run(job.id)
    qtbot.waitUntil(lambda: ctl.running_id() == job.id, timeout=5000)
    assert ctl.is_locked(job.id) and not ctl.is_editable(job.id)
    before = Path(job.settings_path).read_text()
    assert not ctl.set_module(job.id, "measure")
    assert not ctl.import_settings(job.id, tmp_path)
    assert not ctl.remove(job.id)
    assert Path(job.settings_path).read_text() == before
    qtbot.waitUntil(lambda: job.status == bt.STATUS_SUCCESS, timeout=15000)
    qtbot.waitUntil(lambda: ctl.running_id() == "" and not ctl.active_threads(), timeout=5000)


def test_duplicate_lands_below_and_can_change_module(make_controller, tmp_path):
    ctl = make_controller()
    a = _ready_job(ctl, tmp_path, "P1")
    b = _ready_job(ctl, tmp_path, "P2")
    copy = ctl.duplicate(a.id)
    assert [j.id for j in ctl.queue().jobs] == [a.id, copy.id, b.id]
    assert copy.origin == "duplicate" and copy.settings != a.settings
    assert bt._read_job_settings(copy)["nucleus_channel"] == 0
    assert ctl.set_module(copy.id, "measure")
    assert copy.module == "measure" and copy.source == a.source
    assert bt._read_job_settings(copy)["src"] == a.source
    assert "nucleus_channel" not in bt._read_job_settings(copy)


def test_drag_reorder_respects_dependencies(make_controller, tmp_path):
    ctl = make_controller()
    template = _template(tmp_path, "A")
    jobs = ctl.add_template(_plate(tmp_path, "B"), template)
    mask, measure = jobs
    other = _ready_job(ctl, tmp_path, "C")
    assert not ctl.move(measure.id, 0)
    assert [j.id for j in ctl.queue().jobs][:2] == [mask.id, measure.id]
    assert any("must run before" in n for n in ctl.notices)
    assert not ctl.move(mask.id, 2)
    assert ctl.move(other.id, 0)
    assert ctl.queue().jobs[0] is other


def test_queue_survives_a_restart(make_controller, tmp_path):
    ctl = make_controller()
    one = _ready_job(ctl, tmp_path, "P1")
    two = _ready_job(ctl, tmp_path, "P2")
    two.status = bt.STATUS_RUNNING
    ctl.save()
    again = make_controller()
    assert [j.id for j in again.queue().jobs] == [one.id, two.id]
    reread = again.queue().find(two.id)
    assert reread.status == bt.STATUS_NOT_RUN and "closed while this job ran" in reread.error
    assert again.queue().find(one.id).source == one.source
    assert again.waiting() == [] and again.running_id() == ""


def test_old_queue_file_loads_and_adopts_files(make_controller, tmp_path):
    plate = _plate(tmp_path, "P")
    old = tmp_path / "old_queue.json"
    old.write_text(json.dumps({"spacr_queue": 1, "jobs": [
        {"id": "mask-1", "module": "mask", "settings": {"src": str(plate)}}]}))
    before = old.read_text()
    ctl = make_controller()
    existing = ctl.add_folder(plate)
    added = ctl.add_queue_file(str(old))
    assert len(added) == 1 and added[0].id != existing.id
    assert bt._is_template_job(added[0], ctl._job_dir)
    assert bt._read_job_settings(added[0])["src"] == str(plate)
    assert old.read_text() == before
    assert len(ctl.queue()) == 2


def test_console_shows_job_output(make_controller, qtbot, tmp_path):
    ctl = make_controller(threaded=True, runner=FakeRunner(delay=1.5))
    seen = []
    ctl.console_text.connect(lambda jid, text, err: seen.append((jid, text)))
    job = _ready_job(ctl, tmp_path)
    ctl.request_run(job.id)
    qtbot.waitUntil(lambda: any("hello" in t for _j, t in seen), timeout=8000)
    assert seen[0][0] == job.id
    qtbot.waitUntil(lambda: job.status == bt.STATUS_SUCCESS, timeout=15000)
    qtbot.waitUntil(lambda: ctl.running_id() == "" and not ctl.active_threads(), timeout=5000)


def test_run_from_runs_this_and_every_job_below(make_controller, tmp_path):
    runner = FakeRunner()
    ctl = make_controller(runner=runner)
    jobs = [_ready_job(ctl, tmp_path, f"P{n}") for n in range(3)]
    assert ctl.request_run_from(jobs[1].id) == 2
    assert [c[0] for c in runner.calls] == [jobs[1].id, jobs[2].id]
    assert jobs[0].status == bt.STATUS_PENDING


# ------------------------------------------------------------ drop handler ---

class _StubScreen:
    """Stands in for the screen: the handler only asks for the controller."""

    last_error = ""

    def __init__(self, controller):
        self._controller = controller

    def controller(self):
        return self._controller


def test_an_image_folder_drop_is_accepted_and_makes_one_job(make_controller, tmp_path):
    from spacr.qt.dnd_handlers import JobQueueDropHandler, get_handler

    plate = _plate(tmp_path, "P")
    handler = JobQueueDropHandler()
    assert isinstance(get_handler("batch"), JobQueueDropHandler)
    assert handler.accepts_multiple() and handler.can_accept(plate)
    ctl = make_controller()
    handler.apply(plate, _StubScreen(ctl))
    (job,) = ctl.queue().jobs
    assert (job.module, job.source) == ("mask", str(plate))
    assert not handler.can_accept(tmp_path / "missing.txt")


def test_an_orig_folder_drop_uses_the_plate_folder_as_source(make_controller, tmp_path):
    from spacr.qt.dnd_handlers import JobQueueDropHandler

    plate = _plate(tmp_path, "P", sub="orig").parent
    ctl = make_controller()
    handler = JobQueueDropHandler()
    assert handler.can_accept(plate / "orig")
    handler.apply(plate / "orig", _StubScreen(ctl))
    (job,) = ctl.queue().jobs
    assert job.source == str(plate)
    assert bt._read_job_settings(job)["src"] == str(plate)


def test_dropping_an_image_file_adds_its_folder(make_controller, tmp_path):
    from spacr.qt.dnd_handlers import JobQueueDropHandler

    plate = _plate(tmp_path, "P")
    image = next(plate.glob("*.tif"))
    ctl = make_controller()
    handler = JobQueueDropHandler()
    assert handler.can_accept(image)
    handler.apply(image, _StubScreen(ctl))
    assert ctl.queue().jobs[0].source == str(plate)


def test_a_settings_csv_and_a_queue_file_keep_their_meaning(make_controller, tmp_path):
    from spacr.qt.dnd_handlers import JobQueueDropHandler

    plate = _plate(tmp_path, "P")
    csv = tmp_path / "gen_mask_settings.csv"
    csv.write_text(f"Key,Value\nsrc,{plate}\nnucleus_channel,0\n", encoding="utf-8")
    queue_file = tmp_path / "q.json"
    queue_file.write_text(json.dumps({"spacr_queue": 1, "jobs": [
        {"module": "measure", "settings": {"src": str(plate)}}]}))
    ctl = make_controller()
    handler = JobQueueDropHandler()
    assert handler.can_accept(csv) and handler.can_accept(queue_file)
    handler.apply(csv, _StubScreen(ctl))
    handler.apply(queue_file, _StubScreen(ctl))
    assert [j.module for j in ctl.queue().jobs] == ["mask", "measure"]
    assert ctl.queue().jobs[0].origin == "file"


@pytest.mark.skipif(not TRIGGER.is_dir(), reason="the NAS folder is not mounted")
def test_the_trigger_folder_is_accepted():
    from spacr.chaining import project_root_of
    from spacr.qt.dnd_handlers import JobQueueDropHandler

    assert JobQueueDropHandler().can_accept(TRIGGER)
    assert project_root_of(TRIGGER) == str(TRIGGER.parent)
    assert bt.suggested_module(TRIGGER) == "mask"


def test_the_trigger_layout_on_a_tmp_copy(make_controller, tmp_path):
    """The same structure as the real folder: Projection/orig with W...C1.tif files."""
    from spacr.qt.dnd_handlers import JobQueueDropHandler

    root = tmp_path / "Veronica" / "20261120T153947_iSAVU-tEBU" / "Projection"
    orig = root / "orig"
    orig.mkdir(parents=True)
    for n in range(8):
        tifffile.imwrite(orig / f"W00{14 + n // 4:02d}F000{1 + n % 4}T0001Z000C1.tif",
                         np.zeros((8, 8), np.uint16))
    ctl = make_controller()
    handler = JobQueueDropHandler()
    assert handler.can_accept(orig)
    handler.apply(orig, _StubScreen(ctl))
    (job,) = ctl.queue().jobs
    assert job.source == str(root) and job.module == "mask"
    assert bt._read_job_settings(job)["src"] == str(root)


# ------------------------------------------------------------------ window ---

@pytest.fixture
def window(qtbot, qt_theme_applied, tmp_path):
    """The real main window with the Job queue on a fake runner (unthreaded)."""
    from spacr.qt import app as qt_app
    from spacr.qt.job_queue import JobQueueController

    win = qt_app.MainWindow()
    qtbot.addWidget(win)
    win._job_queue = JobQueueController(win, threaded=False, runner=FakeRunner())
    win.resize(1500, 900)
    return win


def _open_queue(window):
    window.open_module("batch")
    return window._screens["batch"]


def test_the_screen_is_the_job_queue_and_the_old_widgets_are_gone(window):
    screen = _open_queue(window)
    assert screen.controller() is window.job_queue()
    assert screen.import_template_button.text() and screen.import_button.text()
    for gone in ("_template_card", "_jobs_card", "_module_combo", "_table",
                 "_problems_view", "_progress", "_on_error_combo", "_btn_load"):
        assert not hasattr(screen, gone)
    assert screen.console is not None and screen.job_list is not None


def test_job_rows_are_blue_with_white_text(window, qtbot, tmp_path):
    from spacr.qt.theme import active_palette

    screen = _open_queue(window)
    job = screen.controller().add_folder(_plate(tmp_path, "P"))
    qtbot.waitUntil(lambda: screen.job_list.row(job.id) is not None, timeout=3000)
    row = screen.job_list.row(job.id)
    assert row.objectName() == "JobQueueRow"
    window.show()
    qtbot.waitExposed(window)
    image = row.grab().toImage()
    # The row background is its most common colour; a single centre pixel can
    # land on the path label or a button, depending on the window width.
    from collections import Counter
    counts = Counter()
    for x in range(0, image.width(), 2):
        for y in range(0, image.height(), 2):
            c = image.pixelColor(x, y)
            counts[(c.red(), c.green(), c.blue())] += 1
    expected = active_palette()["accent_lo"].lstrip("#")
    assert counts.most_common(1)[0][0] == tuple(
        int(expected[i:i + 2], 16) for i in (0, 2, 4))
    white = sum(1 for x in range(image.width()) for y in range(image.height())
                if image.pixelColor(x, y).red() > 240 and image.pixelColor(x, y).green() > 240
                and image.pixelColor(x, y).blue() > 240)
    assert white > 40    # the handle bars and the label text are white


def test_a_dropped_folder_makes_a_row_with_its_source_and_menus(window, qtbot, tmp_path):
    screen = _open_queue(window)
    plate = _plate(tmp_path, "P", sub="orig").parent
    screen.controller().add_path(plate / "orig")
    (row,) = screen.job_list.rows()
    assert row.source_label.full_text() == str(plate)
    assert row.module_combo.currentData() == "mask"
    assert [a.text() for a in row.settings_button.menu().actions()] == ["Import…", "Table…", "Module"]
    assert [a.text() for a in row.run_button.menu().actions()] == [
        "Duplicate", "Run this and every job below", "Remove"]
    assert row.status_label.text() == "Needs settings"
    assert not row.delta_button.isEnabled()


def test_a_running_row_locks_its_controls(window, qtbot, tmp_path):
    screen = _open_queue(window)
    ctl = screen.controller()
    job = _ready_job(ctl, tmp_path)
    row = screen.job_list.row(job.id)
    ctl._running = job.id  # as during a run
    ctl.job_changed.emit(job.id)
    assert not row.module_combo.isEnabled() and not row.settings_button.isEnabled()
    assert not row.handle.isEnabled() and not row.act_remove.isEnabled()
    assert row.run_button.text() == "Stop"
    assert row.status_label.text().startswith("Running")
    ctl._running = ""
    ctl.job_changed.emit(job.id)
    assert row.module_combo.isEnabled() and row.run_button.text() == "Run"


def test_table_edit_coerces_and_refuses_bad_values(window, qtbot, tmp_path):
    from spacr.cli import module_defaults, resolve_module

    screen = _open_queue(window)
    ctl = screen.controller()
    job = _ready_job(ctl, tmp_path)
    defaults = module_defaults(resolve_module("mask"))
    key = next(k for k, v in defaults.items()
               if type(v) is int and not k.startswith("_") and k != "nucleus_channel"
               and k not in bt._read_job_settings(job))
    dialog = screen.open_table(job.id)
    before = Path(job.settings_path).read_text()
    assert dialog.row_of(key) >= 0
    assert not dialog.edit(key, "abc")
    assert Path(job.settings_path).read_text() == before
    assert dialog.edit(key, "250")
    assert Path(job.settings_path).read_text() == before  # held until Apply
    assert dialog.apply_button.isEnabled()
    dialog.apply_button.click()
    assert bt._read_job_settings(job)[key] == 250
    assert not dialog.apply_button.isEnabled()
    assert dialog.edit(key, "300")
    dialog.close_button.click()  # Close drops edits not yet applied
    assert bt._read_job_settings(job)[key] == 250
    assert not dialog.isVisible()


def test_delta_lists_old_and_new_values(window, qtbot, tmp_path):
    screen = _open_queue(window)
    ctl = screen.controller()
    job = _ready_job(ctl, tmp_path)
    (row,) = screen.job_list.rows()
    assert not row.delta_button.isEnabled()
    bt._save_job_settings(job, {"nucleus_channel": 2})
    ctl.job_edited(job.id)
    assert row.delta_button.isEnabled()
    rows = ctl.settings_delta(job.id)
    changed = {r.key: (r.a_val, r.b_val) for r in rows}
    assert changed["nucleus_channel"][1] == 2
    dialog = screen.open_delta(job.id)
    headers = [dialog.table.horizontalHeaderItem(c).text() for c in range(4)]
    assert headers[2] == "→" and headers[0] == "Setting"
    assert dialog.windowTitle() == "Settings changed since this job was made"
    dialog.close()


def test_popups_do_not_block(window, qtbot, tmp_path):
    screen = _open_queue(window)
    job = _ready_job(screen.controller(), tmp_path)
    for dialog in (screen.open_table(job.id), screen.open_template_dialog()):
        qtbot.waitUntil(dialog.isVisible, timeout=3000)
        assert not dialog.isModal()
        dialog.close()


def test_drag_handle_reorders_and_urls_fall_through(window, qtbot, tmp_path):
    from PySide6.QtCore import QMimeData, QPointF, QUrl, Qt
    from PySide6.QtGui import QDragEnterEvent, QDropEvent

    from spacr.qt.screens.batch import JOB_MIME

    screen = _open_queue(window)
    ctl = screen.controller()
    a, b, c = (_ready_job(ctl, tmp_path, f"P{n}") for n in range(3))
    window.show()
    qtbot.waitExposed(window)
    lst = screen.job_list
    # a file drag is ignored by the list so the screen-wide dropzone takes it
    urls = QMimeData()
    urls.setUrls([QUrl.fromLocalFile(str(tmp_path))])
    enter = QDragEnterEvent(lst.rect().center(), Qt.CopyAction, urls, Qt.LeftButton, Qt.NoModifier)
    lst.dragEnterEvent(enter)
    assert not enter.isAccepted()
    # a job drag is taken, and dropping c above a moves it first
    mime = QMimeData()
    mime.setData(JOB_MIME, c.id.encode())
    pos = lst.widget().mapTo(lst, lst.row(a.id).geometry().topLeft())
    drop = QDropEvent(QPointF(pos.x() + 5, pos.y()), Qt.MoveAction,
                      mime, Qt.LeftButton, Qt.NoModifier)
    lst.dropEvent(drop)
    assert [j.id for j in ctl.queue().jobs] == [c.id, a.id, b.id]


def test_a_url_drop_on_the_screen_reaches_the_dropzone_handler(window, qtbot, tmp_path):
    """The list ignores URL drags, so the screen-wide filter handles them."""
    from spacr.qt.dnd_handlers import JobQueueDropHandler

    screen = _open_queue(window)
    assert isinstance(screen._dnd_handler, JobQueueDropHandler)
    assert screen._dnd_screen is screen
    assert screen.job_list.acceptDrops()


def test_import_template_dialog_fills_and_creates_jobs(window, qtbot, tmp_path):
    screen = _open_queue(window)
    dialog = screen.open_template_dialog()
    project = _template(tmp_path, "A")
    new = _plate(tmp_path, "B", sub="orig").parent
    assert not dialog.create_button.isEnabled()
    dialog.source_edit.setText(str(new / "orig"))
    assert not dialog.create_button.isEnabled()
    dialog.project_edit.setText(str(project))
    assert dialog.create_button.isEnabled()
    dialog.create_button.click()
    rows = screen.job_list.rows()
    assert [r.module_combo.currentData() for r in rows] == ["mask", "measure"]
    assert all(r.source_label.full_text() == str(new) for r in rows)


def test_add_job_menu_adds_the_current_module(window, qtbot, tmp_path):
    window.open_module("mask")
    mask = window._screens["mask"]
    plate = _plate(tmp_path, "P")
    assert mask._settings_model.set_value_for_key("src", str(plate))
    window._update_add_job_action()
    assert window._act_add_job.isEnabled()
    window._act_add_job.trigger()
    (job,) = window.job_queue().queue().jobs
    assert (job.module, job.source, job.origin) == ("mask", str(plate), "module")
    assert window._stack.currentWidget() is mask


def test_add_job_is_off_on_the_queue_itself(window):
    _open_queue(window)
    window._update_add_job_action()
    assert not window._act_add_job.isEnabled()


def test_menu_order_and_help(window):
    app_menu = next(m for m in window.menuBar().findChildren(type(window._window_menu))
                    if window._act_add_job in m.actions() and window._act_reset_layout in m.actions())
    actions = app_menu.actions()
    names = [a.objectName() for a in actions]
    at = names.index("ResetModuleLayoutAction")
    assert names[at + 1:at + 3] == ["AddJobAction", "JobQueueAction"]
    assert actions[at + 1].text() == "Add job" and actions[at + 2].text() == "Job queue"
    texts = _all_menu_texts(window.menuBar())
    assert not [t for t in texts if "Batch Runner" in t]
    assert "Job queue" in texts


def _all_menu_texts(bar):
    from PySide6.QtWidgets import QMenu

    out = []
    for menu in bar.findChildren(QMenu):
        for action in menu.actions():
            out.append(action.text())
    return out


def test_a_screen_rebuild_during_a_run_keeps_the_run(window, qtbot, tmp_path):
    from spacr.qt.job_queue import JobQueueController

    ctl = JobQueueController(window, threaded=True, runner=FakeRunner(delay=1.0))
    window._job_queue = ctl
    window._screens.pop("batch", None)
    screen = _open_queue(window)
    job = _ready_job(ctl, tmp_path)
    ctl.request_run(job.id)
    qtbot.waitUntil(lambda: ctl.running_id() == job.id, timeout=5000)
    window._rebuild_for_scale("batch")
    rebuilt = window._screens.get("batch")
    assert rebuilt is not None and rebuilt.controller() is ctl
    qtbot.waitUntil(lambda: job.status == bt.STATUS_SUCCESS, timeout=15000)
    qtbot.waitUntil(lambda: ctl.running_id() == "" and not ctl.active_threads(), timeout=5000)
    ctl.shutdown()


# ------------------------------- behaviours carried over from the old screen ---

def test_a_failed_job_skips_its_dependents_and_says_why(make_controller, tmp_path):
    class _Fails(FakeRunner):
        def __call__(self, job, settings_path, log_path):
            super().__call__(job, settings_path, log_path)
            return 1

    runner = _Fails()
    ctl = make_controller(runner=runner)
    mask, measure = ctl.add_template(_plate(tmp_path, "B"), _template(tmp_path, "A"))
    bt._save_job_settings(mask, {"nucleus_channel": 0})
    assert ctl.request_run_from(mask.id) == 2
    assert [c[0] for c in runner.calls] == [mask.id], "the dependent job was run anyway"
    assert mask.status == bt.STATUS_FAILED and measure.status == bt.STATUS_SKIPPED
    assert mask.id in measure.error


def test_the_log_pane_reads_the_last_bytes_not_the_first(window, tmp_path, monkeypatch):
    import spacr.qt.screens.batch as batch_mod

    screen = _open_queue(window)
    job = _ready_job(screen.controller(), tmp_path)
    log = tmp_path / "long.log"
    tail = b"latest failure\r\n"
    payload = b"stale beginning\n" + "\N{EURO SIGN}".encode() + tail
    log.write_bytes(payload)
    job.log_path = str(log)
    monkeypatch.setattr(batch_mod, "_LOG_TAIL_BYTES", len(tail) + 2)
    screen._load_log(job)
    expected = payload[-(len(tail) + 2):].decode("utf-8", errors="replace")
    assert screen.log_text() == expected.replace("\r\n", "\n").replace("\r", "\n")
    assert "stale beginning" not in screen.log_text()
    log.write_bytes(b"short log\n")
    screen._load_log(job)
    assert screen.log_text() == "short log\n"
    job.log_path = str(tmp_path / "gone.log")
    screen._load_log(job)
    assert "no log yet" in screen.log_text()


def test_the_run_happens_off_the_gui_thread_and_settles_on_it(make_controller, qtbot, tmp_path):
    from PySide6.QtCore import QThread

    threads = []

    def _runner(job, settings_path, log_path):
        threads.append(QThread.currentThread())
        Path(log_path).write_text("ran\n", encoding="utf-8")
        return 0

    ctl = make_controller(threaded=True, runner=_runner)
    job = _ready_job(ctl, tmp_path)
    ctl.request_run(job.id)
    qtbot.waitUntil(lambda: job.status == bt.STATUS_SUCCESS and ctl.running_id() == "",
                    timeout=15000)
    assert ctl.settled_thread is ctl.thread(), "the settle step did not run on the GUI thread"
    assert threads and threads[0] is not ctl.thread(), "the job ran on the GUI thread"
    qtbot.waitUntil(lambda: ctl.active_threads() == 0, timeout=15000)


def test_the_queue_file_follows_every_job_transition(make_controller, tmp_path):
    ctl = make_controller()
    job = _ready_job(ctl, tmp_path)
    ctl.request_run(job.id)
    saved = json.loads(Path(ctl.path()).read_text())
    (entry,) = saved["jobs"]
    assert entry["status"] == "success" and entry["source"] == job.source
    assert saved["spacr_queue"] == 1


def test_a_partial_job_is_shown_as_partial_not_success(window, tmp_path):
    from spacr.errors import RunLedger

    screen = _open_queue(window)
    ctl = screen.controller()
    job = _ready_job(ctl, tmp_path)
    measurements = Path(job.source) / "measurements"
    measurements.mkdir(parents=True, exist_ok=True)

    def _partial(job_, settings_path, log_path):
        Path(log_path).write_text("done\n", encoding="utf-8")
        ledger = RunLedger("mask")
        ledger.record_success("field1")
        ledger.record_failure("field2", exc=ValueError("unreadable"))
        ledger.stamp(measurements / "measurements.db")
        return 0

    ctl.set_runner(_partial)
    ctl.request_run(job.id)
    assert job.is_partial
    assert screen.job_list.row(job.id).status_label.text().startswith("Done (partial)")
    assert "PARTIAL" in screen.console_text()


def test_a_worker_error_is_kept_as_its_last_line_and_fails_the_job(make_controller, tmp_path):
    ctl = make_controller()
    job = _ready_job(ctl, tmp_path)
    job.status = bt.STATUS_RUNNING
    ctl._running = job.id
    ctl._on_worker_error_text("Traceback (most recent call last):\n  File x\nValueError: boom")
    ctl._on_job_settled(False)
    assert job.status == bt.STATUS_FAILED and job.error == "ValueError: boom"
    assert ctl.running_id() == ""


def test_stop_takes_a_waiting_job_off_the_run_list(make_controller, qtbot, tmp_path):
    ctl = make_controller(threaded=True, runner=FakeRunner(delay=0.8))
    one = _ready_job(ctl, tmp_path, "P1")
    two = _ready_job(ctl, tmp_path, "P2")
    ctl.request_run(one.id)
    ctl.request_run(two.id)
    qtbot.waitUntil(lambda: ctl.running_id() == one.id, timeout=5000)
    assert ctl.stop(two.id) and ctl.waiting() == []
    qtbot.waitUntil(lambda: one.status == bt.STATUS_SUCCESS and ctl.running_id() == "",
                    timeout=15000)
    assert two.status == bt.STATUS_PENDING
    qtbot.waitUntil(lambda: ctl.active_threads() == 0, timeout=15000)
