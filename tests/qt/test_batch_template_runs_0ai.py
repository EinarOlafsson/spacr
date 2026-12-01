"""Job queue template runs (item 0ai, driven through the 1116 controller).

A finished run folder is imported as a template; new image folders become
jobs once they match it; a Mask+Measure template makes two chained jobs per
folder; a job opens on its module screen and every edit is saved to the job
settings file; the queue runs Mask before Measure. Nothing real is run: the
queue uses a fake runner.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from spacr import batch as bt
from spacr.settings import SETTINGS_SCHEMA_VERSION, SETTINGS_VERSION_KEY


class FakeRunner:
    """Records the order jobs run in; runs nothing."""

    def __init__(self):
        self.calls = []

    def __call__(self, job, settings_path, log_path):
        self.calls.append((job.id, job.module))
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(f"log for {job.id}\n", encoding="utf-8")
        return 0


def _plate(root, name, channels=(1, 2, 3), shape=(48, 64), dtype=np.uint16,
           pattern="W{well}F0001T0001Z000C{channel}.tif"):
    folder = Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    for well in ("0001", "0002"):
        for channel in channels:
            tifffile.imwrite(folder / pattern.format(well=well, channel=channel),
                             np.zeros(shape, dtype))
    return folder


def _template(root, measure=True):
    run = _plate(root, "template_run")
    settings = run / "settings"
    settings.mkdir()
    mask = {"src": str(run), "metadata_type": "cq1", "nucleus_channel": 0,
            "pathogen_channel": 2, "cell_channel": None, "nucleus_background": 100,
            "_mask_batch_membership": {"x": 1}, SETTINGS_VERSION_KEY: SETTINGS_SCHEMA_VERSION}
    (settings / "gen_mask_settings.json").write_text(json.dumps(mask), encoding="utf-8")
    (settings / "gen_mask_settings.csv").write_text(
        "Key,Value\nsrc,/elsewhere\n", encoding="utf-8")
    if measure:
        values = {"src": str(run), "nucleus_mask_dim": 3,
                  SETTINGS_VERSION_KEY: SETTINGS_SCHEMA_VERSION}
        (settings / "measure_crop_settings.json").write_text(
            json.dumps(values), encoding="utf-8")
    return run


@pytest.fixture
def controller(qtbot, qt_theme_applied, tmp_path, monkeypatch):
    from spacr.qt.job_queue import JobQueueController

    monkeypatch.setenv("SPACR_HOME", str(tmp_path / "home"))
    ctl = JobQueueController(threaded=False, runner=FakeRunner(),
                             job_dir=str(tmp_path / "jobs"))
    yield ctl
    ctl.shutdown()


def test_a_mask_only_template_reads_its_mask_settings(tmp_path):
    run = _template(tmp_path, measure=False)
    template = bt._read_template_run(run)
    assert template.modules == ("mask",)
    assert template.files["mask"].endswith("gen_mask_settings.json")
    assert template.settings["mask"]["nucleus_background"] == 100
    assert "_mask_batch_membership" not in template.settings["mask"]


def test_a_mask_and_measure_template_reads_both_in_run_order(tmp_path):
    run = _template(tmp_path)
    assert bt._read_template_run(run / "settings").modules == ("mask", "measure")


def test_a_folder_without_settings_is_not_a_template(tmp_path):
    with pytest.raises(bt._TemplateError, match="No module settings"):
        bt._read_template_run(_plate(tmp_path, "raw"))


def test_one_folder_makes_a_mask_job_and_a_chained_measure_job(controller, tmp_path):
    new = _plate(tmp_path, "plate_b")
    mask, measure = controller.add_template(new, _template(tmp_path))
    assert (mask.module, measure.module) == ("mask", "measure")
    assert measure.depends_on == [mask.id]
    stored = bt._read_job_settings(mask)
    assert stored["src"] == str(new)
    assert stored["nucleus_background"] == 100
    assert stored["pathogen_channel"] == 2
    assert bt._read_job_settings(measure)["src"] == str(new)
    assert (mask.origin, mask.source) == ("template", str(new))
    assert Path(mask.base_settings).is_file()


def test_three_folders_make_three_job_pairs(controller, tmp_path):
    run = _template(tmp_path)
    folders = [str(_plate(tmp_path, f"plate_{n}")) for n in "cde"]
    for folder in folders:
        assert len(controller.add_template(folder, run)) == 2
    jobs = controller.queue().jobs
    assert [j.module for j in jobs] == ["mask", "measure"] * 3
    for mask, measure in zip(jobs[::2], jobs[1::2]):
        assert measure.depends_on == [mask.id]
        assert bt._read_job_settings(mask)["src"] == bt._read_job_settings(measure)["src"]
    assert sorted(bt._read_job_settings(j)["src"] for j in jobs[::2]) == sorted(folders)


def test_a_folder_that_does_not_match_is_refused_in_plain_words(controller, tmp_path):
    run = _template(tmp_path)
    fewer = _plate(tmp_path, "two_channels", channels=(1, 2), shape=(32, 32))
    other = _plate(tmp_path, "other_names", pattern="img_{well}_c{channel}.tif")
    lines = []
    controller.console_text.connect(lambda _j, text, _e: lines.append(text))
    assert controller.add_template(fewer, run) == []
    assert controller.add_template(other, run) == []
    assert not controller.queue().jobs
    problems = "\n".join(lines)
    assert "The channels differ: the template has 1, 2, 3, this folder has 1, 2." in problems
    assert "The image size differs" in problems
    assert "do not follow the file-name pattern of the template (cq1)" in problems
    assert not list((tmp_path / "jobs").glob("*.json"))


def test_the_pixel_type_and_z_planes_are_checked(tmp_path):
    template = bt._read_template_run(_template(tmp_path))
    eight_bit = _plate(tmp_path, "eight_bit", dtype=np.uint8)
    assert any("pixel type differs" in p for p in bt._check_template_folder(template, eight_bit))
    stacks = _plate(tmp_path, "stacks", pattern="W{well}F0001T0001Z001C{channel}.tif")
    _plate(tmp_path, "stacks", pattern="W{well}F0001T0001Z002C{channel}.tif")
    assert any("z planes differ" in p for p in bt._check_template_folder(template, stacks))


def test_the_queue_runs_mask_before_measure(controller, tmp_path):
    controller.add_template(_plate(tmp_path, "plate_b"), _template(tmp_path))
    assert controller.request_run_from(controller.queue().jobs[0].id) == 2
    assert [module for _id, module in controller._runner.calls] == ["mask", "measure"]
    assert all(j.status == bt.STATUS_SUCCESS for j in controller.queue().jobs)


def test_editing_a_job_on_its_module_screen_saves_to_the_job(qtbot, qt_theme_applied,
                                                             tmp_path, monkeypatch):
    from spacr.qt import app as qt_app
    from spacr.qt.job_queue import JobQueueController

    monkeypatch.setenv("SPACR_HOME", str(tmp_path / "home"))
    window = qt_app.MainWindow()
    qtbot.addWidget(window)
    window._job_queue = JobQueueController(window, threaded=False, runner=FakeRunner(),
                                           job_dir=str(tmp_path / "jobs"))
    window.open_module("batch")
    queue = window.job_queue()
    queue.add_template(_plate(tmp_path, "plate_b"), _template(tmp_path))
    mask = queue.queue().jobs[0]

    queue.open_job_editor(mask.id)
    screen = window._screens["mask"]
    model = screen._settings_model
    assert model.collect()["nucleus_background"] == 100
    assert "mask-1" in screen._batch_job_bar.text()

    widget = model._widgets["nucleus_background"]
    assert model.set_value_for_key("nucleus_background", 250)
    widget.editingFinished.emit()
    assert bt._read_job_settings(mask)["nucleus_background"] == 250
    assert json.loads(Path(mask.settings_path).read_text())["nucleus_background"] == 250

    screen._batch_job_bar._stop()
    assert window._batch_job_editor is None
    model.set_value_for_key("nucleus_background", 300)
    widget.editingFinished.emit()
    assert bt._read_job_settings(mask)["nucleus_background"] == 250
