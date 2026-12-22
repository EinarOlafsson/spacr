"""Every run writes its settings and log into a v2 project; v1 is untouched.

Maintainer decision (2026-12-21): in layout v2 every run of every module
writes its resolved settings into <project>/settings/ with spaCR's own
settings writer and its run log into <project>/logs/. The copies are named
after the run folder under ~/.spacr/runs (UTC time, run id, module), so
repeated runs into one project never overwrite each other. A v1 project
gets no new folders. The settings CSV reads back as it was written.
"""
import json
import logging
import os

import pytest

from spacr import run_journal
from spacr.cli import (MODULES, _parse_csv_setting, load_settings_file,
                       module_defaults, write_settings_file)
from spacr.project_layout import V1, start
from spacr.run_journal import Run, open_run


def _v2_project(tmp_path, name="plate"):
    """A new project started in layout v2."""
    project = tmp_path / name
    start(project, {"output_layout": "v2"})
    return project


def _v1_project(tmp_path, name="classic"):
    """A project that holds a v1 store, so its layout reads as v1."""
    project = tmp_path / name
    (project / "merged").mkdir(parents=True)
    (project / "fov.ome.zarr").mkdir()
    return project


def test_a_v2_run_writes_settings_and_log_named_after_the_run(tmp_path):
    project = _v2_project(tmp_path)
    with open_run("measure", {"src": str(project), "ome_zarr_ngff_version": "0.6",
                              "channels": [0, 1]}) as run:
        name = run.dir.name
        assert (project / "settings" / f"{name}.csv").is_file()
    assert name.endswith("__measure")
    assert sorted(p.name for p in (project / "settings").iterdir()) == [
        f"{name}.csv", f"{name}.json"]
    assert [p.name for p in (project / "logs").iterdir()] == [f"{name}.log"]
    back = load_settings_file(str(project / "settings" / f"{name}.csv"))
    assert back["ome_zarr_ngff_version"] == "0.6"
    assert back["channels"] == [0, 1]
    saved = json.loads((project / "settings" / f"{name}.json").read_text())
    assert saved["src"] == str(project)
    assert (project / "logs" / f"{name}.log").read_text() == (run.dir / "run.log").read_text()


def test_two_runs_into_one_project_keep_both_records(tmp_path):
    project = _v2_project(tmp_path)
    names = []
    for _ in range(2):
        with open_run("ops", {"dst_root": str(project), "genotype_source": str(tmp_path)}) as run:
            names.append(run.dir.name)
    assert names[0] != names[1]
    found = {p.name for p in (project / "settings").iterdir()}
    assert found == {f"{n}.{s}" for n in names for s in ("csv", "json")}
    assert {p.name for p in (project / "logs").iterdir()} == {f"{n}.log" for n in names}


def test_a_v1_project_gets_no_new_folders(tmp_path):
    project = _v1_project(tmp_path)
    before = sorted(os.listdir(project))
    with open_run("measure", {"src": str(project)}) as run:
        assert run.project_folders() == []
    assert sorted(os.listdir(project)) == before


def test_project_folders_reads_dst_root_source_lists_and_skips_the_rest(tmp_path):
    first = _v2_project(tmp_path, "one")
    second = _v2_project(tmp_path, "two")
    classic = _v1_project(tmp_path)
    run = Run(app_key="mask", dir=tmp_path / "run", settings={
        "dst_root": first,
        "src": [str(first), str(second / "merged"), str(classic),
                str(tmp_path / "missing"), "", None],
    })
    assert run.project_folders() == [first, second]
    assert Run(app_key="mask", settings={"src": None}, dir=tmp_path).project_folders() == []


def test_settings_only_at_open_and_failures_are_warnings(tmp_path, monkeypatch):
    project = _v2_project(tmp_path)
    run_dir = tmp_path / "2026-12-21_000000_abcd1234__measure"
    run_dir.mkdir()
    run = Run(app_key="measure", settings={"src": str(project)}, dir=run_dir)
    written = run.write_project_record()
    assert sorted(p.name for p in written) == [f"{run_dir.name}.csv", f"{run_dir.name}.json"]
    assert not (project / "logs").exists()

    def refuse(*_args, **_kwargs):
        raise PermissionError("read-only share")

    monkeypatch.setattr("spacr.cli.write_settings_file", refuse)
    assert run.write_project_record() == []
    assert run.provenance_warnings[-1].startswith("project record not written into")

    def lost(_self):
        raise OSError("share gone")

    monkeypatch.setattr(Run, "project_folders", lost)
    assert run.write_project_record(run_dir / "run.log") == []
    assert run.provenance_warnings[-1] == "project record not written: share gone"


def test_the_layout_of_a_v1_project_is_still_v1_after_a_run(tmp_path):
    from spacr.project_layout import Layout

    project = _v1_project(tmp_path)
    with open_run("mask", {"src": str(project)}):
        pass
    assert Layout.of(project).version == V1


def test_a_text_setting_that_looks_like_a_number_stays_text():
    assert _parse_csv_setting("ome_zarr_ngff_version", "0.6") == "0.6"
    assert _parse_csv_setting("positive_control_id", "239740") == "239740"
    assert _parse_csv_setting("batch_size", "8") == 8
    assert _parse_csv_setting("ome_zarr_ngff_version", "True") is True
    assert _parse_csv_setting("ome_zarr_ngff_version", "[1]") == [1]
    assert _parse_csv_setting("hit_guide_agreement", "nan") != _parse_csv_setting(
        "hit_guide_agreement", "nan")
    assert _parse_csv_setting("hit_guide_agreement", "-inf") == float("-inf")


@pytest.mark.parametrize("key", sorted(MODULES))
def test_every_module_default_survives_the_settings_csv(tmp_path, key):
    from spacr.settings import _stamp_settings_version

    settings = module_defaults(MODULES[key])
    csv_path = tmp_path / f"{key}.csv"
    write_settings_file(settings, csv_path)
    back = load_settings_file(str(csv_path))
    for name, value in _stamp_settings_version(settings).items():
        got = back[name]
        if value == "" or value is None:
            assert got is None, name
        elif isinstance(value, float) and value != value:
            assert got != got, name
        elif isinstance(value, (list, tuple)):
            assert list(got) == list(value), name
        else:
            assert got == value and type(got) is type(value), name



def test_the_log_snapshot_returns_what_it_wrote(tmp_path, monkeypatch):
    log = tmp_path / "spacr.log"
    log.write_text("first\nlast")
    monkeypatch.setattr("spacr.logging_util.log_path", lambda: log)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    run = Run(app_key="measure", settings={}, dir=run_dir)
    run.stages.append({"id": "measure", "state": "done"})
    text = run._snapshot_log_tail()
    assert text.startswith("first\nlast\nFlowView stage measure state=done")
    assert (run_dir / "log.txt").read_text() == text
    gone = Run(app_key="measure", settings={}, dir=tmp_path / "missing")
    assert gone._snapshot_log_tail() is None


def _run_log_handlers():
    """File handlers on the root and spacr.cli loggers that write a run log."""
    found = []
    for logger in (logging.getLogger(), logging.getLogger("spacr.cli")):
        found += [h for h in logger.handlers if isinstance(h, logging.FileHandler)
                  and os.path.basename(h.baseFilename).endswith(".log")
                  and h.formatter is not None
                  and h.formatter._fmt == run_journal.RUN_LOG_FORMAT]
    return found


def test_the_project_log_is_the_full_run_log_with_cli_lines(tmp_path):
    project = _v2_project(tmp_path)
    worker = logging.getLogger("spacr.ops_engine")
    with open_run("ops", {"dst_root": str(project)}) as run:
        streamed = project / "logs" / f"{run.dir.name}.log"
        assert streamed.is_file()
        for i in range(450):
            worker.info("field %d decoded", i)
        logging.getLogger("spacr.cli").info("OPS: plate done")
    text = streamed.read_text()
    assert all(f"field {i} decoded" in text for i in range(450))
    assert text.count("spacr.cli: OPS: plate done") == 1
    assert text == (run.dir / "run.log").read_text()
    assert "field 0 decoded" not in (run.dir / "log.txt").read_text() if (
        run.dir / "log.txt").exists() else True
    assert _run_log_handlers() == []


def test_a_project_that_becomes_v2_during_the_run_gets_the_copy(tmp_path):
    project = tmp_path / "new"
    with open_run("ops", {"dst_root": str(project)}) as run:
        start(project, {"output_layout": "v2"})
        logging.getLogger("spacr.ops_engine").info("late start line")
    text = (project / "logs" / f"{run.dir.name}.log").read_text()
    assert "late start line" in text


def test_the_handler_goes_after_an_error_and_a_v1_project_gets_no_log(tmp_path):
    project = _v1_project(tmp_path)
    before = sorted(os.listdir(project))
    level = logging.getLogger("spacr").level
    with pytest.raises(RuntimeError):
        with open_run("measure", {"src": str(project)}) as run:
            assert len(_run_log_handlers()) == 2
            logging.getLogger("spacr.measure").warning("about to fail")
            raise RuntimeError("boom")
    assert _run_log_handlers() == []
    assert logging.getLogger("spacr").level == level
    assert sorted(os.listdir(project)) == before
    assert "about to fail" in (run.dir / "run.log").read_text()


def test_a_nested_run_writes_no_second_log(tmp_path):
    project = _v2_project(tmp_path)
    with open_run("ops", {"dst_root": str(project)}) as outer:
        with open_run("ops", {"dst_root": str(project)}) as inner:
            assert len(_run_log_handlers()) == 4
            logging.getLogger("spacr.ops_engine").info("inside the inner run")
    assert not (inner.dir / "run.log").exists()
    assert not (project / "logs" / f"{inner.dir.name}.log").exists()
    text = (project / "logs" / f"{outer.dir.name}.log").read_text()
    assert text.count("inside the inner run") == 1


def test_a_plain_cli_run_logs_spacr_progress_and_restores_the_level(tmp_path, monkeypatch):
    monkeypatch.setattr(logging.getLogger("spacr"), "level", logging.NOTSET)
    with open_run("measure", {"src": str(tmp_path)}) as run:
        assert logging.getLogger("spacr").level == logging.INFO
        logging.getLogger("spacr.measure").info("progress line")
    assert logging.getLogger("spacr").level == logging.NOTSET
    assert "progress line" in (run.dir / "run.log").read_text()


def test_a_run_log_that_cannot_open_is_a_warning(tmp_path, monkeypatch):
    def refuse(_self, _path):
        raise PermissionError("read-only")

    monkeypatch.setattr(run_journal._RunLog, "_add", refuse)
    with open_run("measure", {"src": str(tmp_path)}) as run:
        pass
    assert "run log not fully streamed: read-only" in run.provenance_warnings
    log = run_journal._RunLog(run)
    log.close()
    assert log.handlers == []


def test_overlapping_run_logs_keep_a_set_level_and_restore_once(tmp_path, monkeypatch):
    monkeypatch.setattr(logging.getLogger("spacr"), "level", logging.DEBUG)
    runs = []
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        runs.append(run_journal._RunLog(
            Run(app_key="measure", settings={}, dir=tmp_path / name)))
    for log in runs:
        log.open()
    assert logging.getLogger("spacr").level == logging.DEBUG
    logging.getLogger("spacr.measure").debug("both runs see this")
    for log in runs:
        log.close()
    assert logging.getLogger("spacr").level == logging.DEBUG
    assert all("both runs see this" in (tmp_path / n / "run.log").read_text() for n in "ab")
