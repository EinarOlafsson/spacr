"""Item 1214 (GUI): a form resolves the keys a preset fills as the file, run or session behind it does.

The expected values are the old commits' own, as in
``tests/test_preset_resolution_matrix_1214.py``. Each route ends in the
settings Run takes from the form.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from spacr import batch  # noqa: E402
from spacr.settings import SETTINGS_SCHEMA_VERSION, SETTINGS_VERSION_KEY  # noqa: E402
from tests.test_preset_resolution_matrix_1214 import (  # noqa: E402
    STAMPS, cases, expected, final, settings_of, started_run, write)

#: Both sides of the edges that change how a file's own keys are read, and of
#: the edges of the presets' values.
OLD = [939, 940, 965, 982, 983, 984, 985, 994, 1002, 1003, 1155, 1156, 1170]
#: The stamps of the routes that share the drop's reader.
SOME = [958, 984, 985, 1002, 1155, 1170]


def both(stamp, positions=(None, 0, 1, 2)):
    """Each decode preset together with a profile recipe, whose keys are independent.

    :returns: ``(given, values, want, want without the values, label)`` per preset pair and position.
    """
    found = list(cases(min(stamp, STAMPS[-1])))
    decode = [c for c in found if c[0] == "ops_decode_preset"]
    profile = [c for c in found if c[0] != "ops_decode_preset"]
    for i in range(max(len(decode), len(profile))):
        pair = decode[i % len(decode)], profile[i % len(profile)]
        for position in positions:
            given, values, want, unset = {}, {}, {}, {}
            for selector, name, row in pair:
                one, one_values = settings_of(selector, name, position)
                given.update(one)
                values.update(one_values)
                want.update(expected(row, one_values, position))
                unset.update(expected(row, {}, None))
            yield given, values, want, unset, (pair[0][1], pair[1][1], position)


@pytest.fixture
def form(qtbot):
    from spacr.qt.screens.app_screen import AppScreen

    screen = AppScreen("ops")
    qtbot.addWidget(screen)
    screen._settings_model._enable_commit_observation(lambda key: None)
    return screen


def run_settings(screen):
    """What Run collects from the form."""
    model = screen._settings_model
    return model.with_explicit_record(model.collect())


def by_hand(screen, values):
    """Set each value in the form as a user's edit."""
    model = screen._settings_model
    for key, value in values.items():
        assert model.set_value_for_key(key, value), key
        model._setting_committed(key)


def drop(screen, path):
    """Drop a settings CSV on the form."""
    from spacr.qt import dnd

    screen.apply_settings_dict(dnd._read_settings_csv(Path(path))["settings"])


def import_(screen, path, monkeypatch):
    """Import a settings CSV through the Import button."""
    from PySide6.QtWidgets import QFileDialog

    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (path, "")))
    screen._on_import_settings()


def check(screen, want, label):
    assert final(run_settings(screen), want) == want, label


@pytest.mark.parametrize("route, stamp", [
    *(("drop", stamp) for stamp in [*OLD, SETTINGS_SCHEMA_VERSION]),
    *((route, stamp) for route in ("import", "recent run")
      for stamp in [*SOME, SETTINGS_SCHEMA_VERSION])])
def test_a_file_or_a_run_of_any_version(form, route, stamp, tmp_path, monkeypatch):
    for given, _values, want, _unset, label in both(stamp):
        form._settings_model.reset_to_defaults()
        given["ops_replay_old_settings"] = True
        path = write(tmp_path / "s.csv", given, stamp)
        if route == "drop":
            drop(form, path)
        elif route == "import":
            import_(form, path, monkeypatch)
        else:
            form.apply_settings_dict({SETTINGS_VERSION_KEY: stamp, **given})
        check(form, want, label)


ROUTES = ["by hand", "session", "draft", "recent run", "export"]


@pytest.mark.parametrize("route", ROUTES)
def test_what_the_user_set_survives(form, route, tmp_path):
    from spacr.qt.app import MainWindow, _restart_location

    for given, _values, want, _unset, label in both(SETTINGS_SCHEMA_VERSION, (0, 1, 2)):
        form._settings_model.reset_to_defaults()
        edits = {key: value for key, value in given.items() if key != "plate"}
        by_hand(form, edits)
        if route == "by hand":
            check(form, want, label)
            continue
        stored = run_settings(form)
        if route == "session":
            stored = form.workspace_state()
        elif route == "draft":
            stored = MainWindow._collect_screen(form, strict=True)
            assert _restart_location(form) == ("ops", stored)
        elif route == "recent run":
            stored = {SETTINGS_VERSION_KEY: SETTINGS_SCHEMA_VERSION, **started_run(stored)}
        stored = json.loads(json.dumps(stored, default=str))
        form._settings_model.reset_to_defaults()
        if route == "session":
            assert form.apply_workspace_state(stored)
        elif route == "export":
            drop(form, write(tmp_path / "e.csv", stored))
        else:
            form.apply_settings_dict(stored)
        check(form, want, label)


@pytest.mark.parametrize("stamp", [958, 984, 988, 1170, SETTINGS_SCHEMA_VERSION])
def test_an_edit_on_top_of_a_loaded_file_wins_and_is_kept(form, stamp, tmp_path):
    for given, values, _want, unset, label in both(stamp, (0, 1, 2)):
        form._settings_model.reset_to_defaults()
        bare = {key: given[key] for key in given if key not in values}
        drop(form, write(tmp_path / "s.csv", {**bare, "ops_replay_old_settings": True}, stamp))
        by_hand(form, values)
        want = {**unset, **values}
        check(form, want, label)
        state = json.loads(json.dumps(form.workspace_state(), default=str))
        form._settings_model.reset_to_defaults()
        assert form.apply_workspace_state(state)
        check(form, want, label)


@pytest.mark.parametrize("stamp", [984, 988, SETTINGS_SCHEMA_VERSION])
def test_a_job_edited_on_the_form_keeps_the_edit(form, stamp, tmp_path):
    from types import SimpleNamespace

    from spacr.qt.screens.batch import _JobEditor

    selector, name, row = next(c for c in cases(min(stamp, STAMPS[-1])) if c[1] == "rule_a_s2")
    given, _none = settings_of(selector, name, None)
    for whole in (False, True):
        job = batch.Job(module="ops", settings=write(tmp_path / f"{whole}.json", given, stamp))
        form._settings_model.reset_to_defaults()
        form.apply_settings_dict(batch._read_job_settings(job))
        controller = SimpleNamespace(
            queue=lambda: SimpleNamespace(find=lambda _id: job), is_locked=lambda _id: False,
            job_edited=lambda _id: None)
        editor = _JobEditor(controller, job.id, "ops")
        editor.show_on = lambda screen: None
        by_hand(form, {"ops_pixel_quality": 0.2, "ops_single_read_quality": 0.03})
        for key in (None,) if whole else ("ops_pixel_quality", "ops_single_read_quality"):
            assert editor.setting_committed(form, key)
        want = {**expected(row, {}, None), "ops_pixel_quality": 0.2, "ops_single_read_quality": 0.03}
        assert final(batch.resolve_job_settings(job), row["unset"]) == want


def test_a_draft_without_a_record_keeps_the_values_that_differ_from_the_default(form):
    by_hand(form, {"ops_decode_preset": "none", "ops_pixel_quality": 0.3})
    old_draft = json.loads(json.dumps(dict(form._settings_model.collect()), default=str))
    form._settings_model.reset_to_defaults()
    form.apply_settings_dict(old_draft)
    got = final(run_settings(form), ["ops_pixel_quality", "ops_decode_pixel_fallback"])
    assert got == {"ops_pixel_quality": 0.3, "ops_decode_pixel_fallback": False}


def test_the_rebuilt_screen_takes_over_the_record(qtbot):
    from PySide6.QtWidgets import QWidget

    from spacr.qt.screens.settings_model import SettingsWidgets

    holder = QWidget()
    qtbot.addWidget(holder)
    old, new = SettingsWidgets("ops", holder), SettingsWidgets("ops", holder)
    old.note_loaded_record(["default_equals_unset", "ops_tie"],
                           {"_meta_preset_version": 958})
    old._touched.add("ops_footprint")
    new._carry_record_from(old)
    assert new.with_explicit_record({"ops_decode_preset": "none"}) == {
        "ops_decode_preset": "none", "_meta_preset_version": 958,
        "_meta_explicit_keys": ["default_equals_unset", "ops_footprint", "ops_tie"]}


@pytest.mark.parametrize("stamp", [1177, SETTINGS_SCHEMA_VERSION])
def test_the_decoy_seed_of_an_old_file_and_an_edit_on_top_of_it(form, stamp, tmp_path):
    from tests.test_decoy_seed_1214 import seeds

    given = {"plate": "P1", "ops_prefix_decoy_seed": 7, "ops_replay_old_settings": True}
    old = (1, 7) if stamp < SETTINGS_SCHEMA_VERSION else (7, 7)
    drop(form, write(tmp_path / "s.csv", given, stamp))
    assert seeds(run_settings(form)) == old
    state = json.loads(json.dumps(form.workspace_state(), default=str))
    form._settings_model.reset_to_defaults()
    assert form.apply_workspace_state(state)
    assert seeds(run_settings(form)) == old
    by_hand(form, {"ops_decoy_seed": 9})
    assert seeds(run_settings(form)) == (9, 9)


def test_two_different_decoy_seeds_are_refused_on_the_form(form, tmp_path):
    path = write(tmp_path / "s.csv", {"ops_decoy_seed": 3, "ops_prefix_decoy_seed": 7})
    with pytest.raises(ValueError, match="ops_decoy_seed is 3 and ops_prefix_decoy_seed is 7"):
        drop(form, path)
