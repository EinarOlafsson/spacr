"""Item 1214: every way a run starts resolves the keys a preset fills as it should.

A settings file, a dict, a run record and a job of an older settings version
resolve to what that version's own code made of them; the expected values are
in ``data/preset_resolution/table.json``, written by running the old commits
(``tools/build_preset_resolution_table.py``). A value the user sets today wins
over the preset and over the defaults of the file's version on every route.
The GUI routes are in ``qt/test_preset_resolution_matrix_gui_1214.py``.
"""
from __future__ import annotations

import copy
import csv
import json
import logging
import pickle
from pathlib import Path

import pytest

from spacr import batch, cli, ops_decode, ops_engine, ops_tvn
from spacr.ops_settings import MERGED_OPS_SETTINGS, OPS_DEFAULTS
from spacr.settings import (DEFAULT_CHANGES, EXPLICIT_KEYS_KEY, LEGACY_EXPLICIT,
                            PRESET_VALUE_CHANGES, PRESET_VERSION_KEY,
                            SETTINGS_SCHEMA_VERSION, SETTINGS_VERSION_KEY)

TABLE = json.loads((Path(__file__).parent / "data/preset_resolution/table.json").read_text())
DECODE, PROFILE = "ops_decode_preset", "ops_profile_recipe"
#: What a key means in a version that did not have it yet (None in the table).
BEFORE_THE_KEY = {"ops_pixel_read_gate": False, "ops_min_top_share": 0.0,
                  "ops_tvn_engine": "legacy", "ops_well_statistics": "legacy",
                  "ops_profile_aggregation": "guide_then_gene", "ops_profile_impute": "median",
                  "ops_profile_nt_grouping": "pooled", "ops_profile_outlier_filter": "off",
                  "ops_profile_pca_sample": "per_well"}
#: The first version that knows each named recipe.
RECIPE_FROM = {"brieflow_aggregate": 1006, "legacy_median": 1156, "cell_tvn_nt": 1156}
#: Both sides of every band edge.
STAMPS = sorted({s for band in TABLE["bands"] for s in (band["stamps"][0], band["stamps"][-1])})


def band(stamp):
    """The table's column for a stamp."""
    return next(b["cases"] for b in TABLE["bands"] if stamp in b["stamps"])


def cases(stamp):
    """``(selector, name, row)`` of the presets the version has."""
    for case, row in band(stamp).items():
        selector, name = case.split("=")
        name = None if name == "None" else name
        if not isinstance(row, str) and stamp >= RECIPE_FROM.get(name, 0):
            yield selector, name, row


def expected(row, values, position):
    """What the old version resolved for the values at ``position`` of the table."""
    out = {}
    for key, old in row["unset"].items():
        out[key] = BEFORE_THE_KEY.get(key) if old is None else old
        if key in values:
            out[key] = row["set"].get(key, {}).get(str(position), values[key])
    return out


def settings_of(selector, name, position):
    """The mapping of a case: a plate, the preset and, from 0 on, one value per key."""
    values = {} if position is None else {
        key: TABLE["values"][key][position] for key in TABLE["keys"][selector]
        if position < len(TABLE["values"][key])}
    given = {"plate": "P1", **({} if name is None else {selector: name}), **values}
    return given, values


def final(settings, keys):
    """The resolved values of ``keys`` as the decode and the profile phase read them."""
    started = started_run(settings)
    done = {**ops_decode.resolve_settings(started)}
    profile = ops_tvn.resolve_profile_settings(started)[1]
    return {key: (profile if key in TABLE["keys"][PROFILE] else done)[key] for key in keys}


class _Started(Exception):
    """Carries the settings :func:`run_ops` starts with."""


def started_run(settings):
    """The settings ``run_ops`` works with, caught before it reads any file."""
    def stop(resolved):
        raise _Started(resolved)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ops_engine, "_resolve_replay_weights", stop)
        with pytest.raises(_Started) as caught:
            ops_engine.run_ops(settings)
    return caught.value.args[0]


def write(path, settings, stamp=SETTINGS_SCHEMA_VERSION):
    """A settings file as spaCR writes it."""
    rows = {SETTINGS_VERSION_KEY: stamp, **settings}
    if path.suffix == ".json":
        path.write_text(json.dumps(rows))
        return str(path)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows([["Key", "Value"], *rows.items()])
    return str(path)


def from_cli(path, *overrides):
    """``spacr-run ops --settings <path> --set ...`` up to the run."""
    return cli.resolve_settings(cli.resolve_module("ops"), path,
                                ["ops_replay_old_settings=true", *overrides])


def test_the_table_has_every_key_a_preset_fills_and_the_bands_are_whole():
    today = {key for preset in (*ops_decode.DECODE_PRESETS.values(), ops_decode.NO_RULES,
                                *ops_tvn.PROFILE_PRESETS.values()) for key in preset}
    assert today <= set(TABLE["keys"][DECODE]) | set(TABLE["keys"][PROFILE])
    for changes in (*DEFAULT_CHANGES.items(), *PRESET_VALUE_CHANGES.items()):
        assert changes[0] <= SETTINGS_SCHEMA_VERSION
    for b in TABLE["bands"]:
        assert len(b["stamps"]) == len(b["commits"])


@pytest.mark.parametrize("route", ["file", "dict", "record"])
@pytest.mark.parametrize("stamp", STAMPS)
def test_an_old_run_resolves_as_its_own_version_did(stamp, route, tmp_path):
    for selector, name, row in cases(stamp):
        for position in (None, 0, 1, 2):
            given, values = settings_of(selector, name, position)
            if route == "dict":
                run = {**given, SETTINGS_VERSION_KEY: stamp, "ops_replay_old_settings": True}
            else:
                run = from_cli(write(tmp_path / "s.csv", given, stamp))
            if route == "record":
                stored = {SETTINGS_VERSION_KEY: SETTINGS_SCHEMA_VERSION, **started_run(run)}
                run = json.loads(json.dumps(stored, default=str))
            assert final(run, row["unset"]) == expected(row, values, position), (
                selector, name, position)


@pytest.mark.parametrize("carries_a_record", [False, True])
@pytest.mark.parametrize("stamp", [*STAMPS, SETTINGS_SCHEMA_VERSION])
def test_set_wins_over_the_file_and_the_preset(stamp, carries_a_record, tmp_path):
    for selector, name, row in cases(min(stamp, STAMPS[-1])):
        for position in (0, 1, 2):
            _given, values = settings_of(selector, name, position)
            stored, _none = settings_of(selector, name, None)
            if carries_a_record:
                stored[EXPLICIT_KEYS_KEY] = (LEGACY_EXPLICIT if stamp < 985 else sorted(stored))
            run = from_cli(write(tmp_path / "s.json", stored, stamp),
                           *(f"{key}={value}" for key, value in values.items()))
            assert final(run, row["unset"]) == {**expected(row, {}, None), **values}


def current(selector, name):
    """The current version's row of a case."""
    return next(row for s, n, row in cases(STAMPS[-1]) if (s, n) == (selector, name))


CURRENT = [(selector, name) for selector, name, _row in cases(STAMPS[-1])]


@pytest.mark.parametrize("selector, name", CURRENT)
def test_a_current_dict_a_file_and_a_notebook_edit_agree(selector, name, tmp_path):
    row = current(selector, name)
    for position in (None, 0, 1, 2):
        given, values = settings_of(selector, name, position)
        want = expected(row, values, position)
        assert final(given, row["unset"]) == want
        assert final(from_cli(write(tmp_path / "s.csv", given)), row["unset"]) == want
        notebook = cli.resolve_settings(cli.resolve_module("ops"), None, ["plate=P1"])
        if name is not None:
            notebook[selector] = name
        for key, value in values.items():
            notebook[key] = value
        assert final(notebook, row["unset"]) == want
        assert final(copy.deepcopy(notebook), row["unset"]) == want
        assert final(pickle.loads(pickle.dumps(notebook)), row["unset"]) == want
        assert final(json.loads(json.dumps(notebook)), row["unset"]) == want
        updated = cli.resolve_settings(cli.resolve_module("ops"), None)
        updated.update(given)
        assert final(updated, row["unset"]) == want


def test_a_notebook_update_with_a_whole_saved_copy_does_not_make_every_value_the_users():
    module = cli.resolve_module("ops")
    saved = dict(cli.resolve_settings(module, None, ["ops_pixel_quality=0.3"]))
    for record in (True, False):
        copy_of = dict(saved)
        if not record:
            copy_of.pop(EXPLICIT_KEYS_KEY)
        notebook = cli.resolve_settings(module, None)
        notebook |= copy_of
        notebook[DECODE] = "none"
        got = final(notebook, ["ops_pixel_quality", "ops_decode_pixel_fallback"])
        assert got == {"ops_pixel_quality": 0.3, "ops_decode_pixel_fallback": False}


def test_settings_without_any_key_take_the_preset_too():
    run = cli.resolve_settings(cli.resolve_module("ops"), None)
    for settings in (run, {}):
        row = current(PROFILE, None)
        assert final(settings, row["unset"]) == row["unset"]


@pytest.mark.parametrize("stamp", [958, 984, 985, 988, 1168, 1170, SETTINGS_SCHEMA_VERSION])
def test_a_queued_job_resolves_as_the_file_and_keeps_an_edit(stamp, tmp_path):
    for selector, name, row in cases(min(stamp, STAMPS[-1])):
        given, _none = settings_of(selector, name, None)
        for position in (0, 1, 2):
            _all, values = settings_of(selector, name, position)
            path = write(tmp_path / "job.json", given, stamp)
            overridden = batch.Job(module="ops", settings=path, overrides=dict(values))
            want = {**expected(row, {}, None), **values}
            assert final(batch.resolve_job_settings(overridden), row["unset"]) == want
            job = batch.Job(module="ops", settings=path)
            assert final(batch.resolve_job_settings(job), row["unset"]) == expected(row, {}, None)
            batch._save_job_settings(job, values)
            assert final(batch.resolve_job_settings(job), row["unset"]) == want


def test_a_tuned_threshold_is_kept_under_an_old_record():
    from spacr.settings import _add_explicit_keys

    for record in (LEGACY_EXPLICIT, ["plate"]):
        run = {"plate": "P1", DECODE: "rule_a_s2", EXPLICIT_KEYS_KEY: record,
               "ops_single_read_quality": OPS_DEFAULTS["ops_single_read_quality"],
               "ops_pixel_quality": 0.2, PRESET_VERSION_KEY: 984}
        _add_explicit_keys(run, ["ops_pixel_quality"])
        assert final(run, ["ops_pixel_quality"]) == {"ops_pixel_quality": 0.2}


def test_the_log_names_a_value_the_user_set_that_the_preset_gives_differently(caplog):
    run = {"plate": "P1", DECODE: "rule_a_s2", "ops_pixel_quality": 0.3,
           "ops_single_read_quality": 0.06}
    with caplog.at_level(logging.WARNING, logger="spacr"):
        ops_engine._warn_preset_conflicts(started_run(run))
    found = [r.getMessage() for r in caplog.records if "wins over a preset" in r.getMessage()]
    assert found == ["ops_pixel_quality is 0.3 because you set it. ops_decode_preset 'rule_a_s2' "
                     "gives 0.1, which is not used: a value you set wins over a preset."]


def test_a_default_run_logs_no_conflict_and_carries_no_version(caplog):
    with caplog.at_level(logging.WARNING, logger="spacr"):
        started = started_run({"plate": "P1"})
        ops_engine._warn_preset_conflicts(started)
    assert "wins over a preset" not in caplog.text
    assert PRESET_VERSION_KEY not in started


PLATE = json.loads((Path(__file__).parent / "data/preset_resolution/plate_record.json").read_text())


@pytest.mark.parametrize("route", ["file", "dict", "job"])
@pytest.mark.parametrize("stamp", [1177, SETTINGS_SCHEMA_VERSION])
@pytest.mark.parametrize("shape", ["whole", "given"])
def test_the_file_of_a_production_plate_resolves_as_before(shape, stamp, route, tmp_path):
    """A plate file with its record of set keys resolves every key as nightly 738831f19a did.

    ``plate_record.json`` holds the settings of a Funk plate A run and what
    that commit (settings version 1177) made of them: the whole form and the
    set keys alone. A file of the version of today is compared on the keys a
    preset fills, so a later default does not break the test.
    """
    settings, record = PLATE["settings"], PLATE["settings"][EXPLICIT_KEYS_KEY]
    given = settings if shape == "whole" else {
        **{key: settings[key] for key in record}, EXPLICIT_KEYS_KEY: record}
    if route == "dict":
        run = {**given, SETTINGS_VERSION_KEY: stamp, "ops_replay_old_settings": True}
    elif route == "job":
        path = write(tmp_path / "plate.json", given, stamp)
        run = batch.resolve_job_settings(batch.Job(module="ops", settings=path))
        run["ops_replay_old_settings"] = True
    else:
        run = from_cli(write(tmp_path / "plate.json", given, stamp))
    started = started_run(run)
    got = {"decode": ops_decode.resolve_settings(started),
           "profile": ops_tvn.resolve_profile_settings(started)[1]}
    for part, selector in (("decode", DECODE), ("profile", PROFILE)):
        want = {**settings, **PLATE["resolved"][shape][part]}
        if stamp != 1177:
            want = {key: want[key] for key in TABLE["keys"][selector]}
        want["ops_decoy_seed"] = want.pop("ops_prefix_decoy_seed", 1)
        assert set(record) <= set(got[part][EXPLICIT_KEYS_KEY])
        # Item 1273 merged settings; what the engine reads of them for this plate is
        # compared in tests/test_ops_one_setting_1273.py.
        for skipped in ("ops_replay_old_settings", SETTINGS_VERSION_KEY, EXPLICIT_KEYS_KEY,
                        *MERGED_OPS_SETTINGS, "ops_crop_size", "ops_penetrance",
                        "ops_sbs_store_pixels", "ops_phases", "ops_ph_register_files"):
            want.pop(skipped, None)
        have = json.loads(json.dumps({key: got[part].get(key) for key in want}, default=str))
        assert have == want


def test_a_file_without_a_stamp_but_with_a_record_takes_the_presets_of_today(tmp_path):
    path = write(tmp_path / "s.json", {"plate": "P1", DECODE: "rule_a_s2",
                                         EXPLICIT_KEYS_KEY: ["plate", DECODE]})
    rows = json.loads(Path(path).read_text())
    rows.pop(SETTINGS_VERSION_KEY)
    Path(path).write_text(json.dumps(rows))
    assert final(from_cli(path), ["ops_footprint"]) == {"ops_footprint": 3.0}
