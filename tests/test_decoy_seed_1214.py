"""Item 1214: one setting, ops_decoy_seed, draws the decoys of both decodes.

A file from before settings version 1178 keeps the decoys it ran with: its
barcode decode always used seed 1 and did not read ops_prefix_decoy_seed.
"""
from __future__ import annotations

import json
import logging

import pandas as pd
import pytest

from spacr import batch, cli, ops_decode, ops_prefix
from spacr.ops_settings import OPS_DEFAULTS
from spacr.ops_sbs import decoy_library
from spacr.settings import SETTINGS_SCHEMA_VERSION, SETTINGS_VERSION_KEY, decoy_seed
from tests.test_ops_decode_rule_a_s2_873 import rule_a_run  # noqa: F401
from tests.test_preset_resolution_matrix_1214 import from_cli, started_run, write

OLD, NEW = "ops_prefix_decoy_seed", "ops_decoy_seed"
BEFORE = 1177
LIBRARY = ["ACGTACGTAC", "GGATCCTTAA", "TTGACCATGC", "CATGGTACCA"]


def seeds(settings):
    """``(barcode decode, spacer-prefix decode)`` seeds of a started run."""
    started = started_run(settings)
    return (decoy_seed(ops_decode.resolve_settings(started)), decoy_seed(started, prefix=True))


def barcode_decoys(settings):
    """The decoys the barcode decode draws for the settings."""
    resolved = ops_decode.resolve_settings(started_run(settings))
    return ops_decode._cached_rule(resolved, LIBRARY, read_threshold=50.0,
                                   single_read_quality=0.0, pixel_quality=0.1)[2]


def prefix_decoys(settings):
    """The decoys the spacer-prefix decode draws for the settings."""
    chosen = ops_prefix.prefix_settings({**started_run(settings), "ops_library": "library.csv"})
    library = ops_prefix.PrefixLibrary(
        positions=tuple(range(1, 11)), keys=LIBRARY, guides={key: [key] for key in LIBRARY},
        genes={key: [key] for key in LIBRARY}, callable_keys={}, collisions=pd.DataFrame())
    drawn = ops_prefix.prefix_decoy_library(library, 4, chosen[OLD])
    return sorted(set(drawn.keys) - set(LIBRARY))


def test_the_default_is_one_for_both_decodes():
    assert OPS_DEFAULTS[NEW] == 1 and OLD not in OPS_DEFAULTS
    assert seeds({"plate": "P1"}) == (1, 1)


@pytest.mark.parametrize("drawn", [barcode_decoys, prefix_decoys])
def test_the_decoys_change_with_the_seed(drawn):
    one, seven = drawn({"plate": "P1"}), drawn({"plate": "P1", NEW: 7})
    assert one and len(one) == len(seven)
    assert sorted(one) != sorted(seven)
    assert drawn({"plate": "P1", NEW: 7}) == seven
    assert drawn({"plate": "P1", OLD: 7}) == seven
    assert drawn({"plate": "P1", NEW: 1}) == one


def test_the_older_name_is_read_and_the_log_names_the_key_to_use(caplog, tmp_path):
    with caplog.at_level(logging.INFO, logger="spacr"):
        assert seeds({"plate": "P1", OLD: 7}) == (7, 7)
    assert f"{OLD}=7 is applied as {NEW}" in caplog.text
    assert seeds(from_cli(write(tmp_path / "s.csv", {"plate": "P1", OLD: 7}))) == (7, 7)
    assert seeds(from_cli(write(tmp_path / "t.csv", {"plate": "P1"}), f"{OLD}=7")) == (7, 7)


def test_two_names_with_different_values_are_refused_and_equal_ones_are_not(tmp_path):
    both = {"plate": "P1", NEW: 3, OLD: 7}
    with pytest.raises(ValueError, match=f"{NEW} is 3 and {OLD} is 7"):
        started_run(both)
    with pytest.raises(cli.SettingsError, match=f"{NEW} is 3 and {OLD} is 7"):
        from_cli(write(tmp_path / "s.csv", both))
    with pytest.raises(ValueError, match=f"{NEW} is 1 and {OLD} is 7"):
        started_run({"plate": "P1", NEW: 1, OLD: 7})
    assert seeds({"plate": "P1", NEW: 7, OLD: 7}) == (7, 7)
    assert seeds(from_cli(write(tmp_path / "t.csv", {"plate": "P1", NEW: 7, OLD: 7}))) == (7, 7)


def test_the_older_name_set_in_a_notebook_wins_over_the_filled_in_default():
    notebook = cli.resolve_settings(cli.resolve_module("ops"), None, ["plate=P1"])
    assert notebook[NEW] == 1
    notebook[OLD] = 7
    assert seeds(notebook) == (7, 7)
    notebook[NEW] = 3
    with pytest.raises(ValueError, match=f"{NEW} is 3 and {OLD} is 7"):
        seeds(notebook)


@pytest.mark.parametrize("route", ["dict", "file", "record", "job"])
@pytest.mark.parametrize("stamp", [931, 984, 985, BEFORE, SETTINGS_SCHEMA_VERSION])
def test_an_old_barcode_decode_keeps_seed_1_and_says_so(stamp, route, tmp_path, caplog):
    given = {"plate": "P1", OLD: 7}
    with caplog.at_level(logging.WARNING, logger="spacr"):
        if route == "dict":
            run = {**given, SETTINGS_VERSION_KEY: stamp, "ops_replay_old_settings": True}
        elif route == "job":
            path = write(tmp_path / "s.json", {**given, "ops_replay_old_settings": True}, stamp)
            run = batch.resolve_job_settings(batch.Job(module="ops", settings=path))
        else:
            run = from_cli(write(tmp_path / "s.csv", given, stamp))
        started = started_run(run)
    if route == "record":
        run = json.loads(json.dumps({SETTINGS_VERSION_KEY: SETTINGS_SCHEMA_VERSION, **started},
                                    default=str))
    old = stamp < SETTINGS_SCHEMA_VERSION
    assert seeds(run) == ((1, 7) if old else (7, 7))
    assert (f"{OLD} = 7 had no effect on the decoys of this run" in caplog.text) == old


def test_an_old_prefix_run_keeps_its_seed_without_a_warning(tmp_path, caplog):
    given = {"plate": "P1", OLD: 7, "ops_library_mode": "spacer_prefix"}
    with caplog.at_level(logging.WARNING, logger="spacr"):
        assert seeds(from_cli(write(tmp_path / "s.csv", given, BEFORE)))[1] == 7
    assert "had no effect" not in caplog.text


@pytest.mark.parametrize("key", [NEW, OLD])
def test_a_seed_set_on_top_of_an_old_file_is_used(key, tmp_path):
    for value in (7, 9):
        path = write(tmp_path / "s.json", {"plate": "P1", OLD: 7}, BEFORE)
        assert seeds(from_cli(path, f"{key}={value}")) == (value, value)
        notebook = from_cli(path)
        notebook[NEW] = value
        assert seeds(notebook) == (value, value)
        job = batch.Job(module="ops", settings=path, overrides={key: value})
        assert seeds(batch.resolve_job_settings(job)) == (value, value)
        job = batch.Job(module="ops", settings=path)
        batch._save_job_settings(job, {key: value})
        assert seeds(batch.resolve_job_settings(job)) == (value, value)


def test_the_main_decode_draws_its_decoys_with_the_seed_and_stores_it(rule_a_run, tmp_path,
                                                                      monkeypatch):
    """``run_ops`` with the decode phase: the decoys it matches and the report of the well."""
    import shutil

    from spacr import ops_engine, ops_sbs

    _plain, _result, _codes, _nuclei, _short, preset, _rows = rule_a_run
    draw, drawn = ops_sbs.decoy_library, []
    monkeypatch.setattr(ops_sbs, "decoy_library",
                        lambda *args, **kwargs: drawn.append(draw(*args, **kwargs)) or drawn[-1])
    library = rule_a_run[4]

    def decode(**given):
        root = tmp_path / str(len(list(tmp_path.iterdir())))
        shutil.copytree(preset["dst_root"], root)
        drawn.clear()
        result = ops_engine.run_ops({**preset, "dst_root": str(root), **given},
                                    phases=("decode",), library=library)
        assert drawn and all(one == drawn[0] for one in drawn)
        rules = json.loads((root / "A1" / "ops_report.json").read_text())["decode"]["decode_rules"]
        assert rules == json.loads(json.dumps(result["wells"]["A1"]["decode"]["decode_rules"]))
        return drawn[0], rules["decoy_seed"]

    default, seven = decode(), decode(**{NEW: 7})
    assert default == (draw(library, k=4, seed=1), 1) == (draw(library, k=4), 1)
    assert seven == (draw(library, k=4, seed=7), 7) and seven[0] != default[0]
    assert decode(**{NEW: 7}) == decode(**{OLD: 7}) == seven
    assert decode(**{OLD: 7, SETTINGS_VERSION_KEY: BEFORE,
                     "ops_replay_old_settings": True}) == default


def test_the_rule_of_the_tuner_and_the_replays_draws_the_same_decoys():
    for seed in (1, 7):
        resolved = ops_decode._replay_settings({"plate": "P1", NEW: seed})
        assert ops_decode.decode_rule(resolved)["decoy_seed"] == seed
        assert ops_decode._cached_rule(resolved, LIBRARY, read_threshold=50.0, single_read_quality=0.0,
                                       pixel_quality=0.1)[2] == decoy_library(LIBRARY, k=4, seed=seed)


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
