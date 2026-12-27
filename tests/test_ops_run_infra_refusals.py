"""Refusals and fallbacks of the run-record helpers in spacr.ops_run_infra (synthetic data only)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from spacr import ops_run_infra as infra


def test_run_entry_refuses_a_record_without_runs():
    with pytest.raises(ValueError, match="the run record lists no run"):
        infra._run_entry({"runs": []}, ["decode"])


def test_run_entry_picks_the_latest_run_of_the_phases_else_the_latest_run():
    runs = [{"id": 1, "phases": ["decode"]}, {"id": 2, "phases": ["merge"]}]
    assert infra._run_entry({"runs": runs}, ["decode"])["id"] == 1
    assert infra._run_entry({"runs": runs}, ["align"])["id"] == 2


def test_row_changes_without_rows_before_counts_every_row_as_added():
    after = pd.DataFrame({"object_id": [1, 2, 3], "v": [1, 2, 3]})
    assert infra._row_changes(None, after, "ops_objects") == {"added": 3, "replaced": 0, "removed": 0}
    assert infra._row_changes(after.iloc[:0], after, "ops_objects")["added"] == 3
    assert infra._row_changes(after, None, "ops_objects") == {"added": 0, "replaced": 0, "removed": 0}


def test_ops_reads_are_keyed_by_read_and_cycle():
    frame = pd.DataFrame({"read_id": [1, 1], "cycle": [1, 2], "base": ["A", "C"], "x": [0, 0]})
    keyed = infra._keyed(frame, "ops_reads")
    assert list(keyed.index.names) == ["read_id", "cycle"]
    assert infra._keyed(frame, "no_such_table") is frame


@pytest.mark.parametrize("recorded, installed, expected", [
    (None, {"spacr": "1", "git": "abc"}, False),
    ({"spacr": None, "git": ""}, {"spacr": "1"}, False),
    ({"git": "abc+dirty"}, {"git": "abc"}, False),
    ({"git": "abc"}, {"git": "abd"}, False),
    ({"git": "abc"}, {"git": "abcdef"}, True),
    ({"spacr": "1.0"}, {"spacr": "2.0"}, False),
    ({"spacr": "1.0", "git": "abc"}, {"spacr": "1.0", "git": "abc"}, True),
])
def test_stamp_matches_compares_commit_and_version(recorded, installed, expected):
    assert infra._stamp_matches(recorded, installed) is expected


def test_journal_entry_is_none_when_the_runs_folder_cannot_be_listed(tmp_path, monkeypatch):
    from spacr import run_journal

    monkeypatch.setattr(run_journal, "runs_root", lambda: tmp_path / "missing")
    assert infra._journal_entry(str(tmp_path / "dest")) is None


def test_reconstruct_refuses_a_settings_file_that_is_not_an_object(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps([1, 2]), encoding="utf-8")
    with pytest.raises(ValueError, match="holds no settings object"):
        infra.reconstruct_run_entry(str(tmp_path), "A1", settings_path=str(path))


def test_reconstruct_takes_settings_and_stamp_from_the_journal_entry(tmp_path, monkeypatch):
    journal = {"folder": "J1", "settings": {"ops_library": "lib.csv"},
               "code_stamp": {"git": "abc123", "spacr": "9"}}
    monkeypatch.setattr(infra, "_journal_entry", lambda destination: journal)
    entry, provenance = infra.reconstruct_run_entry(str(tmp_path), "A1")
    said = dict(entry["settings"])
    # Item 1273: what the settings merged since then did in that run, kept as a record.
    assert set(said.pop("_meta_merged_ops")) <= {"phase_workers"}
    assert said == {"ops_library": "lib.csv"}
    assert entry["code_stamp"] == {"git": "abc123", "spacr": "9"}
    assert provenance["settings"] == "run journal J1"
    assert provenance["code_stamp"] == "run journal J1"
    assert provenance["reconstructed"] is True
