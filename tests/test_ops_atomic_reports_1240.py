"""Item 1240: an interrupted OPS report write leaves the old file whole.

The per-phase run records (``ops_aggregate_<plate>.json``,
``ops_ph_cell_cycle_<plate>.json``, ``decode_qc_<plate>.json`` and the
flat-field and compare records) were written with a plain ``open("w")``, so
a crash during the write left a torn file, which the next merge then read as
empty. They now go through the one atomic JSON writer
(:func:`spacr.checkpoint._atomic_json`) with the folder synced, as do the well
and plate report writers.
"""
from __future__ import annotations

import json
import os
import stat

import pytest

from spacr import checkpoint, ops_engine


class _Crash(BaseException):
    """A crash in the middle of a write."""


def _torn_dump(obj, stream, **kwargs):
    """Write half of the document, then crash."""
    text = json.dumps(obj, **kwargs)
    stream.write(text[: len(text) // 2])
    stream.flush()
    raise _Crash()


WRITERS = {
    "phase": lambda path, record: ops_engine._write_phase_json(path, record),
    "plate": lambda path, record: ops_engine._write_plate_report(path, record),
    "well": lambda path, record: ops_engine._write_well_report(
        path, record, merge=True),
}


@pytest.mark.parametrize("kind", sorted(WRITERS))
def test_an_interrupted_write_leaves_the_old_file_intact(tmp_path, monkeypatch, kind):
    path = str(tmp_path / "run" / "ops_report.json")
    old = {"wells": {"A1": {"cells": 10}}, "read_stage": {}, "note": "old"}
    WRITERS[kind](path, old)
    before = open(path, "rb").read()
    monkeypatch.setattr(checkpoint.json, "dump", _torn_dump)
    with pytest.raises(_Crash):
        WRITERS[kind](path, {"wells": {"B1": {"cells": 99}}, "read_stage": {},
                             "note": "new " * 5000})
    assert open(path, "rb").read() == before
    left = [n for n in os.listdir(os.path.dirname(path)) if n.endswith(".tmp")]
    assert left == []


@pytest.mark.parametrize("kind", sorted(WRITERS))
def test_the_folder_is_synced_after_the_rename(tmp_path, monkeypatch, kind):
    synced = []
    real = os.fsync

    def record(descriptor):
        synced.append(stat.S_ISDIR(os.fstat(descriptor).st_mode))
        return real(descriptor)

    monkeypatch.setattr(checkpoint.os, "fsync", record)
    WRITERS[kind](str(tmp_path / "ops_x.json"), {"wells": {}, "read_stage": {}})
    assert True in synced and False in synced


def test_a_phase_record_keeps_the_bytes_of_the_plain_writer(tmp_path):
    record = {"b": 1, "a": [1.5, float("nan")], "path": tmp_path, "name": "Ä"}
    path = str(tmp_path / "ops_aggregate_P1.json")
    ops_engine._write_phase_json(path, record)
    expected = json.dumps(record, indent=1, default=str)
    assert open(path, encoding="utf-8").read() == expected
