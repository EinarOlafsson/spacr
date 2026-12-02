"""Item 1133: a failed or crashed register leaves nothing to remove by hand."""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

from spacr import store


def _frame(n=20, seed=0, first=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "object_key": np.arange(first, first + n, dtype=np.int64),
        "f0": rng.normal(size=n).astype(np.float32)})


def _put(project, well, **kwargs):
    store.write_table(project, "cell", _frame(**kwargs), plate="P1",
                      well=well, sort_by=("object_key",),
                      key_columns=("object_key",))


def _pending(project):
    return glob.glob(os.path.join(project, "_pending", "*.json"))


def _parts(project):
    return sorted(os.path.relpath(os.path.join(d, f), project)
                  for d, _s, fs in os.walk(os.path.join(project, "tables"))
                  for f in fs)


def _count(project):
    with store.open(project) as s:
        return s.count("cell")


def test_a_failed_register_rolls_back_and_a_second_one_succeeds(
        tmp_path, monkeypatch):
    project = str(tmp_path)
    _put(project, "A1", seed=1)
    store.register(project)
    before = _parts(project)
    _put(project, "B1", seed=2, first=100)
    assert len(_parts(project)) > len(before)

    def boom(*_a, **_k):
        raise RuntimeError("boom")
    monkeypatch.setattr(store, "_rebuild_views", boom)
    with pytest.raises(RuntimeError, match="boom"):
        store.register(project)
    monkeypatch.undo()
    assert not _pending(project)
    assert _parts(project) == before
    assert _count(project) == 20
    _put(project, "B1", seed=2, first=100)
    store.register(project)
    assert _count(project) == 40


def test_manifest_stats_equal_the_disk(tmp_path):
    project = str(tmp_path)
    _put(project, "A1")
    for path in _pending(project):
        for entry in json.load(open(path))["files"]:
            stat = os.stat(os.path.join(project, entry["path"]))
            assert entry["bytes"] == stat.st_size
            assert entry["mtime_ns"] == stat.st_mtime_ns


def test_a_crashed_writer_is_finished_or_rolled_back_by_the_next_write(
        tmp_path):
    project = str(tmp_path)
    _put(project, "A1", seed=1)
    store.register(project)
    _put(project, "B1", seed=2, first=100)
    # the crashed writer: a complete pending manifest is finished by the next
    # register; one whose part is gone is rolled back
    _put(project, "C1", seed=3, first=200)
    gone = None
    for path in _pending(project):
        manifest = json.load(open(path))
        if manifest["well"] == "C1":
            gone = manifest["files"][0]["path"]
    os.remove(os.path.join(project, gone))
    _put(project, "D1", seed=4, first=300)
    store.register(project)
    assert not _pending(project)
    assert _count(project) == 60
    assert not any("C1" in p for p in _parts(project))


def test_a_part_rewritten_after_its_entry_is_rolled_back(tmp_path):
    project = str(tmp_path)
    _put(project, "A1", seed=1)
    path = _pending(project)[0]
    entry = json.load(open(path))["files"][0]["path"]
    full = os.path.join(project, entry)
    with open(full, "ab") as handle:
        handle.write(b"x")
    _put(project, "B1", seed=2, first=100)
    store.register(project)
    assert not _pending(project)
    assert not os.path.exists(full)
    assert _count(project) == 20
