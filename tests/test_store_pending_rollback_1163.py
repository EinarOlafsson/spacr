"""Item 1163: a failed well write leaves no pending manifest behind.

A well write that fails rolls back its own manifest and parts, and a
register meets a manifest whose files are all gone as an aborted write:
it is moved to ``_pending/aborted/`` and the register goes on.
"""
from __future__ import annotations

import glob
import json
import logging
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

from spacr import ops_store, store


def _frame(n=20, seed=0, first=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "object_key": np.arange(first, first + n, dtype=np.int64),
        "f0": rng.normal(size=n).astype(np.float32)})


def _put(project, well, **kwargs):
    return store.write_table(project, "cell", _frame(**kwargs), plate="P1",
                             well=well, sort_by=("object_key",),
                             key_columns=("object_key",))


def _pending(project):
    return sorted(glob.glob(os.path.join(project, "_pending", "*.json")))


def _left(project, well=None):
    """Mark waiting manifests (of ``well``) as written by a process that is gone (item 1258)."""
    for path in _pending(project):
        with open(path) as handle:
            manifest = json.load(handle)
        if well in (None, manifest["well"]):
            manifest["writer"]["chain"] = [[os.getpid(), 1.0]]
            with open(path, "w") as handle:
                json.dump(manifest, handle)


def _aborted(project):
    return sorted(glob.glob(os.path.join(project, "_pending", "aborted",
                                         "*.json")))


def _files(project):
    return sorted(os.path.relpath(os.path.join(d, f), project)
                  for top in ("tables", "rows", "crops")
                  for d, _s, fs in os.walk(os.path.join(project, top))
                  for f in fs)


def _count(project):
    with store.open(project) as opened:
        return opened.count("cell")


def test_a_failed_write_leaves_no_manifest_or_part(tmp_path, monkeypatch):
    project = str(tmp_path)
    _put(project, "A1", seed=1)
    store.register(project)
    before = _files(project)

    def boom(*_a, **_k):
        raise RuntimeError("boom")
    # the Parquet part has landed when the key table fails
    monkeypatch.setattr(store, "_write_keys", boom)
    with pytest.raises(RuntimeError, match="boom"):
        _put(project, "B1", seed=2, first=100)
    monkeypatch.undo()
    assert not _pending(project)
    assert _files(project) == before
    _put(project, "B1", seed=2, first=100)
    store.register(project)
    assert _count(project) == 40


def test_a_part_that_fails_after_one_part_rolls_back_both(tmp_path,
                                                          monkeypatch):
    project = str(tmp_path)
    db = os.path.join(project, "ops.db")
    ops_store.write_table(db, "ops_reads", pd.DataFrame({
        "plate": ["P1"], "well": ["Z9"], "read": ["AAA"]}))
    before = _files(ops_store._store_project(db))
    real = ops_store._write_part
    calls = []

    def second_fails(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("boom")
        return real(*args, **kwargs)
    monkeypatch.setattr(ops_store, "_write_part", second_fails)
    frame = pd.DataFrame({"plate": ["P1", "P1"], "well": ["A1", "B1"],
                          "read": ["CCC", "GGG"]})
    with pytest.raises(RuntimeError, match="boom"):
        ops_store.write_table(db, "ops_reads", frame, if_exists="append")
    monkeypatch.undo()
    project = ops_store._store_project(db)
    assert not _pending(project)
    assert _files(project) == before
    assert ops_store.write_table(db, "ops_reads", frame,
                                 if_exists="append") == 3


def test_an_aborted_finished_writer_rolls_back_its_own_manifest(tmp_path):
    project = str(tmp_path)
    _put(project, "A1", seed=1)
    other = _pending(project)
    part = store.writer(project, "cell", plate="P1", well="B1",
                        sort_by=("object_key",), key_columns=("object_key",))
    part.append(_frame(seed=2, first=100))
    part.finish()
    assert len(_pending(project)) == 2
    part.abort()
    assert _pending(project) == other
    assert not any("B1" in p for p in _files(project))


def test_an_all_absent_manifest_is_set_aside_and_the_write_succeeds(
        tmp_path, caplog):
    project = str(tmp_path)
    _put(project, "A1", seed=1)
    store.register(project)
    manifest = _put(project, "B1", seed=2, first=100)
    stale = os.path.join(project, "_pending", f"{manifest['uuid']}.json")
    for entry in manifest["files"]:
        store._remove(os.path.join(project, entry["path"]))
    # a second aborted manifest of the same name collides in aborted/
    os.makedirs(os.path.join(project, "_pending", "aborted"))
    with open(os.path.join(project, "_pending", "aborted",
                           os.path.basename(stale)), "w") as handle:
        handle.write("{}")
    _put(project, "B1", seed=2, first=100)
    with caplog.at_level(logging.WARNING, logger="spacr.store"):
        store.register(project)
    assert "aborted write" in caplog.text
    assert not _pending(project)
    kept = _aborted(project)
    assert len(kept) == 2
    moved = [p for p in kept if p.endswith(f"{manifest['uuid']}-1.json")]
    assert moved and json.load(open(moved[0]))["uuid"] == manifest["uuid"]
    assert _count(project) == 40


@pytest.mark.parametrize("gone", [False, True])
def test_a_partly_missing_manifest_is_corruption_not_an_aborted_write(
        tmp_path, caplog, gone):
    project = str(tmp_path)
    _put(project, "A1", seed=1)
    store.register(project)
    manifest = _put(project, "B1", seed=2, first=100)
    assert len(manifest["files"]) > 1
    os.remove(os.path.join(project, manifest["files"][0]["path"]))
    if gone:
        _left(project)
    with caplog.at_level(logging.WARNING, logger="spacr.store"):
        if gone:
            store.register(project)
        else:
            with pytest.raises(store.StoreError, match="cell P1 B1"):
                store.register(project)
    # the existing 1133 path: an own part is rolled back with the existing
    # message and the caller told; another writer's is set aside (item 1258)
    assert f"{manifest['files'][0]['path']} is missing" in caplog.text
    assert "aborted write" not in caplog.text
    assert len(_aborted(project)) == int(gone)
    assert not _pending(project)
    assert _count(project) == 20


def test_other_wells_manifests_are_untouched(tmp_path, monkeypatch):
    project = str(tmp_path)
    _put(project, "A1", seed=1)
    _put(project, "C1", seed=3, first=200)
    others = {p: open(p).read() for p in _pending(project)}

    def boom(*_a, **_k):
        raise RuntimeError("boom")
    monkeypatch.setattr(store, "_write_keys", boom)
    with pytest.raises(RuntimeError, match="boom"):
        _put(project, "B1", seed=2, first=100)
    monkeypatch.undo()
    assert {p: open(p).read() for p in _pending(project)} == others
    for text in others.values():
        for entry in json.loads(text)["files"]:
            assert os.path.exists(os.path.join(project, entry["path"]))
    store.register(project)
    assert _count(project) == 40


def test_an_all_absent_manifest_whose_names_stay_free_is_set_aside(
        tmp_path, caplog):
    project = str(tmp_path)
    manifest = _put(project, "B1", seed=2, first=100)
    for entry in manifest["files"]:
        store._remove(os.path.join(project, entry["path"]))
    _put(project, "C1", seed=3, first=200)
    with caplog.at_level(logging.WARNING, logger="spacr.store"):
        store.register(project)
    assert "aborted write" in caplog.text
    assert [os.path.basename(p) for p in _aborted(project)] == [
        f"{manifest['uuid']}.json"]
    assert not _pending(project)
    assert _count(project) == 20
