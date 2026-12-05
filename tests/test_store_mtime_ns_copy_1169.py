"""Item 1169: a nanosecond-only mtime difference is verified by digest.

A store copied with ``cp -a`` or ``rsync -t`` onto a filesystem that keeps
microseconds but not nanoseconds changes every file's ``mtime_ns`` by less
than a microsecond. That is not a change outside spaCR: the digest decides.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

import duckdb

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
    return store.register(project)


def _parts(project):
    conn = duckdb.connect(os.path.join(project, store.CATALOG),
                          read_only=True)
    try:
        return dict(conn.execute(
            "SELECT path, mtime_ns FROM spacr_files WHERE kind = 'parquet'"
        ).fetchall())
    finally:
        conn.close()


def _truncate_to_us(project):
    """What a microsecond-precision copy does to every registered part."""
    for rel in _parts(project):
        full = os.path.join(project, rel)
        stat = os.stat(full)
        ns = stat.st_mtime_ns // 1000 * 1000
        if ns == stat.st_mtime_ns:
            ns += 1
        os.utime(full, ns=(stat.st_atime_ns, ns))


def test_a_ns_truncating_copy_is_not_an_outside_change(tmp_path):
    project = str(tmp_path)
    _put(project, "A1", seed=1)
    before = _parts(project)
    _truncate_to_us(project)
    assert {k: os.stat(os.path.join(project, k)).st_mtime_ns
            for k in before} != before
    _put(project, "A2", seed=2, first=100)
    with store.open(project) as opened:
        assert opened.count("cell") == 40
    after = _parts(project)
    for rel, was in before.items():
        assert after[rel] != was
        assert after[rel] == os.stat(os.path.join(project, rel)).st_mtime_ns


def test_a_ns_truncating_copy_reads_and_refreshes(tmp_path):
    project = str(tmp_path)
    _put(project, "A1", seed=1)
    _truncate_to_us(project)
    with store.open(project) as opened:
        assert opened.count("cell") == 20
    for rel, mtime in _parts(project).items():
        assert mtime == os.stat(os.path.join(project, rel)).st_mtime_ns


def _first_part(project):
    return os.path.join(project, sorted(_parts(project))[0])


def test_a_real_change_of_the_same_size_still_raises(tmp_path):
    project = str(tmp_path)
    _put(project, "A1", seed=1)
    path = _first_part(project)
    size = os.path.getsize(path)
    with open(path, "r+b") as handle:
        handle.seek(size // 2)
        byte = handle.read(1)
        handle.seek(size // 2)
        handle.write(bytes([byte[0] ^ 0xFF]))
    assert os.path.getsize(path) == size
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5))
    with pytest.raises(store.StoreError, match="files changed outside spaCR"):
        with store.open(project) as opened:
            opened.count("cell")


def test_a_size_change_still_raises(tmp_path):
    project = str(tmp_path)
    _put(project, "A1", seed=1)
    path = _first_part(project)
    with open(path, "ab") as handle:
        handle.write(b"x")
    with pytest.raises(store.StoreError, match="files changed outside spaCR"):
        with store.open(project) as opened:
            opened.count("cell")


def test_an_equal_mtime_hashes_nothing(tmp_path, monkeypatch):
    project = str(tmp_path)
    _put(project, "A1", seed=1)
    calls = []
    real = store._sha256
    monkeypatch.setattr(store, "_sha256",
                        lambda p: calls.append(p) or real(p))
    with store.open(project) as opened:
        assert opened.count("cell") == 20
    store.open(project).verify()
    assert calls == []


def test_a_differing_mtime_hashes_only_that_file(tmp_path, monkeypatch):
    project = str(tmp_path)
    _put(project, "A1", seed=1)
    _put(project, "A2", seed=2, first=100)
    paths = [os.path.join(project, r) for r in sorted(_parts(project))]
    stat = os.stat(paths[0])
    os.utime(paths[0], ns=(stat.st_atime_ns, stat.st_mtime_ns + 7))
    calls = []
    real = store._sha256
    monkeypatch.setattr(store, "_sha256",
                        lambda p: calls.append(p) or real(p))
    with store.open(project) as opened:
        assert opened.count("cell") == 40
    assert calls == [paths[0]]


def _forget_digests(project):
    conn = duckdb.connect(os.path.join(project, store.CATALOG))
    try:
        conn.execute("UPDATE spacr_files SET sha256 = NULL")
    finally:
        conn.close()


def test_without_a_recorded_digest_only_a_sub_microsecond_drift_passes(tmp_path):
    project = str(tmp_path)
    _put(project, "A1", seed=1)
    _forget_digests(project)
    path = _first_part(project)
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 500))
    with store.open(project) as opened:
        assert opened.count("cell") == 20
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5000))
    with pytest.raises(store.StoreError, match="files changed outside spaCR"):
        with store.open(project) as opened:
            opened.count("cell")
