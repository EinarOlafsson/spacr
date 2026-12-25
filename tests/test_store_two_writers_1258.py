"""Item 1258: two processes that write one project keep every row of both.

Real processes throughout. The limits are shortened constants; a wait of
the old length is never sat out.
"""
from __future__ import annotations

import glob
import json
import logging
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

import duckdb  # noqa: E402

from spacr import ops_store, store  # noqa: E402

SHORT = 0.5


def _ctx():
    return multiprocessing.get_context("spawn")


def _frame(well="A1", n=20, first=0, kind=np.int32, **extra):
    return pd.DataFrame({
        "object_key": np.arange(first, first + n, dtype=np.int64),
        "well_name": [well] * n,
        "f0": np.arange(n).astype(kind),
        **extra})


def _put(project, well, table="cell", **kwargs):
    return store.write_table(project, table, _frame(well, **kwargs),
                             plate="P1", well=well, sort_by=("object_key",),
                             key_columns=("object_key", "well_name"))


def _pending(project):
    return sorted(glob.glob(os.path.join(project, "_pending", "*.json")))


def _rows(project, table="cell"):
    with store.open(project) as opened:
        found = opened.sql(f"SELECT well, count(*) AS n FROM {table} "
                           f"GROUP BY well ORDER BY well")
    return dict(zip(found["well"], found["n"].astype(int)))


def _short_waits():
    """The old limits of 120 s and 600 s, short; also the old default argument."""
    store._LOCK_WAIT = SHORT
    store._CONNECT_WAIT = SHORT
    given = store._register_lock.__wrapped__.__defaults__
    if given == (120.0,):
        store._register_lock.__wrapped__.__defaults__ = (SHORT,)


@pytest.fixture
def short_waits():
    kept = (store._LOCK_WAIT, store._CONNECT_WAIT,
            store._register_lock.__wrapped__.__defaults__)
    _short_waits()
    yield
    store._LOCK_WAIT, store._CONNECT_WAIT = kept[:2]
    store._register_lock.__wrapped__.__defaults__ = kept[2]


def _start(target, *args):
    proc = _ctx().Process(target=target, args=args)
    proc.start()
    return proc


def _hold_lock(project, ready, seconds, die=False):
    """Hold the register lock, as a register that widens a large plate does."""
    lock = store._register_lock(project)
    lock.__enter__()
    ready.set()
    if die:
        os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(seconds)
    lock.__exit__(None, None, None)


def test_register_waits_as_long_as_the_holder_lives(tmp_path, short_waits):
    project = str(tmp_path)
    _put(project, "A1")
    ready = _ctx().Event()
    holder = _start(_hold_lock, project, ready, 6 * SHORT)
    try:
        assert ready.wait(60)
        store.register(project)
    finally:
        holder.join(60)
    assert holder.exitcode == 0
    assert _rows(project) == {"A1": 20}


def test_the_lock_of_a_killed_process_is_taken_over_at_once(tmp_path, short_waits):
    project = str(tmp_path)
    _put(project, "A1")
    ready = _ctx().Event()
    holder = _start(_hold_lock, project, ready, 0, True)
    assert ready.wait(60)
    holder.join(60)
    assert os.path.exists(os.path.join(project, store._LOCK))
    began = time.monotonic()
    store.register(project)
    assert time.monotonic() - began < 20
    assert not os.path.exists(os.path.join(project, store._LOCK))
    assert _rows(project) == {"A1": 20}


def _record(project, **changes):
    """A lock file left in ``project``, with ``changes`` to a holder record of this process."""
    path = os.path.join(project, store._LOCK)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"pid": os.getpid(), "started": store._started(os.getpid()),
                   "host": store._this_host(), "token": "t", **changes}, handle)
    return path


def test_a_process_id_used_again_does_not_keep_the_lock(tmp_path, short_waits):
    project = str(tmp_path)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        _record(project, pid=other.pid, started=time.time() - 86400)
        with store._register_lock(project, wait=2):
            pass
        _record(project, pid=other.pid, started=store._started(other.pid))
        with pytest.raises(store.StoreError, match="registering"):
            with store._register_lock(project, wait=1):
                pass
    finally:
        other.kill()
        other.wait()


def test_a_holder_on_another_computer_is_judged_by_its_touches(tmp_path, monkeypatch):
    project = str(tmp_path)
    monkeypatch.setattr(store, "_LOCK_STALE", 1.5)
    path = _record(project, pid=999999999, host="elsewhere")
    stop = threading.Event()

    def touch():
        while not stop.wait(0.2):
            os.utime(path)

    toucher = threading.Thread(target=touch)
    toucher.start()
    try:
        with pytest.raises(store.StoreError, match="registering"):
            with store._register_lock(project, wait=4):
                pass
    finally:
        stop.set()
        toucher.join()
    began = time.monotonic()
    with store._register_lock(project, wait=10):
        assert time.monotonic() - began >= 1.5


def test_a_held_lock_is_touched_and_only_its_holder_removes_it(tmp_path, monkeypatch):
    project = str(tmp_path)
    monkeypatch.setattr(store, "_LOCK_BEAT", 0.1)
    path = os.path.join(project, store._LOCK)
    with store._register_lock(project):
        os.utime(path, (1, 1))
        deadline = time.monotonic() + 10
        while os.path.getmtime(path) == 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert os.path.getmtime(path) > 1
        _record(project, token="another")
    assert "another" in open(path).read()


def test_one_thread_does_not_wait_for_itself(tmp_path):
    with store._register_lock(str(tmp_path)):
        began = time.monotonic()
        with pytest.raises(store.StoreError):
            with store._register_lock(str(tmp_path)):
                pass
        assert time.monotonic() - began < 5


def _hold_catalog_as_register(project, ready, seconds):
    """A long register: the lock and the catalog held together."""
    with store._register_lock(project):
        conn = store._connect(os.path.join(project, store.CATALOG))
        ready.set()
        time.sleep(seconds)
        conn.close()


def test_a_reader_waits_out_a_long_register(tmp_path, short_waits):
    project = str(tmp_path)
    _put(project, "A1")
    store.register(project)
    ready = _ctx().Event()
    holder = _start(_hold_catalog_as_register, project, ready, 6 * SHORT)
    try:
        assert ready.wait(60)
        assert _rows(project) == {"A1": 20}
    finally:
        holder.join(60)
    assert holder.exitcode == 0


def _wide_project(project):
    """Two registered wells of integers, and a waiting third that needs floats."""
    for number, well in enumerate(("A1", "B1")):
        _put(project, well, first=100 * number)
        store.register(project)
    return _put(project, "C1", first=300, kind=np.float64, n=7)


def _parts_schema(project):
    import pyarrow.parquet as pq

    return {os.path.relpath(p, project): str(pq.read_schema(p).remove_metadata())
            for p in sorted(glob.glob(os.path.join(project, "tables", "**", "*.parquet"),
                                      recursive=True))}


def test_a_long_widening_leaves_the_lock_free_and_the_same_store(tmp_path, monkeypatch):
    outside, inside = str(tmp_path / "outside"), str(tmp_path / "inside")
    free = []
    real = store._conformed_part

    def watched(path, *args, **kwargs):
        if store._WIDEN_AHEAD in path:
            free.append(not os.path.exists(os.path.join(outside, store._LOCK)))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(store, "_conformed_part", watched)
    _wide_project(inside)
    store.register(inside)
    assert not free
    monkeypatch.setattr(store, "_WIDEN_LOCKED_BYTES", 0)
    _wide_project(outside)
    store.register(outside)
    assert free and all(free)
    assert _parts_schema(outside) == _parts_schema(inside)
    with store.open(outside) as a, store.open(inside) as b:
        order = "SELECT * FROM cell ORDER BY object_key"
        pd.testing.assert_frame_equal(a.sql(order), b.sql(order))
        assert a.verify(full=True) == b.verify(full=True)
    assert not [p for p in _files(outside) if ".tmp-" in p]


def _files(project):
    return sorted(os.path.relpath(os.path.join(d, f), project)
                  for d, _s, fs in os.walk(project) for f in fs)


def test_a_well_registered_during_a_widening_is_widened_too(tmp_path, monkeypatch):
    project = str(tmp_path)
    monkeypatch.setattr(store, "_WIDEN_LOCKED_BYTES", 0)
    _wide_project(project)
    real = store._widen_beside
    others = []

    def then_another(root, parts, ahead):
        real(root, parts, ahead)
        if len(others) < 2:
            others.append(len(others))
            proc = _start(_write_and_register, project, f"D{len(others)}", np.int32)
            proc.join(60)
            assert proc.exitcode == 0

    monkeypatch.setattr(store, "_widen_beside", then_another)
    store.register(project)
    assert _rows(project) == {"A1": 20, "B1": 20, "C1": 7, "D1": 20, "D2": 20}
    with store.open(project) as opened:
        opened.verify(full=True)
        assert opened.sql("SELECT sum(f0) AS s FROM cell")["s"].iloc[0] == 4 * 190 + 21


def _write_and_register(project, well, kind=np.int32, wells=1):
    for number in range(wells):
        name = well if wells == 1 else f"{well}{number}"
        _put(project, name, kind=kind)
        store.register(project)


def _write_wait_register(project, well, kind, written, go, wells=1):
    """Write a part, say so, and register it once told to."""
    _put(project, well, kind=kind)
    written.set()
    go.wait(60)
    store.register(project)


@pytest.mark.parametrize("registered", [True, False])
def test_a_failed_commit_removes_only_its_own_part(tmp_path, monkeypatch, registered):
    project = str(tmp_path)
    if registered:
        _put(project, "Z1", first=900)
        store.register(project)
    ctx = _ctx()
    written, go = ctx.Event(), ctx.Event()
    other = _start(_write_wait_register, project, "A1", np.int32, written, go)
    try:
        assert written.wait(60)
        theirs = _pending(project)
        # this process owns what its child wrote; a stranger does not
        monkeypatch.setattr(store, "_started", _stranger, raising=False)
        mine = _put(project, "B1", first=100)

        def boom(*_a, **_k):
            raise RuntimeError("boom")

        monkeypatch.setattr(store, "_rebuild_views", boom)
        with pytest.raises(RuntimeError, match="boom"):
            store.register(project)
        monkeypatch.undo()
        assert _pending(project) == theirs
        assert not os.path.exists(os.path.join(project, mine["files"][0]["path"]))
    finally:
        go.set()
        other.join(60)
    assert other.exitcode == 0
    assert _rows(project) == {"A1": 20, **({"Z1": 20} if registered else {})}


_BEGAN = getattr(store, "_started", None)


def _stranger(pid):
    """Start times as an unrelated process would record them for itself."""
    began = _BEGAN(pid)
    return began + 1e6 if pid == os.getpid() else began


def _fail_or_register(project, well, start, broken, results):
    """Ten rounds of write and register; ``broken`` fails every other commit."""
    if broken:
        real = store._rebuild_views
        calls = []

        def sometimes(*args, **kwargs):
            calls.append(1)
            if len(calls) % 2:
                raise RuntimeError("boom")
            return real(*args, **kwargs)

        store._rebuild_views = sometimes
    kept = []
    start.wait(60)
    for number in range(10):
        name = f"{well}{number}"
        try:
            manifest = _put(project, name, kind=np.float64 if number > 5 else np.int32)
            store._register_parts(project, [manifest])
            kept.append(name)
        except RuntimeError:
            pass
    results.put((well, kept))


def test_no_row_of_a_writer_is_lost_to_another_ones_failures(tmp_path):
    project = str(tmp_path)
    ctx = _ctx()
    start, results = ctx.Barrier(2), ctx.Queue()
    lanes = [_start(_fail_or_register, project, "A", start, False, results),
             _start(_fail_or_register, project, "B", start, True, results)]
    kept = dict(results.get(timeout=100) for _lane in lanes)
    for lane in lanes:
        lane.join(60)
        assert lane.exitcode == 0
    assert len(kept["A"]) == 10 and len(kept["B"]) == 5
    assert _rows(project) == {well: 20 for well in kept["A"] + kept["B"]}
    assert not _pending(project)
    with store.open(project) as opened:
        opened.verify(full=True)


def test_two_writers_that_widen_a_column_keep_all_rows(tmp_path):
    project = str(tmp_path)
    lanes = [_start(_write_and_register, project, "A", np.int32, 6),
             _start(_write_and_register, project, "B", np.float64, 6)]
    for lane in lanes:
        lane.join(100)
        assert lane.exitcode == 0
    assert _rows(project) == {f"{lane}{n}": 20 for lane in "AB" for n in range(6)}
    assert len({kind for path, kind in _parts_schema(project).items()
                if "cell__keys" not in path}) == 1
    with store.open(project) as opened:
        opened.verify(full=True)
        assert opened.sql("SELECT sum(f0) AS s FROM cell")["s"].iloc[0] == 12 * 190


def _killed_in_commit(project, well, kind, step):
    """A register killed after it rewrote its part's keys, or after it widened the others."""
    _put(project, well, kind=kind)
    real = getattr(store, step)

    def then_die(*args, **kwargs):
        if step != "_rebuild_views":
            real(*args, **kwargs)
        os.kill(os.getpid(), signal.SIGKILL)

    setattr(store, step, then_die)
    store.register(project)


@pytest.mark.parametrize("kinds, step", [
    ((np.int32, np.float64), "_rebuild_views"), ((np.int32, np.float64), "_rebuilt_keys"),
    ((np.float64, np.int32), "_conformed_part")])
def test_a_register_killed_in_its_commit_loses_nothing(tmp_path, kinds, step):
    project = str(tmp_path)
    _put(project, "A1", kind=kinds[0])
    store.register(project)
    victim = _start(_killed_in_commit, project, "B1", kinds[1], step)
    victim.join(60)
    assert victim.exitcode == -signal.SIGKILL
    assert os.path.exists(os.path.join(project, store._LOCK))
    assert len(_pending(project)) == 1
    _put(project, "C1")
    began = time.monotonic()
    assert store.register(project)["registered"] == 2
    assert time.monotonic() - began < 30
    assert _rows(project) == {"A1": 20, "B1": 20, "C1": 20}
    assert not _pending(project)
    assert not [p for p in _files(project) if ".tmp-" in p]
    with store.open(project) as opened:
        opened.verify(full=True)
        assert opened.sql("SELECT sum(f0) AS s FROM cell")["s"].iloc[0] == 3 * 190


def _write_and_die(project, wells):
    for well in wells:
        _put(project, well)
    os._exit(0)


def test_what_a_dead_writer_left(tmp_path):
    project = str(tmp_path)
    _start(_write_and_die, project, ["A1", "B1", "C1"]).join(60)
    left = {}
    for path in _pending(project):
        with open(path) as handle:
            manifest = json.load(handle)
        del manifest["writer"]["chain"][1:]  # started by a shell, not by this process
        with open(path, "w") as handle:
            json.dump(manifest, handle)
        left[manifest["well"]] = (path, manifest)
    # A1 lacks a file; B1 was registered again since by a later write; C1 is whole
    broken = os.path.join(project, left["A1"][1]["files"][1]["path"])
    os.remove(broken)
    path, manifest = left["B1"]
    manifest["written_at"] = "2000-01-01T00:00:00+00:00"
    aside = path + ".aside"
    os.rename(path, aside)
    held = {w: left[w][0] for w in ("A1", "C1")}
    for name in held.values():
        os.rename(name, name + ".aside")
    _put(project, "B1", n=5)
    store.register(project)
    for name in held.values():
        os.rename(name + ".aside", name)
    with open(aside, "w") as handle:
        json.dump(manifest, handle)
    os.rename(aside, path)
    _put(project, "D1")
    store.register(project)
    assert _rows(project) == {"B1": 5, "C1": 20, "D1": 20}
    assert not _pending(project)
    aborted = glob.glob(os.path.join(project, "_pending", "aborted", "*.json"))
    assert len(aborted) == 2
    # nothing of the dead writer's was deleted
    for well in ("A1", "B1"):
        assert os.path.exists(os.path.join(project, left[well][1]["files"][0]["path"]))


def test_a_pool_workers_part_is_registered_by_its_parent(tmp_path):
    project = str(tmp_path)
    ctx = _ctx()
    with ctx.Pool(1) as pool:
        pool.apply(_put, (project, "A1"))
        store.register(project)
        assert _rows(project) == {"A1": 20}


def test_two_writers_of_one_well_never_take_one_name(tmp_path):
    project = str(tmp_path)
    first, second = (store.writer(project, "cell", plate="P1", well="A1",
                                  sort_by=("object_key",), key_columns=("object_key",))
                     for _n in range(2))
    assert first._final == second._final
    first.append(_frame(n=3))
    second.append(_frame(n=5))
    one, two = first.finish(), second.finish()
    assert one["files"][0]["path"] != two["files"][0]["path"]
    for manifest in (one, two):
        for entry in manifest["files"]:
            assert store._stat(os.path.join(project, entry["path"]))["bytes"] == entry["bytes"]


def test_an_ops_well_whose_rows_do_not_arrive_raises(tmp_path, monkeypatch):
    db = str(tmp_path / "ops.db")
    project = ops_store._store_project(db)
    rows = pd.DataFrame({"plate": "P1", "well": "A1", "object_id": [1, 2],
                         "barcode": ["AC", "GT"]})
    assert ops_store._write_well(db, "ops_barcodes", rows, "P1", "A1") == 2
    real = store._waiting_parts

    def another_took_them(root, accept):
        for path in _pending(root):
            store._rollback_pending(root, [(path, json.load(open(path)))], "another's failure")
        return real(root, accept)

    monkeypatch.setattr(store, "_waiting_parts", another_took_them)
    with pytest.raises(ValueError, match="does not hold the rows"):
        ops_store._write_well(db, "ops_barcodes", rows.assign(barcode="TT"), "P1", "A1")
    monkeypatch.undo()
    with store.open(project) as opened:
        assert opened.count("barcodes") == 2


def test_dropping_a_well_leaves_another_writers_part(tmp_path, monkeypatch):
    project = str(tmp_path)
    _put(project, "A1")
    store.register(project)
    ctx = _ctx()
    written, go = ctx.Event(), ctx.Event()
    other = _start(_write_wait_register, project, "A1", np.int32, written, go)
    assert written.wait(60)
    monkeypatch.setattr(store, "_started", _stranger)
    store._drop_tables(project, ["cell"], plate="P1", wells=["A1"])
    monkeypatch.undo()
    go.set()
    other.join(60)
    assert other.exitcode == 0
    assert _rows(project) == {"A1": 20}


def test_a_store_in_use_is_not_an_empty_store(tmp_path, monkeypatch):
    from spacr import crop_store, io, measurement_store, original_filenames, training_basis
    from spacr.anndata_export import _available_tables
    from spacr.architecture_training import _crop_index_of

    root = tmp_path / "run"
    project = str(root / "measurements")
    os.makedirs(project)
    db = os.path.join(project, "measurements.db")
    readers = {
        "read": lambda: measurement_store.read(db, "cell"),
        "tables": lambda: measurement_store.tables(db),
        "crop index": lambda: crop_store._index_store(root),
        "crop sets": lambda: crop_store._set_rows(root),
        "settings history": lambda: io.settings_history(db),
        "available": lambda: _available_tables(project),
        "one well's crops": lambda: _crop_index_of(root, "P1", "A1"),
    }
    readers = {k: v for k, v in readers.items()
               if k != "settings history" or hasattr(io, "settings_history")}
    for name in ("read", "tables", "crop sets"):
        assert len(readers[name]()) == 0, name
    _put(project, "A1")
    store.register(project)

    def busy(*_a, **_k):
        raise store._StoreBusy("held")

    monkeypatch.setattr(store, "_connect", busy)
    store.release_shared()
    for name, reader in readers.items():
        with pytest.raises(store.StoreError, match="held"):
            reader()


def test_a_lock_timeout_never_writes_a_well_without_genotypes(tmp_path, monkeypatch):
    from spacr import ops_engine

    design = tmp_path / "design.csv"
    design.write_text("sgRNA,gene_symbol\nACGTACGTACGT,G1\n")
    links = pd.DataFrame({"well": "A1", "site": 1, "label": [1], "object_id": [1]})
    given = (str(tmp_path / "ops.db"), "P1", ["A1"], links, {"ops_design": str(design)})
    assert ops_engine._ph_link_genotypes(*given) is None  # no barcodes table yet

    def busy(*_a, **_k):
        raise store.StoreError("stayed open in another process")

    monkeypatch.setattr(ops_engine, "_rows_for_wells", busy)
    with pytest.raises(store.StoreError, match="stayed open"):
        ops_engine._ph_link_genotypes(*given)
