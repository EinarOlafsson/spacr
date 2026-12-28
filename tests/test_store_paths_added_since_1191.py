"""Behaviour of store.py paths added since item 1191: locks, left-behind parts, repairs, comparisons."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from spacr import store

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")


def _table(n=3, **extra):
    cols = {"object_key": pa.array(list(range(1, n + 1)), pa.int64()),
            "field": pa.array([0] * n, pa.int32()),
            "x": pa.array(np.arange(n, dtype="float32") + 0.5)}
    cols.update(extra)
    return pa.table(cols)


def _write(project, well="A1", table="cell", **kw):
    return store.write_table(project, table, kw.pop("frame", _table()),
                             plate="P", well=well, sort_by=(), **kw)


def _part(project, well="A1", table="cell"):
    return next(rel for rel, (t, _p, w) in store._part_index(project).items()
                if w == well and t == table)


def _dead_pid():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


# ---------------------------------------------------------------- locks

def test_a_zombie_process_is_not_alive():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        for _ in range(200):
            if store._alive(proc.pid) is False:
                break
            time.sleep(0.05)
        assert store._alive(proc.pid) is False
        assert store._alive(os.getpid()) is True
    finally:
        proc.wait()


def test_alive_falls_back_when_the_process_table_cannot_be_read(monkeypatch):
    import psutil

    def broken(pid):
        raise psutil.AccessDenied(pid)

    monkeypatch.setattr(psutil, "Process", broken)
    assert store._alive(os.getpid()) is True


def test_this_host_without_proc_names_only_the_computer(monkeypatch):
    import platform

    def refuse(*_a, **_k):
        raise OSError("no /proc")

    monkeypatch.setattr(store.builtins, "open", refuse)
    assert store._this_host.__wrapped__() == platform.node()


def test_read_lock_of_garbage_has_no_holder(tmp_path):
    path = tmp_path / "lock"
    path.write_text("not a lock")
    assert store._read_lock(str(path)) == ("not a lock", None)
    path.write_text(json.dumps({"nopid": 1}))
    assert store._read_lock(str(path))[1] is None
    path.write_text("4242")
    assert store._read_lock(str(path))[1] == {"pid": 4242}


def test_before_restart_needs_the_same_name_and_another_boot(monkeypatch):
    import psutil

    now = store._this_host().rsplit(" ", 2)
    if len(now) != 3:
        pytest.skip("no boot id on this system")
    other = f"{now[0]} not-this-boot {now[2]}"
    monkeypatch.setattr(psutil, "boot_time", lambda: 1000.0)
    assert store._before_restart(other, 500.0) is True
    assert store._before_restart(other, 1500.0) is False
    assert store._before_restart("x y", 500.0) is False
    assert store._before_restart(f"elsewhere {now[1]} {now[2]}", 500.0) is False

    def broken():
        raise RuntimeError("no boot time")

    monkeypatch.setattr(psutil, "boot_time", broken)
    assert store._before_restart(other, 500.0) is False


def test_holder_state_reads_the_holder():
    assert store._holder_state(None) == "unknown"
    me = {"pid": os.getpid(), "host": store._this_host()}
    assert store._holder_state(me) == "alive"
    gone = {"pid": _dead_pid(), "host": store._this_host()}
    assert store._holder_state(gone) == "dead"
    assert store._holder_state({"pid": _dead_pid()}) == "unknown"
    assert store._holder_state({"pid": 1, "host": "other-box 1 2"}) == "unknown"


def test_take_over_removes_only_the_lock_it_read(tmp_path):
    path = str(tmp_path / "lock")
    with open(path, "w") as handle:
        handle.write("old")
    store._take_over_lock(path, "something else")
    assert os.path.exists(path)
    assert not os.path.exists(path + ".takeover")
    store._take_over_lock(path, "old")
    assert not os.path.exists(path)
    assert not os.path.exists(path + ".takeover")


def test_take_over_waits_for_a_fresh_guard_and_clears_a_stale_one(tmp_path):
    path = str(tmp_path / "lock")
    with open(path, "w") as handle:
        handle.write("old")
    guard = path + ".takeover"
    with open(guard, "w"):
        pass
    store._take_over_lock(path, "old")
    assert os.path.exists(path) and os.path.exists(guard)
    long_ago = time.time() - 3600
    os.utime(guard, (long_ago, long_ago))
    store._take_over_lock(path, "old")
    assert os.path.exists(path)
    assert not os.path.exists(guard)


def test_take_over_of_a_vanished_lock_is_quiet(tmp_path):
    path = str(tmp_path / "gone")
    store._take_over_lock(path, "old")
    assert not os.path.exists(path + ".takeover")


def test_register_lock_takes_over_the_lock_of_a_dead_holder(tmp_path):
    project = str(tmp_path)
    lock = tmp_path / store._LOCK
    lock.write_text(json.dumps({"pid": _dead_pid(), "started": None,
                                "host": store._this_host(), "token": "t"}))
    with store._register_lock(project, wait=5):
        text = lock.read_text()
        assert json.loads(text)["pid"] == os.getpid()
    assert not lock.exists()


def test_register_lock_gives_up_while_a_live_process_holds_it(tmp_path):
    project = str(tmp_path)
    lock = tmp_path / store._LOCK
    lock.write_text(json.dumps({"pid": os.getpid(), "started": None,
                                "host": store._this_host(), "token": "t"}))
    with pytest.raises(store._StoreBusy, match="stayed for 0 s"):
        with store._register_lock(project, wait=0):
            pass
    assert lock.exists()


def test_register_lock_reports_a_wait_and_takes_a_stale_unnamed_lock(
        tmp_path, monkeypatch, caplog):
    project = str(tmp_path)
    lock = tmp_path / store._LOCK
    lock.write_text("not json")
    monkeypatch.setattr(store, "_LOCK_WAIT", 0.0)
    monkeypatch.setattr(store, "_LOCK_STALE", 0.2)
    with caplog.at_level("WARNING", logger=store._log.name):
        with store._register_lock(project, wait=10):
            assert json.loads(lock.read_text())["pid"] == os.getpid()
    assert any("waiting for" in r.getMessage() for r in caplog.records)


def test_touch_lock_renews_a_lock_it_still_holds(tmp_path, monkeypatch):
    path = tmp_path / "lock"
    path.write_text("mine")
    os.utime(path, (1000, 1000))
    monkeypatch.setattr(store, "_LOCK_BEAT", 0.01)
    stop = threading.Event()
    worker = threading.Thread(target=store._touch_lock,
                              args=(str(path), "mine", stop))
    worker.start()
    for _ in range(200):
        if path.stat().st_mtime > 2000:
            break
        time.sleep(0.01)
    assert path.stat().st_mtime > 2000
    path.write_text("someone else")
    worker.join(5)
    assert not worker.is_alive()


def test_touch_lock_survives_a_vanished_file(tmp_path, monkeypatch):
    path = tmp_path / "lock"
    monkeypatch.setattr(store, "_LOCK_BEAT", 0.01)
    stop = threading.Event()
    worker = threading.Thread(target=store._touch_lock,
                              args=(str(path), "mine", stop))
    worker.start()
    time.sleep(0.1)
    assert worker.is_alive()
    stop.set()
    worker.join(5)
    assert not worker.is_alive()


# ------------------------------------------------- whose waiting part

def test_part_owner_tells_mine_other_and_left_apart(monkeypatch):
    now = time.time()
    me = [[os.getpid(), store._started(os.getpid())]]
    host = store._this_host()
    assert store._part_owner({"writer": {"host": host, "chain": me}}, now) == "mine"
    gone = [[_dead_pid(), None]]
    assert store._part_owner({"writer": {"host": host, "chain": gone}}, now) == "left"
    mixed = gone + [[os.getppid(), store._started(os.getppid())]]
    assert store._part_owner({"writer": {"host": host, "chain": mixed}}, now) == "other"
    foreign = {"writer": {"host": "far-away 1 2", "chain": me}}
    assert store._part_owner(foreign, now) == "other"
    assert store._part_owner(foreign, now - store._LEFT_BEHIND - 5) == "left"
    assert store._part_owner({}, now) == "other"
    assert store._part_owner({}, now - store._LOCK_STALE - 5) == "left"


# ---------------------------------------------- replacing key columns

def _keyed(tmp_path, wells=("A1",)):
    project = str(tmp_path / "s")
    for well in wells:
        store.write_table(project, "cell", _table(
            label=pa.array([10, 20, 30], pa.int64())), plate="P", well=well,
            sort_by=("object_key",), key_columns=["object_key"])
    store.register(project)
    return project


def _labels(project):
    with store.open(project) as handle:
        frame = handle.sql("SELECT well, label FROM cell ORDER BY well, object_key")
    return [(str(w), int(v)) for w, v in zip(frame["well"], frame["label"], strict=True)]


def test_replace_key_columns_needs_wells_and_a_plate(tmp_path):
    project = _keyed(tmp_path)
    with pytest.raises(store.StoreError, match="named wells of one plate"):
        store.replace_key_columns(project, ["label"], lambda p, k: {},
                                  tables=["cell"], plate="P", wells=[])


def test_replace_key_columns_names_a_missing_column(tmp_path):
    project = _keyed(tmp_path)
    with pytest.raises(store.StoreError, match="holds no column nope"):
        store.replace_key_columns(project, ["nope"], lambda p, k: {},
                                  tables=["cell"], plate="P", wells=["A1"])
    assert _labels(project) == [("A1", 10), ("A1", 20), ("A1", 30)]


def test_replace_key_columns_refuses_the_wrong_number_of_values(tmp_path):
    project = _keyed(tmp_path)
    with pytest.raises(store.StoreError, match="2 values for 3 rows"):
        store.replace_key_columns(project, ["label"],
                                  lambda p, k: {"label": [1, 2]},
                                  tables=["cell"], plate="P", wells=["A1"])
    assert _labels(project) == [("A1", 10), ("A1", 20), ("A1", 30)]
    assert not os.listdir(os.path.join(project, "_pending"))


def test_replace_key_columns_replaces_and_reports(tmp_path):
    project = _keyed(tmp_path, ("A1", "B1"))
    seen = []

    def values(part, keys):
        seen.append((part["well"], list(keys["object_key"])))
        return {"label": [10, 21, 31]}

    done = store.replace_key_columns(project, ["label"], values,
                                     tables=["cell"], plate="P", wells=["A1"],
                                     ready=lambda: seen.append("ready"))
    assert seen == [("A1", [1, 2, 3]), "ready"]
    assert done["parts"][0]["changed"] == {"label": 2}
    assert done["parts"][0]["rows_after"] == 3
    assert _labels(project) == [("A1", 10), ("A1", 21), ("A1", 31),
                                ("B1", 10), ("B1", 20), ("B1", 30)]
    same = store.replace_key_columns(project, ["label"],
                                     lambda p, k: {"label": [10, 21, 31]},
                                     tables=["cell"], plate="P", wells=["A1"])
    assert same["parts"][0]["changed"] == {"label": 0}
    assert same["registered"] is None


def test_replace_key_columns_rolls_back_when_the_callback_fails(tmp_path):
    project = _keyed(tmp_path)

    def fail():
        raise RuntimeError("stop here")

    with pytest.raises(RuntimeError, match="stop here"):
        store.replace_key_columns(project, ["label"],
                                  lambda p, k: {"label": [1, 2, 3]},
                                  tables=["cell"], plate="P", wells=["A1"],
                                  ready=fail)
    assert _labels(project) == [("A1", 10), ("A1", 20), ("A1", 30)]
    assert not [n for n in os.listdir(os.path.join(project, "_pending"))
                if n.endswith(".json")]


# ---------------------------------------- parts left by a writer that is gone

def _manifest_paths(project):
    folder = os.path.join(project, "_pending")
    return sorted(os.path.join(folder, n) for n in os.listdir(folder)
                  if n.endswith(".json"))


def _edit_manifest(project, change):
    (path,) = _manifest_paths(project)
    with open(path) as handle:
        manifest = json.load(handle)
    change(manifest)
    with open(path, "w") as handle:
        json.dump(manifest, handle)
    return path


def _abandon(project):
    """Say that the one waiting part was written by a process that is gone."""
    def gone(manifest):
        manifest["writer"]["chain"] = [[_dead_pid(), None]]

    return _edit_manifest(project, gone)


def _rows_of(project, table="cell"):
    with store.open(project) as handle:
        frame = handle.sql(f"SELECT well, count(*) AS n FROM {table} GROUP BY well ORDER BY well")
    return [(str(w), int(n)) for w, n in zip(frame["well"], frame["n"], strict=True)]


def test_a_part_left_by_a_dead_writer_is_registered_by_the_next_register(
        tmp_path, caplog):
    project = str(tmp_path / "s")
    _write(project, "A1")
    _abandon(project)
    _write(project, "B1")
    with caplog.at_level("WARNING", logger=store._log.name):
        done = store.register(project)
    assert done["registered"] == 2
    assert _rows_of(project) == [("A1", 3), ("B1", 3)]
    assert any("left by a writer that is gone" in r.getMessage()
               for r in caplog.records)


def test_a_left_part_of_a_well_registered_again_since_is_set_aside(tmp_path):
    project = str(tmp_path / "s")
    _write(project, "A1", frame=_table(5))
    store.register(project)
    assert _rows_of(project) == [("A1", 5)]
    _write(project, "A1", frame=_table(2))
    _abandon(project)
    _edit_manifest(project, lambda m: m.update(written_at="2000-01-01T00:00:00+00:00"))
    store.register(project)
    assert _rows_of(project) == [("A1", 5)]
    assert len(os.listdir(os.path.join(project, "_pending", "aborted"))) == 1


def test_several_left_parts_are_tried_one_by_one_and_the_bad_one_is_set_aside(
        tmp_path):
    project = str(tmp_path / "s")
    _write(project, "A1")
    first = _abandon(project)
    _write(project, "B1")
    bad = [p for p in _manifest_paths(project) if p != first][0]
    with open(bad) as handle:
        manifest = json.load(handle)
    part = os.path.join(project, manifest["files"][0]["path"])
    with open(part, "wb") as handle:
        handle.write(b"x" * manifest["files"][0]["bytes"])
    manifest["files"][0]["mtime_ns"] = os.stat(part).st_mtime_ns
    manifest["writer"]["chain"] = [[_dead_pid(), None]]
    with open(bad, "w") as handle:
        json.dump(manifest, handle)
    store.register(project)
    assert _rows_of(project) == [("A1", 3)]
    aborted = os.listdir(os.path.join(project, "_pending", "aborted"))
    assert aborted == [os.path.basename(bad)]


def test_a_left_part_with_a_missing_file_is_set_aside_not_registered(tmp_path):
    project = str(tmp_path / "s")
    _write(project, "A1")
    _write(project, "B1")
    mine = _manifest_paths(project)
    path = _edit_manifest_of(mine[0], lambda m: m["writer"].update(
        chain=[[_dead_pid(), None]]))
    with open(path) as handle:
        manifest = json.load(handle)
    os.remove(os.path.join(project, manifest["files"][1]["path"]))
    store.register(project)
    assert len(_rows_of(project)) == 1
    assert os.path.basename(path) in os.listdir(
        os.path.join(project, "_pending", "aborted"))


def _edit_manifest_of(path, change):
    with open(path) as handle:
        manifest = json.load(handle)
    change(manifest)
    with open(path, "w") as handle:
        json.dump(manifest, handle)
    return path


def test_a_conforming_manifest_takes_the_part_as_it_is_now(tmp_path):
    project = str(tmp_path / "s")
    _write(project, "A1")
    (path,) = _manifest_paths(project)
    with open(path) as handle:
        manifest = json.load(handle)
    part = os.path.join(project, manifest["files"][0]["path"])
    table = pq.read_table(part)
    pq.write_table(table, part)
    _edit_manifest(project, lambda m: m.update(conforming=True))
    done = store.register(project)
    assert done["registered"] == 1
    assert _rows_of(project) == [("A1", 3)]


def test_a_conforming_manifest_whose_part_lost_rows_is_refused(tmp_path):
    project = str(tmp_path / "s")
    _write(project, "A1")
    (path,) = _manifest_paths(project)
    with open(path) as handle:
        manifest = json.load(handle)
    part = os.path.join(project, manifest["files"][0]["path"])
    pq.write_table(pq.read_table(part).slice(0, 1), part)
    _edit_manifest(project, lambda m: m.update(conforming=True))
    with pytest.raises(store.StoreError, match="changed after it was recorded"):
        store.register(project)
    assert not os.path.exists(part)


def test_a_conforming_manifest_whose_part_is_gone_is_refused(tmp_path):
    project = str(tmp_path / "s")
    _write(project, "A1")
    (path,) = _manifest_paths(project)
    with open(path) as handle:
        manifest = json.load(handle)
    os.remove(os.path.join(project, manifest["files"][0]["path"]))
    _edit_manifest(project, lambda m: m.update(conforming=True))
    with pytest.raises(store.StoreError, match="part-0.parquet is missing"):
        store.register(project)
    assert _manifest_paths(project) == []


# ------------------------------------------------ float and integer types

def test_float_holding_climbs_the_ladder_until_the_range_holds():
    assert store._float_holding("float16", 100.0) == "float16"
    assert store._float_holding("float16", 1e10) == "float32"
    assert store._float_holding("float32", 1e300) == "float64"
    assert store._float_holding("float64", float("inf")) == "float64"
    assert store._float_holding("nonsense", 1e10) == "float32"


def test_float_fits_names_why_a_column_does_not_fit():
    quiet = {"error": {"float16": 0.0, "float32": 0.0}, "integral": False,
             "sd": 1.0}
    assert store._float_fits("float16", -70000.0, 3.0, quiet) == "range"
    assert store._float_fits("float16", -3.0, 3.0, quiet) is None
    assert store._float_fits("float64", -1e300, 1e300, quiet) is None
    whole = dict(quiet, integral=True, error={"float16": 1.0, "float32": 0.0},
                 abs_max=2049.0)
    assert store._float_fits("float16", 0, 2049, whole) == "integers not exact"
    coarse = dict(quiet, error={"float16": 0.5, "float32": 0.0}, abs_max=3.0)
    assert store._float_fits("float16", 0, 3, coarse).startswith("rounding error")


def test_an_intensity_statistic_is_stored_in_float32_at_least(tmp_path):
    schema = pa.schema([("cell_mean_intensity", pa.float32())])
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"version": 1, "columns": {
        "cell_mean_intensity": {"kind": "float", "dtype": "float16"}}}))
    types, promoted = store._stored_types(schema, {}, path=str(path))
    assert types["cell_mean_intensity"] == pa.float32()
    assert promoted == []


def test_an_integer_measurement_is_promoted_when_its_range_needs_it(tmp_path):
    schema = pa.schema([("cell_euler_number", pa.int64())])
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"version": 1, "columns": {}}))
    types, promoted = store._stored_types(
        schema, {"cell_euler_number": (-5, 1000, None)}, path=str(path))
    assert types["cell_euler_number"] == pa.int16()
    assert promoted == [{"column": "cell_euler_number", "recorded": "int8",
                         "stored": "int16", "reason": "range"}]


def test_integer_types_refuse_values_that_are_not_whole(tmp_path):
    project = str(tmp_path / "s")
    store.write_table(project, "cytoplasm", pa.table({
        "object_key": pa.array([1, 2, 3], pa.int64()),
        "cytoplasm_euler_number": pa.array(
            np.asarray([1.0, 2.5, np.inf], dtype="float32"))}),
        plate="P", well="A1", sort_by=())
    store.register(project)
    plan = store.repair_integer_types(project)
    assert plan["changes"] == []
    assert [r["why"] for r in plan["refused"]] == [
        "1 value(s) not whole; 1 infinite value(s)"]
    assert plan["refused"][0]["column"] == "cytoplasm_euler_number"


# --------------------------------------- scans of the registered parts

def test_snapshot_refuses_a_part_that_is_gone(tmp_path):
    project = str(tmp_path / "s")
    _write(project, "A1")
    store.register(project)
    os.remove(os.path.join(project, _part(project)))
    with pytest.raises(store.StoreError, match="store changed during scan: tables/cell/"):
        store.snapshot_parts(project)


def test_find_inf_refuses_a_part_the_snapshot_lacks(tmp_path):
    project = str(tmp_path / "s")
    _write(project, "A1")
    _write(project, "B1")
    store.register(project)
    snapshot = store.snapshot_parts(project, wells=["B1"])
    with pytest.raises(store.StoreError, match="store changed during scan: tables/cell/plate=P/well=A1"):
        store.find_inf(project, snapshot=snapshot, wells=["A1"])
    assert store.find_inf(project, snapshot=snapshot, wells=["B1"]) == []


def _break_part(project, rel):
    """Overwrite a part with bytes of the same size and time that no reader opens."""
    full = os.path.join(project, rel)
    info = os.stat(full)
    with open(full, "wb") as handle:
        handle.write(b"\0" * info.st_size)
    os.utime(full, ns=(info.st_atime_ns, info.st_mtime_ns))


def test_scans_report_an_unreadable_part_as_it_is(tmp_path):
    project = str(tmp_path / "s")
    _write(project, "A1")
    store.register(project)
    _break_part(project, _part(project))
    with pytest.raises(pa.ArrowException):
        store.find_inf(project)
    with pytest.raises(pa.ArrowException):
        store.null_type_columns(project)


def test_scans_report_a_part_that_changed_while_it_was_read(tmp_path, monkeypatch):
    project = str(tmp_path / "s")
    _write(project, "A1")
    store.register(project)
    rel = _part(project)

    def change(root, name):
        with open(os.path.join(root, name), "ab") as handle:
            handle.write(b"junk")

    monkeypatch.setattr(store, "_before_read", change)
    with pytest.raises(store.StoreError, match="store changed during scan"):
        store.find_inf(project)
    assert rel in store.snapshot_parts(project)


def test_null_type_columns_find_none_in_a_store_the_writer_typed(tmp_path):
    project = str(tmp_path / "s")
    store.write_table(project, "cell", pa.table({
        "object_key": pa.array([1, 2], pa.int64()),
        "owner_status": pa.nulls(2)}), plate="P", well="A1", sort_by=())
    store.register(project)
    assert store.null_type_columns(project) == []
    assert store.null_type_columns(project, wells=["B1"]) == []
    with pytest.raises(store.StoreError, match="no store catalog"):
        store.null_type_columns(str(tmp_path / "nothing"))


# --------------------------------------------------- comparing parts

def _two(tmp_path, before, after):
    first, second = str(tmp_path / "a.parquet"), str(tmp_path / "b.parquet")
    pq.write_table(before, first)
    pq.write_table(after, second)
    return first, second


def test_compare_parts_counts_a_column_that_cannot_be_cast_back(tmp_path):
    first, second = _two(
        tmp_path,
        pa.table({"v": pa.array(["a", "b"]), "w": pa.array([1.0, 2.0])}),
        pa.table({"v": pa.array([1, 2], pa.int64()), "w": pa.array([1.0, 2.0])}))
    report = store.compare_parts(first, second, table="cell")
    assert report["mismatched"] == {"v": 2}
    assert report["retyped"] == {"v": ["string", "int64"]}
    assert "2 value(s) of v changed" in report["violations"]
    assert report["ok"] is False


def test_compare_parts_compares_nested_columns_as_a_whole(tmp_path):
    same = pa.table({"v": pa.array([[1], [2, 3]])})
    other = pa.table({"v": pa.array([[1], [2, 4]])})
    first, second = _two(tmp_path, same, other)
    assert store.compare_parts(first, second, table="cell")["mismatched"] == {"v": 2}
    first, second = _two(tmp_path, same, same)
    assert store.compare_parts(first, second, table="cell")["ok"] is True


def _keys_part(path, keys, **columns):
    data = {"object_key": pa.array(keys, pa.int64())}
    data.update(columns)
    pq.write_table(pa.table(data), path)
    return str(path)


def test_compare_fields_counts_removed_added_and_changed_rows_by_field(tmp_path):
    f1, f2 = 1 << 20, 2 << 20
    before = _keys_part(tmp_path / "a.parquet", [f1 + 1, f1 + 2, f2 + 1, f2 + 2],
                        mitotic=pa.array([0, 0, 0, 0], pa.int8()))
    after = _keys_part(tmp_path / "b.parquet", [f1 + 1, f1 + 2, f2 + 1, f2 + 3],
                       mitotic=pa.array([0, 1, 0, 0], pa.int8()))
    report = store.compare_fields(before, after, [])
    assert report["rows_compared"] == 3
    assert (report["removed"], report["added"]) == (1, 1)
    assert report["changed"] == {"mitotic": 1}
    assert report["fields"] == {"1": {"mitotic": 1}, "2": {"added": 1, "removed": 1}}
    assert "field 1 mitotic in 1 row(s)" in report["violations"]
    ignored = store.compare_fields(before, after, [1, 2])
    assert ignored["violations"] == [] and ignored["rows_compared"] == 0


def test_compare_fields_uses_the_field_column_when_there_is_one(tmp_path):
    before = _keys_part(tmp_path / "a.parquet", [1, 2], field=pa.array([7, 8], pa.int32()),
                        genotype=pa.array(["a", "b"]))
    after = _keys_part(tmp_path / "b.parquet", [1, 2], field=pa.array([7, 8], pa.int32()),
                       genotype=pa.array(["a", "c"]))
    report = store.compare_fields(before, after, [8], key_columns=["field", "genotype"])
    assert report["violations"] == []
    report = store.compare_fields(before, after, [])
    assert report["changed"] == {"genotype": 1}
    assert report["fields"] == {"8": {"genotype": 1}}


def test_compare_fields_skips_a_part_without_object_key(tmp_path):
    first, second = _two(tmp_path, pa.table({"x": [1.0]}), pa.table({"x": [1.0]}))
    assert store.compare_fields(first, second, []) == {
        "skipped": "no object_key column", "violations": []}


def test_compare_fields_refuses_rows_it_cannot_match_by_key(tmp_path):
    clash = _keys_part(tmp_path / "a.parquet", [5, 5, 6],
                       genotype=pa.array(["a", "b", "c"]))
    fine = _keys_part(tmp_path / "b.parquet", [5, 6, 7],
                      genotype=pa.array(["a", "b", "c"]))
    with pytest.raises(store.StoreError, match="rows cannot be matched by object_key"):
        store.compare_fields(clash, fine, [])


def test_the_key_columns_of_a_table_come_from_the_catalog(tmp_path):
    project = _keyed(tmp_path)
    assert store._key_columns_of(project, "cell") == ["object_key"]
    assert store._key_columns_of(project, "absent") is None
    assert store._key_columns_of(str(tmp_path / "empty"), "cell") is None


# ------------------------------------------- whole-column replacement

def _replace(project, column, values):
    rel = _part(project)
    return store._patch_parts(project, {rel: {column: (None, pa.array(
        values, pa.float64()))}})


def test_a_whole_column_is_replaced_in_its_own_type(tmp_path):
    project = _keyed(tmp_path)
    done = _replace(project, "label", [1.0, None, 3.0])
    assert done["patched"] == [_part(project)]
    with store.open(project) as handle:
        frame = handle.sql("SELECT label FROM cell ORDER BY object_key")
    assert [None if v != v else int(v) for v in frame["label"]] == [1, None, 3]
    assert str(pq.read_schema(os.path.join(project, _part(project))).field("label").type) == "int64"


@pytest.mark.parametrize("column, values, text", [
    ("nope", [1.0, 2.0, 3.0], "is not a numeric column of the part"),
    ("label", [1.0, 2.0], "2 new values of label for 3 rows"),
    ("label", [1.5, 2.0, 3.0], "a new value of label does not fit its type"),
    ("label", [2.0 ** 60, 2.0, 3.0], "holds integers beyond 2\\*\\*53"),
])
def test_a_whole_column_that_does_not_fit_is_refused_and_nothing_changes(
        tmp_path, column, values, text):
    project = _keyed(tmp_path)
    with pytest.raises(store.StoreError, match=text):
        _replace(project, column, values)
    assert _labels(project) == [("A1", 10), ("A1", 20), ("A1", 30)]


def test_a_float_column_refuses_a_value_beyond_its_range(tmp_path):
    project = _keyed(tmp_path)
    with pytest.raises(store.StoreError, match="a new value of x does not fit its type"):
        _replace(project, "x", [1e300, 1.0, 2.0])


def test_migrating_an_empty_database_is_refused(tmp_path):
    import sqlite3

    folder = tmp_path / "m"
    folder.mkdir()
    with sqlite3.connect(folder / "measurements.db") as con:
        con.execute("CREATE TABLE cell (a INTEGER)")
    with pytest.raises(store.StoreError, match="could not write a store project from"):
        store.migrate_sqlite(str(folder))
    assert not (folder / store.CATALOG).exists()
