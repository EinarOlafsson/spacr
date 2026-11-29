"""Item 1072: two processes writing one plate store at once lose nothing.

A plate launcher runs a GPU lane (well N+1: fields and labels into
fov.ome.zarr, decode tables registered into ``measurements``) beside a CPU
lane (well N: phenotype tables rebuilt, root metadata). Each case runs the
lanes as real spawned processes on small arrays: the plate root lists every
well and the ledger every field once, the catalog takes every table while a
third process keeps opening it read-only, ``_drop_tables`` waits for the
register lock, a catalog held open past the deadline is a clear
:class:`StoreError`, and the ledger lock is re-entrant.
"""
from __future__ import annotations

import contextlib
import json
import multiprocessing
import os
import threading
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("zarr")
duckdb = pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

from spacr import image_store, store
from spacr.image_store import PlateWriter

FIELDS = 12


def _ctx():
    return multiprocessing.get_context("spawn")


def _write_well(root: str, well: str, fields: int, start) -> None:
    """One lane: ``fields`` fields of ``well`` into the shared plate store."""
    start.wait(30)
    writer = PlateWriter(root, "P1", channel_names=["a", "b"],
                         attributes={f"lane_{well}": well})
    rng = np.random.default_rng(sum(map(ord, well)))
    for field in range(fields):
        image = rng.integers(0, 60000, (2, 16, 16)).astype(np.uint16)
        mask = np.zeros((16, 16), np.uint16)
        mask[2:8, 2:8] = field + 1
        writer.write_field(well, field, image, {"cell": mask})
        image_store._update_store_spacr_attrs(writer.path, {f"seen_{well}_{field}": field})


def _run(target, args_list, timeout=50):
    ctx = _ctx()
    procs = [ctx.Process(target=target, args=args) for args in args_list]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout)
    for proc in procs:
        if proc.is_alive():
            proc.terminate()
    assert [p.exitcode for p in procs] == [0] * len(procs)


def test_two_processes_writing_two_wells_both_land_in_the_root(tmp_path):
    start = _ctx().Barrier(2)
    wells = ["A01", "B02"]
    _run(_write_well, [(str(tmp_path), w, FIELDS, start) for w in wells])
    path = tmp_path / "P1.ome.zarr"
    root = json.loads((path / "zarr.json").read_text())["attributes"]
    plate = root["ome"]["plate"]
    assert [w["path"] for w in plate["wells"]] == ["A/1", "B/2"]
    assert plate["field_count"] == FIELDS
    spacr_attrs = root["spacr"]
    assert spacr_attrs["lane_A01"] == "A01" and spacr_attrs["lane_B02"] == "B02"
    assert all(spacr_attrs[f"seen_{w}_{f}"] == f for w in wells for f in range(FIELDS))
    keys = [json.loads(line)["key"] for line in
            (path / "spacr_commits.jsonl").read_text().splitlines()]
    expected = sorted(f"{r}/{c}/{f}" for r, c in (("A", "1"), ("B", "2"))
                      for f in range(FIELDS))
    assert sorted(keys) == expected and len(keys) == len(set(keys))
    for row, column in (("A", "1"), ("B", "2")):
        well = json.loads((path / row / column / "zarr.json").read_text())
        assert [i["path"] for i in well["attributes"]["ome"]["well"]["images"]] == [
            str(f) for f in range(FIELDS)]
    reopened = PlateWriter(tmp_path, "P1")
    assert all(reopened.committed(w, f) for w in wells for f in range(FIELDS))


def _frame(well: str, n: int = 40) -> pd.DataFrame:
    frame = pd.DataFrame({"cell_id": np.arange(n, dtype=np.int64),
                          "prcfo": [f"{well}_{i}" for i in range(n)]})
    frame["f0"] = np.arange(n, dtype=np.float32)
    return frame


def _register_wells(project: str, table: str, wells, start) -> None:
    """One lane: each well written and registered on its own."""
    start.wait(30)
    for well in wells:
        store.write_part(project, table, _frame(well), plate="P1", well=well,
                         key_columns=("prcfo",))
        store.register(project, run={"run_id": f"{table}-{well}"})


def _keep_opening(project: str, stop, start, errors) -> None:
    """The reader: open the catalog read-only again and again."""
    start.wait(30)
    catalog = os.path.join(project, store.CATALOG)
    while not stop.is_set():
        if os.path.isfile(catalog):
            try:
                conn = store._connect(catalog, read_only=True)
                conn.execute("SELECT count(*) FROM spacr_files").fetchone()
                conn.close()
            except Exception as error:  # noqa: BLE001 - reported to the test
                errors.put(repr(error))
                return
        time.sleep(0.005)


def test_two_registering_lanes_and_a_reader_lose_no_rows(tmp_path):
    ctx = _ctx()
    project = str(tmp_path / "measurements")
    os.makedirs(project)
    start, stop, errors = ctx.Barrier(3), ctx.Event(), ctx.Queue()
    reader = ctx.Process(target=_keep_opening, args=(project, stop, start, errors))
    lanes = [ctx.Process(target=_register_wells,
                         args=(project, table, [f"A{i}" for i in range(1, 7)], start))
             for table in ("decode", "ph_cell")]
    for proc in [reader, *lanes]:
        proc.start()
    for proc in lanes:
        proc.join(50)
    stop.set()
    reader.join(20)
    for proc in [reader, *lanes]:
        if proc.is_alive():
            proc.terminate()
    assert [p.exitcode for p in [reader, *lanes]] == [0, 0, 0]
    assert errors.empty()
    opened = store.open(project)
    try:
        for table in ("decode", "ph_cell"):
            count = opened.sql(f"SELECT count(*) AS n FROM {table}")["n"].iloc[0]
            assert int(count) == 6 * 40
    finally:
        opened.close()


def test_drop_tables_waits_for_the_register_lock(tmp_path, monkeypatch):
    project = str(tmp_path / "m")
    os.makedirs(project)
    store.write_part(project, "t", _frame("A1"), plate="P1", well="A1",
                     key_columns=("prcfo",))
    store.register(project)
    order = []
    held = threading.Event()

    def hold():
        with store._register_lock(project):
            held.set()
            time.sleep(0.6)
            order.append("released")

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait(5)
    removed = store._drop_tables(project, ["t"])
    order.append("dropped")
    thread.join()
    assert order == ["released", "dropped"]
    assert removed and not os.path.exists(os.path.join(project, removed[0]))


def _hold_catalog(catalog: str, ready, stop) -> None:
    conn = duckdb.connect(catalog)
    ready.set()
    stop.wait(30)
    conn.close()


def test_a_catalog_held_past_the_deadline_is_a_store_error(tmp_path, monkeypatch):
    catalog = str(tmp_path / store.CATALOG)
    duckdb.connect(catalog).close()
    ctx = _ctx()
    ready, stop = ctx.Event(), ctx.Event()
    proc = ctx.Process(target=_hold_catalog, args=(catalog, ready, stop))
    proc.start()
    try:
        assert ready.wait(30)
        monkeypatch.setattr(store, "_CONNECT_WAIT", 0.3)
        began = time.monotonic()
        with pytest.raises(store.StoreError) as raised:
            store._connect(catalog, read_only=True)
        assert time.monotonic() - began < 5
        assert catalog in str(raised.value) and "Could not set lock" in str(raised.value)
    finally:
        stop.set()
        proc.join(20)
    store._connect(catalog, read_only=True).close()


def test_other_connect_errors_are_not_retried(tmp_path, monkeypatch):
    calls = []

    def broken(path, read_only=False):
        calls.append(path)
        raise duckdb.IOException("IO Error: Cannot open file: No such file")

    monkeypatch.setattr(duckdb, "connect", broken)
    with pytest.raises(duckdb.IOException):
        store._connect(str(tmp_path / "x.duckdb"), read_only=True)
    assert len(calls) == 1


def test_the_ledger_lock_is_reentrant_in_the_reopen_path(tmp_path):
    writer = PlateWriter(tmp_path, "P1", channel_names=["a"])
    image = np.ones((1, 8, 8), np.uint16)
    writer.write_field("A01", 0, image, {"cell": np.ones((8, 8), np.uint16)})
    entry = dict(writer._committed["A/1/0"], name="P1_A01_0")
    done = threading.Event()

    def reopen():
        with image_store._ledger_lock(writer.path):
            image_store._reopen_merged_field(writer, writer.path, entry)
        done.set()

    thread = threading.Thread(target=reopen, daemon=True)
    thread.start()
    assert done.wait(10), "the ledger lock deadlocked"
    lines = (writer.path / "spacr_commits.jsonl").read_text().splitlines()
    assert len(lines) == 2
    with contextlib.ExitStack() as stack:
        stack.enter_context(image_store._ledger_lock(writer.path))
        stack.enter_context(image_store._ledger_lock(writer.path))
    assert not any(slot[2] for slot in image_store._LEDGER_LOCKS.values())
