"""Item 1101: store reads are cheap and survive a concurrent register.

Plate A runs two lanes that write one store at once. Opening or
refreshing a store no longer stats every registered file (a read checks
only the tables it touches), a read that meets a part a newer register
superseded reads the catalog again and returns one whole generation, and
a part that is really gone is still a clear :class:`StoreError`.
"""
from __future__ import annotations

import json
import multiprocessing
import os
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

from spacr import store

GENERATIONS = 25
WELLS = ("A1", "B2")


def _frame(well: str, n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "object_key": np.arange(n, dtype=np.int64),
        "cell_id": np.arange(n, dtype=np.int64) + 10_000 * (ord(well[0]) - 64),
        "prcfo": [f"P_{well}_{i}" for i in range(n)]})
    for j in range(4):
        frame[f"f{j}"] = rng.normal(size=n).astype(np.float32)
    return frame


def _write(project, wells, n: int, seed: int = 0) -> None:
    for well in wells:
        store.write_part(project, "cells", _frame(well, n, seed), plate="p1",
                         well=well, key_columns=("prcfo",))
    store.register(project)


def _rows(generation: int) -> int:
    return 40 + 7 * generation


class _StatSpy:
    """Counts ``os.stat`` calls on the store's table and crop files."""

    def __init__(self, monkeypatch, project):
        self.calls = 0
        self.prefix = os.path.join(os.fspath(project), "tables")
        real = os.stat

        def spy(path, *args, **kwargs):
            if os.fspath(path).startswith(self.prefix):
                self.calls += 1
            return real(path, *args, **kwargs)

        monkeypatch.setattr(os, "stat", spy)


def test_open_and_refresh_do_not_stat_every_registered_file(tmp_path, monkeypatch):
    wells = [f"{chr(65 + r)}{c}" for r in range(16) for c in range(1, 25)][:300]
    for well in wells:
        store.write_part(tmp_path, "cells", _frame(well, 5), plate="p1",
                         well=well, key_columns=("prcfo",))
    store.register(tmp_path)
    with store.open(tmp_path, verify="none") as held:
        files = len(held._files)
    assert files >= 2 * len(wells)
    spy = _StatSpy(monkeypatch, tmp_path)
    opened = store.open(tmp_path)
    opened.refresh()
    assert spy.calls < 20, spy.calls
    # The full sweep is still there when asked for.
    spy.calls = 0
    assert opened.verify() == files
    assert spy.calls >= files
    # A read checks the files of the table it touches, once per refresh.
    spy.calls = 0
    assert len(opened.query({"well": "A1"}, table="cells")) == 5
    first = spy.calls
    assert first >= len(wells)
    opened.query({"well": "B2"}, table="cells")
    assert spy.calls == first
    opened.close()


def _writer(project: str, ready: str, done: str) -> None:
    try:
        for generation in range(1, GENERATIONS):
            _write(project, WELLS, _rows(generation), seed=generation)
            with open(ready, "a", encoding="ascii") as handle:
                handle.write(f"{generation}\n")
            time.sleep(0.02)
    finally:
        with open(done, "w", encoding="ascii") as handle:
            handle.write("done")


def _reader(project: str, done: str, out: str) -> None:
    seen, errors = [], []
    stale = store.open(project)
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        finished = os.path.exists(done)
        for opened in (stale, None):
            try:
                held = opened or store.open(project)
                frame = held.query(table="cells", features=["f0"])
                counts = frame.groupby("well").size().to_dict()
                total = int(held.sql("SELECT COUNT(*) AS n FROM cells")["n"][0])
                seen.append([counts.get(w, 0) for w in WELLS] + [total])
                if opened is None:
                    held.close()
            except Exception as error:  # noqa: BLE001 - the test reports it
                errors.append(f"{type(error).__name__}: {error}")
        if finished:
            break
    stale.close()
    with open(out, "w", encoding="utf-8") as handle:
        json.dump({"seen": seen, "errors": errors}, handle)


def test_a_reader_survives_a_register_superseding_parts(tmp_path):
    project = str(tmp_path / "store")
    _write(project, WELLS, _rows(0))
    ready, done = str(tmp_path / "ready"), str(tmp_path / "done")
    out = str(tmp_path / "out.json")
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_writer, args=(project, ready, done)),
             ctx.Process(target=_reader, args=(project, done, out))]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(300)
    for proc in procs:
        if proc.is_alive():
            proc.terminate()
    assert [p.exitcode for p in procs] == [0, 0]
    result = json.load(open(out, encoding="utf-8"))
    assert result["errors"] == []
    allowed = {_rows(g) for g in range(GENERATIONS)}
    assert len(result["seen"]) >= 4
    for first, second, total in result["seen"]:
        assert first == second, (first, second)
        assert first in allowed
        # query() and sql() are two reads, so each is one whole generation.
        assert total // 2 in allowed and total % 2 == 0
    assert {s[0] for s in result["seen"]} != {_rows(0)}


@pytest.mark.parametrize("verify", ["quick", "none"])
def test_a_really_deleted_part_is_a_clear_store_error(tmp_path, verify):
    _write(tmp_path, WELLS, 30)
    with store.open(tmp_path, verify="none") as held:
        part = next(f["path"] for f in held._files
                    if f["table_name"] == "cells" and f["well"] == "B2")
    os.remove(tmp_path / part)
    # DuckDB lists every file of a view when the view is made, so the view
    # over the missing part fails at open; the catalog read again still
    # lists the part, so it is a real loss and not a retry.
    with pytest.raises(store.StoreError) as raised:
        with store.open(tmp_path, verify=verify) as opened:
            opened.query({"well": "B2"}, table="cells")
    text = str(raised.value)
    assert "missing" in text and "no newer catalog" in text
    assert f"{part} of table cells" in text
    assert not isinstance(raised.value, store._PartGone)


def test_a_part_gone_under_an_open_store_is_a_clear_store_error(tmp_path):
    """The store opened first; the read touching the gone part reports it."""
    _write(tmp_path, WELLS, 30)
    opened = store.open(tmp_path)
    try:
        part = next(f["path"] for f in opened._files
                    if f["table_name"] == "cells" and f["well"] == "B2")
        os.remove(tmp_path / part)
        with pytest.raises(store.StoreError) as raised:
            opened.query({"well": "B2"}, table="cells")
        text = str(raised.value)
        assert "missing" in text and "no newer catalog" in text
        assert f"{part} of table cells" in text
        assert not isinstance(raised.value, store._PartGone)
    finally:
        opened.close()
