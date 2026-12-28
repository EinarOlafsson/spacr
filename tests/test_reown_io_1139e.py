"""Item 1139e: the cross-field re-own reads each label field once, same owners.

On Home plate A A1 ``reown-fields --dry-run`` took 6 h 20 min for one well
at 0.17 CPU threads: it read the label images of a field up to 14 times
from a busy NAS (the cellless check twice, the highest label in both
rescue passes, a window per cell). One label reader per well
(:class:`spacr.image_store.LabelCache` under ``_PhLabelWindows``) now
reads a field once, keeps the answers it derives, and reads
``ops_label_prefetch`` fields ahead.

REGRESSION: the owner table and the counts of a dry run must equal what
the implementation before item 1139e gave (``tests/data/reown_1139e``,
written by ``tests/reown_1139e_cases.py`` on nightly ``c1e8619a9f``), as a
frame and as parquet bytes from one writer, with and without read-ahead.

Item 1181 added one column, ``rescue_biased``, and a count of the same name
(in the dry-run counts and in the table's ``nearest_missed_rescue`` attrs)
after these goldens were written. The column is checked against
:func:`spacr.ops_tvn.rescue_biased` of the golden rows (no rescue here is
clipped past the threshold, so it is False throughout) and the counts against
the column; every other column, value, attr and count must still equal the
golden unchanged, as a frame and as parquet bytes.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine, ops_tvn
from spacr.image_store import LabelCache
from spacr.tabular import write_table
from tests.reown_1139e_cases import CASES, owner_table

DATA = Path(__file__).parent / "data" / "reown_1139e"


@pytest.mark.parametrize("prefetch", [0, 2])
@pytest.mark.parametrize("name", CASES)
def test_the_owner_table_equals_the_implementation_before(tmp_path, name,
                                                          prefetch):
    table, result = owner_table(name, tmp_path / "run", prefetch=prefetch)
    expected = pd.read_parquet(DATA / f"{name}.parquet")
    biased = ops_tvn.rescue_biased(expected, {})
    assert table["rescue_biased"].to_numpy(bool).tolist() == biased.tolist()
    assert table.attrs["nearest_missed_rescue"].pop("rescue_biased") == int(biased.sum())
    broken = table[table["rescue_degenerate"].fillna(False).astype(bool)]
    assert table.attrs["nearest_missed_rescue"].pop("rescue_degenerate") == len(
        broken.drop_duplicates(["owner_field", "owner_label"]))
    # The rescue shape columns are newer than the fixture too: filled for the rescued cells only.
    shape = ["rescue_cell_pieces", "rescue_nucleus_pieces", "rescue_degenerate"]
    rescued = table["rescue_source_label"].notna().to_numpy()
    assert not (table.loc[~rescued, shape].notna().to_numpy()).any()
    table = table.drop(columns=["rescue_biased", *shape])
    # Item 1209 added one attr to the owner table, its ownership_stamp (schema
    # version, code sha, rule); the "before" fixture predates it. pandas 3
    # carries it through to_parquet (pandas 2 dropped it on the way), so it is
    # checked and set aside here; everything else must be byte-identical.
    stamp = table.attrs.pop("ownership_stamp", None)
    assert stamp is None or stamp["schema_version"] == ops_engine._PH_CROSS_FIELD_SCHEMA
    table.to_parquet(tmp_path / "table.parquet")
    table = pd.read_parquet(tmp_path / "table.parquet")
    pd.testing.assert_frame_equal(table, expected)
    assert table.attrs == expected.attrs
    write_table(table, str(tmp_path / "new.parquet"), canonicalise=False)
    write_table(expected, str(tmp_path / "old.parquet"), canonicalise=False)
    assert (tmp_path / "new.parquet").read_bytes() == (
        tmp_path / "old.parquet").read_bytes()
    well = {k: v for k, v in result["wells"][0].items() if k != "table"}
    assert well.pop("rescue_biased") == int(biased.sum())
    assert well.pop("rescue_degenerate") == len(broken.drop_duplicates(["owner_field", "owner_label"]))
    assert json.loads(json.dumps(well, sort_keys=True, default=str)) == \
        json.loads((DATA / f"{name}.json").read_text())


def test_a_dry_run_reads_each_label_image_whole_at_most_once(tmp_path,
                                                             monkeypatch):
    """With room for the well, every whole image is read once: the cellless
    check twice, the highest label and both rescue passes share the reads."""
    monkeypatch.setattr(ops_engine._PhLabelWindows, "FIELDS_HELD", 64)
    readers = []
    make = ops_engine._ph_label_reader

    def keep(*args, **kwargs):
        """Keep each well reader."""
        readers.append(make(*args, **kwargs))
        return readers[-1]

    monkeypatch.setattr(ops_engine, "_ph_label_reader", keep)
    loads = []
    load = ops_engine._PhLabelWindows._load

    def count(self, key):
        """Count every whole read."""
        loads.append((id(self), tuple(key)))
        return load(self, key)

    monkeypatch.setattr(ops_engine._PhLabelWindows, "_load", count)
    owner_table("mixed_3x4_zarr", tmp_path / "run", prefetch=0)
    assert len(readers) == 2, "one for the phase that built the run, one for the dry run"
    assert loads and len(loads) == len(set(loads))


def test_the_cache_holds_no_more_than_its_budget_least_recent_first():
    reads = []

    def reader(key):
        """A 100-byte image per key."""
        reads.append(key)
        return np.zeros(100, np.uint8)

    cache = LabelCache(300, reader=reader)
    for key in "abc":
        cache.get(key)
    cache.get("a")
    cache.get("d")
    assert "b" not in cache and all(k in cache for k in "acd")
    assert cache.bytes == 300 and cache.stats()["peak_bytes"] <= 300
    cache.get("a")
    assert reads == list("abcd")
    assert cache.stats()["evictions"] == 1


def test_an_image_over_the_budget_is_returned_not_held_and_none_is_held():
    cache = LabelCache(50, reader=lambda key: None if key == "gone"
                       else np.zeros(100, np.uint8))
    assert cache.get("big").nbytes == 100 and "big" not in cache
    assert cache.get("gone") is None and "gone" in cache
    assert cache.bytes == 0


def test_threads_asking_for_one_key_read_it_once():
    started = threading.Event()
    reads = []

    def reader(key):
        """A slow read."""
        reads.append(key)
        started.set()
        time.sleep(0.05)
        return np.full(10, 7, np.uint8)

    with LabelCache(1 << 20, reader=reader, workers=2) as cache:
        cache.prefetch(["x"])
        started.wait(1)
        out = []
        threads = [threading.Thread(target=lambda: out.append(cache.get("x")))
                   for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert reads == ["x"] and len(out) == 8
    assert all((a == 7).all() for a in out)


def test_prefetch_reads_ahead_and_a_failed_read_raises_on_get():
    def reader(key):
        """Fail one key."""
        if key == "bad":
            raise OSError("unreadable")
        return np.zeros(4, np.uint8)

    with LabelCache(1 << 10, reader=reader, workers=2) as cache:
        cache.prefetch(["p", "q", "bad"])
        cache.close()
        assert "p" in cache and "q" in cache
        assert cache.stats()["reads"] == 3
        with pytest.raises(OSError):
            cache.get("bad")


def test_without_workers_prefetch_reads_nothing():
    cache = LabelCache(1 << 10, reader=lambda key: np.zeros(1, np.uint8))
    cache.prefetch(["a"])
    assert "a" not in cache and cache.stats()["reads"] == 0


def test_a_negative_label_prefetch_is_refused(tmp_path):
    with pytest.raises(ValueError, match="ops_label_prefetch"):
        ops_engine._ph_label_reader(str(tmp_path), "P1", "A1",
                                    {"ops_label_prefetch": -1})


@pytest.mark.parametrize("name", ["mixed_3x4", "mixed_3x4_zarr"])
def test_the_cellless_check_answers_as_before_on_every_field(tmp_path, capsys,
                                                             name):
    """``tools/check_cellless_probe_1139e.py``, the check Home runs on A1."""
    import importlib.util

    owner_table(name, tmp_path / "run")
    spec = importlib.util.spec_from_file_location(
        "check_1139e", Path(__file__).parents[1] / "tools"
        / "check_cellless_probe_1139e.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"ops_ph_image_format": "ome-zarr"
                                    if name.endswith("zarr") else "npz"}))
    assert check.main([str(tmp_path / "run"), "--well", "A1", "--settings",
                       str(settings), "--points", "40"]) == 0
    assert "12 fields checked, 0 differ" in capsys.readouterr().out
