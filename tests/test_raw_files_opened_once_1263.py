"""Item 1263: raw image files are opened once and several at a time, and ph_segment starts on the first field.

Before, the check before a run opened the tiles one after the other, the decode
read a multi-channel file once per channel, and ph_segment read a whole group
of fields before it segmented the first. The results must stay the same.
"""
from __future__ import annotations

import builtins
import json
import os
import threading
import time
from collections import Counter

import numpy as np
import pandas as pd
import pytest

tifffile = pytest.importorskip("tifffile")
pytest.importorskip("pyarrow")

from spacr import _mask_array_batches as arrays
from spacr import ops_engine, raw_integrity
import tests.test_ops_engine_phenotype_coverage as cover


class _Opens:
    """Counts the opens of the files under a folder; each may take ``delay`` seconds."""

    def __init__(self, folder, delay=0.0):
        self.folder, self.delay = str(folder), delay
        self.count, self.now, self.most = Counter(), 0, 0
        self.lock, self.real = threading.Lock(), builtins.open

    def __call__(self, file, *args, **kwargs):
        if not (isinstance(file, (str, os.PathLike)) and str(file).startswith(self.folder)):
            return self.real(file, *args, **kwargs)
        with self.lock:
            self.count[os.path.basename(str(file))] += 1
            self.now += 1
            self.most = max(self.most, self.now)
        time.sleep(self.delay)
        with self.lock:
            self.now -= 1
        return self.real(file, *args, **kwargs)


def _aged(*paths):
    """Date the files an hour back: what was read of a file changed just now is not kept."""
    for path in paths:
        os.utime(path, (time.time() - 3600,) * 2)


def _plate(folder, count=8):
    """``count`` whole tiles, one cut short and one with a damaged header."""
    folder.mkdir()
    for number in range(count):
        tifffile.imwrite(folder / f"tile_{number}.tif",
                         np.full((64, 64), number + 1, np.uint16))
    cut = folder / "tile_90.tif"
    cut.write_bytes((folder / "tile_1.tif").read_bytes()[:1500])
    long = folder / "tile_91.tif"
    long.write_bytes((folder / "tile_2.tif").read_bytes()[:-200])
    _aged(*folder.iterdir())
    return sorted(str(p) for p in folder.iterdir())


def test_the_check_opens_each_file_once_and_several_at_a_time(tmp_path, monkeypatch):
    paths = _plate(tmp_path / "raw")
    one = raw_integrity.check_raw_files(paths, deep="outliers")
    assert {os.path.basename(p.path) for p in one} == {"tile_90.tif", "tile_91.tif"}
    raw_integrity._FILE_FACTS.clear()
    opens = _Opens(tmp_path / "raw", delay=0.05)
    monkeypatch.setattr(builtins, "open", opens)
    with raw_integrity._reading_files(4):
        assert raw_integrity.check_raw_files(paths, deep="outliers") == one
    assert set(opens.count.values()) == {1} and 2 <= opens.most <= 4
    whole = {name: 1 for name in opens.count if name < "tile_90"}
    again = raw_integrity.check_raw_files(paths, deep="outliers")
    assert again == one
    assert {n: c for n, c in opens.count.items() if n < "tile_90"} == whole


def test_a_changed_file_is_opened_again(tmp_path):
    path = tmp_path / "tile.tif"
    tifffile.imwrite(path, np.ones((8, 8), np.uint16))
    _aged(path)
    assert raw_integrity.tiff_header(str(path))[1][5] == (8, 8)
    tifffile.imwrite(path, np.ones((9, 9), np.uint16))
    assert raw_integrity.tiff_header(str(path))[1][5] == (9, 9)


def test_a_file_changed_twice_within_one_tick_is_opened_again(tmp_path):
    """Same size, same time, other header: what a just written file gave is not kept."""
    path = tmp_path / "tile.tif"
    tifffile.imwrite(path, np.ones((8, 16), np.uint16), metadata=None)
    stamp = os.stat(path)
    assert raw_integrity.tiff_header(str(path))[1][5] == (8, 16)
    tifffile.imwrite(path, np.ones((16, 8), np.uint16), metadata=None)
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert os.stat(path).st_size == stamp.st_size
    assert raw_integrity.tiff_header(str(path))[1][5] == (16, 8)


def test_a_header_that_could_not_be_read_is_asked_again(tmp_path, monkeypatch):
    """A share that fails once must not leave the file out for the rest of the process."""
    path = tmp_path / "tile.tif"
    tifffile.imwrite(path, np.ones((8, 8), np.uint16))
    with monkeypatch.context() as patch:
        def failing(*_args, **_kwargs):
            raise OSError("the share is gone")
        patch.setattr("spacr.tiff_io.tiff_strip_table", failing)
        assert raw_integrity.tiff_header(str(path))[1] is None
    assert raw_integrity.tiff_header(str(path)) [0] == []


def test_the_first_error_in_path_order_is_raised():
    def read(value):
        time.sleep(0.02 if value == 1 else 0)
        raise ValueError(value)

    with raw_integrity._reading_files(3), pytest.raises(ValueError, match="^1$"):
        raw_integrity._read_files(read, [1, 2, 3])


def test_a_multi_channel_file_is_read_once_for_all_its_planes(tmp_path, monkeypatch):
    path = str(tmp_path / "stack.tif")
    tifffile.imwrite(path, np.arange(3 * 16 * 16, dtype=np.uint16).reshape(3, 16, 16),
                     metadata={"axes": "CYX"})
    sources = [(path, 0), (path, 2), (path, 7)]
    want_lost: list = []
    want = [ops_engine._read_plane(source, want_lost) for source in sources]
    real, calls = ops_engine._load_tiff, []
    monkeypatch.setattr(ops_engine, "_load_tiff", lambda p: calls.append(p) or real(p))
    lost: list = []
    got = ops_engine._read_file_planes(sources, lost)
    assert calls == [path] and lost == want_lost == [(path, "has no plane 7")]
    assert got[2] is None is want[2]
    for mine, theirs in zip(got[:2], want[:2]):
        assert mine.dtype == theirs.dtype == np.float32 and np.array_equal(mine, theirs)


def test_the_first_field_is_handed_on_before_the_rest_is_loaded():
    loaded = []

    def load(record):
        loaded.append(record)
        return np.ones((4, 4), np.uint16), {}

    with arrays._array_batches(range(6), load, {"batch_size": 6}, stream=True,
                               one_by_one=True) as resident:
        next(resident)
        assert loaded == [0]
        assert [record for record, *_ in resident] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("stop", [None, 1, 3, 5])
def test_the_plan_is_that_of_the_eager_stream(tmp_path, stop):
    """Fields without an image, and a run stopped after ``stop`` fields and continued."""
    def load(record):
        return (None if record in (2, 4) else np.ones((4, 4), np.uint16)), {}

    settings = {"batch_size": 5}
    eager, lazy = tmp_path / "eager.json", tmp_path / "lazy.json"
    with arrays._array_batches(range(8), load, settings, plan_path=eager, stream=True) as resident:
        want = [record for record, *_ in resident]
    first = []
    if stop is not None:
        with arrays._array_batches(range(8), load, settings, plan_path=lazy, stream=True,
                                   one_by_one=True) as resident:
            for record, image, *_ in resident:
                first.append(record)
                if len(first) == stop:
                    break
        assert json.loads(lazy.read_text())["groups"][0].keys() >= {"absent"}
    rest = [r for r in range(8) if r not in first or r in (2, 4)]
    with arrays._array_batches(rest, load, settings, plan_path=lazy, stream=True,
                               one_by_one=True) as resident:
        got = [record for record, *_ in resident]
    assert want == list(range(8)) and got == rest
    assert json.loads(lazy.read_text()) == json.loads(eager.read_text())


SITES = tuple(range(12))


def _segment(root, index, monkeypatch, **extra):
    """Run ph_segment and ph_measure of well A1; returns the report and the tiles read before the first mask."""
    opens = _Opens(index["folder"], delay=0.005)
    before = []

    real_eval = ops_engine._ops_mask_eval

    def seen_eval(*args, **kwargs):
        before.append(len(opens.count))
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(ops_engine, "_ops_mask_eval", seen_eval)
    monkeypatch.setattr(ops_engine, "_cellpose_model", lambda s, g, key="cellpose_model": (
        cover._ThresholdModel(grow=0 if "nucleus" in key else 5)))
    os.makedirs(root / "A1", exist_ok=True)
    db = str(root / "measurements.db")
    cover._placed(db, sites=SITES)
    settings = dict(cover.SETTINGS, ops_store_raw_masks=True, **extra)
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", opens)
        report = ops_engine._ph_fields(db, cover.PLATE, "A1", index["files"], settings, False,
                                       str(root), segment=True, measure=True)
    return report, before[0], opens


def _stored(root):
    """Every file of the field store by name, without the ledger lock."""
    store = root / "fov.ome.zarr"
    return {str(p.relative_to(store)): p.read_bytes() for p in sorted(store.rglob("*")) if p.is_file()}


@pytest.fixture
def index(tmp_path):
    folder = cover._write_fields(tmp_path / "tiles", sites=SITES)
    bad = folder / f"20X_DAPI-AF750_A1_AF750_Site-{SITES[-2]}.tif"
    bad.write_bytes(bad.read_bytes()[:3000])
    return {"folder": folder, "files": ops_engine._index_tiles(str(folder), "uncycled")["A1"]}


def test_ph_segment_starts_before_the_well_is_read_and_gives_the_same(tmp_path, index, monkeypatch):
    """One mask group of all fields; ``mask_eval_batch_size`` 0 still loads it whole first."""
    real = ops_engine._ops_tile_batch
    runs = {}
    for name, threads in (("eager", 1), ("one", 1), ("three", 3)):
        with monkeypatch.context() as patch:
            if name == "eager":
                patch.setattr(ops_engine, "_ops_tile_batch", lambda settings, site, count: (
                    count if count < 3 else real(settings, site, count)))
            runs[name] = _segment(tmp_path / name, index, patch, ops_ph_stage_threads=threads,
                                  mask_eval_batch_size="auto_vram")
    assert runs["eager"][1] == 2 * len(SITES)
    assert runs["one"][1] <= 2 * 3 and runs["three"][1] <= 2 * 5
    assert runs["three"][2].most >= 2
    want = _stored(tmp_path / "eager")
    table = pd.read_parquet(ops_engine._ph_cells_path(str(tmp_path / "eager"), "A1"))
    for name in ("one", "three"):
        report, _before, opens = runs[name]
        good = {n: c for n, c in opens.count.items() if f"Site-{SITES[-2]}." not in n}
        assert set(good.values()) == {1}
        assert _stored(tmp_path / name) == want
        pd.testing.assert_frame_equal(
            pd.read_parquet(ops_engine._ph_cells_path(str(tmp_path / name), "A1")), table)
        assert report["failed_fields"] == runs["eager"][0]["failed_fields"] != []
        assert report["ph_segment"]["objects"] == runs["eager"][0]["ph_segment"]["objects"]


def test_the_batch_journal_is_that_of_the_eager_run(tmp_path, index, monkeypatch):
    """With automatic batches every field is journalled with the final size of its group."""
    from spacr.settings import RESOLVED_PARAMETERS_KEY

    real, found = ops_engine._ops_tile_batch, {}
    for name in ("eager", "lazy"):
        with monkeypatch.context() as patch:
            if name == "eager":
                patch.setattr(ops_engine, "_ops_tile_batch", lambda settings, site, count: (
                    count if count < 3 else real(settings, site, count)))
            root = tmp_path / name
            kept = {}
            real_batches = ops_engine._ops_array_batches

            def keep(records, load, settings, **kwargs):
                kept["settings"] = settings
                return real_batches(records, load, settings, **kwargs)

            patch.setattr(ops_engine, "_ops_array_batches", keep)
            _segment(root, index, patch, batch_size="auto_vram", mask_eval_batch_size="auto_vram")
            fields = kept["settings"][RESOLVED_PARAMETERS_KEY]["fields"]
            [plan] = root.rglob("mask_batch_plan.json")
            found[name] = ({k: {x: y for x, y in v["mask_batch"]["value"].items() if x != "tiles"}
                            for k, v in fields.items()}, json.loads(plan.read_text()))
    assert len(found["lazy"][0]) == len(SITES) - 1
    assert found["lazy"] == found["eager"]


def test_the_cropped_site_index_asks_each_header_once(tmp_path, monkeypatch):
    from spacr import cpg_cropped

    path = str(tmp_path / "plane.tiff")
    tifffile.imwrite(path, np.ones((5, 7), np.uint16))
    _aged(path)
    opens = _Opens(tmp_path)
    monkeypatch.setattr(builtins, "open", opens)
    assert [cpg_cropped._tiff_header(path) for _ in range(3)] == [((5, 7), "uint16")] * 3
    assert opens.count["plane.tiff"] == 1
    assert cpg_cropped._tiff_md5(path) == cpg_cropped._tiff_md5(path)
    assert opens.count["plane.tiff"] == 2


def test_an_input_named_twice_is_hashed_once(tmp_path, monkeypatch):
    from spacr.run_journal import open_run

    monkeypatch.setenv("HOME", str(tmp_path))
    folder = tmp_path / "in"
    folder.mkdir()
    for number in range(4):
        (folder / f"{number}.bin").write_bytes(bytes([number]) * 100)
    _aged(*folder.iterdir())
    opens = _Opens(folder)
    with open_run("test", {"hash_inputs": True, "n_jobs": 3}) as run:
        monkeypatch.setattr(builtins, "open", opens)
        run.record_input(folder, setting_key="a")
        run.record_input(folder, setting_key="b")
        monkeypatch.setattr(builtins, "open", opens.real)
        records = {os.path.basename(k): v for k, v in run.input_hashes.items()}
    import hashlib

    assert set(opens.count.values()) == {1}
    assert list(records) == ["0.bin", "1.bin", "2.bin", "3.bin"]
    assert records["2.bin"]["sha256"] == hashlib.sha256(bytes([2]) * 100).hexdigest()
    assert records["2.bin"]["setting_keys"] == ["a", "b"]
