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


# --- the registration before the first mask -------------------------------------

REJECTED, CUT = 7, 10


class _Spans(_Opens):
    """As :class:`_Opens`, and keeps when each open waited."""

    def __init__(self, folder, delay=0.0):
        super().__init__(folder, delay)
        self.spans = []

    def __call__(self, file, *args, **kwargs):
        start = time.monotonic()
        handle = super().__call__(file, *args, **kwargs)
        if isinstance(file, (str, os.PathLike)) and str(file).startswith(self.folder):
            with self.lock:
                self.spans.append((start, time.monotonic()))
        return handle

    def gain(self):
        """The summed waits over the time in which at least one open waited: 1 for one open at a time."""
        covered, end = 0.0, float("-inf")
        for start, stop in sorted(self.spans):
            covered += max(0.0, stop - max(start, end))
            end = max(end, stop)
        return sum(stop - start for start, stop in self.spans) / covered


def _funk_well(folder):
    """Twelve fields of three files, as Funk plate A: one with noise for A594, one with a cut file."""
    import tests.test_ops_register_default_path_1212 as plate

    folder.mkdir()
    for site in SITES:
        truth = plate._truth(site)
        a594 = (np.random.default_rng(7).integers(0, 4000, (plate.SIZE,) * 2).astype(np.uint16)
                if site == REJECTED else plate._moving(truth["A594"], (site % 3, -2)))
        for name, image in (("DAPI-GFP", np.stack([truth["DAPI"], truth["GFP"]])),
                            ("A594", a594), ("AF750", plate._moving(truth["AF750"], (site % 3, -2)))):
            tifffile.imwrite(folder / f"20X_B_A1_{name}_Site-{site}.tif", image)
    cut = folder / f"20X_B_A1_A594_Site-{CUT}.tif"
    cut.write_bytes(cut.read_bytes()[:3000])
    _aged(*folder.iterdir())
    return plate


def _phases(root, tiles, plate, monkeypatch, threads, phases, seen):
    """Run the phases as a user does; ``seen[phase]`` gets the opens before its first field."""
    from tests.test_ops_phenotype_run_v2 import PLATE, SETTINGS

    raw_integrity._FILE_FACTS.clear()
    db = str(root / "measurements.db")
    if not root.exists():
        root.mkdir()
        frame = pd.DataFrame([{
            "plate": PLATE, "well": "A1", "site": site, "centre_y": 1000.0 + 100 * (site // 4),
            "centre_x": 1000.0 + 100 * (site % 4), "sbs_site": 0,
            "is_anchor": int(site == 0)} for site in SITES])
        from spacr.ops_store import write_table

        write_table(db, "ops_phenotype", ops_engine._ph_transform_columns(
            frame, 0.25, 0.0, (plate.SIZE,) * 2))
    settings = {**SETTINGS, "dst_root": str(root), "phenotype_source": str(tiles),
                "ops_ph_channels": plate.CHANNELS, "ops_ph_secondary_window": plate.SIZE,
                "ops_ph_stage_threads": threads, "ops_ph_image_format": "ome-zarr",
                "ops_max_failed_field_share": 0.5, "ops_ph_register_min_accepted": 0.5}
    settings.pop("ops_ph_register_files")
    opens = _Spans(tiles, delay=0.02)
    monkeypatch.setattr(builtins, "open", opens)
    monkeypatch.setattr(ops_engine, "_cellpose_model", lambda s, g, key="cellpose_model": (
        plate._ThresholdModel(grow=0) if "nucleus" in key else plate._BodyModel()))
    fields, now, most = ops_engine._ph_site_pairs, [], [0]

    def pairs(*args, **kwargs):
        now.append(1)
        most[0] = max(most[0], len(now))
        try:
            return fields(*args, **kwargs)
        finally:
            now.pop()

    monkeypatch.setattr(ops_engine, "_ph_site_pairs", pairs)
    register, first = ops_engine._ph_register_well_files, ops_engine._ph_fields

    def registering(*args, **kwargs):
        seen["check"] = (Counter(opens.count), opens.gain(), 0)
        opens.count.clear()
        opens.spans.clear()
        report = register(*args, **kwargs)
        seen["registration"] = (Counter(opens.count), opens.gain() if opens.spans else None, most[0])
        opens.count.clear()
        opens.spans.clear()
        return report

    def segmenting(*args, **kwargs):
        report = first(*args, **kwargs)
        seen["fields"] = (Counter(opens.count), None, 0)
        return report

    monkeypatch.setattr(ops_engine, "_ph_register_well_files", registering)
    monkeypatch.setattr(ops_engine, "_ph_fields", segmenting)
    return ops_engine.run_ops(settings, phases=phases)["wells"]["A1"]


def _plain(value):
    """A report without what differs between two runs of the same work: times and folders."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items() if "seconds" not in str(k)}
    return [_plain(v) for v in value] if isinstance(value, (list, tuple)) else value


def test_the_registration_reads_several_fields_at_once_and_gives_the_same(tmp_path, monkeypatch):
    """The reader before the first mask: one field after the other, now ``ops_ph_stage_threads`` at once."""
    from spacr.ops_store import read_table

    tiles = tmp_path / "tiles"
    plate = _funk_well(tiles)
    found = {}
    for threads in (1, 3):
        seen, root = {}, tmp_path / f"run_{threads}"
        with monkeypatch.context() as patch:
            report = _phases(root, tiles, plate, patch, threads, ("ph_segment",), seen)
        found[threads] = (seen, _plain(report["ph_secondary"]), report["failed_fields"],
                          read_table(str(root / "measurements.db"), "ops_phenotype_registration"),
                          _stored(next(root.rglob("fov.ome.zarr")).parent))
    (seen_one, *one), (seen, *three) = found[1], found[3]
    opens, gain, fields = seen["registration"]
    assert seen_one["registration"][1] == pytest.approx(1.0, abs=0.01)
    assert gain > 1.5 and 2 <= fields <= 3 and seen_one["registration"][2] == 1
    assert seen_one["registration"][0] == opens
    again = {f"20X_B_A1_{name}_Site-{REJECTED}.tif" for name in ("DAPI-GFP", "A594")}
    assert {name for name, count in opens.items() if count == 2} == again
    assert set(opens.values()) == {1, 2}
    assert set(seen["check"][0].values()) == {1} and seen["check"][1] > 1.5
    assert set(seen["fields"][0].values()) == {1}
    table = one[2]
    assert set(table["site"]) == set(SITES) - {CUT}
    assert set(table.loc[table["fallback"] == 1, "site"]) == {REJECTED}
    assert table.loc[table["site"] == REJECTED, "ncc_applied"].notna().all()
    assert one[0] == three[0] and one[0]["unreadable"] and one[1] == three[1]
    pd.testing.assert_frame_equal(three[2], table, check_exact=True)
    assert three[3] == one[3] and len(one[3]) > 10


def test_ph_measure_asks_each_raw_file_once_before_its_first_field(tmp_path, monkeypatch):
    """A later run of ``ph_measure`` alone: only the headers are read, several files at a time.

    The well has one damaged file, for which it was registered a second time, file by file.
    """
    tiles = tmp_path / "tiles"
    plate = _funk_well(tiles)
    for phases in (("ph_segment",), ("ph_measure",)):
        seen = {}
        with monkeypatch.context() as patch:
            report = _phases(tmp_path / "run", tiles, plate, patch, 3, phases, seen)
    assert report["ph_fields"]["ph_measure"]["measured"] == len(SITES) - 1
    good = {n: c for n, c in seen["check"][0].items() if f"Site-{CUT}." not in n}
    assert len(good) == 3 * (len(SITES) - 1) and set(good.values()) == {1}
    assert seen["check"][1] > 1.5
    assert not seen["registration"][0] and not seen["fields"][0]
    assert report["ph_secondary"]["resumed"] == len(SITES) - 1
    assert [f"Site-{CUT}." in path for path, _why in report["ph_secondary"]["unreadable"]] == [True]


def test_a_repaired_file_registers_the_well_again(tmp_path, monkeypatch):
    tiles = tmp_path / "tiles"
    plate = _funk_well(tiles)
    for repaired in (False, True):
        if repaired:
            path = tiles / f"20X_B_A1_A594_Site-{CUT}.tif"
            tifffile.imwrite(path, plate._moving(plate._truth(CUT)["A594"], (1, -2)))
            _aged(path)
        with monkeypatch.context() as patch:
            report = _phases(tmp_path / "run", tiles, plate, patch, 3, ("ph_segment",), {})
        assert report["ph_secondary"].get("registered") == len(SITES) - (not repaired)


def test_a_stack_asked_for_two_channels_is_opened_once_by_the_registration(tmp_path, monkeypatch):
    """The edge pair sums the A594 and AF750 planes of one file, after its A594 plane was tried alone."""
    import tests.test_ops_register_default_path_1212 as plate

    truth = plate._truth(0)
    files = {}
    for token, image in (("DAPI", truth["DAPI"]),
                         ("GFP-A594", np.stack([truth["GFP"], truth["A594"]]))):
        files[token] = str(tmp_path / f"20X_B_A1_{token}_Site-0.tif")
        tifffile.imwrite(files[token], image)
    spec = ops_engine._ph_register_spec({"ops_ph_secondary_window": plate.SIZE,
                                         "ops_ph_register_min_ncc_bandpass": 0.999,
                                         "ops_ph_channels": "DAPI,GFP,A594"})
    inventory = ops_engine._ph_file_inventory(files, spec)
    real, calls = ops_engine._load_tiff, Counter()
    monkeypatch.setattr(ops_engine, "_load_tiff", lambda p: calls.update([p]) or real(p))
    record = ops_engine._ph_site_pairs(files, inventory, spec, [])["pairs"]["GFP-A594"]
    assert [method for method, *_ in record["tried"]] == ["bandpass", "edge"]
    assert calls == {files["DAPI"]: 1, files["GFP-A594"]: 1}


def test_the_readers_stay_within_their_bound_and_stop_with_the_caller():
    started, lock = [], threading.Lock()

    def read(item):
        with lock:
            started.append(item)
        return item

    values = raw_integrity._read_in_order(read, range(100), 3)
    for taken in range(20):
        assert next(values) == taken
        assert len(started) <= taken + 1 + 6
    values.close()
    assert len(started) <= 26
