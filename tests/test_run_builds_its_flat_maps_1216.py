"""Item 1216: a run builds its own flat-field maps from its own segmentation, one set per plate.

A synthetic plate of four wells laid out as a Funk plate (a DAPI-GFP stack, an
A594 file and an AF750 file per field), the A594 and AF750 files moved by a
known shift and every channel seen through its own uneven illumination. Only
two fields per well are placed; the maps are fitted on a seeded sample of every
field of every well. Cellpose is replaced by a threshold model; everything
else is the shipped engine.

The recipe the maps must follow is written out in :func:`_recipe`, which calls
the ``flat_nuclear`` phase channel by channel as the per-plate Funk maps were
made, and never the code under test.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("skimage")
pytest.importorskip("pyarrow")
tifffile = pytest.importorskip("tifffile")

import pandas as pd
from scipy import ndimage

from spacr import ops_engine, ops_flatfield
from spacr.ops_settings import OPS_DEFAULTS, OPS_TOOLTIPS
from spacr.ops_store import read_table, write_table
from spacr.settings import DEFAULT_CHANGES, SETTINGS_SCHEMA_VERSION, _fold_older_defaults

PLATE = "P1"
SIZE = 320
OFFSET = 100.0
WELLS = ("A1", "A2", "B1", "B2")
SITES = 26
PER_WELL = 24
PLACED = (0, 1)
SHIFT = (4, -6)
CHANNELS = ("DAPI", "GFP", "A594", "AF750")
#: Depth and centre (fractions of the field) of each channel's illumination.
LIGHT = {"DAPI": (0.55, 0.45, 0.55), "GFP": (0.45, 0.6, 0.5), "A594": (0.5, 0.5, 0.4),
         "AF750": (0.4, 0.55, 0.6), "A594@1": (0.3, 0.2, 0.8), "GFP@1": (0.3, 0.3, 0.7)}
TABLE = {"DAPI": ("nucleus", "nucleus"), "A594": ("nucleus", "nucleus"),
         "GFP": ("cytoplasm", "cell"), "AF750": ("cytoplasm", "cell")}


def _light(channel):
    """The illumination of a channel over the camera, 1 at its brightest point."""
    depth, cy, cx = LIGHT[channel]
    yy, xx = np.mgrid[:SIZE, :SIZE] / SIZE
    return 1.0 - depth * ((yy - cy) ** 2 + (xx - cx) ** 2) / 0.5


def _truth(well, site):
    """The stained cells of a field without illumination or camera offset."""
    rng = np.random.default_rng([WELLS.index(well), site])
    yy, xx = np.mgrid[:SIZE, :SIZE]
    planes = {c: np.zeros((SIZE, SIZE)) for c in CHANNELS}
    for cy in range(20, SIZE - 10, 40):
        for cx in range(20, SIZE - 10, 40):
            y, x = cy + rng.integers(-3, 4), cx + rng.integers(-3, 4)
            distance = np.hypot(yy - y, xx - x)
            body, nucleus = distance < 14, distance < 7
            bright = np.exp(rng.normal(0, 0.05, 4))
            planes["DAPI"][nucleus] = 800 * bright[0]
            planes["GFP"][body] = 500 * bright[1]
            planes["A594"][body] = 60
            planes["A594"][nucleus] = 700 * bright[2]
            planes["AF750"][body] = 600 * bright[3]
    return planes


def _write_plate(folder, sites=SITES, wells=WELLS):
    """The phenotype files of the plate; A594 and AF750 lie moved by ``SHIFT``, the light does not."""
    folder.mkdir(parents=True)
    for well in wells:
        for site in range(sites):
            noise = np.random.default_rng([7, WELLS.index(well), site])
            truth = _truth(well, site)
            seen = {}
            for channel, plane in truth.items():
                if channel in ("A594", "AF750"):
                    plane = np.roll(plane, (-SHIFT[0], -SHIFT[1]), axis=(0, 1))
                seen[channel] = np.clip(OFFSET + _light(channel) * plane
                                        + noise.normal(0, 2, plane.shape), 0, None
                                        ).astype(np.uint16)
            stem = f"20X_DAPI-GFP-A594-AF750_{well}"
            tifffile.imwrite(folder / f"{stem}_DAPI-GFP_Site-{site}.tif",
                             np.stack([seen["DAPI"], seen["GFP"]]))
            tifffile.imwrite(folder / f"{stem}_A594_Site-{site}.tif", seen["A594"])
            tifffile.imwrite(folder / f"{stem}_AF750_Site-{site}.tif", seen["AF750"])
    return folder


class _Model:
    """Labels one channel of the Cellpose input above a fixed level over its background."""

    def __init__(self, role, fed):
        self.role, self.fed = role, fed

    def eval(self, image, batch_size=8, resample=True, channels=None, channel_axis=None,
             z_axis=None, normalize=True, rescale=None, diameter=None, flow_threshold=0.4,
             cellprob_threshold=0.0, do_3D=False, anisotropy=None, flow3D_smooth=0,
             stitch_threshold=0.0, min_size=15, max_size_fraction=0.4, niter=None,
             augment=False, tile_overlap=0.1, bsize=None, compute_masks=True, progress=None):
        """The bright regions of the DNA plane (nuclei) or of the first plane (cells)."""
        plane = np.asarray(image, float)
        if plane.ndim == 3:
            plane = plane[..., -1 if self.role == "nucleus" else 0]
        self.fed.append((self.role, plane.copy()))
        ground = np.median(plane)
        return ndimage.label(plane > ground + 0.15 * (plane.max() - ground))[0], None, None


@contextlib.contextmanager
def _threshold_models():
    """The threshold model in place of Cellpose; yields the planes it was given."""
    fed = []
    kept = ops_engine._cellpose_model
    ops_engine._cellpose_model = lambda settings, gpu, key="cellpose_model": _Model(
        "nucleus" if "nucleus" in key else "cell", fed)
    try:
        yield fed
    finally:
        ops_engine._cellpose_model = kept


def _place(db, wells):
    """``ops_phenotype`` rows of the placed fields of ``wells`` only."""
    frame = pd.DataFrame([{"plate": PLATE, "well": well, "site": site,
                           "centre_y": 1000.0 + 100 * site, "centre_x": 1000.0, "sbs_site": 0,
                           "is_anchor": int(site == 0)} for well in wells for site in PLACED])
    write_table(db, "ops_phenotype",
                ops_engine._ph_transform_columns(frame, 0.25, 0.0, (SIZE, SIZE)))


def _run(run, tiles, wells, phases=("ph_segment", "ph_measure"), **extra):
    """One ``run_ops`` on ``wells``; returns its result and the planes the model saw."""
    run.mkdir(parents=True, exist_ok=True)
    db = str(run / "measurements.db")
    placed = ops_engine._placed_wells(db, PLATE) if (run / "measurements").exists() else []
    if set(wells) - set(placed):
        _place(db, sorted(set(wells) | set(placed)))
    settings = {"plate": PLATE, "dst_root": str(run), "phenotype_source": str(tiles),
                "ops_ph_channels": ",".join(CHANNELS), "ops_ph_downsample": 1,
                "ops_ph_cell_model": "cyto3", "ops_ph_texture": False, "n_workers": 1,
                "ops_gpu": False,
                "ops_flatfield_fields": 40, "ops_flatfield_fields_per_well": PER_WELL, **extra}
    with _threshold_models() as fed:
        out = ops_engine.run_ops(settings, wells=list(wells), phases=phases)
    return out, fed


def _maps(folder):
    """``{channel: map}`` and ``flat_info.json`` of a maps folder."""
    maps, _offsets, info = ops_flatfield.load_flat_maps(str(folder), list(CHANNELS))
    return maps, info


def _measured(run, well):
    """The measured cells of one well."""
    return pd.read_parquet(ops_engine._ph_cells_path(str(run), well)).sort_values(
        ["site", "label"]).reset_index(drop=True)


@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    """The tiles of the plate."""
    return _write_plate(tmp_path_factory.mktemp("plate") / "tiles")


@pytest.fixture(scope="module")
def one_well(plate, tmp_path_factory):
    """The run that names the last well only: ``(folder, result, planes fed)``."""
    run = tmp_path_factory.mktemp("one") / "run"
    return (run, *_run(run, plate, ["B2"]))


def test_a_run_of_one_well_builds_the_maps_from_every_well(one_well):
    """No maps folder, no flat-field phase named: the maps come from all four wells and say so."""
    run, out, _fed = one_well
    info = json.loads((run / "flatfield" / "flat_info.json").read_text())
    assert not info["pending"]
    built = info["built_from"]
    assert built["recipe"] == "object_median_1216" and built["commit"]
    assert built["wells"] == list(WELLS)
    assert built["fields_per_well"] == PER_WELL and built["seed"] == 0
    assert {w: len(s) for w, s in built["fields_by_well"].items()} == {w: PER_WELL for w in WELLS}
    assert built["registered_fields"] == PER_WELL * len(WELLS)
    assert built["wells_without_images"] == [] and built["fields_left_out"] == {}
    assert built["n_left_out"] == built["n_replaced"] == 0 and "pixel_sample" not in info
    assert set(built["tables"]) == set(CHANNELS)
    for channel, table in built["tables"].items():
        compartment, centroid = TABLE[channel]
        assert table["mean"] == f"{compartment}_{channel.lower()}_mean_intensity"
        assert table["position"] == [f"{centroid}_cy", f"{centroid}_cx"]
        assert set(table["rows_by_well"]) == set(WELLS)
        assert sum(table["rows_by_well"].values()) == table["rows"]
        assert table["offset_source"] == "ph_flatfield"
        assert table["offset"] == pytest.approx(OFFSET, abs=3)
        assert (table["map_grid"], table["lookup"]) == ("lookup", "zoom_endpoints")
        assert (table["fit"], table["sigma_px"], table["floor"], table["block"]) == (
            "local_quadratic_log", 32.0, 0.10, 16)
        assert table["field_px"] == SIZE
        assert table["held_out_fields"] == (24 if channel == "DAPI" else 0)
        assert table["md5"] == _md5(run / "flatfield" / table["name"])
    assert info["fields_by_well"] == built["fields_by_well"]
    assert info["n_fields"] == built["fields"] and info["wells_available"] == built["wells"]
    offset = info["offset_measured_on"]
    assert offset["phase"] == "ph_flatfield" and offset["percentile"] == 0.1
    assert offset["fields"] == sum(len(s) for s in offset["fields_by_well"].values())
    assert offset["wells"] == sorted(offset["fields_by_well"])
    for channel in CHANNELS:
        record = json.loads((run / "flatfield" / f"flat_{PLATE}_{channel}.json").read_text())
        assert record["offset_measured_on"] == offset
    report = json.loads((run / "B2" / "ops_report.json").read_text())
    assert report["flatfield_maps"]["md5"] == info["md5"]
    assert report["flatfield_maps"]["built_from"] == built
    assert sorted(p.name for p in run.iterdir() if p.name in WELLS) == ["B2"]
    assert out["ph_flatfield_objects"]["md5"] == info["md5"]
    build = run / "flatfield" / "build"
    held = {"folder": str(build), "bytes": sum(
        p.stat().st_size for p in build.rglob("*") if p.is_file())}
    assert held["bytes"] > 0 and report["flatfield_maps"]["build"] == held
    assert json.loads((run / f"ops_flatfield_objects_{PLATE}.json").read_text())["build"] == held


def test_the_report_gives_the_replaced_share_and_the_cells_carry_the_flag(one_well):
    """Item 1179: share and note per channel; the flag of every measured cell follows the map record."""
    run, _out, _fed = one_well
    _maps_held, info = _maps(run / "flatfield")
    report = json.loads((run / f"ops_flatfield_objects_{PLATE}.json").read_text())["channels"]
    for channel in CHANNELS:
        record = info["method"][channel]["replaced_blocks"]
        assert record["min_objects"] == ops_flatfield.FLAT_MIN_OBJECTS
        assert report[channel]["replaced_blocks"] == ops_flatfield.replaced_summary({"replaced_blocks": record})
        assert len(record["cells"]) == record["count"]
        assert ("sparse" in record.get("note", "")) == (record["needed"] < record["min_objects"])
    cells = _measured(run, "B2")
    expected = ops_flatfield.in_replaced_block(info, CHANNELS, cells["nucleus_centroid_y"],
                                               cells["nucleus_centroid_x"], (SIZE, SIZE))
    assert cells["flatfield_replaced"].astype("boolean").tolist() == expected.tolist()


def _md5(path):
    import hashlib

    return hashlib.md5(open(path, "rb").read()).hexdigest()


def test_the_maps_are_the_illumination_in_the_frame_of_each_camera(one_well):
    """Every map matches its known illumination, the moved A594 and AF750 files included.

    The fit reaches 2 of the 20 map cells of this small field, so it rounds
    the edge off by up to a tenth; the illumination itself varies by 25
    percent or more.
    """
    run, _out, _fed = one_well
    maps, info = _maps(run / "flatfield")
    for channel in CHANNELS:
        plane = ops_flatfield.flat_to_field(maps[channel].astype(np.float64), (SIZE, SIZE))
        true = _light(channel)
        inner = slice(16, SIZE - 16)
        ratio = (plane / true)[inner, inner]
        ratio = ratio / np.median(ratio)
        assert np.median(np.abs(ratio - 1)) < 0.03, channel
        assert np.abs(ratio - 1).max() < 0.10, channel
        assert true[inner, inner].min() / true.max() < 0.75


def test_the_registered_frame_matters(plate, one_well):
    """The sampled A594 objects lie at their position on the A594 camera, not on the DAPI camera."""
    run, _out, _fed = one_well
    tables = {c: pd.read_parquet(run / "flatfield" / f"objects_{PLATE}_{c}.parquet")
              for c in ("DAPI", "A594")}
    both = tables["DAPI"].merge(tables["A594"], on=["well", "site", "label"],
                                suffixes=("_dapi", "_a594"))
    assert len(both) > 4000
    assert (both["nucleus_cy_dapi"] - both["nucleus_cy_a594"]).median() == pytest.approx(SHIFT[0], abs=0.1)
    assert (both["nucleus_cx_dapi"] - both["nucleus_cx_a594"]).median() == pytest.approx(SHIFT[1], abs=0.1)


def _spread(cells, channel):
    """The 5th-95th percentile spread of an object mean over the field, background removed, / median."""
    compartment, _c = TABLE[channel]
    column = next(c for c in cells.columns
                  if c.lower() == f"{compartment}_channel_{CHANNELS.index(channel)}_mean_intensity"
                  or c.lower() == f"{compartment}_{channel.lower()}_mean_intensity")
    values = cells[column].to_numpy(float)
    ground = OFFSET if np.median(values) > 0.9 * OFFSET + 300 else 0.0
    values = values - ground
    low, high = np.percentile(values, [5, 95])
    return (high - low) / np.median(values)


def test_the_maps_are_used_to_segment_and_to_measure(one_well, plate, tmp_path):
    """The same md5 in the segmentation marker and the measurement options; with correction off
    the known illumination stays in the planes and in the measured intensities."""
    run, out, fed = one_well
    info = json.loads((run / "flatfield" / "flat_info.json").read_text())
    report = out["wells"]["B2"]["ph_fields"]
    assert report["ph_measure"]["flatfield"]["md5"] == info["md5"]
    assert report["provenance"]["segment_flatfield_md5"] == {
        c: info["md5"][c] for c in ("AF750", "DAPI")}

    off = tmp_path / "off"
    _out, raw_fed = _run(off, plate, ["B2"], ops_flatfield="none", ops_ph_segment_flatfield=False)
    assert not (off / "flatfield").exists()

    def unevenness(planes, role):
        """Corner over centre brightness of the objects in the last planes the model saw."""
        yy, xx = np.mgrid[:SIZE, :SIZE]
        radius = np.hypot(yy - SIZE / 2, xx - SIZE / 2)
        ratios = []
        for plane in [p for r, p in planes if r == role][-len(PLACED):]:
            top = plane > np.median(plane) + 0.15 * (plane.max() - np.median(plane))
            edge = np.median(plane[top & (radius > 180)]) - OFFSET
            ratios.append(edge / (np.median(plane[top & (radius < 70)]) - OFFSET))
        return float(np.mean(ratios))

    for role in ("nucleus", "cell"):
        assert unevenness(fed, role) == pytest.approx(1.0, abs=0.06)
        assert unevenness(raw_fed, role) < 0.8
    corrected, uncorrected = _measured(run, "B2"), _measured(off, "B2")
    for channel in CHANNELS:
        assert _spread(uncorrected, channel) > 0.3, channel
        assert _spread(corrected, channel) < 0.7 * _spread(uncorrected, channel), channel


def test_every_start_gives_the_same_maps_and_tables_byte_for_byte(one_well, plate, tmp_path):
    """A run of all wells, and a run of another single well, write the maps of the first run;
    the repeated well has the same masks and cell table."""
    run, _out, _fed = one_well
    first = json.loads((run / "flatfield" / "flat_info.json").read_text())
    for name, wells in (("every", list(WELLS)), ("first", ["A1"])):
        again = tmp_path / name
        _run(again, plate, wells)
        info = json.loads((again / "flatfield" / "flat_info.json").read_text())
        assert info["md5"] == first["md5"]
        assert info["built_from"]["tables"] == first["built_from"]["tables"]
        for channel in CHANNELS:
            assert (_maps(again / "flatfield")[0][channel].tobytes()
                    == _maps(run / "flatfield")[0][channel].tobytes())
    pd.testing.assert_frame_equal(_measured(tmp_path / "every", "B2"), _measured(run, "B2"),
                                  check_exact=True)
    for site in PLACED:
        paths = [ops_engine._ph_mask_paths(str(r), PLATE, "B2", {})[site]
                 for r in (run, tmp_path / "every")]
        one, two = (ops_engine._ph_read_masks(p) for p in paths)
        for key in ("nuclei", "cells"):
            assert one[key].tobytes() == two[key].tobytes()


def test_a_later_run_uses_the_recorded_maps(one_well, plate, tmp_path):
    """A second well on the same folder reads the maps and segments no sample."""
    run = _copied(one_well[0], tmp_path / "run")
    before = {p.name: p.stat().st_mtime_ns for p in (run / "flatfield").iterdir() if p.is_file()}
    out, fed = _run(run, plate, ["A2"])
    assert out["ph_flatfield"]["reused"] == str(run / "flatfield")
    assert "ph_flatfield_objects" not in out
    assert len([r for r, _p in fed if r == "nucleus"]) == len(PLACED)
    after = {p.name: p.stat().st_mtime_ns for p in (run / "flatfield").iterdir() if p.is_file()}
    assert before == after
    assert out["wells"]["A2"]["flatfield_maps"]["built_from"]["wells"] == list(WELLS)


def _recipe(run, plate, work):
    """The per-plate Funk recipe, called literally: one ``flat_nuclear`` run per channel.

    Base maps from ``ph_flatfield`` pixel maps of every channel, of the
    fields the run drew, which also give the camera offsets; then DAPI,
    A594, GFP and AF750 in turn, each run taking the folder of the run before
    it as ``ops_flatfield_maps``. The object tables are those the run wrote,
    renamed to the ``nucleus_*`` columns ``flat_nuclear`` reads. DAPI holds out
    24 drawn fields, the others none (a field that does not exist).
    """
    base = work / "pixel"
    _run(base, plate, list(WELLS), phases=("ph_flatfield",), ops_flatfield_build="phases",
         ops_flatfield_channel_fit="legacy",
         ops_flatfield_field_list=str(run / "flatfield" / "fields.json"))
    maps = base / "flatfield"
    for channel in ("DAPI", "A594", "GFP", "AF750"):
        compartment, centroid = TABLE[channel]
        table = pd.read_parquet(run / "flatfield" / f"objects_{PLATE}_{channel}.parquet")
        table = table.rename(columns={
            f"{centroid}_cy": "nucleus_cy", f"{centroid}_cx": "nucleus_cx",
            f"{compartment}_{channel.lower()}_mean_intensity":
                f"nucleus_{channel.lower()}_mean_intensity"})
        source = work / f"objects_{channel}.parquet"
        table.to_parquet(source)
        settings = {"plate": PLATE, "dst_root": str(work), "ops_flatfield_nuclear_channel": channel,
                    "ops_flatfield_nuclei": str(source), "ops_flatfield_maps": str(maps),
                    "ops_flatfield_nuclear_maps": str(work / f"step_{channel}"),
                    "ops_flatfield_map_grid": "lookup", "ops_flatfield_lookup": "zoom_endpoints",
                    "ops_flatfield_field_px": SIZE, "ops_flatfield_seed": 0}
        if channel != "DAPI":
            settings["ops_flatfield_holdout_fields"] = ["A1:999999"]
        ops_engine.run_ops(settings, phases=["flat_nuclear"])
        maps = work / f"step_{channel}" / PLATE
    return maps


def test_identical_tables_give_the_maps_of_the_flat_nuclear_recipe(one_well, plate, tmp_path):
    """Byte for byte, every channel: the run's maps equal the chain of ``flat_nuclear`` calls."""
    run, _out, _fed = one_well
    expected, recipe_info = _maps(_recipe(run, plate, tmp_path))
    found, info = _maps(run / "flatfield")
    for channel in CHANNELS:
        assert found[channel].dtype == expected[channel].dtype
        assert found[channel].tobytes() == expected[channel].tobytes(), channel
        assert info["md5"][channel] == recipe_info["md5"][channel], channel
        for key in ("offset", "lookup"):
            assert info["method"][channel][key] == recipe_info["method"][channel][key]


_CHILD = """
import sys
from pathlib import Path
from spacr import _mask_batches
from tests import test_run_builds_its_flat_maps_1216 as t
_mask_batches._wait_for_ram = lambda *args, **kwargs: 0.0
run, tiles, well = sys.argv[1:]
t._run(Path(run), Path(tiles), [well], phases=("ph_segment",), ops_flatfield_fields_per_well=9)
"""


def test_two_single_well_runs_started_together_share_one_build(plate, tmp_path):
    """Two processes on one folder: one builds, the other waits and uses the same maps.

    The wait for free RAM is off in both, so a full machine cannot run them into the time limit.
    """
    run = tmp_path / "run"
    run.mkdir()
    _place(str(run / "measurements.db"), ["A1", "B2"])
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONPATH": here}
    started = [subprocess.Popen([sys.executable, "-c", _CHILD, str(run), str(plate), well],
                                env=env, cwd=str(tmp_path), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True) for well in ("A1", "B2")]
    said = [p.communicate(timeout=600)[0] for p in started]
    assert [p.returncode for p in started] == [0, 0], said
    reports = [json.loads((run / w / "ops_report.json").read_text()) for w in ("A1", "B2")]
    assert sorted("built" in r["ph_flatfield"] for r in reports) == [False, True]
    maps = [r["flatfield_maps"] for r in reports]
    assert maps[0]["md5"] == maps[1]["md5"]
    assert maps[0]["built_from"] == maps[1]["built_from"]
    assert maps[0]["built_from"]["wells"] == list(WELLS)
    waited = ["another run is building the flat-field maps" in text for text in said]
    assert waited.count(True) <= 1
    if any(waited):
        assert "built" not in reports[waited.index(True)]["ph_flatfield"]


def test_a_run_that_finds_the_build_locked_says_that_it_waits(tmp_path, capsys):
    """The message is printed while the lock is held, and not when it is free."""
    import fcntl
    import threading

    lock = str(tmp_path / "flatfield.lock")
    with ops_engine._report_lock(lock, waiting="it waits"):
        pass
    assert "it waits" not in capsys.readouterr().out
    with open(lock, "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        entered = threading.Event()

        def enter():
            with ops_engine._report_lock(lock, waiting="it waits"):
                entered.set()

        thread = threading.Thread(target=enter)
        thread.start()
        assert not entered.wait(1.0)
        assert "it waits" in capsys.readouterr().out
        fcntl.flock(held, fcntl.LOCK_UN)
        assert entered.wait(10.0)
        thread.join()


def test_every_field_is_the_default_and_the_log_gives_the_cost(small, tmp_path, capsys):
    """A run of one well with the default takes all eight fields of both wells and says so first."""
    run = tmp_path / "run"
    _run(run, small, ["A1"], phases=("ph_segment",),
         ops_flatfield_fields_per_well=OPS_DEFAULTS["ops_flatfield_fields_per_well"])
    built = json.loads((run / "flatfield" / "flat_info.json").read_text())["built_from"]
    assert built["fields_per_well"] == "all"
    assert built["fields_by_well"] == {"A1": [0, 1, 2, 3], "A2": [0, 1, 2, 3]}
    said = capsys.readouterr().out
    assert "segments 8 of the 8 fields of 2 wells without correction" in said
    assert said.index("segments 8 of the 8 fields") < said.index("ph_segment: site")
    for wrong in (0, "most"):
        with pytest.raises(ValueError, match="must be 'all' or a number of at least 1"):
            _run(tmp_path / f"wrong{wrong}", small, ["A1"], ops_flatfield_fields_per_well=wrong)


class _Stopped(BaseException):
    """Stands for a killed run: no handler of the engine catches it."""


@pytest.mark.parametrize("where", ["in the second well", "between two maps",
                                   "before the pixel maps are recorded"])
def test_a_build_that_is_stopped_resumes_and_leaves_nothing_to_use(small, tmp_path, monkeypatch, where):
    """No map can be loaded after the stop; the next run completes the same maps as an undisturbed one."""
    settings = {"phases": ("ph_segment",), "ops_flatfield_fields_per_well": "all"}
    if where.startswith("before"):
        settings["ops_flatfield_channel_fit"] = {"GFP": "pixel_median"}
    _run(tmp_path / "whole", small, ["A1"], **settings)
    calls = []
    with monkeypatch.context() as patch:
        if where == "in the second well":
            kept = ops_engine._ph_fields

            def fields(db, plate, well, *rest, **named):
                if well == "A2":
                    raise _Stopped
                return kept(db, plate, well, *rest, **named)

            patch.setattr(ops_engine, "_ph_fields", fields)
        elif where == "between two maps":
            save = ops_flatfield.save_flat_map

            def saving(*rest, **named):
                calls.append(1)
                if len(calls) == 3:
                    raise _Stopped
                return save(*rest, **named)

            patch.setattr(ops_flatfield, "save_flat_map", saving)
        else:
            patch.setattr(ops_flatfield, "_write_flat_info",
                          lambda *_rest: (_ for _ in ()).throw(_Stopped()))
        with pytest.raises(_Stopped):
            _run(tmp_path / "run", small, ["A1"], **settings)
    folder = tmp_path / "run" / "flatfield"
    for channel in ("DAPI", "A594", "AF750"):
        with pytest.raises((ValueError, FileNotFoundError), match="pending|no flat_info.json"):
            ops_flatfield.load_flat_maps(str(folder), [channel])

    registered = []
    kept_register = ops_engine._ph_register_well_files
    monkeypatch.setattr(ops_engine, "_ph_register_well_files", lambda db, plate, well, *rest: (
        registered.append((well, os.path.join("flatfield", "build") in db)), kept_register(db, plate, well, *rest))[1])
    _run(tmp_path / "run", small, ["A1"], **settings)
    again = [well for well, sampled in registered if sampled]
    assert again == {"in the second well": ["A2"], "between two maps": [],
                     "before the pixel maps are recorded": ["A1", "A2"]}[where]
    whole, info = _maps(tmp_path / "whole" / "flatfield")
    found, resumed = _maps(folder)
    for channel in CHANNELS:
        assert found[channel].tobytes() == whole[channel].tobytes(), channel
    assert resumed["md5"] == info["md5"] and not resumed["pending"]
    assert resumed["built_from"]["tables"] == info["built_from"]["tables"]
    assert not (folder / ops_flatfield.FLAT_WRITING).exists()


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """Two wells of four fields each."""
    return _write_plate(tmp_path_factory.mktemp("small") / "tiles", sites=4, wells=("A1", "A2"))


def test_too_few_objects_are_refused(small, tmp_path):
    """One field per well cannot support the fit: a message with the numbers, no map, no raw run."""
    with pytest.raises(ValueError, match="cannot be built from .* objects in 2 fields"):
        _run(tmp_path / "run", small, ["A1"], ops_flatfield_fields_per_well=1,
             ops_flatfield_sigma_px=8.0)
    assert not (tmp_path / "run" / "A1" / "phenotype_masks").exists()


@pytest.mark.parametrize("empty", ["corner", "centre"])
def test_an_empty_corner_builds_and_an_empty_centre_is_refused(small, tmp_path, monkeypatch, empty):
    """Item 1179: the dark corner of a camera holds no object; its blocks take the nearest supported value."""
    measured = ops_engine._ph_object_means
    middle = 0 if empty == "corner" else SIZE / 2

    def spread(task):
        """The field's objects at 4,000 even positions, none within 100 px of the empty place."""
        result = measured(task)
        rng = np.random.default_rng(task["site"])
        for channel, (_compartment, centroid) in TABLE.items():
            y, x = rng.uniform(0, SIZE - 1, (2, 4000))
            far = np.hypot(y - middle, x - middle) > 100
            table = result["tables"][channel]
            table = table.iloc[rng.integers(0, len(table), int(far.sum()))].reset_index(drop=True)
            result["tables"][channel] = table.assign(**{f"{centroid}_cy": y[far], f"{centroid}_cx": x[far]})
        return result

    monkeypatch.setattr(ops_engine, "_ph_object_means", spread)
    run = tmp_path / "run"
    settings = {"ops_flatfield_fields_per_well": 4, "ops_flatfield_sigma_px": 16.0,
                "ops_flatfield_centre_cells": 4}
    if empty == "centre":
        with pytest.raises(ValueError, match="cannot be built from .* 0.0 objects within reach"):
            _run(run, small, ["A1"], phases=("ph_segment",), **settings)
        return
    # The hole is over 5 % of this small field; that limit has its own test (item 1180).
    with pytest.raises(ValueError, match="of the field has too few objects"):
        _run(tmp_path / "limit", small, ["A1"], phases=("ph_segment",), **settings)
    monkeypatch.setattr(ops_engine, "_PH_OWN_MAP_REPLACED_PCT", 50.0)
    _run(run, small, ["A1"], phases=("ph_segment",), **settings)
    maps, info = _maps(run / "flatfield")
    for channel in CHANNELS:
        method = info["method"][channel]
        record = json.loads((run / "flatfield" / f"flat_{PLATE}_{channel}.json").read_text())
        assert record["least_support"] < 0.01 and record["centre_support"] > 6
        assert [0, 0] in method["replaced_blocks"]["cells"] and np.isfinite(maps[channel]).all()


def _copied(source, folder):
    """A copy of tiles or of a run folder that a test may change."""
    import shutil

    shutil.copytree(source, folder)
    return folder


def _record(run):
    """``built_from`` and ``pixel_sample`` of a run's maps."""
    info = json.loads((run / "flatfield" / "flat_info.json").read_text())
    return info["built_from"], info.get("pixel_sample")


def test_a_damaged_file_is_replaced_from_the_same_well_and_counted(small, tmp_path):
    """A truncated file of a well the run never names: another field of that well is drawn with
    the same seed, whichever well starts; the maps equal those of the two starts."""
    drawn = ops_flatfield.choose_flat_fields([("A2", s) for s in range(4)], 2, 0)
    tiles = _copied(small, tmp_path / "tiles")
    broken = next(tiles.glob(f"*_A2_AF750_Site-{drawn[0][1]}.tif"))
    broken.write_bytes(broken.read_bytes()[:400])
    md5 = []
    for well in ("A1", "A2"):
        run = tmp_path / well
        _place_usable(run, well, drawn[0][1])
        settings = dict(ops_flatfield_fields_per_well=2, ops_flatfield_sigma_px=48.0,
                        ops_max_failed_field_share=1.0)
        _run(run, tiles, [well], phases=("ph_segment",), **settings)
        built, pixel = _record(run)
        rest = [("A2", s) for s in range(4) if ("A2", s) not in drawn]
        extra = ops_flatfield.choose_flat_fields(rest, 1, 0)
        assert built["fields_by_well"]["A2"] == sorted([drawn[1][1], extra[0][1]])
        assert (built["n_left_out"], built["n_replaced"]) == (1, 1)
        assert broken.name in built["fields_left_out"]["A2"][str(drawn[0][1])]
        assert pixel["n_left_out"] == 1 and list(pixel["fields_left_out"]) == ["A2"]
        md5.append(json.loads((run / "flatfield" / "flat_info.json").read_text())["md5"])
    assert md5[0] == md5[1]


def test_the_number_of_workers_changes_no_byte(small, tmp_path):
    """Pixel maps, object maps, tables and records with ``n_workers`` 1 and 3, one file unreadable."""
    drawn = ops_flatfield.choose_flat_fields([("A2", s) for s in range(4)], 2, 0)
    tiles = _copied(small, tmp_path / "tiles")
    broken = next(tiles.glob(f"*_A2_AF750_Site-{drawn[0][1]}.tif"))
    broken.write_bytes(broken.read_bytes()[:400])
    held, reports = [], []
    for workers in (1, 3):
        run = tmp_path / f"workers{workers}"
        _place_usable(run, "A1", drawn[0][1])
        out, _fed = _run(run, tiles, ["A1"], phases=("ph_segment",), n_workers=workers,
                         ops_flatfield_fields_per_well=2, ops_flatfield_sigma_px=48.0)
        info = json.loads((run / "flatfield" / "flat_info.json").read_text())
        assert info.pop("built") and info["pixel_sample"]["n_left_out"] == 1
        assert out["ph_flatfield"]["workers"] == out["ph_flatfield_objects"]["workers"] == workers
        held.append({p.name: _md5(p) for p in (run / "flatfield").iterdir()
                     if p.is_file() and p.name != "flat_info.json"})
        reports.append((info, {k: v for k, v in out["ph_flatfield"].items()
                               if k not in ("built", "workers", "seconds")}))
    assert len(held[0]) >= 2 * len(CHANNELS)
    assert held[0] == held[1]
    assert reports[0] == reports[1]


def _place_usable(run, well, broken):
    """Place the two wells, without the damaged field of A2."""
    run.mkdir()
    db = str(run / "measurements.db")
    _place(db, ["A1", "A2"])
    if broken in PLACED:
        rows = read_table(db, "ops_phenotype")
        write_table(db, "ops_phenotype", rows[~((rows["well"] == "A2")
                                                & (rows["site"] == broken))])


def test_a_well_without_one_usable_field_stops_the_run(small, tmp_path):
    """Every file of well A2 truncated: the run stops and names the well and a file."""
    tiles = _copied(small, tmp_path / "tiles")
    for path in tiles.glob("*_A2_A594_*.tif"):
        path.write_bytes(path.read_bytes()[:400])
    with pytest.raises(ValueError, match="well A2, but none of its 4 fields can be used"):
        _run(tmp_path / "run", tiles, ["A1"], ops_flatfield_fields_per_well=2)


@pytest.mark.parametrize("listed", ["table", "file"])
def test_a_field_listed_as_excluded_is_not_used(small, tmp_path, listed):
    """A row of ``ops_field_exclusions`` or of ``ops_raw_exclusions_file`` keeps its field out of
    both samples, in a well the run does not name; another field is drawn."""
    drawn = ops_flatfield.choose_flat_fields([("A2", s) for s in range(4)], 2, 0)
    site = drawn[0][1]
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    _place(db, ["A1"])
    extra, reason = {}, "listed by a test"
    if listed == "table":
        ops_engine._replace_well_rows(db, "ops_field_exclusions", pd.DataFrame([{
            "plate": PLATE, "well": "A2", "phase": "phenotype", "cycle": 0, "site": site,
            "channel": "A594", "path": "x.tif", "kind": "truncated", "reason": reason,
            "source": "preflight"}])[list(ops_engine._EXCLUSION_COLUMNS)], PLATE, "A2")
    else:
        rows = tmp_path / "damaged.csv"
        rows.write_text("well,phase,site,channel,reason\n"
                        f"A2,phenotype,{site},A594,{reason}\n")
        extra["ops_raw_exclusions_file"] = str(rows)
        reason = f"ops_raw_exclusions_file row 1: {reason}"
    _run(run, small, ["A1"], phases=("ph_segment",), ops_flatfield_fields_per_well=2,
         ops_flatfield_sigma_px=48.0, **extra)
    built, pixel = _record(run)
    assert built["fields_left_out"] == {"A2": {str(site): reason}}
    assert site not in built["fields_by_well"]["A2"] and len(built["fields_by_well"]["A2"]) == 2
    assert pixel["fields_left_out"] == built["fields_left_out"]


def test_a_placed_well_without_images_is_recorded(small, tmp_path, capsys):
    """The maps are fitted on the wells with tiles; the record and the log name the other."""
    run = tmp_path / "run"
    run.mkdir()
    _place(str(run / "measurements.db"), ["A1", "B1"])
    _run(run, small, ["A1"], phases=("ph_segment",), ops_flatfield_fields_per_well="all")
    built = json.loads((run / "flatfield" / "flat_info.json").read_text())["built_from"]
    assert built["wells"] == ["A1", "A2"] and built["wells_without_images"] == ["B1"]
    assert "without wells ['B1']" in capsys.readouterr().out


def test_a_field_the_registration_rejects_is_left_out_and_recorded(small, tmp_path):
    """Noise in place of one A594 file: that field gives no object, the record says why."""
    tiles = _copied(small, tmp_path / "tiles")
    noise = np.random.default_rng(3).integers(0, 4000, (SIZE, SIZE)).astype(np.uint16)
    tifffile.imwrite(next(tiles.glob("*_A2_A594_Site-2.tif")), noise)
    run = tmp_path / "run"
    _run(run, tiles, ["A1"], phases=("ph_segment",), ops_flatfield_fields_per_well="all")
    built = json.loads((run / "flatfield" / "flat_info.json").read_text())["built_from"]
    assert list(built["fields_left_out"]) == ["A2"] and list(built["fields_left_out"]["A2"]) == ["2"]
    assert built["fields_left_out"]["A2"]["2"].startswith("registration rejected: A594 ncc_after")
    assert built["fields_by_well"]["A2"] == [0, 1, 3]
    assert (built["n_left_out"], built["n_replaced"]) == (1, 0)


def test_an_explicit_maps_folder_is_used_as_it_is(small, tmp_path):
    """``ops_flatfield_maps`` set: nothing is built, the run divides by those maps."""
    given = tmp_path / "given"
    _run(given, small, ["A1"], phases=("ph_flatfield",), ops_flatfield_build="phases",
         ops_flatfield_channel_fit="legacy")
    folder = given / "flatfield"
    before = {p.name: _md5(p) for p in folder.iterdir() if p.is_file()}
    run = tmp_path / "run"
    out, _fed = _run(run, small, ["A1"], ops_flatfield_maps=str(folder))
    assert "ph_flatfield" not in out and not (run / "flatfield").exists()
    md5 = json.loads((folder / "flat_info.json").read_text())["md5"]
    assert out["wells"]["A1"]["ph_fields"]["ph_measure"]["flatfield"]["md5"] == md5
    assert "flatfield_maps" not in out["wells"]["A1"]
    assert before == {p.name: _md5(p) for p in folder.iterdir() if p.is_file()}


def test_the_old_value_builds_nothing_by_itself(small, tmp_path):
    """``'phases'``: without the named phases the exact correction refuses, as before."""
    with pytest.raises(FileNotFoundError, match="flat_info.json"):
        _run(tmp_path / "run", small, ["A1"], ops_flatfield_build="phases")
    with pytest.raises(ValueError, match="ops_flatfield_build must be one of"):
        _run(tmp_path / "other", small, ["A1"], ops_flatfield_build="always")


def test_no_nucleus_of_a_cell_counts_as_its_cytoplasm():
    """The cytoplasm mean leaves out every label of the nucleus mask, a second nucleus included.

    With ``ops_ph_extra_nuclei`` ``'drop_exclude'`` (item 1214 G8) the second
    nucleus of a cell stays in the nucleus mask under a label of its own.
    """
    cells = np.zeros((40, 40), np.int32)
    cells[5:35, 5:35] = 1
    nuclei = np.zeros_like(cells)
    nuclei[10:15, 10:15] = 1
    nuclei[22:27, 22:27] = 2
    image = np.where(nuclei > 0, 5000.0, 100.0)
    table = ops_flatfield.field_object_means(image, nuclei, cells, well="A1", site=0,
                                             channel="GFP", compartment="cytoplasm")
    row = table[table["label"] == 1].iloc[0]
    assert row["cytoplasm_gfp_mean_intensity"] == 100.0
    largest = ops_flatfield.field_object_means(image, nuclei, cells, well="A1", site=0,
                                               channel="DAPI", compartment="nucleus")
    assert list(largest["label"]) == [1]


def _write_two_acquisitions(folder):
    """Two wells laid out as Funk plate B: a first acquisition with a DAPI-GFP-A594 stack, and a
    second, moved one with A594 again and AF750, each a file of its own. The two A594 images
    have a different light."""
    for name in ("first", "second"):
        (folder / name).mkdir(parents=True)
    for well in ("A1", "A2"):
        for site in range(SITES):
            noise = np.random.default_rng([8, WELLS.index(well), site])
            truth = _truth(well, site)
            seen = {}
            for name in (*CHANNELS, "A594@1"):
                plane = truth[name.split("@")[0]]
                if name in ("A594@1", "AF750"):
                    plane = np.roll(plane, (-SHIFT[0], -SHIFT[1]), axis=(0, 1))
                seen[name] = np.clip(OFFSET + _light(name) * plane
                                     + noise.normal(0, 2, plane.shape), 0, None).astype(np.uint16)
            tifffile.imwrite(folder / "first" / f"20X_DAPI-GFP-A594_{well}_DAPI-GFP-A594_Site-{site}.tif",
                             np.stack([seen[c] for c in ("DAPI", "GFP", "A594")]))
            for name in ("A594@1", "AF750"):
                channel = name.split("@")[0]
                tifffile.imwrite(folder / "second" / f"20X_A594-AF750_{well}_{channel}_Site-{site}.tif",
                                 seen[name])
    return folder


@pytest.mark.parametrize("named", ["", "AF750"])
def test_a_channel_imaged_twice_keeps_the_light_of_the_acquisition_it_is_measured_in(tmp_path, named):
    """Funk plate B: the A594 map comes from the first acquisition only, AF750 from the second.

    ``ops_ph_secondary_channels`` empty and ``AF750`` give the same maps.
    """
    tiles = _write_two_acquisitions(tmp_path / "tiles")
    run = tmp_path / "run"
    _run(run, tiles, ["A2"], ops_ph_secondary_channels=named, ops_ph_acquisitions={
        "first": "DAPI,GFP,A594", "second": "AF750", "register_on": "A594"})
    maps, info = _maps(run / "flatfield")
    assert set(maps) == set(CHANNELS)
    built = info["built_from"]
    assert built["channel_acquisitions"] == {"DAPI": "first", "GFP": "first", "A594": "first",
                                             "AF750": "second"}
    assert built["channel_files"]["A594"] == ["DAPI-GFP-A594"]
    assert built["channel_files"]["AF750"] == ["AF750"]
    assert built["fields_of_other_acquisitions"] == {}

    def worst(channel, light):
        inner = slice(16, SIZE - 16)
        plane = ops_flatfield.flat_to_field(maps[channel].astype(np.float64), (SIZE, SIZE))
        ratio = (plane / _light(light))[inner, inner]
        return np.abs(ratio / np.median(ratio) - 1).max()

    for channel in CHANNELS:
        assert worst(channel, channel) < 0.12, channel
    assert worst("A594", "A594@1") > 0.25

    tables = {c: pd.read_parquet(run / "flatfield" / f"objects_{PLATE}_{c}.parquet")
              for c in CHANNELS}
    keys = ["well", "site", "label"]
    first = tables["DAPI"].merge(tables["A594"], on=keys, suffixes=("_a", "_b"))
    assert np.abs(first["nucleus_cy_a"] - first["nucleus_cy_b"]).max() < 1e-6
    second = tables["GFP"].merge(tables["AF750"], on=keys, suffixes=("_a", "_b"))
    assert (second["cell_cy_a"] - second["cell_cy_b"]).median() == pytest.approx(SHIFT[0], abs=0.1)
    assert (second["cell_cx_a"] - second["cell_cx_b"]).median() == pytest.approx(SHIFT[1], abs=0.1)


@pytest.mark.parametrize("measured", [[], ["GFP"]])
def test_a_reimaged_channel_takes_the_light_of_the_file_it_is_measured_from(tmp_path, measured):
    """Funk plates D, F and 025A: a DAPI-GFP stack, A594, AF750 and a later folder of GFP again.

    The GFP map has the light of the stack by default and of the re-image when
    ``ops_ph_reimage_measure`` names GFP; the other channels keep their maps.
    """
    tiles = tmp_path / "tiles"
    _write_plate(tiles / "main")
    (tiles / "again").mkdir()
    for well in WELLS:
        for site in range(SITES):
            noise = np.random.default_rng([8, WELLS.index(well), site])
            plane = np.roll(_truth(well, site)["GFP"], (-SHIFT[0], -SHIFT[1]), axis=(0, 1))
            tifffile.imwrite(tiles / "again" / f"20X_GFP_{well}_GFP_Site-{site}.tif", np.clip(
                OFFSET + _light("GFP@1") * plane + noise.normal(0, 2, plane.shape), 0, None
                ).astype(np.uint16))
    run = tmp_path / "run"
    _run(run, tiles, ["A2"], ops_ph_reimage_measure=measured, ops_ph_acquisitions={
        "main": "DAPI,GFP,A594,AF750", "again": "GFP", "reimage": "again"})
    maps, info = _maps(run / "flatfield")
    assert set(maps) == set(CHANNELS)
    used = "again" if measured else "main"
    assert info["built_from"]["channel_acquisitions"] == {
        "DAPI": "main", "GFP": used, "A594": "main", "AF750": "main"}

    def worst(channel, light):
        inner = slice(16, SIZE - 16)
        plane = ops_flatfield.flat_to_field(maps[channel].astype(np.float64), (SIZE, SIZE))
        ratio = (plane / _light(light))[inner, inner]
        return np.abs(ratio / np.median(ratio) - 1).max()

    right, wrong = ("GFP@1", "GFP") if measured else ("GFP", "GFP@1")
    for channel, light in {"DAPI": "DAPI", "A594": "A594", "AF750": "AF750", "GFP": right}.items():
        assert worst(channel, light) < 0.12, channel
    assert worst("GFP", wrong) > 0.2


def test_a_field_that_takes_a_channel_from_another_acquisition_is_not_used():
    """Its light is another one; a ``<channel>@<n>`` file alone does not count as the channel."""
    first = {"DAPI-GFP-A594": "/t/first/a.tif"}
    second = {"A594@1": "/t/second/b.tif", "AF750": "/t/second/c.tif"}
    files = {0: {**first, **second}, 1: {**first, **second},
             2: {"DAPI-GFP": "/t/first/d.tif", **second},
             3: {"DAPI-GFP": "/t/first/d.tif", "A594": "/t/second/b.tif",
                 "AF750": "/t/second/c.tif"}}
    settings = {"phenotype_source": "/t", "ops_ph_acquisitions": {
        "first": "DAPI,GFP,A594", "second": "AF750", "register_on": "A594"}}
    pool, origins = ops_engine._ph_plate_pool({"A1": {0: files}}, CHANNELS, settings)
    assert pool == [("A1", 0), ("A1", 1)]
    assert origins["fields_of_other_acquisitions"] == {"A1": [3]}
    assert origins["channel_acquisitions"]["A594"] == "first"


def test_the_default_and_the_replay_of_older_files():
    """The run builds its maps by default; an older file keeps the named phases."""
    assert OPS_DEFAULTS["ops_flatfield_build"] == "auto"
    assert OPS_DEFAULTS["ops_flatfield_maps"] is None
    row = next(v for v, keys in DEFAULT_CHANGES.items() if "ops_flatfield_build" in keys)
    assert SETTINGS_SCHEMA_VERSION >= row
    assert DEFAULT_CHANGES[row] == {"ops_flatfield_build": "phases",
                                     "ops_flatfield_lookup": "block_centre",
                                    "ops_flatfield_map_grid": "block_centre"}
    old = {"plate": "P1"}
    _fold_older_defaults(old, row - 1)
    assert old["ops_flatfield_build"] == "phases"
    new = {"plate": "P1"}
    _fold_older_defaults(new, row)
    assert "ops_flatfield_build" not in new
    for key in ("ops_flatfield_build", "ops_flatfield_fields_per_well", "ops_flatfield_maps"):
        assert len(OPS_TOOLTIPS[key]) <= 600


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
