"""The SBS pixels go into the SBS image store, byte-identical to the tiles (1.6.0.2).

The decode phase writes every cycle x channel plane of each field into the
store the SBS masks use (``sbs/fov.ome.zarr``; ``images/sbs.ome.zarr`` in
the v2 layout), keeps the tiles by default, and decodes exactly as without
it. ``spacr convert sbs-to-zarr`` stores the pixels of a run processed
without them and checks each plane against its tile.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
zarr = pytest.importorskip("zarr")

from spacr import ops_engine
from spacr.image_store import field_key
from tests.test_a_nucleus_is_assigned_from_its_library_matched_reads import (  # noqa: F401
    _decode, well)


def _tiles(raw):
    """``c<cycle>_<channel> -> plane`` of site 0, read straight from the tiles."""
    out = {}
    stack = tifffile.imread(raw / "c1" / "10X_c1_A1_DAPI-CY3-A594-CY5-CY7_Site-0.tif")
    for index, name in enumerate(["DAPI", "CY3", "A594", "CY5", "CY7"]):
        out[f"c1_{name}"] = stack[index]
    for cycle in (2, 3, 4):
        for path in sorted((raw / f"c{cycle}").glob("*.tif")):
            name = path.name.split("_")[3]
            out[f"c{cycle}_{name}"] = tifffile.imread(path)
    return out


def _stored(store):
    group = zarr.open_group(str(store), mode="r")
    entry = [e for e in _ledger(store) if e.get("image")][-1]
    image = np.asarray(group[field_key("A1", 0)]["0"][...])
    return dict(zip(entry["source_channels"], image.reshape((-1,) + image.shape[-2:])))


def _ledger(store):
    import json

    with open(os.path.join(store, "spacr_commits.jsonl"), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _same_planes(store, raw):
    tiles, stored = _tiles(raw), _stored(store)
    assert sorted(stored) == sorted(tiles)
    for name, plane in tiles.items():
        assert stored[name].dtype == plane.dtype and np.array_equal(stored[name], plane), name


def test_decode_stores_every_sbs_plane_byte_identical_and_keeps_the_tiles(well):
    settings, db = well
    raw = os.path.dirname(settings["genotype_source"] + "/")
    report, table = _decode(settings, db)
    store = os.path.join(settings["dst_root"], "sbs", "fov.ome.zarr")
    _same_planes(store, __import__("pathlib").Path(raw))
    assert len(list(__import__("pathlib").Path(raw).rglob("*.tif"))) == 4 * 3 + 1


def test_decode_values_do_not_depend_on_storing_the_pixels(well, tmp_path):
    settings, db = well
    _report, with_pixels = _decode(settings, db)
    import shutil

    shutil.rmtree(os.path.join(settings["dst_root"], "sbs"))
    _report, without = _decode(settings, db, ops_sbs_store_pixels="raw")
    assert not os.path.exists(os.path.join(settings["dst_root"], "sbs", "fov.ome.zarr"))
    import pandas as pd

    pd.testing.assert_frame_equal(with_pixels, without, check_exact=True)


def test_a_v2_run_stores_the_sbs_pixels_in_images(well):
    settings, db = well
    _decode(settings, db, output_layout="v2")
    store = os.path.join(settings["dst_root"], "images", "sbs.ome.zarr")
    _same_planes(store, __import__("pathlib").Path(settings["genotype_source"]))
    assert not os.path.exists(os.path.join(settings["dst_root"], "sbs"))


def test_the_converter_stores_a_processed_run_and_checks_every_plane(well):
    settings, db = well
    _decode(settings, db, ops_sbs_store_pixels="raw")
    from spacr.__main__ import main

    assert main(["convert", "sbs-to-zarr", settings["dst_root"]]) == 0
    store = os.path.join(settings["dst_root"], "sbs", "fov.ome.zarr")
    _same_planes(store, __import__("pathlib").Path(settings["genotype_source"]))
    again = ops_engine.sbs_to_zarr(settings["dst_root"], settings=settings)
    assert again["wells"]["A1"]["skipped"] == 1 and again["wells"]["A1"]["compared"] == 17


def test_keep_raw_off_deletes_the_tiles_of_a_verified_field(well):
    settings, db = well
    _decode(settings, db, ops_sbs_store_pixels="store")
    store = os.path.join(settings["dst_root"], "sbs", "fov.ome.zarr")
    assert len(_stored(store)) == 17
    assert not list(__import__("pathlib").Path(settings["genotype_source"]).rglob("*.tif"))


def test_the_converter_stores_a_processed_v2_run_in_images(well):
    """A v2 run processed without the pixels: the converter reads its run
    record under measurements/run/ and writes images/sbs.ome.zarr only."""
    settings, db = well
    _decode(settings, db, ops_sbs_store_pixels="raw", output_layout="v2")
    root = settings["dst_root"]
    assert not os.path.exists(os.path.join(root, "images", "sbs.ome.zarr",
                                           "spacr_commits.jsonl"))
    report = ops_engine.sbs_to_zarr(root)
    store = os.path.join(root, "images", "sbs.ome.zarr")
    assert report["store"] == store and report["wells"]["A1"]["compared"] == 17
    _same_planes(store, __import__("pathlib").Path(settings["genotype_source"]))
    assert not os.path.exists(os.path.join(root, "sbs"))


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
