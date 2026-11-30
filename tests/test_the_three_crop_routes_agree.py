"""The same objects, cut three ways, must be the same images.

spaCR can produce a set of single-object crops by three routes:

* `measure_crop`, during a Measure run;
* streaming from the ARRAY, reading the object masks in the merged stacks;
* streaming from the DATABASE, reading the coordinate columns.

If they disagree, an annotation made against one set does not describe the
images a model is then trained on, and the label noise that introduces is
invisible: nothing errors, the numbers just get quietly worse.

WHAT IS AND IS NOT COMPARABLE. The database stores coordinates, so its route
can only ever produce a BOUNDING BOX. The array route has the mask and can cut
to the object. The two are therefore comparable only with
``bounding_box=True``, and this file pins that rather than leaving it to be
rediscovered.

Instruction 338. The routes share `measure._save_object_crop`, so identical
bytes are a property of the code rather than a coincidence; that sharing is
what these tests defend.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile

import numpy as np
import pandas as pd
import pytest

from spacr.annotation_dataset import generate_annotation_dataset


@pytest.fixture
def plate(tmp_path):
    """A one-field plate with two objects, reachable by both routes."""
    merged = tmp_path / "merged"
    merged.mkdir()
    (tmp_path / "measurements").mkdir()

    stack = np.zeros((48, 48, 4), dtype=np.uint16)
    stack[6:16, 6:16, 0] = 900          # object 1, bright in channel 0
    stack[6:16, 6:16, 3] = 1
    stack[28:40, 28:40, 1] = 700        # object 2, bright in channel 1
    stack[28:40, 28:40, 3] = 2
    np.save(merged / "plate1_A01_1_1.npy", stack)
    from spacr.crops import MERGED_LAYOUT_SIDECAR

    (merged / MERGED_LAYOUT_SIDECAR).write_text(json.dumps({
        "version": 1, "intensity_channels": [0, 1, 2], "mask_plane_order": ["cell"],
        "mask_dims": {"cell": 3}}))

    # The coordinate columns a Measure run would have written, in the spaCR store (item 1076:
    # a legacy measurements.db is refused by the generator).
    from spacr import store

    folder = str(tmp_path / "measurements")
    store.write_table(folder, "cell", pd.DataFrame({
        "plateID": ["plate1", "plate1"],
        "rowID": ["r1", "r1"],
        "columnID": ["c1", "c1"],
        "fieldID": ["1", "1"],
        "objectID": [1, 2],
    }), plate="plate1", well="A01", sort_by=None)
    store.register(folder)
    return tmp_path


def _twin(plate, tmp_path):
    """A copy of the plate: the first set written in a legacy-database project hides its
    measurements.db tables from the engine, so the database route runs on its own copy."""
    twin = tmp_path / "twin"
    shutil.copytree(plate, twin)
    return twin


def _run(plate, source, dst):
    return generate_annotation_dataset({
        "src": str(plate), "stream_source": source, "object_array": "cell",
        "channel_arrays": [0, 1, 2], "bounding_box": True,
        "dst": str(dst),
    })


def _shown(plate, report):
    """Every crop of the generated set as the store view shows it, keyed by object id."""
    from spacr.annotation_dataset import CropSetSource

    source = CropSetSource(str(plate), report["set"])
    return {r["object_id"]: source.get({"object_id": r["object_id"]}).tobytes() for r in source.rows()}


@pytest.mark.parametrize("route, folder", [("array", "a"), ("database", "d")])
def test_each_route_finds_both_objects(plate, tmp_path, route, folder):
    report = _run(plate, route, tmp_path / folder)
    assert report["written"] == 2, report.get("trouble")


def test_the_two_streaming_routes_produce_the_same_images(plate, tmp_path):
    """THE CLAIM INSTRUCTION 338 IS ABOUT, now for crop sets (item 1076): same objects, same pixels."""
    twin = _twin(plate, tmp_path)
    from_array = _shown(plate, _run(plate, "array", tmp_path / "a"))
    from_database = _shown(twin, _run(twin, "database", tmp_path / "d"))
    assert set(from_array) == set(from_database), "the two routes selected different objects"
    assert from_array and from_array == from_database


def test_each_route_registers_its_own_set(plate, tmp_path):
    """Two sets in one project must not collide: the second would otherwise replace the first."""
    from spacr.crop_store import crop_set_names

    first = _run(plate, "array", tmp_path / "a")["set"]
    second = _run(plate, "array", tmp_path / "b")["set"]
    assert (first, second) == ("annotation_1", "annotation_2")
    assert crop_set_names(str(plate)) == ["annotation_1", "annotation_2"]


def test_the_registered_rows_point_at_fields_that_exist(plate, tmp_path):
    """A set naming a field that is not there is worse than no set."""
    from spacr.crop_store import read_crop_set

    report = _run(plate, "array", tmp_path / "a")
    rows = read_crop_set(str(plate), report["set"])
    assert rows and all((plate / "merged" / r["source_field"]).is_file() for r in rows)


def test_filtration_reaches_both_routes(plate, tmp_path):
    """"the same filtration criteria" is half of the parity claim, so a filter
    that only one route honoured would break it silently."""
    settings = {"src": str(plate), "object_array": "cell",
                "channel_arrays": [0, 1, 2], "bounding_box": True,
                "max_objects": 1}
    twin = _twin(plate, tmp_path)
    from_array = generate_annotation_dataset(
        {**settings, "stream_source": "array", "dst": str(tmp_path / "a")})
    from_database = generate_annotation_dataset(
        {**settings, "src": str(twin), "stream_source": "database", "dst": str(tmp_path / "d")})
    assert from_array["written"] == from_database["written"] == 1


def test_a_filter_that_keeps_nothing_says_so(plate, tmp_path):
    report = generate_annotation_dataset({
        "src": str(plate), "stream_source": "array", "object_array": "cell",
        "dst": str(tmp_path / "a"), "max_objects": 0, "wells": ["nowhere"]})
    assert report["written"] == 0
    assert report["table"] == "" and report["set"] == ""
    assert "filtered out" in " ".join(report["trouble"])


def test_a_database_with_no_such_object_says_so(plate, tmp_path):
    report = generate_annotation_dataset({
        "src": str(plate), "stream_source": "database",
        "object_array": "pathogen", "dst": str(tmp_path / "d")})
    assert report["written"] == 0
    assert "no pathogen rows" in " ".join(report["trouble"])




def test_the_database_route_is_always_a_bounding_box(plate, tmp_path):
    """It has coordinates and no mask, so asking it to cut to the object is a request it cannot
    honour; the set records a box either way."""
    from spacr.crop_store import read_crop_set

    twin = _twin(plate, tmp_path)
    for flag, name, where in ((True, "box", plate), (False, "cut", twin)):
        report = generate_annotation_dataset({
            "src": str(where), "stream_source": "database", "set_name": name,
            "object_array": "cell", "channel_arrays": [0, 1, 2], "bounding_box": flag})
        assert not any(r["zero_outside"] for r in read_crop_set(str(where), report["set"]))
    assert _shown(plate, {"set": "box"}) == _shown(twin, {"set": "cut"})
    assert len(_shown(plate, {"set": "box"})) == 2
