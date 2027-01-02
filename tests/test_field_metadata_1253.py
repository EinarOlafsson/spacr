"""Item 1253 (L3): ``fov.ome.zarr`` says what its tables were measured on.

The rescued cells become label images of their field and the registration
shift of a second acquisition becomes a coordinate transformation, without a
stored pixel or an existing label changing. scipy and napari, given only the
metadata, must put the stored planes where spaCR measured them.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("zarr")
pytest.importorskip("pyarrow")

from scipy import ndimage

from spacr import image_store, ops_engine, ops_field_store
from spacr.cli_store import main as store_main
from spacr.image_store import (_stack_writer, _write_stack_field, field_key, read_labels,
                               verify_store)
from spacr.ops_field_store import (label_store_writer, plate_store_path, write_label_field,
                                   write_ph_labels)
from spacr.ops_store import write_table

PLATE, WELL = "P1", "A1"
CHANNELS = ["DAPI", "GFP", "A594", "AF750"]
SHIFT = (-8, 5)
SIDE = 96


def _settings(root):
    return {"dst_root": str(root), "plate": PLATE, "ops_ph_channels": ",".join(CHANNELS),
            "ops_ph_secondary_channels": "A594,AF750", "ops_ph_register_files": "none"}


@pytest.fixture
def run(tmp_path):
    """Two stored fields; field 1 owns a rescued cell; A594/AF750 lie (-8, 5) px off.

    The rescue store also holds what an earlier rescue left: field 0 and label 7.
    """
    rng = np.random.default_rng(1)
    writer = _stack_writer(str(tmp_path), PLATE)
    cells = np.zeros((SIDE, SIDE), np.uint32)
    cells[10:30, 10:30] = 1
    nuclei = np.where(ndimage.binary_erosion(cells > 0, iterations=6), cells, 0)
    for site in (0, 1):
        stack = rng.integers(100, 60000, (SIDE, SIDE, 4)).astype(np.uint16)
        _write_stack_field(writer, ops_engine._ph_field_name(PLATE, WELL, site), stack, CHANNELS)
        write_ph_labels(writer, WELL, site, {"cells": cells, "nuclei": nuclei})
    rescued = np.zeros_like(cells)
    rescued[80:90, 20:30] = 7
    rescued[50:70, 50:70] = 2
    core = np.where(ndimage.binary_erosion(rescued > 0, iterations=6), rescued, 0)
    from spacr.project_layout import Layout

    folder, name = Layout.of(str(tmp_path)).rescue_store(WELL)
    store = label_store_writer(folder, PLATE, {}, name)
    for site in (0, 1):
        write_label_field(store, WELL, site, {"cells": rescued, "nuclei": core})
    rescued, core = (np.where(rescued == 2, a, 0) for a in (rescued, core))
    table = ops_engine._ph_rescued_path(str(tmp_path), WELL)
    os.makedirs(os.path.dirname(table), exist_ok=True)
    pd.DataFrame({"site": [1], "label": [2]}).to_parquet(table)
    write_table(str(tmp_path / "measurements.db"), "ops_phenotype", pd.DataFrame({
        "plate": PLATE, "well": WELL, "site": [0, 1],
        "secondary_dy": float(SHIFT[0]), "secondary_dx": float(SHIFT[1])}))
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(_settings(tmp_path)), encoding="utf-8")
    return tmp_path, rescued, core


def _files(store, skip=()):
    """``{relative path: md5}`` of every file under ``store``."""
    out = {}
    for base, _dirs, names in os.walk(store):
        for name in names:
            path = os.path.join(base, name)
            rel = os.path.relpath(path, store)
            if not any(part in rel for part in skip):
                with open(path, "rb") as handle:
                    out[rel] = hashlib.md5(handle.read()).hexdigest()
    return out


def _command(root, *more):
    return store_main(["publish-fields", str(root), "--settings",
                       str(root / "settings.json"), "--json", *more])


def test_the_command_adds_metadata_and_changes_no_pixel(run, capsys):
    root, rescued, core = run
    store = plate_store_path(str(root))
    before = _files(store)
    assert _command(root, "--dry-run") == 0
    planned = json.loads(capsys.readouterr().out)
    assert _files(store) == before
    assert _command(root) == 0
    done = json.loads(capsys.readouterr().out)
    for result in (planned, done):
        well, = result["wells"]
        assert (well["rescued"]["fields"], well["rescued"]["cells"],
                well["rescued"]["written"], well["rescued"]["linked"]) == (1, 1, 1, 2)
        # "skipped" is item 1330: a field the read spec says nothing about is
        # left alone rather than having its record removed.
        assert well["channels"] == {"fields": 2, "moved": 2, "written": 2, "skipped": 0}
    after = _files(store)
    changed = {p for p in before if after.get(p) != before[p]}
    keys = [field_key(WELL, s) for s in (0, 1)]
    assert changed == {os.path.join(k, "zarr.json") for k in keys} | {
        os.path.join(keys[1], "labels", "zarr.json")}
    assert all("_rescued" in p for p in set(after) - set(before))
    assert verify_store(store)["mismatches"] == []
    field = os.path.join(store, keys[1])
    np.testing.assert_array_equal(read_labels(field, "cell_rescued"), rescued)
    np.testing.assert_array_equal(read_labels(field, "nucleus_rescued"), core)
    assert _command(root) == 0
    again, = json.loads(capsys.readouterr().out)["wells"]
    assert again["rescued"]["unchanged"] == 1 and again["rescued"]["written"] == 0
    assert again["rescued"]["linked"] == again["channels"]["written"] == 0
    assert _files(store) == after


def test_both_label_groups_name_their_image(run):
    root, _rescued, _core = run
    ops_field_store._publish_rescued_labels(str(root), PLATE, WELL)
    field = os.path.join(plate_store_path(str(root)), field_key(WELL, 1))
    with open(os.path.join(field, "labels", "zarr.json"), encoding="utf-8") as handle:
        assert json.load(handle)["attributes"]["ome"]["labels"] == [
            "cell", "cell_rescued", "nucleus", "nucleus_rescued"]
    source = ops_engine._ph_rescue_path(str(root), WELL, 1)
    for folder in (os.path.join(field, "labels", "cell_rescued"),
                   os.path.join(source, "labels", "cell")):
        with open(os.path.join(folder, "zarr.json"), encoding="utf-8") as handle:
            image = json.load(handle)["attributes"]["ome"]["image-label"]["source"]["image"]
        assert os.path.samefile(os.path.join(folder, image), field)


def test_a_field_without_rescued_cells_loses_the_labels(run):
    root, _rescued, _core = run
    ops_field_store._publish_rescued_labels(str(root), PLATE, WELL)
    os.remove(ops_engine._ph_rescued_path(str(root), WELL))
    assert ops_field_store._publish_rescued_labels(str(root), PLATE, WELL)["removed"] == 1
    labels = os.path.join(plate_store_path(str(root)), field_key(WELL, 1), "labels")
    assert sorted(n for n in os.listdir(labels) if n != "zarr.json") == ["cell", "nucleus"]
    with open(os.path.join(labels, "zarr.json"), encoding="utf-8") as handle:
        assert json.load(handle)["attributes"]["ome"]["labels"] == ["cell", "nucleus"]


def _reads(m=((1.0, 0.0), (0.0, 1.0)), dy=float(SHIFT[0]), dx=float(SHIFT[1]), order=0):
    move = ops_engine._ph_transform_record(dy, dx, m, order, channels=["A594", "AF750"],
                                           stamp="table")
    return {s: {"channels": ["A594", "AF750"], "transforms": {"A594-AF750": move},
                "by_channel": {"A594": move, "AF750": move}} for s in (0, 1)}


@pytest.mark.parametrize("reads", [
    _reads(), _reads(((0.9995, 0.004), (-0.004, 0.9995)), -7.6, 5.3, 1)])
def test_scipy_and_napari_place_the_planes_where_they_were_measured(run, reads):
    root, _rescued, _core = run
    store = plate_store_path(str(root))
    ops_field_store._store_channel_transforms(str(root), PLATE, WELL, reads)
    field = os.path.join(store, field_key(WELL, 0))
    measured, _shape = ops_engine._ph_stored_field(
        {"store": store, "name": ops_engine._ph_field_name(PLATE, WELL, 0)},
        CHANNELS, reads[0], [])
    with open(os.path.join(field, "zarr.json"), encoding="utf-8") as handle:
        scale = json.load(handle)["attributes"]["ome"]["multiscales"][0]
    named = {s["name"] for s in scale["coordinateSystems"]}
    move, = scale["coordinateTransformations"]
    assert move["input"] == {"name": "acquisition_A594-AF750"} and move["input"]["name"] in named
    assert move["output"] == {"name": "physical"}
    if move["type"] == "translation":
        assert move["translation"] == [0.0, -8.0, 5.0]
        matrix = np.eye(3)
        matrix[:2, 2] = move["translation"][1:]
    else:
        matrix = np.vstack([np.array(move["affine"])[1:, 1:], [0, 0, 1]])
    from spacr.napari_bridge import store_field_specs

    specs = {s["name"]: s for s in store_field_specs(field)}
    assert set(image_store.channel_transforms(field)) == {"A594", "AF750"}
    order = image_store.channel_transforms(field)["A594"]["order"]
    back = np.linalg.inv(matrix)
    for i, name in enumerate(CHANNELS):
        moved = name in ("A594", "AF750")
        assert ("affine" in specs[name]) is moved
        plane = specs[name]["data"].astype(np.float32)
        if moved:
            np.testing.assert_allclose(specs[name]["affine"], matrix, atol=1e-9)
            plane = ndimage.affine_transform(plane, back[:2, :2], back[:2, 2], order=order,
                                             mode="constant", cval=0.0)
        inner = (slice(12, -12), slice(12, -12))
        np.testing.assert_allclose(plane[inner], measured[..., i][inner], rtol=1e-3, atol=1.0)


def test_napari_takes_the_layers(run):
    layers = pytest.importorskip("napari.components")
    root, _rescued, _core = run
    ops_field_store._publish_rescued_labels(str(root), PLATE, WELL)
    ops_field_store._store_channel_transforms(str(root), PLATE, WELL, _reads())
    from spacr.napari_bridge import store_field_specs

    viewer = layers.ViewerModel()
    for spec in store_field_specs(os.path.join(plate_store_path(str(root)), field_key(WELL, 1))):
        spec = dict(spec)
        getattr(viewer, f"add_{spec.pop('kind')}")(**spec)
    names = [layer.name for layer in viewer.layers]
    assert names == [*CHANNELS, "cell", "cell_rescued", "nucleus", "nucleus_rescued"]
    np.testing.assert_allclose(viewer.layers["A594"].data_to_world((20, 20)), (12, 25))
    np.testing.assert_allclose(viewer.layers["DAPI"].data_to_world((20, 20)), (20, 20))


def test_other_coordinate_systems_stay(run):
    """The placement written by ph_merged and the acquisition shift do not remove each other."""
    root, _rescued, _core = run
    store = plate_store_path(str(root))
    writer = _stack_writer(str(root), PLATE)
    path = os.path.join(store, field_key(WELL, 0), "zarr.json")

    def names():
        with open(path, encoding="utf-8") as handle:
            scale = json.load(handle)["attributes"]["ome"]["multiscales"][0]
        return [s["name"] for s in scale["coordinateSystems"]], len(
            scale["coordinateTransformations"])

    ops_field_store._store_channel_transforms(str(root), PLATE, WELL, _reads())
    writer.set_field_registration(WELL, 0, {"dy": 2.0, "dx": -3.0})
    assert names() == (["physical", "acquisition_A594-AF750", "sbs"], 2)
    assert ops_field_store._store_channel_transforms(str(root), PLATE, WELL, _reads())["written"] == 0
    # Item 1330: clearing a record is now the caller's explicit decision, because
    # an empty read spec used to erase it by accident. The removal itself is
    # unchanged, and this is what it still has to do to the other systems.
    assert ops_field_store._store_channel_transforms(
        str(root), PLATE, WELL, {}, clear_missing=True)["written"] == 2
    assert ops_field_store._store_channel_transforms(
        str(root), PLATE, WELL, {})["skipped"] == 2
    assert names() == (["physical", "sbs"], 1)
    assert image_store.channel_transforms(os.path.dirname(path)) == {}


def test_the_rescue_publishes_its_cells(tmp_path, monkeypatch):
    """The ownership phase itself puts the rescued cell among the labels of its field."""
    import tests.test_seam_rescue_1139b as seam

    writer = _stack_writer(str(tmp_path), seam.PLATE)
    for site in (0, 1):
        _write_stack_field(writer, ops_engine._ph_field_name(seam.PLATE, WELL, site),
                           np.full((seam.SIDE, seam.SIDE, 2), site + 1, np.uint16), ["DAPI", "GFP"])
    _db, report = seam._run(tmp_path, seam.NORMAL + [seam.SEAM], raw=False,
                            monkeypatch=monkeypatch)
    assert report["cells_rescued"] == 1
    field = os.path.join(plate_store_path(str(tmp_path)), field_key(WELL, 1))
    folder = os.path.join(field, "labels")
    assert os.path.isdir(folder) and sorted(
        n for n in os.listdir(folder) if n != "zarr.json") == ["cell_rescued", "nucleus_rescued"]
    label, = pd.read_parquet(ops_engine._ph_rescued_path(str(tmp_path), WELL))["label"]
    yy, xx = np.mgrid[:seam.SIDE, :seam.SIDE]
    disk = np.hypot(yy - seam.SEAM["y"], xx - (seam.SEAM["x"] - 120.0)) <= seam.SEAM["radius"]
    np.testing.assert_array_equal(read_labels(field, "cell_rescued") == label, disk)


def test_the_measurement_records_its_transforms(tmp_path, monkeypatch):
    """The phase that reads a channel moved writes the move beside the stored channel."""
    import tests.test_ops_ph_store_1077 as phases
    import tests.test_ops_engine_phenotype_coverage as cover

    index = phases._tiles(tmp_path)
    moved = ops_engine._ph_channels(cover.SETTINGS)[-1]
    monkeypatch.setattr(ops_engine, "_ph_field_reads", lambda *a, **k: {
        s: {"channels": [moved], "dy": SHIFT[0], "dx": SHIFT[1]} for s in phases.SITES})
    root = tmp_path / "run"
    phases._run(str(root), index, phases._settings(None), monkeypatch, wells=("A1",))
    for site in phases.SITES:
        with open(root / "fov.ome.zarr" / field_key("A1", site) / "zarr.json",
                  encoding="utf-8") as handle:
            attributes = json.load(handle)["attributes"]
        found = attributes.get("spacr", {}).get("channel_transforms", {})
        assert list(found) == [moved] and (found[moved]["dy"], found[moved]["dx"]) == SHIFT
        assert attributes["ome"]["multiscales"][0]["coordinateTransformations"][0][
            "translation"] == [0.0, -8.0, 5.0]
