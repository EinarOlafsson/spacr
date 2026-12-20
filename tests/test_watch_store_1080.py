"""Watch mode keeps fields in fov.ome.zarr and tables in the spaCR store (item 1080).

Fields arrive in steps (synthetic TIFFs dropped into the watched folder, then
the watch loop is run once more, which takes the new field and skips the old
ones). The result must equal a batch Make Masks + Measure run on the same
fields: masks exactly, table values within the store dtype map. No NPY working
folder and no SQLite file is written to the watch project, a killed collection
resumes, and an explicit ``mask_image_format='npy'`` still gives the old layout.
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures('mask_archives_on_disk')

tifffile = pytest.importorskip("tifffile")

from spacr import core                                              # noqa: E402
from tests.test_watch_folder_and_analyse import (                   # noqa: E402
    FAST, MASK, MEASURE, _channels, _label_the_painted_squares, _name)

WELLS = ("A01", "A02", "B01")


@pytest.fixture
def real_pipeline(monkeypatch):
    import spacr.measure as measure
    import spacr.object as spacr_object

    monkeypatch.setattr(spacr_object, "generate_cellpose_masks_sam",
                        _label_the_painted_squares)
    monkeypatch.setattr(
        measure, "_load_zernike_moments",
        lambda: (_ for _ in ()).throw(ImportError("not needed here")))
    monkeypatch.setattr(measure, "_ZERNIKE_AVAILABLE", None)


def _drop(folder, shift, well):
    """One field arrives: both channel files appear in the watched folder."""
    for channel, image in enumerate(_channels(shift), start=1):
        tifffile.imwrite(os.path.join(folder, _name(well, channel)), image)


def _watch(folder, tmp_path, **extra):
    measure = tmp_path / "measure_settings.json"
    measure.write_text(json.dumps(MEASURE), encoding="utf-8")
    return core.preprocess_generate_masks(dict(
        MASK, src=str(folder), watch_folder=True, watch_pipeline="mask_measure",
        watch_measure_settings=str(measure), watch_idle_minutes=1.5 / 60.0,
        **{k: v for k, v in FAST.items() if k != "watch_idle_minutes"}, **extra))


def _tables(project):
    from spacr import store

    out = {}
    with store.open(os.path.join(project, "measurements"), verify="none") as opened:
        for table in ("cell", "nucleus"):
            frame = opened.query(table=table)
            frame = frame.drop(columns=[c for c in frame.columns if c in (
                "file_name", "path_name", "png_path", "crop_store", "crop_index")
                or c.endswith("_path")], errors="ignore")
            out[table] = frame.sort_values(
                [c for c in ("plateID", "rowID", "columnID", "fieldID", "object_label")
                 if c in frame.columns]).reset_index(drop=True)
    return out


def _stored(project):
    from spacr.image_store import _list_fields, _read_field

    store = os.path.join(project, "fov.ome.zarr")
    return store, {name: _read_field(os.path.join(store, name))
                   for name in _list_fields(store)}


def _plain_files(folder):
    return [os.path.join(root, name) for root, _d, files in os.walk(folder)
            for name in files]


def test_arriving_fields_match_a_batch_run(tmp_path, real_pipeline):
    from spacr.image_store import PlateWriter  # noqa: F401  (public writer)
    from spacr.measure import measure_crop

    batch = tmp_path / "batch"
    batch.mkdir()
    watched = tmp_path / "watched"
    watched.mkdir()
    for shift, well in enumerate(WELLS):
        _drop(batch, shift, well)
    core.preprocess_generate_masks(dict(MASK, src=str(batch)))
    measure_crop(dict(MEASURE, src=str(batch)))

    done = []
    for shift, well in enumerate(WELLS):
        _drop(watched, shift, well)
        result = _watch(watched, tmp_path)
        assert not result["failed"]
        done = result["done"]
        _store, fields = _stored(watched / "spacr_watch")
        assert len(fields) == shift + 1, "each arriving field is added to fov.ome.zarr"
    assert len(done) == len(WELLS)

    work = watched / "spacr_watch"
    batch_store, batch_fields = _stored(batch)
    watch_store, watch_fields = _stored(work)
    assert sorted(watch_fields) == sorted(batch_fields)
    for name in batch_fields:
        np.testing.assert_array_equal(watch_fields[name], batch_fields[name])
    from spacr.image_store import read_labels

    for key in ("A/1/1", "A/2/1", "B/1/1"):
        for label in ("cell", "nucleus"):
            mine = read_labels(watch_store, label, key=key)
            ref = read_labels(batch_store, label, key=key)
            assert mine.dtype == ref.dtype and mine.any()
            np.testing.assert_array_equal(mine, ref)
    ome = json.loads((work / "fov.ome.zarr" / "zarr.json").read_text())
    assert ome["attributes"]["ome"]["version"] == "0.6"

    batch_tables, watch_tables = _tables(str(batch)), _tables(str(work))
    for table, ref in batch_tables.items():
        got = watch_tables[table]
        assert len(ref) == 2 * len(WELLS) and list(got.columns) == list(ref.columns)
        for column in ref.columns:
            if ref[column].dtype.kind in "fiu":
                np.testing.assert_allclose(got[column].to_numpy(float),
                                           ref[column].to_numpy(float),
                                           rtol=1e-5, atol=1e-6, equal_nan=True)
            else:
                assert got[column].tolist() == ref[column].tolist()

    assert not [p for p in _plain_files(work) if p.endswith((".npy", ".npz"))]
    assert not os.path.exists(work / "merged")
    for path in _plain_files(work / "measurements") + _plain_files(work / "fov.ome.zarr"):
        with open(path, "rb") as handle:
            assert handle.read(15) != b"SQLite format 3"
    assert not os.path.exists(work / "measurements" / "measurements.db")


def test_a_killed_collection_resumes_without_duplicates(tmp_path, real_pipeline,
                                                         monkeypatch):
    watched = tmp_path / "watched"
    watched.mkdir()
    _drop(watched, 0, "A01")
    real = core._watch_merge_database
    state = {"die": True}

    def dying(*args, **kwargs):
        if state["die"]:
            state["die"] = False
            raise KeyboardInterrupt("killed between the images and the tables")
        return real(*args, **kwargs)

    monkeypatch.setattr(core, "_watch_merge_database", dying)
    with pytest.raises(KeyboardInterrupt):
        _watch(watched, tmp_path)
    work = watched / "spacr_watch"
    _store, fields = _stored(work)
    assert len(fields) == 1
    result = _watch(watched, tmp_path)
    assert result["done"] == ["plate1_A01_0001_001"] and not result["failed"]
    _store, fields = _stored(work)
    assert len(fields) == 1
    assert len(_tables(str(work))["cell"]) == 2
    again = _watch(watched, tmp_path)
    assert len(_tables(str(work))["cell"]) == 2 and again["done"] == result["done"]


def test_explicit_npy_keeps_the_old_layout(tmp_path):
    watched = tmp_path / "watched"
    watched.mkdir()
    seen = {}

    def analyse(field_dir, settings):
        seen["format"] = core._watch_image_format(field_dir, settings)
        merged = os.path.join(field_dir, "merged")
        os.makedirs(merged)
        np.save(os.path.join(merged, os.path.basename(field_dir) + ".npy"),
                np.zeros((2, 2), np.uint16))

    _drop(watched, 0, "A01")
    core._watch_folder_and_analyse(dict(
        MASK, src=str(watched), watch_folder=True, mask_image_format="npy",
        **FAST), analyse)
    assert seen["format"] == "npy"
    assert [n for n in os.listdir(watched / "spacr_watch" / "merged")
            if n.endswith(".npy")]
    assert not os.path.exists(watched / "spacr_watch" / "fov.ome.zarr")
    assert core._watch_image_format("x", {}) == "ome-zarr"
    assert core._watch_image_format("x", {"mask_image_format": "ome-zarr"}) == "ome-zarr"
    assert core._watch_image_format("x", {"timelapse": True}) == "npy"


def test_an_old_watch_settings_file_keeps_npy_until_it_chooses(caplog):
    import logging

    from spacr.core import WATCH_STORE_VERSION, _watch_image_format
    from spacr.settings import SETTINGS_VERSION_KEY

    def read(**file):
        settings = {"watch_folder": True, **file}
        core._watch_replay_format(settings, settings.pop(SETTINGS_VERSION_KEY, 0))
        return _watch_image_format("x", settings), settings

    with caplog.at_level(logging.WARNING):
        assert read(**{SETTINGS_VERSION_KEY: 995})[0] == "npy"
    assert "predate the store layout" in caplog.text
    caplog.clear()
    assert read(**{SETTINGS_VERSION_KEY: WATCH_STORE_VERSION})[0] == "ome-zarr"
    assert read()[0] == "ome-zarr"                      # unstamped: fresh run
    assert read(**{SETTINGS_VERSION_KEY: 995,
                   "mask_image_format": "ome-zarr"})[0] == "ome-zarr"
    assert read(**{SETTINGS_VERSION_KEY: WATCH_STORE_VERSION,
                   "mask_image_format": "npy"})[0] == "npy"
    assert not caplog.records
    # a raw stamped mapping is read the same way inside the field step
    assert _watch_image_format("x", {"watch_folder": True,
                                     SETTINGS_VERSION_KEY: 995}) == "npy"
    # a batch Make Masks file is never touched
    batch = {}
    assert not core._watch_replay_format(batch, 995) and not batch


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
