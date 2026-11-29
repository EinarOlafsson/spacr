"""Item 1007: OME-Zarr NGFF 0.6 is the default of every new spaCR image store.

The proof that let the default stand: a project's ``fov.ome.zarr`` written
by the real Mask writers (``_stack_writer``, ``_write_stack_field``,
``_write_mask``) with no version given, and an OPS plate store written by
``PlateWriter`` with no version given, are read back with zarr-python
directly (raw ``zarr.json`` and arrays, no spaCR code) and validated by the
independent ``ome_zarr_models`` 0.6 models; the pixels and labels are byte
identical to what was written. A 0.5 store that already holds fields keeps
0.5 when written to again and still reads through every spaCR reader.
Settings schema 990 records the default: files stamped 959 or lower replay
'0.5', files stamped 960 to 989 keep the '0.6' they ran with.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")

from spacr import image_store as ims  # noqa: E402

FIELDS = ("plate1_B03_1.npy", "plate1_B03_2.npy", "plate1_C04_1.npy")


def _fields():
    """Three fields: (Y, X, 3) uint16 stacks with uint16 cell masks."""
    rng = np.random.default_rng(1007)
    out = {}
    for name in FIELDS:
        stack = rng.integers(0, 65535, (300, 410, 3), dtype=np.uint16)
        yy, xx = np.indices(stack.shape[:2])
        out[name] = (stack, ((yy // 37) * 20 + xx // 41 + 1).astype(np.uint16))
    return out


def _write_project(project: Path, data, first_version=None) -> Path:
    """Write the fields as Mask preprocessing and Mask Generation do."""
    store = project / "fov.ome.zarr"
    items = list(data.items())
    if first_version is not None:
        writer = ims.PlateWriter(project, "plate1", store_path=store, shards=True,
                                 ngff_version=first_version)
        name, (stack, _mask) = items.pop(0)
        ims._write_stack_field(writer, name, stack, ["a", "b", "c"])
    writer = ims._stack_writer(project, "plate1")
    for name, (stack, _mask) in items:
        ims._write_stack_field(writer, name, stack, ["a", "b", "c"])
    for name, (_stack, mask) in data.items():
        ims._write_mask(project / "masks" / "cell_mask_stack" / name, mask)
    return store


def _ome(path: Path):
    return json.loads((path / "zarr.json").read_text(encoding="utf-8"))["attributes"]["ome"]


def _same(actual, expected):
    actual = np.asarray(actual)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def _key(name):
    _plate, well, field = ims.split_field_name(name)
    return ims._field_key(well, field)


def test_default_constant_and_ops_setting_are_06():
    from spacr.ops_engine import _ph_ngff_version
    from spacr.ops_settings import OPS_DEFAULTS, ops_defaults

    assert ims.DEFAULT_NGFF_VERSION == "0.6"
    assert OPS_DEFAULTS["ome_zarr_ngff_version"] == "0.6"
    assert _ph_ngff_version({}) == "0.6"
    assert ops_defaults({})["ome_zarr_ngff_version"] == "0.6"
    assert _ph_ngff_version({"ome_zarr_ngff_version": "0.5"}) == "0.5"


def test_default_fov_store_is_06_read_raw_by_zarr_python(tmp_path):
    data = _fields()
    store = _write_project(tmp_path, data)
    root = _ome(store)
    assert root["version"] == "0.6"
    assert sorted(w["path"] for w in root["plate"]["wells"]) == ["B/3", "C/4"]
    for name, (stack, mask) in data.items():
        key = _key(name)
        well = _ome(store / Path(key).parent)
        assert well["version"] == "0.6" and "well" in well
        image = _ome(store / key)
        multiscale = image["multiscales"][0]
        assert image["version"] == "0.6"
        assert multiscale["coordinateSystems"]
        for dataset in multiscale["datasets"]:
            for transform in dataset["coordinateTransformations"]:
                assert transform["input"] is not None and transform["output"] is not None
        assert _ome(store / key / "labels")["labels"] == ["cell"]
        label = _ome(store / key / "labels" / "cell")
        assert label["version"] == "0.6" and "image-label" in label
        level0 = multiscale["datasets"][0]["path"]
        _same(zarr.open_array(str(store / key / level0), mode="r")[...],
              np.ascontiguousarray(np.moveaxis(stack, -1, 0)))
        _same(zarr.open_array(str(store / key / "labels" / "cell" / "0"), mode="r")[...],
              ims._compact_labels(mask))


def test_default_fov_store_validates_with_ome_zarr_models_06(tmp_path):
    models = pytest.importorskip("ome_zarr_models")
    pytest.importorskip("ome_zarr_models.v06")
    store = _write_project(tmp_path, _fields())
    key = _key(FIELDS[0])
    for location in (store, store / "B" / "3", store / key, store / key / "labels",
                     store / key / "labels" / "cell"):
        model = models.open_ome_zarr(str(location), version="0.6")
        assert type(model).__module__.startswith("ome_zarr_models.v06.")


def test_default_ops_plate_store_is_06_and_validates(tmp_path):
    stack, mask = _fields()[FIELDS[0]]
    image = np.ascontiguousarray(np.moveaxis(stack, -1, 0))
    writer = ims.PlateWriter(tmp_path, "plate1", channel_names=["a", "b", "c"])
    assert writer.ngff_version == "0.6"
    key = writer.write_field("B03", 1, image, {"cells": mask})
    assert _ome(writer.path)["version"] == "0.6"
    _same(zarr.open_array(str(writer.path / key / "0"), mode="r")[...], image)
    _same(ims.read_image(writer.path, key=("B03", 1)), image)
    assert np.array_equal(ims.read_labels(writer.path, "cells", key=("B03", 1)), mask)
    models = pytest.importorskip("ome_zarr_models")
    pytest.importorskip("ome_zarr_models.v06")
    for location in (writer.path, writer.path / "B" / "3", writer.path / key,
                     writer.path / key / "labels" / "cells"):
        models.open_ome_zarr(str(location), version="0.6")


@pytest.mark.parametrize("version", ["0.6", "0.5"])
def test_every_spacr_fov_reader_reads_06_and_05(tmp_path, version):
    data = _fields()
    store = _write_project(tmp_path, data, first_version="0.5" if version == "0.5" else None)
    for group in (store, store / _key(FIELDS[-1]), store / _key(FIELDS[-1]) / "labels" / "cell"):
        assert _ome(group)["version"] == version
    stack_dir = tmp_path / "stack"
    mask_dir = tmp_path / "masks" / "cell_mask_stack"
    assert ims._stack_names(stack_dir) == sorted(data)
    assert ims._mask_names(mask_dir) == sorted(data)
    for name, (stack, mask) in data.items():
        _same(ims._read_stack(stack_dir / name), stack)
        assert ims._stack_header(stack_dir / name) == (stack.shape, stack.dtype)
        assert np.array_equal(ims._read_mask(mask_dir / name), mask)
        _plate, well, field = ims.split_field_name(name)
        _same(ims.read_image(store, key=(well, field)),
              np.ascontiguousarray(np.moveaxis(stack, -1, 0)))
        assert np.array_equal(ims.read_labels(store, "cell", key=(well, field)), mask)
    report = ims.verify_store(store)
    assert report["fields"] == len(data) and not report["mismatches"]


def test_an_05_store_resumes_as_05_and_refuses_06(tmp_path):
    data = _fields()
    store = _write_project(tmp_path, data, first_version="0.5")
    assert ims.PlateWriter(tmp_path, "plate1", store_path=store, shards=True).ngff_version == "0.5"
    with pytest.raises(ValueError):
        ims.PlateWriter(tmp_path, "plate1", store_path=store, shards=True, ngff_version="0.6")


def test_schema_990_replays_05_for_files_older_than_the_default():
    from spacr.settings import (DEFAULT_CHANGES, SETTINGS_SCHEMA_VERSION,
                                _DEFAULT_CHANGE_EARLIER, _fold_older_defaults)

    assert SETTINGS_SCHEMA_VERSION >= 990
    assert 989 not in DEFAULT_CHANGES
    assert DEFAULT_CHANGES[990] == {"ome_zarr_ngff_version": "0.6"}
    assert _DEFAULT_CHANGE_EARLIER[990] == {"ome_zarr_ngff_version": (960, "0.5")}
    for stamp, expected in ((0, "0.5"), (958, "0.5"), (959, "0.5"),
                            (960, "0.6"), (988, "0.6"), (990, None)):
        settings = {}
        _fold_older_defaults(settings, stamp)
        assert settings.get("ome_zarr_ngff_version") == expected, stamp
    chosen = {"ome_zarr_ngff_version": "0.6"}
    _fold_older_defaults(chosen, 900)
    assert chosen["ome_zarr_ngff_version"] == "0.6"
