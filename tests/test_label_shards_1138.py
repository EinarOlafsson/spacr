"""Item 1138 stage 1: phenotype labels are sharded like the field images, and older masks migrate into them.

The split layout wrote each label array unsharded, one file per 256 x 256
chunk (about 580 files per 2960 px field for nuclei, cells and their raw
copies; on plate A A1 that was 741,000 files per well, read at NAS latency).
The shared writer stores one shard per label array, so a field holds four
label data files; inner chunks stay 256 x 256, so windowed reads still work.
:func:`spacr.ops_field_store.migrate_masks_to_field` copies older masks into
that layout, value for value.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("zarr")

from spacr import ops_field_store as fs  # noqa: E402
from spacr.image_store import (PlateWriter, _stack_writer, _write_stack_field,  # noqa: E402
                               field_key)

SIZE = 600  # 3 x 3 chunks of 256 per label array


def _labels(seed):
    rng = np.random.default_rng(seed)
    nuclei = np.zeros((SIZE, SIZE), np.uint32)
    for label in range(1, 40):
        y, x = rng.integers(0, SIZE - 30, 2)
        nuclei[y:y + 20, x:x + 20] = label
    return {"nuclei": nuclei, "cells": nuclei.copy(), "nuclei_raw": nuclei.copy(),
            "cells_raw": nuclei.copy()}


def _data_files(field):
    """The array data files under a field's labels (chunks or shards, not metadata)."""
    return [n for here, _d, names in os.walk(os.path.join(field, "labels"))
            for n in names if n != "zarr.json" and ".zarr" not in n]


def _run(tmp_path, sites=(1, 2)):
    """A run folder with split-layout masks and the field images in fov.ome.zarr."""
    dest = tmp_path / "run"
    old = PlateWriter(dest / "A1" / "phenotype_masks", "P1", channel_names=[])
    writer = _stack_writer(dest, "P1")
    data = {}
    for site in sites:
        data[site] = _labels(site)
        old.write_field("A1", site, None, data[site])
        _write_stack_field(writer, f"P1_A1_{site}.npy",
                           np.zeros((SIZE, SIZE, 1), np.uint16), ["DAPI"])
    return dest, data


def test_new_labels_are_one_shard_per_array(tmp_path):
    dest, data = _run(tmp_path, sites=(1,))
    split = dest / "A1" / "phenotype_masks" / "P1.ome.zarr" / field_key("A1", 1)
    assert len(_data_files(split)) > 4 * 4  # one file per (non-empty) chunk
    writer = _stack_writer(dest, "P1")
    fs.write_ph_labels(writer, "A1", 1, data[1])
    field = dest / "fov.ome.zarr" / field_key("A1", 1)
    assert len(_data_files(field)) == 4  # one shard per label array
    import json

    meta = json.loads((field / "labels" / "cell" / "0" / "zarr.json").read_text())
    codec = meta["codecs"][0]
    assert codec["name"] == "sharding_indexed"
    assert codec["configuration"]["chunk_shape"] == [256, 256]
    shard = meta["chunk_grid"]["configuration"]["chunk_shape"]
    assert all(s >= SIZE for s in shard)  # one shard covers the field


def test_migration_reshards_and_keeps_every_value(tmp_path):
    dest, data = _run(tmp_path)
    dry = fs.migrate_masks_to_field(str(dest), "P1", dry_run=True)
    assert dry["wells"]["A1"]["migrated"] == [1, 2]
    assert not (dest / "fov.ome.zarr" / field_key("A1", 1) / "labels").exists()
    report = fs.migrate_masks_to_field(str(dest), "P1")
    assert report["fields"] == 2
    for site in (1, 2):
        field = str(dest / "fov.ome.zarr" / field_key("A1", site))
        assert len(_data_files(field)) == 4
        back = fs.read_ph_masks(field)
        assert set(back) == set(data[site])
        for name, array in data[site].items():
            assert np.array_equal(back[name], array)
    again = fs.migrate_masks_to_field(str(dest), "P1")
    assert again["fields"] == 0 and again["wells"]["A1"]["skipped"] == [1, 2]


def test_a_field_without_its_image_is_listed_not_migrated(tmp_path):
    dest, _data = _run(tmp_path, sites=(1,))
    extra = PlateWriter(dest / "A1" / "phenotype_masks", "P1", channel_names=[])
    extra.write_field("A1", 3, None, _labels(3))
    report = fs.migrate_masks_to_field(str(dest), "P1")
    assert report["wells"]["A1"]["no_image"] == [3]
    assert report["wells"]["A1"]["migrated"] == [1]
