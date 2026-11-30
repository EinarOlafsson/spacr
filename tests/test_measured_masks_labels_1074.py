"""Item 1074: Measure's measured masks are NGFF labels of the field, not an .npz beside it."""
import os

import numpy as np
import pytest

from spacr import crops, image_store
from spacr.crop_store import _measured_record  # noqa: F401  (reader exists)

NAME = "plate1_A01_1.npy"


def _project(tmp_path):
    layout = {"version": 1, "intensity_channels": [0], "mask_plane_order": ["cell", "nucleus"],
              "mask_dims": {"cell": 1, "nucleus": 2}}
    stack = np.zeros((24, 24, 3), np.uint16)
    stack[..., 0] = np.arange(24 * 24).reshape(24, 24) % 97
    stack[2:12, 2:12, 1] = 1
    stack[14:22, 14:22, 1] = 2
    stack[4:8, 4:8, 2] = 1
    writer = image_store._merged_writer(tmp_path, "plate1", layout)
    image_store._write_merged_field(writer, NAME, stack, layout)
    store = tmp_path / "fov.ome.zarr"
    return store, str(store / NAME), stack


def _settings(store):
    return {"src": str(store), "cell_mask_dim": 1, "nucleus_mask_dim": 2,
            "pathogen_mask_dim": None}


def _npz_files(root):
    return [os.path.join(b, n) for b, _d, ns in os.walk(root) for n in ns if n.endswith(".npz")]


def test_measure_writes_labels_identical_to_the_old_npz(tmp_path):
    from spacr.measure import _record_measured_masks

    store, path, stack = _project(tmp_path)
    cell = stack[..., 1].copy()
    cell[2:6, 2:12] = 0  # a size filter shrank the cell
    nucleus = stack[..., 2].copy()
    record = _record_measured_masks(path, _settings(store), {"cell": cell, "nucleus": nucleus})
    assert record is not None
    assert not _npz_files(tmp_path)
    assert (store / "A" / "1" / "1" / "labels" / "cell_measured").is_dir()
    assert not (store / "A" / "1" / "1" / "labels" / "nucleus_measured").exists()
    got = image_store.read_image(store / "A" / "1" / "1" / "labels" / "cell_measured")
    assert got.dtype == cell.dtype and np.array_equal(got, cell)
    # the segmentation labels and the field are untouched
    assert np.array_equal(image_store._read_field(path), stack)
    # the old npz format of the same call, for comparison
    with_npz = tmp_path / "ref" / "x.npy"
    with_npz.parent.mkdir()
    np.save(with_npz, stack)
    crops._write_measured_masks(str(with_npz), {1: cell, 2: nucleus})
    with np.load(crops.measured_masks_path(str(with_npz))) as ref:
        assert np.array_equal(ref["plane_1"], got)


def test_readers_find_the_measured_labels_and_staleness_follows(tmp_path):
    store, path, stack = _project(tmp_path)
    cell = stack[..., 1].copy()
    cell[2:6, 2:12] = 0
    cyto = cell.copy()
    crops._write_measured_masks(path, {1: cell, 2: stack[..., 2]}, cyto)
    assert crops.measured_masks_state(path) == "current"
    assert crops._measured_masks_stamp(path) is not None
    out = crops._read_measured_masks(path, image_store._read_field(path))
    assert set(out) == {1, "cytoplasm"} and np.array_equal(out[1], cell)
    from spacr.crop_store import _measured_record
    rec = _measured_record(path, crops._measured_masks_stamp(path))
    assert np.array_equal(rec[1], cell)
    # unchanged planes clear the record
    crops._write_measured_masks(path, {1: stack[..., 1]})
    assert crops.measured_masks_state(path) == "none"
    assert crops._measured_masks_stamp(path) is None
    assert crops._read_measured_masks(path, image_store._read_field(path)) == {}


def test_legacy_npz_sidecar_is_still_read_and_superseded(tmp_path):
    store, path, stack = _project(tmp_path)
    cell = stack[..., 1].copy()
    cell[2:6, 2:12] = 0
    # legacy sidecar made by the old writer
    legacy = crops.measured_masks_path(path)
    os.makedirs(os.path.dirname(legacy))
    np.savez_compressed(legacy, plane_1=cell, source_dims=np.asarray([1, 2]),
                        source_digest=np.asarray(crops._label_planes_digest(stack, [1, 2])))
    assert crops.measured_masks_state(path) == "current"
    out = crops._read_measured_masks(path, stack)
    assert np.array_equal(out[1], cell)
    # a new write goes to labels and removes the superseded sidecar
    crops._write_measured_masks(path, {1: cell, 2: stack[..., 2]})
    assert not os.path.exists(legacy)
    assert (store / "A" / "1" / "1" / "labels" / "cell_measured").is_dir()


def test_resegmenting_makes_the_record_stale(tmp_path):
    store, path, stack = _project(tmp_path)
    cell = stack[..., 1].copy()
    cell[2:6, 2:12] = 0
    crops._write_measured_masks(path, {1: cell, 2: stack[..., 2]})
    layout = image_store._store_layout(store)
    writer = image_store.PlateWriter(tmp_path, "plate1", store_path=store, shards=True)
    changed = stack.copy()
    changed[15:20, 15:20, 1] = 3
    writer.write_labels("A01", 1, {"cell": changed[..., 1], "nucleus": changed[..., 2]})
    assert crops.measured_masks_state(path) == "none"  # the labels were replaced with it
