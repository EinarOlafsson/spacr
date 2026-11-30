"""Item 1081: the external label import writes fov.ome.zarr like Make Masks."""
from __future__ import annotations

import os

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
pytest.importorskip("zarr")

from spacr import external_masks as em  # noqa: E402

IMAGE_REGEX = r"(?P<wellID>[A-P]\d{2})_s(?P<fieldID>\d+)_w(?P<chanID>\d)"
CELL_REGEX = r"(?P<wellID>[A-P]\d{2})_s(?P<fieldID>\d+)_Cell\.tiff$"


def _project(root, fmt=None):
    """One field, two channels, one cell label; return (settings, images, label)."""
    images, labels = root / "img", root / "lab"
    images.mkdir(parents=True)
    labels.mkdir()
    rng = np.random.default_rng(1)
    planes = [rng.integers(0, 60000, (16, 16), dtype=np.uint16) for _ in range(2)]
    for channel, plane in enumerate(planes, start=1):
        tifffile.imwrite(images / f"B02_s1_w{channel}.tif", plane)
    label = np.zeros((16, 16), np.uint16)
    label[2:6, 2:6] = 1
    label[8:14, 8:14] = 7
    tifffile.imwrite(labels / "B02_s1_Cell.tiff", label)
    src = root / "work" / "plate"
    src.mkdir(parents=True)
    settings = {"src": str(src), "label_import_images": str(images),
                "label_import_image_regex": IMAGE_REGEX,
                "cell_label_folder": str(labels), "cell_label_regex": CELL_REGEX}
    if fmt:
        settings["mask_image_format"] = fmt
    return settings, planes, label


def test_import_writes_the_project_store_and_nothing_else(tmp_path):
    from spacr.image_store import (_list_fields, _read_field, _read_stack,
                                   _is_merged_store, read_labels)

    settings, planes, label = _project(tmp_path)
    src = settings["src"]
    resolved, manifest = em._import_label_images_for_measure(settings)
    for folder in ("stack", "masks", "merged"):
        assert not os.path.exists(os.path.join(src, folder))
    store = os.path.join(src, "fov.ome.zarr")
    assert _is_merged_store(store)
    assert manifest["written"] == ["fov.ome.zarr"]
    assert os.path.isdir(os.path.join(store, "B", "2", "1", "labels", "cell"))

    name = _list_fields(store)[0]
    field = _read_field(os.path.join(store, name))
    assert field.shape == (16, 16, 3)
    for index, plane in enumerate(planes):
        np.testing.assert_array_equal(field[..., index], plane)
    np.testing.assert_array_equal(field[..., 2], label)
    assert field.dtype == np.uint16
    assert (resolved["cell_mask_dim"], resolved["nucleus_mask_dim"]) == (2, None)
    np.testing.assert_array_equal(
        read_labels(os.path.join(store, "B", "2", "1"), "cell"), label)
    np.testing.assert_array_equal(
        _read_stack(os.path.join(src, "stack", name))[..., 1], planes[1])


def test_measure_reader_reads_the_import_like_make_masks_output(tmp_path):
    from spacr.measure import _measure_merged_folder
    from spacr.image_store import (_is_merged_store, _list_fields, _read_field,
                                   _store_layout)

    settings, planes, label = _project(tmp_path)
    resolved, _manifest = em._import_label_images_for_measure(settings)
    folder = _measure_merged_folder(resolved["src"])
    assert _is_merged_store(folder)
    layout = _store_layout(folder)
    assert layout["mask_plane_order"] == ["cell"]
    assert layout["mask_dims"] == {"cell": 2}
    name = _list_fields(folder)[0]
    np.testing.assert_array_equal(_read_field(os.path.join(folder, name))[..., 2], label)


def test_import_is_reused_and_rebuilt(tmp_path):
    settings, planes, label = _project(tmp_path)
    _r, first = em._import_label_images_for_measure(settings)
    store = os.path.join(settings["src"], "fov.ome.zarr")
    before = os.stat(os.path.join(store, "zarr.json")).st_mtime_ns
    _r, again = em._import_label_images_for_measure(settings)
    assert again == first
    assert os.stat(os.path.join(store, "zarr.json")).st_mtime_ns == before
    _r, rebuilt = em._import_label_images_for_measure(
        dict(settings, label_import_channels=[1]))
    assert rebuilt["channels"] == ["1"]
    assert rebuilt["plane_layout"]["mask_dims"] == {"cell": 1}


def test_npy_project_keeps_the_old_folders(tmp_path):
    settings, _planes, _label = _project(tmp_path, fmt="npy")
    em._import_label_images_for_measure(settings)
    src = settings["src"]
    assert os.path.isfile(os.path.join(src, "stack", "img_B02_1.npy"))
    assert os.path.isfile(os.path.join(src, "merged", "img_B02_1.npy"))
    assert not os.path.exists(os.path.join(src, "fov.ome.zarr"))
