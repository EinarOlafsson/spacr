"""Item 1187f: Measure cuts its PNG crops and region arrays with the OPS crop cutter.

The legacy PNG crops of Measure (``crop_image_format`` ``'png'``) were cut by
``spacr.utils._crop_center``, which rounds the object's centroid in field
pixels; the OPS window (``ops_crop_size``) rounds it in a frame around the
object's box. Rounding half to even is not the same before and after adding
an odd frame origin, so the two put the window of the same object one pixel
apart. Measure now cuts through ``spacr.crops.object_window`` and
``spacr.crops.cut_object_crop``, the window and cut of the OPS ``ph_crops``
phase.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.test_measure_crop_core_synth import _settings_for, _write_stack


def _tie_field():
    """A 200 x 200 field with one cell whose centroid is a half-pixel tie on both axes.

    The cell covers rows 101-102 and columns 101-110, so its centroid is
    (101.5, 105.5); with a 64 px window the frame origin is 37, an odd
    number, so rounding in the frame and in the field disagree.
    """
    rng = np.random.default_rng(7)
    cell = np.zeros((200, 200), np.uint16)
    cell[101:103, 101:111] = 1
    channels = [rng.integers(100, 4000, size=(200, 200)).astype(np.uint16)
                for _ in range(4)]
    return np.stack(channels + [cell], axis=-1)


def _run(tmp_path, monkeypatch, **over):
    """Run one Measure field; return the PNG crops handed to the writer."""
    from spacr import measure

    data = _tie_field()
    merged, name = _write_stack(tmp_path, data)
    settings = _settings_for(
        merged, cell_mask_dim=4, nucleus_mask_dim=None, pathogen_mask_dim=None,
        cytoplasm=False, crop_intensity="raw", normalize=False,
        png_size=[64, 64], **over)
    written = []

    def keep(png_channels, img_path, grid, plot=False, crop_format=None,
             marker=None):
        """Record the crop instead of writing it."""
        written.append(np.array(png_channels))
        return grid

    monkeypatch.setattr(measure, "save_and_add_image_to_grid", keep)
    monkeypatch.setattr(measure, "filepaths_to_database",
                        lambda *a, **k: None, raising=False)
    measure._measure_crop_core(0, [], name, settings)
    return data, written


def test_png_crop_is_the_ops_window_crop(tmp_path, monkeypatch):
    """The PNG crop equals the OPS window cut of the same object, pixel for pixel."""
    from spacr import ops_engine
    from spacr.crops import build_png_channels, resolve_png_channel_mapping
    from scipy import ndimage

    data, written = _run(tmp_path, monkeypatch)
    assert len(written) == 1
    cells = data[..., 4].astype(np.int32)
    box = ndimage.find_objects(cells)[0]
    (top, left), _centre, _edge = ops_engine._ph_fixed_window(cells, box, 1, 64)
    assert (top, left) == (69, 73)
    png = build_png_channels(data, resolve_png_channel_mapping(
        {"png_dims": [0, 1, 2]}), dtype=data.dtype)
    expected, _ = ops_engine._ph_cut(np.moveaxis(png, -1, 0), cells, cells, 1,
                                     (top, left, top + 64, left + 64), True, False)
    np.testing.assert_array_equal(written[0], np.moveaxis(expected, 0, -1))


def test_png_crop_calls_the_public_cutter(tmp_path, monkeypatch):
    """Measure reaches the public cutter, not a cut of its own."""
    import spacr.crops as crops

    calls = {"window": 0, "cut": 0}
    window, cut = crops.object_window, crops.cut_object_crop

    def counted_window(*args, **kwargs):
        calls["window"] += 1
        return window(*args, **kwargs)

    def counted_cut(*args, **kwargs):
        calls["cut"] += 1
        return cut(*args, **kwargs)

    monkeypatch.setattr(crops, "object_window", counted_window)
    monkeypatch.setattr(crops, "cut_object_crop", counted_cut)
    _data, written = _run(tmp_path, monkeypatch)
    assert len(written) == 1
    assert calls == {"window": 1, "cut": 1}


@pytest.mark.parametrize("height, width", [(64, 64), (40, 72), (7, 3)])
def test_window_of_a_square_is_the_ops_square(height, width):
    """object_window with one side is the OPS square; two sides keep the OPS rounding."""
    from scipy import ndimage

    from spacr.crops import object_window

    rng = np.random.default_rng(3)
    labels = np.zeros((90, 120), np.int32)
    labels[30:44, 50:61] = 4
    labels[rng.random(labels.shape) > 0.97] = 0
    box = ndimage.find_objects(labels)[3]
    (top, left), (cy, cx), edge = object_window(labels, 4, height, width, box=box)
    grow = max(height, width)
    y0, x0 = max(0, box[0].start - grow), max(0, box[1].start - grow)
    local = (labels[y0:box[0].stop + grow, x0:box[1].stop + grow] == 4)
    centre = np.round(ndimage.center_of_mass(local.astype(np.int32))).astype(int)
    assert (cy, cx) == (y0 + centre[0], x0 + centre[1])
    assert (top, left) == (cy - height // 2, cx - width // 2)
    assert edge == int(top < 0 or left < 0 or top + height > 90 or left + width > 120)


def test_region_array_is_the_box_of_every_plane():
    """The save_arrays cut keeps every plane of the region's box unchanged."""
    from spacr.measure import _cut_region_array

    data = _tie_field()
    region = np.zeros(data.shape[:2], bool)
    region[60:75, 20:33] = True
    region[61, 20] = False
    np.testing.assert_array_equal(_cut_region_array(data, region),
                                  data[60:75, 20:33, :])


@pytest.mark.parametrize("keep", ["object", "object_bbox"])
def test_the_geometry_cutter_puts_the_window_where_ops_does(keep):
    """crop_store.cut_array with a window geometry centres as the OPS window."""
    from scipy import ndimage

    from spacr import ops_engine
    from spacr.crop_store import CropGeometry, cut_array

    data = _tie_field()
    cells = data[..., 4].astype(np.int32)
    geometry = CropGeometry(box="window", size=(64, 64), edge="pad", keep=keep,
                            channels=(0, 1, 2))
    (record,) = cut_array(data[..., :4], cells, geometry, channels_last=True)
    region = cells
    if keep == "object_bbox":
        region = np.zeros_like(cells)
        region[91:113, 91:121] = 1
    box = ndimage.find_objects(region)[0]
    (top, left), _centre, _edge = ops_engine._ph_fixed_window(region, box, 1, 64)
    assert (record["bbox_y0"], record["bbox_x0"]) == (top, left)
