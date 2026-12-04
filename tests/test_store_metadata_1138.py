"""Item 1138 stage 1, part 1: the shared field writer metadata, for Make Masks and OPS alike.

* ``omero`` channel labels come from the field record ``source_channels``
  when the writer has no channel names of its own.
* The physical pixel size is written when it is known
  (``PlateWriter.set_pixel_size``), for the image and every later label
  writer of the store; a z step that is not known is never invented.
* ``z_source`` records where a z axis came from (``axis``, ``file_name``
  or ``inferred``).
* The axis-folding guard: OPS stores a leading axis as z only when the file
  names it ``Z``; an unnamed leading axis is refused, not folded.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("zarr")
tifffile = pytest.importorskip("tifffile")

from spacr import ops_engine
from spacr.image_store import (_compact_labels, _stack_writer, _write_stack_field,
                               _write_stack_series, _write_volume_field, read_image,
                               read_labels)


def _meta(path):
    return json.loads((path / "zarr.json").read_text(encoding="utf-8"))


def _scale(path):
    """The level-0 scale of a multiscale group and its axis units."""
    scale = _meta(path)["attributes"]["ome"]["multiscales"][0]
    axes = scale.get("axes") or scale["coordinateSystems"][0]["axes"]
    transform = scale["datasets"][0]["coordinateTransformations"][0]
    steps = transform.get("transformations") or [transform]
    found = next(step["scale"] for step in steps if "scale" in step)
    return found, [a.get("unit") for a in axes]


def test_omero_labels_come_from_source_channels(tmp_path):
    writer = _stack_writer(tmp_path, "P1")
    image = np.arange(2 * 8 * 8, dtype=np.uint16).reshape(8, 8, 2)
    key = _write_stack_field(writer, "P1_A01_1_1.npy", image, ["DAPI", "GFP"])
    channels = _meta(writer.path / key)["attributes"]["ome"]["omero"]["channels"]
    assert [c["label"] for c in channels] == ["DAPI", "GFP"]
    assert np.array_equal(read_image(writer.path / key), np.moveaxis(image, -1, 0))


def test_pixel_size_is_written_when_known_and_shared_with_label_writers(tmp_path):
    from spacr.image_store import PlateWriter

    writer = _stack_writer(tmp_path, "P1", pixel_size_um=0.65)
    key = _write_stack_field(writer, "P1_A01_1_1.npy", np.ones((8, 8, 1), np.uint16), ["0"])
    scale, units = _scale(writer.path / key)
    assert scale == [1.0, 0.65, 0.65] and units[1:] == ["micrometer", "micrometer"]
    labels = PlateWriter(tmp_path, "P1", store_path=writer.path, shards=True)
    labels.write_labels("A01", 1, {"cell": _compact_labels(np.ones((8, 8), np.uint32))},
                        keep_others=True)
    assert _scale(writer.path / key / "labels" / "cell")[0] == [0.65, 0.65]
    assert read_labels(writer.path / key, "cell").dtype == np.uint16
    with pytest.raises(ValueError):
        writer.set_pixel_size(0.5)


def test_an_unknown_z_step_is_not_invented(tmp_path):
    writer = _stack_writer(tmp_path, "P1", pixel_size_um=0.65)
    frame = np.ones((1, 3, 8, 8), np.uint16)
    key = _write_stack_series(writer, ["P1_A01_1_1.npy"], [frame], ["0"], z_planes=True,
                              z_source="axis")
    scale, units = _scale(writer.path / key)
    assert scale == [1.0, 1.0, 1.0, 1.0] and "micrometer" not in units
    stepped = _stack_writer(tmp_path / "z", "P1", pixel_size_um=0.65, z_step_um=2.0)
    key = _write_stack_series(stepped, ["P1_A01_1_1.npy"], [frame], ["0"], z_planes=True)
    assert _scale(stepped.path / key)[0] == [1.0, 2.0, 0.65, 0.65]


def test_without_a_pixel_size_nothing_physical_is_written(tmp_path):
    writer = _stack_writer(tmp_path, "P1")
    key = _write_stack_field(writer, "P1_A01_1_1.npy", np.ones((8, 8, 1), np.uint16), ["0"])
    assert "pixel_size_um" not in _meta(writer.path)["attributes"].get("spacr", {})
    assert _scale(writer.path / key)[0] == [1.0, 1.0, 1.0]


def test_z_source_is_recorded(tmp_path):
    writer = _stack_writer(tmp_path, "P1")
    frame = np.ones((1, 2, 8, 8), np.uint16)
    _write_stack_series(writer, ["P1_A01_1_1.npy"], [frame], ["0"], z_planes=True,
                        z_source="file_name")
    _write_stack_series(writer, ["P1_A01_2_1.npy"], [frame], ["0"], z_planes=True)
    _write_volume_field(writer, "P1_A01_3_1.npy", np.ones((2, 8, 8, 1), np.uint16), ["0"],
                        z_source="axis")
    _write_stack_field(writer, "P1_A01_4_1.npy", np.ones((8, 8, 1), np.uint16), ["0"])
    found = {int(e["field"]): e.get("z_source") for e in writer._committed.values()}
    assert found == {1: "file_name", 2: "inferred", 3: "axis", 4: None}
    with pytest.raises(ValueError, match="z_source"):
        _write_stack_series(writer, ["P1_A01_5_1.npy"], [frame], ["0"], z_planes=True,
                            z_source="guess")


def _frame(tmp_path, array, axes=None):
    path = tmp_path / "f.tif"
    tifffile.imwrite(path, array, **({"metadata": {"axes": axes}} if axes else {}))
    return ops_engine._ph_field_frame({"site": 0, "files": {"DAPI": str(path)},
                                       "channels": ["DAPI"], "secondary": None})


def test_a_named_z_axis_is_stored_as_z(tmp_path):
    stack = np.arange(4 * 8 * 8, dtype=np.uint16).reshape(4, 8, 8)
    result = _frame(tmp_path, stack, "ZYX")
    assert result["z"] and result["frame"].shape == (1, 4, 8, 8)
    assert np.array_equal(result["frame"][0], stack)


def test_an_unnamed_leading_axis_is_refused_not_folded_into_z(tmp_path):
    result = _frame(tmp_path, np.ones((4, 8, 8), np.uint16))
    assert result["frame"] is None
    assert "only a named Z axis" in result["unreadable"][0][1]


def test_a_plane_with_a_size_one_leading_axis_is_not_refused(tmp_path):
    result = _frame(tmp_path, np.ones((1, 8, 8), np.uint16))
    assert result["frame"] is not None and not result["z"]
    assert ops_engine._ph_z_named(np.ones((8, 8)), "")
    assert not ops_engine._ph_z_named(np.ones((2, 3, 8, 8)), "ZTYX")
    assert ops_engine._ph_z_named(np.ones((1, 3, 8, 8)), "TZYX")


def test_named_zcyx_takes_the_channel_and_keeps_z(tmp_path):
    stack = np.arange(4 * 2 * 8 * 8, dtype=np.uint16).reshape(4, 2, 8, 8)
    path = tmp_path / "two.tif"
    tifffile.imwrite(path, stack, metadata={"axes": "ZCYX"})
    result = ops_engine._ph_field_frame({"site": 0, "files": {"DAPI-GFP": str(path)},
                                         "channels": ["DAPI", "GFP"], "secondary": None})
    assert result["z"] and result["frame"].shape == (2, 4, 8, 8)
    assert np.array_equal(result["frame"][1], stack[:, 1])


def test_plate_b_second_a594_is_not_stored_as_another_channel(tmp_path):
    """Item 1138e: two A594 files per field (Funk plate B) give ONE A594 channel in fov.ome.zarr.

    ``_ph_acquisition_index`` keeps the later acquisition's A594 under the
    token ``A594@1`` (the registration reference); ``_ph_field_planes`` reads
    only the ``ops_ph_channels``, so the stored field holds the primary A594
    and the ``A594@1`` file is not written (it is read again from its TIFF
    when the shift is registered).
    """
    first = np.stack([np.full((8, 8), v, np.uint16) for v in (1, 2, 3)])
    second = np.full((8, 8), 99, np.uint16)
    af750 = np.full((8, 8), 4, np.uint16)
    paths = {}
    for name, array, axes in (("p.tif", first, "CYX"), ("a2.tif", second, "YX"),
                              ("af.tif", af750, "YX")):
        tifffile.imwrite(tmp_path / name, array, metadata={"axes": axes})
        paths[name] = str(tmp_path / name)
    files = {"DAPI-GFP-A594": paths["p.tif"], "AF750": paths["af.tif"],
             "A594@1": paths["a2.tif"]}
    channels = ["DAPI", "GFP", "A594", "AF750"]
    result = ops_engine._ph_field_frame({"site": 0, "files": files, "channels": channels,
                                         "secondary": None})
    assert result["frame"].shape == (4, 8, 8)
    assert result["frame"][2].max() == 3 and 99 not in result["frame"]
    writer = _stack_writer(tmp_path / "run", "P1")
    _write_stack_field(writer, "P1_A1_0.npy", np.moveaxis(result["frame"], 0, -1), channels)
    entry = next(iter(writer._committed.values()))
    assert entry["source_channels"] == channels
