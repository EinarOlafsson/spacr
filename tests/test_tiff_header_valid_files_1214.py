"""Valid TIFFs of every common writer pass the header check; damaged tables do not (item 1214).

The header of a classic TIFF is its bytes 0 to 7 and of a BigTIFF its bytes 0
to 15. OpenCV, and Pillow with a compression, write the pixels straight after
it, ahead of the page directory, so offset 8 is valid data.
"""
from __future__ import annotations

import struct

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

from spacr import ops_engine, raw_integrity                          # noqa: E402
from tests.test_ops_phenotype_run_v2 import models                   # noqa: E402,F401
from tests.test_ops_raw_exclusion_1214 import SITES, _prepared, _run, _tile  # noqa: E402


def _plane(seed=0):
    """A uint16 plane without a zero value."""
    return np.random.default_rng(seed).integers(200, 4000, (61, 67)).astype(np.uint16)


def _cv2(path, plane, *flags):
    """Write with OpenCV."""
    cv2 = pytest.importorskip("cv2")
    assert cv2.imwrite(path, plane, list(flags))


def _pillow(path, plane, compression=None):
    """Write with Pillow."""
    image = pytest.importorskip("PIL.Image")
    image.fromarray(plane).save(path, compression=compression)


def _tifffile(path, plane, **options):
    """Write with tifffile."""
    tifffile.imwrite(path, plane, **options)


WRITERS = {
    "cv2_default": _cv2,
    "cv2_none": lambda p, a: _cv2(p, a, 259, 1),
    "cv2_lzw": lambda p, a: _cv2(p, a, 259, 5),
    "cv2_deflate": lambda p, a: _cv2(p, a, 259, 8),
    "pillow_none": _pillow,
    "pillow_lzw": lambda p, a: _pillow(p, a, "tiff_lzw"),
    "pillow_deflate": lambda p, a: _pillow(p, a, "tiff_deflate"),
    "classic": _tifffile,
    "big_endian": lambda p, a: _tifffile(p, a, byteorder=">"),
    "bigtiff": lambda p, a: _tifffile(p, a, bigtiff=True),
    "bigtiff_big_endian": lambda p, a: _tifffile(p, a, bigtiff=True, byteorder=">"),
    "tiled": lambda p, a: _tifffile(p, a, tile=(32, 32)),
    "tiled_zlib": lambda p, a: _tifffile(p, a, tile=(32, 32), compression="zlib"),
    "zlib": lambda p, a: _tifffile(p, a, compression="zlib"),
    "strips": lambda p, a: _tifffile(p, a, rowsperstrip=7),
    "imagej": lambda p, a: _tifffile(p, a, imagej=True),
}


@pytest.mark.parametrize("writer", sorted(WRITERS))
def test_a_valid_file_is_accepted_and_read_unchanged(tmp_path, writer):
    planes = [_plane(site) for site in range(6)]
    paths = [str(tmp_path / f"GFP_Site-{site}.tif") for site in range(6)]
    for path, plane in zip(paths, planes):
        WRITERS[writer](path, plane)
    for deep in (False, "outliers", True):
        assert raw_integrity.check_raw_files(paths, group_key=lambda p: "GFP", deep=deep) == []
    for path, plane in zip(paths, planes):
        assert raw_integrity.refuse_bad_header(path) is None
        array, _axes = ops_engine._load_tiff(path)
        assert np.array_equal(np.squeeze(array), plane)


def test_opencv_writes_at_byte_eight(tmp_path):
    """The case that was refused: pixels directly after the classic header."""
    path = str(tmp_path / "a.tif")
    _cv2(path, _plane())
    with tifffile.TiffFile(path) as handle:
        assert handle.pages[0].dataoffsets[0] == 8


@pytest.mark.parametrize("array", [
    np.random.default_rng(1).integers(0, 2, (9, 13)).astype(bool),
    np.random.default_rng(2).integers(0, 255, (9, 13, 3)).astype(np.uint8),
    np.random.default_rng(3).random((9, 13)).astype(np.float32)], ids=["bilevel", "rgb", "float"])
def test_rows_padded_to_a_byte_and_several_samples_fit_the_page(tmp_path, array):
    path = str(tmp_path / "a.tif")
    tifffile.imwrite(path, array, photometric="rgb" if array.ndim == 3 else "minisblack")
    assert raw_integrity.tiff_header(path)[0] == []
    planar = str(tmp_path / "b.tif")
    if array.ndim == 3:
        tifffile.imwrite(planar, np.moveaxis(array, 2, 0), photometric="rgb",
                         planarconfig="separate")
        assert raw_integrity.tiff_header(planar)[0] == []


def _at_offset(path, stack, offset, order="<"):
    """Write a classic TIFF whose pixels start at byte ``offset``, as ImageJ lays it out.

    The first page directory follows the header; the planes are contiguous;
    the directories of the later planes follow the pixels.
    """
    planes = np.atleast_3d(stack.T).T
    count, height, width = planes.shape
    size, entries = height * width * 2, 10
    directory = 2 + 12 * entries + 4
    end = offset + count * size
    with open(path, "wb") as handle:
        handle.write((b"II" if order == "<" else b"MM") + struct.pack(order + "HI", 42, 8))
        for index in range(count):
            here = 8 if index == 0 else end + (index - 1) * directory
            following = 0 if index == count - 1 else end + index * directory
            handle.seek(here)
            handle.write(struct.pack(order + "H", entries))
            for tag, kind, value in ((256, 4, width), (257, 4, height), (258, 3, 16),
                                     (259, 3, 1), (262, 3, 1), (273, 4, offset + index * size),
                                     (277, 3, 1), (278, 4, height), (279, 4, size), (284, 3, 1)):
                handle.write(struct.pack(order + "HHI", tag, kind, 1)
                             + (struct.pack(order + "I", value) if kind == 4
                                else struct.pack(order + "HH", value, 0)))
            handle.write(struct.pack(order + "I", following))
        handle.seek(offset)
        handle.write(planes.astype(order + "u2").tobytes())
        handle.seek(max(end, end + (count - 1) * directory))
        handle.truncate()


def _refused(paths):
    """What the preflight refuses of one channel group, for every depth."""
    return [(deep, p.path, p.detail) for deep in (False, "outliers", True)
            for p in raw_integrity.check_raw_files(paths, group_key=lambda q: 0, deep=deep)]


@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("planes, offset", [(1, 318), (5, 4335), (1, 369), (1, 370), (2, 1980)],
                         ids=["sbs", "sbs_c1", "af750", "gfp_a594_af750", "dapi_gfp"])
def test_the_layouts_of_the_funk_plates_are_accepted(tmp_path, planes, offset, order):
    """First data offsets measured on the Funk tiles."""
    stack = np.stack([_plane(p) for p in range(planes)])
    paths = [str(tmp_path / f"a_Site-{site}.tif") for site in range(5)]
    for path in paths:
        _at_offset(path, stack, offset, order)
        with tifffile.TiffFile(path) as handle:
            assert len(handle.pages) == planes and handle.pages[0].dataoffsets[0] == offset
        assert np.array_equal(tifffile.imread(path), np.squeeze(stack))
        assert raw_integrity.refuse_bad_header(path) is None
    assert _refused(paths) == []


def test_a_minority_of_offsets_is_accepted_without_a_full_read(tmp_path, monkeypatch):
    """95 files at 370 and 5 at 369: the offset follows the length of the description."""
    paths = [str(tmp_path / f"AF750_Site-{site}.tif") for site in range(100)]
    for site, path in enumerate(paths):
        _at_offset(path, _plane(site), 369 if site >= 95 else 370)
    assert _refused(paths) == []
    monkeypatch.setattr(raw_integrity, "deep_problems",
                        lambda path: pytest.fail(f"{path} was read in full"))
    assert raw_integrity.check_raw_files(paths, group_key=lambda p: 0, deep="outliers") == []


@pytest.mark.parametrize("writer", ["classic", "strips", "tiled_zlib", "cv2_default", "bigtiff"])
def test_files_written_again_by_other_software_are_accepted_beside_the_originals(
        tmp_path, writer):
    paths = [str(tmp_path / f"AF750_Site-{site}.tif") for site in range(30)]
    for site, path in enumerate(paths):
        if site % 6 == 0:
            WRITERS[writer](path, _plane(site))
        else:
            _at_offset(path, _plane(site), 370)
    assert _refused(paths) == []
    _overwrite(paths[7], "StripOffsets", 0)
    assert {path for _deep, path, _detail in _refused(paths)} == {paths[7]}


def _overwrite(path, tag, value):
    """Change one tag of the first page in place."""
    with tifffile.TiffFile(path, mode="r+") as handle:
        handle.pages[0].tags[tag].overwrite(value)


@pytest.mark.parametrize("options, last", [
    ({}, 7), ({"byteorder": ">"}, 7), ({"bigtiff": True}, 15),
    ({"bigtiff": True, "byteorder": ">"}, 15)],
    ids=["classic", "big_endian", "bigtiff", "bigtiff_big_endian"])
def test_an_offset_inside_the_header_is_refused_up_to_its_last_byte(tmp_path, options, last):
    path = str(tmp_path / "a.tif")
    for offset in (0, 4, last):
        _tifffile(path, _plane(), **options)
        _overwrite(path, "StripOffsets", offset)
        with pytest.raises(raw_integrity.RawIntegrityError, match=f"data offset {offset} lies"):
            raw_integrity.refuse_bad_header(path)
        with pytest.raises(raw_integrity.RawIntegrityError, match="damaged TIFF header"):
            ops_engine._load_tiff(path)
    _tifffile(path, _plane(), **options)
    _overwrite(path, "StripOffsets", last + 1)
    assert raw_integrity.tiff_header(path)[0] == []


def test_data_past_the_end_and_a_wrong_strip_table_are_refused(tmp_path):
    path = str(tmp_path / "a.tif")
    _tifffile(path, _plane())
    _overwrite(path, "StripOffsets", 10 ** 6)
    assert "runs past the end of the file" in raw_integrity.tiff_header(path)[0][0]
    with pytest.raises(raw_integrity.RawIntegrityError):
        ops_engine._load_tiff(path)
    _tifffile(path, _plane())
    _overwrite(path, "StripByteCounts", 100)
    with pytest.raises(raw_integrity.RawIntegrityError, match="byte counts sum to 100"):
        raw_integrity.refuse_bad_header(path)


def test_a_run_on_opencv_tiles_leaves_nothing_out(tmp_path, models):
    root = _prepared(tmp_path / "cv2")
    for site in SITES:
        for channel in ("DAPI", "GFP", "AF750"):
            path = _tile(root, site, channel)
            _cv2(path, np.squeeze(tifffile.imread(path)))
            with tifffile.TiffFile(path) as handle:
                assert handle.pages[0].dataoffsets[0] == 8
    report = _run(root)["wells"]["A1"]
    assert report["failed_fields"] == [] and "raw_exclusions" not in report
    assert report["ph_fields"]["ph_segment"]["segmented"] == len(SITES)
