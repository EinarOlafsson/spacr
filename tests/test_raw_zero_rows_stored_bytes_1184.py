"""Item 1184: in a compressed TIFF the stored bytes tell an edge tile from a cut copy.

Tiles cut from a stitched well are zero outside the imaged area, in steps,
often without one whole zero column. The pixel rule took them for copies cut
short. A cut copy holds zero bytes where its compressed data should be.
"""
from pathlib import Path

import numpy as np
import pytest
import tifffile

from spacr import ops_engine
from spacr.raw_integrity import (
    RawIntegrityError,
    check_raw_files,
    check_raw_main,
    scan_zero_tails,
    zero_tails_in_array,
)
from spacr.tiff_io import _stored_bytes_written

H, W = 400, 256
LAYOUTS = {
    "row_strips": {"rowsperstrip": 1},
    "strips_of_32": {"rowsperstrip": 32},
    "predictor": {"rowsperstrip": 8, "predictor": True},
    "tiles": {"tile": (64, 64)},
    "bigtiff": {"rowsperstrip": 4, "bigtiff": True},
}
CODECS = ("lzw", "zlib", "packbits")


def _image(seed=0):
    return np.random.default_rng(seed).integers(100, 4000, (H, W), dtype="uint16")


def _stepped(top=False):
    """A stitched-well edge: zero rows, a staircase, no whole zero column."""
    image = _image(1)
    image[150:, 80:] = 0
    image[260:] = 0
    return image[::-1].copy() if top else image


def _write(path, image, codec, layout):
    if codec == "packbits" and layout == "predictor":
        pytest.skip("tifffile writes no predictor with PackBits")
    tifffile.imwrite(path, image, compression=codec, photometric="minisblack",
                     **LAYOUTS[layout])
    return str(path)


def _table(path, page=0):
    with tifffile.TiffFile(path) as handle:
        return list(handle.pages[page].dataoffsets), list(handle.pages[page].databytecounts)


def _blank(path, start, stop):
    data = bytearray(Path(path).read_bytes())
    data[start:stop] = bytes(stop - start)
    Path(path).write_bytes(bytes(data))


def _unwrite(path, first, last, page=0):
    """Set the offsets and byte counts of strips ``first``-``last`` to 0.

    tifffile reads such a strip as zero pixels without an error, where a
    strip of zero bytes mostly fails to decode.
    """
    with tifffile.TiffFile(path) as handle:
        tags = [handle.pages[page].tags[name] for name in ("StripOffsets", "StripByteCounts")]
        spots = [(t.valueoffset, {3: 2, 4: 4, 16: 8}[int(t.dtype)]) for t in tags]
    data = bytearray(Path(path).read_bytes())
    for start, size in spots:
        data[start + first * size:start + (last + 1) * size] = bytes((last + 1 - first) * size)
    Path(path).write_bytes(bytes(data))


def _read_refuses(path):
    try:
        ops_engine._load_tiff(path)
    except RawIntegrityError:
        return True
    return False


def _verdicts(path, folder):
    """Refused by: the deep check, the preflight, the OPS reader, check-raw."""
    # four large siblings make the file a size outlier, which the preflight reads in full
    sites = {1: {"C": path}}
    for site in range(2, 7):
        sibling = folder / f"sibling_{site}.tif"
        if not sibling.exists():
            tifffile.imwrite(sibling, np.tile(_image(site), (4, 4)), compression="lzw",
                             photometric="minisblack")
        sites[site] = {"C": str(sibling)}
    preflight = ops_engine._raw_exclusions({"A1": {0: sites}}, ["A1"], "phenotype_source")
    alone = folder / f"alone_{Path(path).stem}"
    alone.mkdir()
    (alone / "tile.tif").write_bytes(Path(path).read_bytes())
    return {"deep": bool(check_raw_files([path], deep=True)),
            "preflight": any(v["site"] == 1 for v in preflight.values()),
            "read": _read_refuses(path),
            "check-raw": check_raw_main([str(alone)]) == 1}


@pytest.mark.parametrize("codec", CODECS)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("top", [False, True])
def test_stepped_edge_tiles_are_read(tmp_path, codec, layout, top):
    from spacr.io import load_images_from_paths

    image = _stepped(top)
    path = _write(tmp_path / "edge.tif", image, codec, layout)
    assert zero_tails_in_array(image).tails, "the pixel rule alone takes this for a cut"
    assert set(_verdicts(path, tmp_path).values()) == {False}
    np.testing.assert_array_equal(ops_engine._load_tiff(path)[0], image)
    if not (codec == "packbits" and layout == "tiles"):  # Pillow's own codec limits
        np.testing.assert_array_equal(load_images_from_paths({"k": [path]})["k"][0], image)


@pytest.mark.parametrize("codec", CODECS)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("share", [0.1, 0.5, 0.8])
@pytest.mark.parametrize("stray", [False, True])
@pytest.mark.parametrize("edge", [False, True])
def test_cut_compressed_copies_are_refused_everywhere(tmp_path, codec, layout, share, stray, edge):
    path = _write(tmp_path / "cut.tif", _stepped(top=True) if edge else _image(), codec, layout)
    offsets, counts = _table(path)
    begin, end = offsets[0], offsets[-1] + counts[-1]
    stop = offsets[int(len(offsets) * 0.95)] if stray else end
    _blank(path, begin + int((end - begin) * share), stop)
    assert set(_verdicts(path, tmp_path).values()) == {True}


@pytest.mark.parametrize("codec", CODECS)
def test_a_cut_inside_the_empty_part_of_an_edge_tile_is_refused(tmp_path, codec):
    path = _write(tmp_path / "edge.tif", _stepped(), codec, "row_strips")
    offsets, counts = _table(path)
    _blank(path, offsets[300] + counts[300] // 2, offsets[-1] + counts[-1])
    assert check_raw_files([path], deep=True) and _read_refuses(path)


def test_every_zero_run_is_checked_not_only_the_longest(tmp_path):
    image = _image()
    image[:200] = 0
    path = _write(tmp_path / "t.tif", image, "lzw", "row_strips")
    _unwrite(path, 360, H - 1)
    assert [(t.first_row, t.last_row) for t in scan_zero_tails(path).tails] == [(360, 399)]


def test_a_cut_is_found_beside_whole_zero_columns(tmp_path):
    image = _image()
    image[:, :40] = 0
    path = _write(tmp_path / "t.tif", image, "lzw", "row_strips")
    _unwrite(path, 200, H - 1)
    assert scan_zero_tails(path).tails and _read_refuses(path)


@pytest.mark.parametrize("planar", ["separate", "contig"])
def test_planes_are_matched_to_their_page_and_sample(tmp_path, planar):
    stack = np.stack([_stepped(), _image(3), _stepped(top=True)] * 2).reshape(2, 3, H, W)
    path = str(tmp_path / "stack.tif")
    data = stack if planar == "separate" else np.moveaxis(stack, 1, -1)
    tifffile.imwrite(path, data, compression="lzw", photometric="rgb",
                     planarconfig=planar, rowsperstrip=4)
    assert scan_zero_tails(path).tails == () and not _read_refuses(path)
    # strips of 4 rows: page 1, its second sample when the samples are stored apart
    _unwrite(path, *((125, 199) if planar == "separate" else (25, 99)), page=1)
    planes = [t.plane for t in scan_zero_tails(path).tails]
    assert planes == ([4] if planar == "separate" else [3, 4, 5])
    assert _read_refuses(path)


@pytest.mark.parametrize("layout", ["row_strips", "strips_of_32", "predictor", "bigtiff"])
@pytest.mark.parametrize("stray", [False, True])
def test_strips_never_written_are_refused_everywhere(tmp_path, layout, stray):
    path = _write(tmp_path / "cut.tif", _stepped(top=True), "lzw", layout)
    strips = len(_table(path)[0])
    _unwrite(path, strips // 2, strips - (2 if stray else 1))
    assert zero_tails_in_array(tifffile.imread(path), path=path).tails
    assert set(_verdicts(path, tmp_path).values()) == {True}


def test_uncompressed_files_keep_the_pixel_rule(tmp_path):
    for name, image in (("edge", _stepped()), ("cut", _image())):
        path = str(tmp_path / f"{name}.tif")
        tifffile.imwrite(path, image, photometric="minisblack", rowsperstrip=1)
        if name == "cut":
            offsets, counts = _table(path)
            _blank(path, offsets[200], offsets[-1] + counts[-1])
        assert scan_zero_tails(path).tails and _read_refuses(path)


def test_stored_bytes_rule():
    body = bytes(range(1, 200))
    assert _stored_bytes_written(body, len(body), False)
    assert not _stored_bytes_written(b"", 0, False)
    assert not _stored_bytes_written(body, len(body) + 1, False)
    assert not _stored_bytes_written(bytes(40), 40, True)
    assert not _stored_bytes_written(body + bytes(4), len(body) + 4, True)
    hole = body + bytes(16) + body
    assert not _stored_bytes_written(hole, len(hole), False)
    assert _stored_bytes_written(hole, len(hole), True)
