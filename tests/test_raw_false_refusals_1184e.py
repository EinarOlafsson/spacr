"""Item 1184e: whole files that were refused are read, and the same files cut short are still refused."""
import json
import logging
import os
import struct

import numpy as np
import pytest
import tifffile

from spacr import ops_engine
from spacr.raw_integrity import (RawIntegrityError, deep_problems, refuse_zero_tail,
                                 scan_zero_tails, strict_tiff_read, zero_tails_in_array)

H, W = 200, 160


def _signal(seed=1):
    return np.random.default_rng(seed).integers(90, 250, (H, W), dtype=np.uint8)


def _stack(path, planes, listed=None, pages=None, **summary):
    """A Micro-Manager 1.4 stack file: header, JSON summary, pages, index map."""
    declared = {"MicroManagerVersion": "1.4.23", "Channels": len(planes), "Slices": 1,
                "Frames": 1, "Positions": 7, "Height": H, "Width": W, "PixelType": "GRAY16",
                "Prefix": "acquisition_1", **summary}
    text = json.dumps(declared).encode()
    body = bytearray(b"II*\0" + bytes(36)) + text
    body += bytes(len(body) % 2)
    offsets, size = [], H * W * 2
    count = len(planes) if pages is None else pages
    for number, plane in enumerate(planes[:count]):
        at = len(body)
        offsets.append(at)
        tags = [(256, 4, 1, W), (257, 4, 1, H), (258, 3, 1, 16), (259, 3, 1, 1), (262, 3, 1, 1),
                (273, 4, 1, at + 162), (277, 3, 1, 1), (278, 4, 1, H), (279, 4, 1, size),
                (284, 3, 1, 1), (296, 3, 1, 1), (339, 3, 1, 1),
                (51123, 2, 3, int.from_bytes(b"{}\0\0", "little"))]
        body += struct.pack("<H", len(tags)) + b"".join(struct.pack("<HHII", *t) for t in tags)
        body += struct.pack("<I", at + 162 + size if number + 1 < count else 0)
        body += plane.astype("<u2").tobytes()
    index = listed or [(c, 0, 0, 5) for c in range(len(offsets))]
    end = len(body)
    body += struct.pack("<II", 3453623, len(index))
    for row, at in zip(index, offsets + offsets[-1:] * len(index)):
        body += struct.pack("<5I", *row, at)
    notes = len(body)
    body += struct.pack("<II2s", 347834724, 2, b"[]") + struct.pack("<II2s", 84720485, 2, b"{}")
    struct.pack_into("<I", body, 4, offsets[0])
    struct.pack_into("<8I", body, 8, 54773648, end, 483765892, notes, 99384722, notes + 10,
                     2355492, len(text))
    with open(path, "wb") as handle:
        handle.write(body)
    return str(path), offsets


def _planes(count=3):
    return [_signal(n) for n in range(count)]


def _refusal(path):
    with pytest.raises(RawIntegrityError) as caught:
        ops_engine._load_tiff(path)
    return str(caught.value)


def test_a_renamed_micromanager_tile_is_read_whole(tmp_path, caplog):
    path, _offsets = _stack(tmp_path / "renamed_Tile-5.sbs.tif", _planes())
    with caplog.at_level(logging.WARNING, "tifffile"):
        array = strict_tiff_read(path, lambda: tifffile.imread(path))
    assert "MMStack file name is invalid" in caplog.text
    assert np.array_equal(array, np.stack(_planes()))
    assert np.array_equal(ops_engine._load_tiff(path)[0], array) and deep_problems(path) == []


@pytest.mark.parametrize("summary", [{"Frames": 4}, {"Slices": 2}, {"Channels": 5}])
def test_a_stack_that_continues_in_other_files_is_refused_with_that_reason(tmp_path, summary):
    path, _offsets = _stack(tmp_path / "renamed.tif", _planes(), **summary)
    text = _refusal(path)
    assert "this file holds 3; the stack continues in other files" in text


def test_a_second_position_with_planes_missing_is_refused(tmp_path):
    listed = [(0, 0, 0, 2), (1, 0, 0, 2), (0, 0, 0, 3)]
    path, _offsets = _stack(tmp_path / "renamed.tif", _planes(), listed, Channels=2)
    assert "position 3, this file holds 1" in _refusal(path)


def test_an_index_that_does_not_match_the_pages_is_refused(tmp_path):
    listed = [(c, 0, 0, 5) for c in range(3)]
    path, _offsets = _stack(tmp_path / "renamed.tif", _planes(), listed, pages=2)
    assert "lists 3 planes, the file has 2 pages" in _refusal(path)


def test_a_frame_size_unlike_the_metadata_is_refused(tmp_path):
    path, _offsets = _stack(tmp_path / "renamed.tif", _planes(), Height=H + 1)
    assert "metadata declares (201, 160)" in _refusal(path)


@pytest.mark.parametrize("cut", ["tail", "middle", "short"])
def test_a_renamed_tile_cut_short_is_refused(tmp_path, cut):
    path, offsets = _stack(tmp_path / "renamed.tif", _planes())
    size = os.path.getsize(path)
    with open(path, "r+b") as handle:
        if cut == "short":
            handle.truncate(offsets[2] + 9000)
        else:
            handle.seek(offsets[1] + 20000)
            handle.write(bytes((size if cut == "tail" else offsets[1] + 50000)
                               - offsets[1] - 20000))
    assert _refusal(path) and deep_problems(path)


def test_any_other_warning_beside_the_accepted_one_refuses(tmp_path):
    path, _offsets = _stack(tmp_path / "renamed.tif", _planes())

    def read():
        logging.getLogger("tifffile").warning("F MMStack is missing 2 pages. Missing data are zeroed")
        return tifffile.imread(path)

    with pytest.raises(RawIntegrityError, match="MMStack is missing 2 pages"):
        strict_tiff_read(path, read)
    with pytest.raises(RawIntegrityError, match="series is missing files"):
        strict_tiff_read(path, lambda: logging.getLogger("tifffile").warning(
            "F MMStack series is missing files. Returning subset"))


def _colour(path, samples, planar, **options):
    data = np.stack(samples, -1 if planar == "contig" else 0)
    tifffile.imwrite(path, data, photometric="rgb", planarconfig=planar, metadata=None, **options)
    return str(path)


def _verdicts(path):
    """Refused by the streamed check, by the array with and without axes, and by the two readers."""
    from PIL import Image

    from spacr.io import load_images_from_paths

    with tifffile.TiffFile(path) as handle:
        array, axes = handle.series[0].asarray(), handle.series[0].axes
    out = [bool(scan_zero_tails(path).tails), bool(zero_tails_in_array(array, axes, path).tails),
           bool(zero_tails_in_array(array, path=path).tails), bool(deep_problems(path))]
    reads = [lambda: ops_engine._load_tiff(path)]
    with Image.open(path) as image:
        if image.mode == "RGB":
            reads.append(lambda: load_images_from_paths({"k": [path]}))
    for read in reads:
        try:
            read()
            out.append(False)
        except RawIntegrityError:
            out.append(True)
    return set(out)


@pytest.mark.parametrize("channel", [0, 1, 2])
def test_an_interleaved_export_of_one_colour_is_read(tmp_path, channel):
    samples = [np.zeros((H, W), np.uint8)] * 3
    samples[channel] = _signal()
    path = _colour(tmp_path / "one.tif", samples, "contig", rowsperstrip=16)
    assert _verdicts(path) == {False}


def _zero(path, first, last):
    with tifffile.TiffFile(path) as handle:
        page = handle.pages[0]
        start, end = page.dataoffsets[0], page.dataoffsets[-1] + page.databytecounts[-1]
    a, b = (start + int((end - start) * share) for share in (first, last))
    with open(path, "r+b") as handle:
        handle.seek(a)
        handle.write(bytes(b - a))


@pytest.mark.parametrize("planar", ["contig", "separate"])
@pytest.mark.parametrize("cut", [(0.6, 1), (0.3, 0.6), (0.1, 0.25)])
@pytest.mark.parametrize("kind", ["colour", "grey", "one"])
def test_a_colour_image_cut_short_is_refused(tmp_path, planar, cut, kind):
    empty = np.zeros((H, W), np.uint8)
    samples = {"colour": _planes(), "grey": [_signal()] * 3,
               "one": [_signal(), empty, empty]}[kind]
    path = _colour(tmp_path / "cut.tif", samples, planar, rowsperstrip=16)
    if kind == "one" and planar == "separate":
        cut = (cut[0] / 3, cut[1] / 3)
    _zero(path, *cut)
    assert _verdicts(path) == {True}


def test_an_empty_separate_channel_before_later_data_is_content(tmp_path):
    empty = np.zeros((H, W), np.uint8)
    path = _colour(tmp_path / "middle.tif", [_signal(1), empty, _signal(2)], "separate")
    assert _verdicts(path) == {False}


@pytest.mark.parametrize("stored_last", [False, True])
def test_an_empty_last_channel_is_judged_by_its_stored_position(tmp_path, stored_last):
    empty = np.zeros((H, W), np.uint8)
    stored = [_signal(1), _signal(2), empty] if stored_last else [empty, _signal(1), _signal(2)]
    path = _colour(tmp_path / "last.tif", stored, "separate", rowsperstrip=H)
    if not stored_last:
        with tifffile.TiffFile(path, mode="r+") as handle:
            a, b, c = handle.pages[0].dataoffsets
            handle.pages[0].tags["StripOffsets"].overwrite((b, c, a))
        assert not tifffile.imread(path)[2].any()
    assert _verdicts(path) == {stored_last}


def test_a_colour_picture_without_a_tiff_is_judged_over_its_samples():
    image = np.zeros((H, W, 3), np.uint8)
    image[..., 1] = _signal()
    refuse_zero_tail("field.png", image)
    image[100:] = 0
    with pytest.raises(RawIntegrityError, match="rows 100-199"):
        refuse_zero_tail("field.png", image)
