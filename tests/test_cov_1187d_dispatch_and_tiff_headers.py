"""Coverage of the CLI dispatch entries and the TIFF header reads of item 1184.

``spacr check-raw``, ``spacr check-store``, ``spacr crops`` and ``spacr
relocate-record`` are dispatched before the window parser; each entry is
run here on an argument it refuses. The TIFF header helpers of
:mod:`spacr.tiff_io` (pages, the declared data end, the pixel end of a
contiguous series and the page shortfall of a stack cut at a plane boundary)
are checked on small real files and, for the header shapes tifffile does
not write, on a stand-in.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

from spacr import tiff_io


def test_the_dispatch_entries_refuse_a_missing_folder(tmp_path, capsys):
    from spacr.__main__ import main

    missing = str(tmp_path / "missing")
    assert main(["check-raw", missing]) == 2
    assert main(["check-store", str(tmp_path), "--null-types"]) == 2
    assert main(["crops", missing]) == 2
    assert main(["relocate-record", str(tmp_path), "--well", "A2", "--root", missing,
                 "--mode", "plate"]) == 2
    err = capsys.readouterr().err
    assert "spacr check-raw" in err and "spacr crops" in err and "spacr relocate-record" in err


def test_pages_and_the_data_end(tmp_path):
    stack = np.arange(3 * 4 * 5, dtype=np.uint16).reshape(3, 4, 5)
    path = tmp_path / "stack.tif"
    tifffile.imwrite(path, stack, photometric="minisblack")
    tiff_io.read_every_page(path)
    pages = list(tiff_io.iter_page_arrays(path))
    assert len(pages) == 3 and all(axes for _array, axes in pages)
    assert np.array_equal(np.stack([array for array, _axes in pages]), stack)
    end = tiff_io.tiff_data_end(path)
    assert stack.nbytes <= end <= os.path.getsize(path)
    assert tiff_io._tiff_pixel_end(path) >= end
    assert tiff_io._tiff_page_shortfall(path) is None


def test_a_single_page_or_unshaped_file_is_not_judged(tmp_path):
    one = tmp_path / "one.tif"
    tifffile.imwrite(one, np.zeros((4, 5), np.uint8))
    assert tiff_io._tiff_page_shortfall(one) is None
    plain = tmp_path / "plain.tif"
    with tifffile.TiffWriter(plain) as writer:
        for _ in range(2):
            writer.write(np.zeros((4, 5), np.uint8), metadata=None, contiguous=False)
    assert tiff_io._tiff_page_shortfall(plain) is None


def test_a_compressed_series_has_no_contiguous_end(tmp_path):
    path = tmp_path / "packed.tif"
    tifffile.imwrite(path, np.zeros((2, 8, 8), np.uint8), compression="zlib")
    assert tiff_io._tiff_pixel_end(path) == tiff_io.tiff_data_end(path)


class _Series:
    """A series header: its shape and the key page's shape."""

    def __init__(self, shape, key_shape):
        self.shape = shape
        self.keyframe = None if key_shape is None else type("K", (), {"shape": key_shape})()


class _Tiff:
    """A stand-in TiffFile with the given pages and series."""

    def __init__(self, pages, series):
        self.pages, self.series = [object()] * pages, series
        self.is_shaped, self.is_imagej = True, False

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_the_page_shortfall_of_a_cut_stack(monkeypatch):
    shapes = {"cut": _Tiff(2, [_Series((3, 4, 5), (4, 5))]),
              "keyless": _Tiff(2, [_Series((3, 4, 5), None)]),
              "empty": _Tiff(2, [_Series((0, 4, 5), (0, 5))])}
    monkeypatch.setattr(tiff_io.tifffile, "TiffFile", lambda name: shapes[name])
    assert tiff_io._tiff_page_shortfall("cut") == (3, 2)
    assert tiff_io._tiff_page_shortfall("keyless") is None
    assert tiff_io._tiff_page_shortfall("empty") is None
