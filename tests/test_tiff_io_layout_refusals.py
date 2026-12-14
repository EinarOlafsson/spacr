"""Refusal and fallback branches of the TIFF layout helpers in spacr.tiff_io (synthetic data only)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import tifffile

from spacr import tiff_io


def test_array_layout_is_unknown_when_the_file_cannot_be_opened(tmp_path):
    assert tiff_io._array_layout(tmp_path / "missing.tif", (4, 4)) == ("", False)


def test_declared_stack_reads_the_summary_or_returns_none_pair():
    summary = {"Channels": "2", "Slices": 3, "Frames": 4, "Height": 5, "Width": "6"}
    assert tiff_io._declared_stack(summary) == ([2, 3, 4], (5, 6))
    assert tiff_io._declared_stack({"Channels": 1}) == (None, None)
    assert tiff_io._declared_stack({**summary, "Height": "tall"}) == (None, None)


def _page(shape, dtype, offsets, counts):
    return SimpleNamespace(shape=shape, dtype=np.dtype(dtype), dataoffsets=offsets,
                           databytecounts=counts)


def test_page_gap_names_a_page_whose_bytes_lie_outside_the_file():
    handle = SimpleNamespace(filehandle=SimpleNamespace(size=100))
    good = _page((4, 4), "uint16", (8,), (32,))
    outside = _page((4, 4), "uint16", (90,), (32,))
    reason = tiff_io._micromanager_page_gap(handle, [good, outside], (4, 4), "GRAY16")
    assert reason == "the stored bytes of page 1 are not all in the file"
    assert tiff_io._micromanager_page_gap(handle, [good], (4, 4), "GRAY16") is None
    empty = _page((4, 4), "uint16", (), ())
    assert "page 0 are not all" in tiff_io._micromanager_page_gap(handle, [empty], (4, 4), None)


def test_micromanager_gap_refuses_a_file_without_summary_or_index(tmp_path):
    path = tmp_path / "plain.tif"
    tifffile.imwrite(path, np.zeros((4, 4), np.uint16))
    assert tiff_io._micromanager_gap(path) == (
        "its Micro-Manager metadata has no summary or plane index")


def test_micromanager_gap_refuses_a_summary_without_plane_counts(tmp_path, monkeypatch):
    class _Handle:
        micromanager_metadata = {"Summary": {"Channels": 1}, "IndexMap": [[0, 0, 0, 0, 8]]}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(tiff_io.tifffile, "TiffFile", lambda path: _Handle())
    assert tiff_io._micromanager_gap(tmp_path / "x.tif") == (
        "its Micro-Manager metadata does not declare the planes of a position")
