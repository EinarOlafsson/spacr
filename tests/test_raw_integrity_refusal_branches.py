"""Refusal and fallback branches of spacr.raw_integrity (synthetic data only)."""
from __future__ import annotations

import logging
import pickle

import numpy as np
import pytest
import tifffile

from spacr import raw_integrity as ri


def test_an_excluded_file_error_survives_pickling():
    error = ri.RawExcludedError("a.tif", "bad_header", "cut short")
    again = pickle.loads(pickle.dumps(error))
    assert isinstance(again, ri.RawExcludedError)
    assert (again.path, again.kind, again.detail) == ("a.tif", "bad_header", "cut short")
    assert str(again) == "a.tif excluded before reading (bad_header: cut short)"


def test_judge_add_takes_one_plane_and_a_zero_size_plane_counts_as_seen():
    judge = ri._ZeroTailJudge()
    judge.add(np.array([True, True]), np.array([True]))
    assert judge.planes == 1 and judge.any_nonzero
    judge.add_samples([(np.array([], bool), np.array([], bool))])
    assert judge.planes == 2


def test_a_one_dimensional_array_has_no_planes():
    assert ri._planes_yx(np.arange(5)) == ([], 1)


def test_scan_cache_is_cleared_when_it_reaches_its_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(ri, "_SCAN_CACHE", {})
    monkeypatch.setattr(ri, "_SCAN_CACHE_LIMIT", 1)
    for name in ("a.tif", "b.tif"):
        tifffile.imwrite(tmp_path / name, np.full((8, 8), 3, np.uint16))
        ri.scan_zero_tails(str(tmp_path / name))
    assert len(ri._SCAN_CACHE) == 1


def test_collector_ignores_records_below_warning():
    collector = ri._Collector()
    before = collector.unowned
    collector.emit(logging.LogRecord("t", logging.INFO, "f", 1, "note", None, None))
    assert collector.unowned == before


def test_structure_problem_names_a_file_that_is_not_a_tiff(tmp_path):
    path = tmp_path / "x.nd2"
    path.write_bytes(b"abc")
    assert ri._structure_problem(str(path)) == (
        "not a TIFF, so its size cannot be checked against its layout")


def test_structure_problem_returns_the_message_of_a_refused_read(tmp_path, monkeypatch):
    path = tmp_path / "x.tif"
    tifffile.imwrite(path, np.ones((4, 4), np.uint8))

    def refuse(_path, _read):
        raise ri.RawIntegrityError("decoder refused it")

    monkeypatch.setattr(ri, "strict_tiff_read", refuse)
    assert ri._structure_problem(str(path)) == "decoder refused it"


def test_pages_missing_is_none_for_a_file_that_is_not_a_tiff():
    assert ri._pages_missing("x.nd2") is None


def test_strict_read_passes_a_memory_error_through(tmp_path):
    path = tmp_path / "x.tif"
    tifffile.imwrite(path, np.ones((4, 4), np.uint8))

    def read():
        raise MemoryError("no room")

    with pytest.raises(MemoryError):
        ri.strict_tiff_read(str(path), read)


def test_a_vanished_file_is_skipped_by_the_shallow_check(tmp_path):
    assert ri.check_raw_files([str(tmp_path / "gone.tif")]) == []


def test_progress_finish_prints_the_last_line_only_when_sites_were_read_since(tmp_path):
    lines = []
    clock = iter(range(0, 1000))
    progress = ri.RawLoadProgress(10, every=2, interval=1e9, clock=lambda: next(clock),
                                  emit=lines.append)
    progress.advance(count=2)
    assert len(lines) == 1 and "2/10 sites" in lines[0]
    progress.finish()
    assert len(lines) == 1
    progress.advance(count=1)
    progress.finish()
    assert len(lines) == 2 and "3/10 sites" in lines[1]


def test_scan_one_tolerates_a_file_that_cannot_be_scanned(monkeypatch):
    monkeypatch.setattr(ri, "deep_problems", lambda path: [])

    def unreadable(path):
        raise OSError("gone")

    monkeypatch.setattr(ri, "scan_zero_tails", unreadable)
    assert ri._scan_one("x.tif") == []


def test_scan_one_notes_a_file_of_all_zero_pixels(tmp_path):
    path = tmp_path / "z.tif"
    tifffile.imwrite(path, np.zeros((8, 8), np.uint16))
    rows = ri._scan_one(str(path))
    assert [r[1] for r in rows] == ["all_zero"]
