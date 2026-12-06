"""Item 1184: a full-size raw tile whose plane ends in all-zero rows is refused.

Three plate A fields were built from GFP tiles that were full size and opened
cleanly with 8 pages, but the tail of one plane was zeros (a pre-allocated copy cut
short). These tests use small synthetic multi-page TIFFs.
"""
import csv

import numpy as np
import pytest
import tifffile

from spacr import raw_integrity
from spacr.raw_integrity import (
    RawIntegrityError,
    check_raw_files,
    refuse_zero_tail,
    scan_zero_tails,
    zero_tail_threshold,
)

H, W, PAGES = 200, 48, 4  # threshold for 200 rows: max(16, 2) = 16


def _tile(seed, low=100, high=4000):
    """A (PAGES, H, W) uint16 tile with a camera-like offset (no zero rows)."""
    return np.random.default_rng(seed).integers(low, high, (PAGES, H, W), dtype="uint16")


def _write(path, array):
    tifffile.imwrite(path, array, photometric="minisblack")  # one page per plane
    return str(path)


def _cut(array, plane, first_row):
    out = array.copy()
    out[plane, first_row:] = 0
    return out


def _set(folder, n=6, cut=None):
    """n tiles of one channel; ``cut`` = (index, plane, first_row) zeroes one tail."""
    paths = []
    for i in range(n):
        array = _tile(i)
        if cut and cut[0] == i:
            array = _cut(array, cut[1], cut[2])
        paths.append(_write(folder / f"20X_B3_GFP_Site-{i}.tif", array))
    return paths


def test_threshold_is_16_rows_or_1_percent():
    assert zero_tail_threshold(200) == 16
    assert zero_tail_threshold(2960) == 30
    assert zero_tail_threshold(10) == 16


def test_zero_tail_is_caught_by_the_deep_check_and_named(tmp_path):
    paths = _set(tmp_path, cut=(2, 1, 120))
    problems = check_raw_files(paths, deep=True)
    assert [(p.kind, p.path) for p in problems] == [("zero_tail", paths[2])]
    assert "plane 1 rows 120-199 of 200 are all zero" in problems[0].detail
    assert "re-download this tile" in problems[0].detail
    # the cheap pre-run check reads no pixels and cannot see it (same size)
    assert check_raw_files(paths) == []


def test_zero_tail_is_caught_by_the_ops_reader(tmp_path):
    from spacr.ops_engine import _guarded_field_read, _load_tiff

    path = _write(tmp_path / "t.tif", _cut(_tile(1), 3, 50))
    with pytest.raises(RawIntegrityError) as caught:
        _load_tiff(path)
    message = str(caught.value)
    assert path in message and "plane 3 rows 50-199" in message
    assert "re-download this tile" in message
    value, failed = _guarded_field_read(lambda: _load_tiff(path), path=path)
    assert value is None and failed["reason"].startswith("raw_read_error")


def test_zero_tail_refuses_the_make_masks_reader(tmp_path):
    from spacr.io import load_images_from_paths

    bad = _write(tmp_path / "bad.tif", _cut(_tile(2)[:1], 0, 100)[0])
    good = _write(tmp_path / "good.tif", _tile(3)[0])
    assert len(load_images_from_paths({"k": [good]})["k"]) == 1
    with pytest.raises(RawIntegrityError, match="plane 0 rows 100-199"):
        load_images_from_paths({"k": [bad]})


def test_a_whole_zero_plane_beside_data_planes_is_caught(tmp_path):
    array = _tile(4)
    array[2:] = 0  # a copy cut at the end of plane 1
    scan = scan_zero_tails(_write(tmp_path / "t.tif", array))
    assert [(t.plane, t.first_row) for t in scan.tails] == [(2, 0), (3, 0)]


def test_dark_tile_is_not_caught(tmp_path):
    rng = np.random.default_rng(7)
    dark = rng.poisson(0.8, (PAGES, H, W)).astype("uint16")  # many zero pixels, dim
    path = _write(tmp_path / "dark.tif", dark)
    assert scan_zero_tails(path).tails == ()
    refuse_zero_tail(path, tifffile.imread(path))
    assert check_raw_files([path], deep=True) == []


def test_all_zero_tile_is_not_refused_but_noted(tmp_path):
    path = _write(tmp_path / "empty.tif", np.zeros((PAGES, H, W), "uint16"))
    scan = scan_zero_tails(path)
    assert scan.tails == () and scan.all_zero
    assert check_raw_files([path], deep=True) == []
    refuse_zero_tail(path, np.zeros((H, W), "uint16"))


def test_tail_shorter_than_threshold_is_not_caught(tmp_path):
    path = _write(tmp_path / "t.tif", _cut(_tile(5), 0, H - 15))
    assert scan_zero_tails(path).tails == ()
    refuse_zero_tail(path, tifffile.imread(path))
    path16 = _write(tmp_path / "t16.tif", _cut(_tile(5), 0, H - 16))
    assert len(scan_zero_tails(path16).tails) == 1


def test_marker_case_still_works(tmp_path):
    paths = _set(tmp_path)
    (tmp_path / "20X_B3_GFP_Site-4.tif.lftp-pget-status").write_text("x")
    problems = check_raw_files(paths, deep=True)
    assert [(p.kind, p.path) for p in problems] == [("partial_marker", paths[4])]


def test_scan_is_cached_by_size_and_mtime(tmp_path, monkeypatch):
    path = _write(tmp_path / "t.tif", _tile(6))
    calls = []
    real = raw_integrity._stream_zero_tails
    monkeypatch.setattr(raw_integrity, "_stream_zero_tails",
                        lambda p: calls.append(p) or real(p))
    scan_zero_tails(path)
    scan_zero_tails(path)
    assert len(calls) == 1


def test_planar_samples_of_one_page_are_judged_one_by_one(tmp_path):
    array = _cut(_tile(8)[:3], 1, 40)
    path = str(tmp_path / "rgb.tif")
    tifffile.imwrite(path, array, photometric="rgb", planarconfig="separate")
    assert [(t.plane, t.first_row) for t in scan_zero_tails(path).tails] == [(1, 40)]


def test_array_axes_are_honoured():
    array = np.full((H, W, 2), 500, "uint16")  # YXC with C last
    array[150:, :, 1] = 0
    with pytest.raises(RawIntegrityError, match="plane 1 rows 150-199"):
        refuse_zero_tail("x.tif", array, "YXC")


@pytest.mark.parametrize("jobs", [1, 2])
def test_cli_finds_the_bad_tile_and_writes_a_report(tmp_path, capsys, jobs):
    from spacr.raw_integrity import check_raw_main as main

    plate = tmp_path / "plate"
    (plate / "sub").mkdir(parents=True)
    paths = _set(plate, cut=(1, 2, 60))
    _write(plate / "sub" / "20X_B3_GFP_Site-9.tif", _cut(_tile(9), 0, 10))
    _write(plate / "empty.tif", np.zeros((2, H, W), "uint16"))
    report = tmp_path / "report.csv"
    code = main([str(plate), "--jobs", str(jobs), "--report", str(report)])
    out = capsys.readouterr().out
    assert code == 1
    assert f"BAD zero_tail {paths[1]}: plane 2 rows 60-199" in out
    assert "NOTE all_zero" in out
    rows = list(csv.DictReader(open(report)))
    assert {(r["kind"], r["path"]) for r in rows} == {
        ("zero_tail", paths[1]), ("all_zero", str(plate / "empty.tif"))}
    assert main([str(plate), "--recursive"]) == 1
    assert "Site-9.tif" in capsys.readouterr().out


def test_cli_exits_zero_on_clean_folder_and_is_dispatched(tmp_path, capsys):
    from spacr.__main__ import main as module_main

    _set(tmp_path)
    assert module_main(["check-raw", str(tmp_path)]) == 0
    assert "0 bad tile(s)" in capsys.readouterr().out
    assert module_main(["check-raw", str(tmp_path / "missing")]) == 2
