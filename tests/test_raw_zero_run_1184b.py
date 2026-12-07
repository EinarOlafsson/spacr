"""Item 1184b: a cut copy whose zero block is followed by a stray last chunk is refused.

The three known-bad plate A GFP tiles (2960 x 2960 uint16, 8 pages) each hold
a long block of all-zero full-width rows, but their last row (2959) is partly
non-zero: a parallel download (lftp pget) wrote a final chunk after the gap.
The 1184 rule looked only at the END of a plane and passed all three. These
tests copy the exact row patterns, at full height and a narrower width.
"""
import numpy as np
import pytest
import tifffile

from spacr.raw_integrity import (
    RawIntegrityError,
    check_raw_files,
    check_raw_main,
    refuse_zero_tail,
    scan_zero_tails,
)

H, W, PAGES = 2960, 512, 8

REAL = {
    "B2_Site-154": {1: (2310, 2958), 5: (505, 2958)},
    "B3_Site-525": {3: (2328, 2958)},
    "B3_Site-526": {1: (1042, 2958)},
}


def _tile(seed):
    """A (PAGES, H, W) uint16 tile with a camera-like offset (no zero rows)."""
    return np.random.default_rng(seed).integers(100, 4000, (PAGES, H, W), dtype="uint16")


def _truncated(seed, blocks, partial=300):
    """Zero ``blocks`` {page: (first, last)} and leave ``partial`` px of the last row non-zero."""
    array = _tile(seed)
    for page, (first, last) in blocks.items():
        array[page, first:last + 1] = 0
        array[page, H - 1, partial:] = 0
    return array


@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    folder = tmp_path_factory.mktemp("plate_A")
    paths = {}
    for seed, (name, blocks) in enumerate(REAL.items()):
        path = str(folder / f"20X_{name}_GFP.tif")
        tifffile.imwrite(path, _truncated(seed, blocks, partial=222 + 200 * seed),
                         photometric="minisblack")
        paths[name] = path
    good = str(folder / "20X_B2_Site-1_GFP.tif")
    tifffile.imwrite(good, _tile(99), photometric="minisblack")
    return folder, paths, good


@pytest.mark.parametrize("name", list(REAL))
def test_real_patterns_fail_the_streamed_check(plate, name):
    _folder, paths, _good = plate
    tails = scan_zero_tails(paths[name]).tails
    expected = [(page, first, last) for page, (first, last) in sorted(REAL[name].items())]
    assert [(t.plane, t.first_row, t.last_row) for t in tails] == expected
    assert all(t.trailing_rows == 1 for t in tails)


def test_message_names_plane_rows_and_trailing_chunk(plate):
    _folder, paths, _good = plate
    problems = check_raw_files([paths["B2_Site-154"]], deep=True)
    assert [p.kind for p in problems] == ["zero_tail"]
    detail = problems[0].detail
    assert "plane 1 rows 2310-2958 of 2960 are all zero" in detail
    assert "plane 5 rows 505-2958 of 2960 are all zero" in detail
    assert "rows 2959-2959 hold data again" in detail
    assert "re-download this tile" in detail


def test_real_pattern_fails_the_reader_path(plate):
    _folder, paths, _good = plate
    path = paths["B3_Site-526"]
    with pytest.raises(RawIntegrityError, match="plane 1 rows 1042-2958") as caught:
        refuse_zero_tail(path, tifffile.imread(path))
    assert "re-download this tile" in str(caught.value)


def test_real_pattern_fails_the_ops_reader(plate):
    from spacr.ops_engine import _load_tiff

    _folder, paths, _good = plate
    with pytest.raises(RawIntegrityError, match="plane 3 rows 2328-2958"):
        _load_tiff(paths["B3_Site-525"])


def test_real_pattern_fails_the_make_masks_reader(tmp_path):
    from spacr.io import load_images_from_paths

    plane = _truncated(5, {0: (1042, 2958)})[0]
    path = str(tmp_path / "bad.tif")
    tifffile.imwrite(path, plane)
    with pytest.raises(RawIntegrityError, match="plane 0 rows 1042-2958"):
        load_images_from_paths({"k": [path]})


def test_cli_flags_all_three_and_exits_one(plate, capsys):
    folder, paths, good = plate
    assert check_raw_main([str(folder), "--jobs", "2"]) == 1
    out = capsys.readouterr().out
    for path in paths.values():
        assert f"BAD zero_tail {path}" in out
    assert good not in out
    assert "3 bad tile(s)" in out


def _small(seed, h=200, w=48, pages=4):
    return np.random.default_rng(seed).integers(100, 4000, (pages, h, w), dtype="uint16")


def test_interior_run_below_threshold_passes(tmp_path):
    array = _small(1)
    array[1, 80:95] = 0  # 15 rows < 16
    path = str(tmp_path / "t.tif")
    tifffile.imwrite(path, array, photometric="minisblack")
    assert scan_zero_tails(path).tails == ()
    refuse_zero_tail(path, tifffile.imread(path))


def test_interior_run_at_threshold_fails(tmp_path):
    array = _small(2)
    array[1, 80:96] = 0
    path = str(tmp_path / "t.tif")
    tifffile.imwrite(path, array, photometric="minisblack")
    assert [(t.plane, t.first_row, t.last_row) for t in scan_zero_tails(path).tails] == [
        (1, 80, 95)]


def test_longest_run_is_reported(tmp_path):
    array = _small(3)
    array[2, 20:40] = 0
    array[2, 100:190] = 0
    with pytest.raises(RawIntegrityError, match="plane 2 rows 100-189 of 200"):
        refuse_zero_tail("x.tif", array)


def test_interior_footprint_with_zero_columns_passes(tmp_path):
    array = _small(4)
    array[:, 50:150] = 0
    array[:, :, :20] = 0  # zero columns too: a masked-subset / footprint zero area, not a cut
    array[0, 10, 30] = 0
    path = str(tmp_path / "t.tif")
    tifffile.imwrite(path, array, photometric="minisblack")
    assert scan_zero_tails(path).tails == ()


def test_identical_interior_band_in_every_plane_passes(tmp_path):
    array = _small(5)
    array[:, 60:120] = 0
    path = str(tmp_path / "t.tif")
    tifffile.imwrite(path, array, photometric="minisblack")
    assert scan_zero_tails(path).tails == ()


def test_dark_tile_passes(tmp_path):
    dark = np.random.default_rng(7).poisson(0.8, (4, 200, 48)).astype("uint16")
    path = str(tmp_path / "dark.tif")
    tifffile.imwrite(path, dark, photometric="minisblack")
    assert scan_zero_tails(path).tails == ()


# --- cired10: whole-zero planes a writer put there are not a cut ---------------
#
# A stack padded to a fixed depth, channels with unequal plane counts and a
# channel left empty all hold planes that are zero everywhere beside planes of
# camera data. Such a run of zero planes starts and ends exactly on plane
# boundaries with data on both sides, or ends the pixels of a file whose TIFF
# directories after them were written. A cut is a run of unwritten bytes: it
# starts or ends mid-plane (a zero row at the edge of the neighbouring plane)
# or runs on to the end of the file, over the directories.

def _stack(seed, z=4, c=2, h=200, w=48):
    return np.random.default_rng(seed).integers(100, 4000, (z, c, h, w), dtype="uint16")


def _write_stack(path, array, axes):
    tifffile.imwrite(path, array, metadata={"axes": axes}, photometric="minisblack")
    return str(path)


def _assert_passes(path):
    assert scan_zero_tails(path).tails == ()
    assert check_raw_files([path], deep=True) == []
    refuse_zero_tail(path, tifffile.imread(path))


def test_z_stack_padded_to_a_fixed_depth_passes(tmp_path):
    stack = _stack(10)
    stack[3, 1] = 0  # channel 1 was acquired at 3 focal planes, padded to 4
    _assert_passes(_write_stack(tmp_path / "zpad.tif", stack, "ZCYX"))


def test_unequal_plane_counts_across_channels_pass(tmp_path):
    stack = _stack(11).transpose(1, 0, 2, 3).copy()  # C, Z, Y, X
    stack[0, 2:] = 0  # channel 0: 2 focal planes of 4, padded mid-file
    stack[1, 3:] = 0  # channel 1: 3 of 4, padding ends the pixels
    _assert_passes(_write_stack(tmp_path / "unequal.tif", stack, "CZYX"))


def test_an_intentionally_empty_channel_passes(tmp_path):
    stack = _stack(12, c=3)
    stack[:, 2] = 0  # channel 2 left empty at every focal plane
    _assert_passes(_write_stack(tmp_path / "empty_channel.tif", stack, "ZCYX"))


def test_leading_and_interior_zero_planes_pass(tmp_path):
    stack = _stack(13, z=3)
    stack[0] = 0
    stack[1, 1] = 0
    stack[2, 0] = 0  # each channel holds data at one focal plane only
    _assert_passes(_write_stack(tmp_path / "focal.tif", stack, "ZCYX"))


def test_a_hole_spanning_whole_planes_is_still_a_cut(tmp_path):
    """A parallel download hole: starts inside plane 1, ends inside plane 4."""
    array = _small(14, pages=6)
    array[1, 150:] = 0
    array[2:4] = 0
    array[4, :5] = 0  # fewer zero rows than the threshold: only an edge
    path = str(tmp_path / "hole.tif")
    tifffile.imwrite(path, array, photometric="minisblack")
    tails = scan_zero_tails(path).tails
    assert [(t.plane, t.first_row, t.last_row) for t in tails] == [
        (1, 150, 199), (2, 0, 199), (3, 0, 199)]
    with pytest.raises(RawIntegrityError, match="plane 2 rows 0-199"):
        refuse_zero_tail(path, tifffile.imread(path))


def test_a_hole_ending_inside_the_next_plane_is_a_cut(tmp_path):
    array = _small(15, pages=5)
    array[2] = 0  # the hole began exactly on a plane boundary ...
    array[3, :3] = 0  # ... and ended 3 rows into plane 3
    path = str(tmp_path / "hole_end.tif")
    tifffile.imwrite(path, array, photometric="minisblack")
    assert [t.plane for t in scan_zero_tails(path).tails] == [2]


def test_zero_planes_ending_pixels_with_no_file_are_a_cut():
    """Pixels with no file behind them: no directories to look at, judged a cut."""
    stack = _stack(16)
    stack[3, 1] = 0
    with pytest.raises(RawIntegrityError, match="plane 7 rows 0-199"):
        refuse_zero_tail("not_on_disk.tif", stack, "ZCYX")
