"""Train 1679: Make Masks deletes no raw image it did not merge, and keeps every frame of a series."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("zarr")
tifffile = pytest.importorskip("tifffile")

from tests.conftest import merged_field_arrays  # noqa: E402
from tests.test_make_masks_review_1244 import FIELDS, _plate, _run, segmented  # noqa: E402,F401

FORMATS = [("npy", "v1"), ("ome-zarr", "v1"), ("ome-zarr", "v2")]


def _raws(plate):
    """The raw image names left anywhere in a project."""
    return {name for _base, _dirs, names in os.walk(plate) for name in names
            if name.endswith(".tif")}


def _of_field(field):
    return {f"plate1_A01_T0001F{field:03d}L01A01Z01C{channel:02d}.tif" for channel in (1, 2, 3)}


def _damage(path):
    data = Path(path).read_bytes()
    Path(path).write_bytes(data[:len(data) // 3])


def test_a_repeated_run_without_raw_images_merges_the_same_planes(
        tmp_path, segmented):  # noqa: F811
    plate = _three(tmp_path)
    _run(plate, keep_original_images=False)
    first = merged_field_arrays(plate)
    assert not _raws(plate) and {field.shape[-1] for field in first.values()} == {5}
    _run(plate, keep_original_images=False)
    second = merged_field_arrays(plate)
    assert sorted(second) == sorted(first)
    assert all(np.array_equal(second[name], first[name]) for name in first)


def _three(tmp_path, **over):
    return _plate(tmp_path / "plate1", channels=(1, 2, 3), **over)


@pytest.mark.parametrize("image_format, layout", FORMATS)
@pytest.mark.parametrize("fault", ["damaged", "first", "last"])
def test_the_raw_images_of_a_field_left_out_are_kept(
        tmp_path, segmented, capsys, image_format, layout, fault):  # noqa: F811
    without = {"first": {(2, 1)}, "last": {(2, 3)}}.get(fault, ())
    plate = _three(tmp_path, without=without)
    if fault == "damaged":
        _damage(plate / "plate1_A01_T0001F002L01A01Z01C02.tif")
    waiting = _raws(plate) & _of_field(2)
    for _attempt in range(2):
        capsys.readouterr()
        _run(plate, mask_image_format=image_format, output_layout=layout,
             keep_original_images=False)
        out = capsys.readouterr().out
        merged = merged_field_arrays(plate)
        assert sorted(merged) == [FIELDS[0], FIELDS[2]]
        assert {field.shape[-1] for field in merged.values()} == {5}
        assert waiting <= _raws(plate)
        assert ("left out" if fault == "damaged" else "RUN INCOMPLETE") in out
        assert "plate1_A01_2_1" in out
        if image_format == "npy":
            assert "cleanup: keeping" in out and "plate1_A01_2_1" in out.split("cleanup: keeping")[1]


@pytest.mark.parametrize("image_format, layout", FORMATS)
def test_the_field_is_added_once_its_raw_images_are_repaired(
        tmp_path, segmented, image_format, layout):  # noqa: F811
    plate = _three(tmp_path, without={(2, 3)})
    over = dict(mask_image_format=image_format, output_layout=layout, keep_original_images=False)
    _run(plate, **over)
    _plate(plate, fields=(2,), channels=(3,))
    _run(plate, **over)
    assert sorted(merged_field_arrays(plate)) == FIELDS
    assert not _raws(plate)


@pytest.mark.parametrize("over", [{"keep_original_images": False}, {"save_original_images": False}])
def test_an_npy_run_deletes_raw_images_only_after_the_merge(
        tmp_path, segmented, monkeypatch, over):  # noqa: F811
    """A write error in the masks, then a kill, then a run that finishes."""
    import spacr.object as O

    real = O._write_mask
    plate = _three(tmp_path)
    every = _raws(plate)
    over = dict(over, mask_image_format="npy", output_layout="v1")

    def full_disk(path, mask):
        if path.endswith(FIELDS[1]):
            raise OSError("No space left on device")
        return real(path, mask)

    def killed(path, mask):
        raise KeyboardInterrupt

    for stand_in in (full_disk, killed):
        with monkeypatch.context() as patch:
            patch.setattr(O, "_write_mask", stand_in)
            try:
                _run(plate, **over)
            except (Exception, KeyboardInterrupt):
                pass
        assert _raws(plate) == every
    _run(plate, **over)
    assert sorted(merged_field_arrays(plate)) == FIELDS
    assert not _raws(plate)


def test_raw_images_the_filename_pattern_cannot_read_are_kept(
        tmp_path, segmented, capsys):  # noqa: F811
    plate = _three(tmp_path)
    tifffile.imwrite(plate / "overview.tif", np.ones((8, 8), np.uint16))
    _run(plate, mask_image_format="npy", output_layout="v1", keep_original_images=False)
    assert _raws(plate) == {"overview.tif"}
    assert "overview.tif" in capsys.readouterr().out.split("cleanup: keeping")[1]


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("image_format", ["ome-zarr", "npy"])
def test_channel_folders_that_hold_the_raw_images_follow_keep_original_images(
        tmp_path, segmented, keep, image_format):  # noqa: F811
    """Images sorted into 1/ and 2/ are originals: a field lacking a channel is left out and kept."""
    plate = tmp_path / "plate1"
    for channel in (1, 2):
        (plate / str(channel)).mkdir(parents=True)
        for field in (1, 2, 3):
            if (field, channel) == (2, 2):
                continue
            image = np.full((96, 96), 1000 * channel + field, np.uint16)
            image[10:30, 10:30] += 3000
            tifffile.imwrite(plate / str(channel) / f"plate1_A01_{field}_1.tif", image)
    _run(plate, keep_original_images=keep, mask_image_format=image_format, output_layout="v1")
    assert sorted(merged_field_arrays(plate)) == [FIELDS[0], FIELDS[2]]
    assert (plate / "1" / "plate1_A01_2_1.tif").is_file()
    assert (plate / "1" / "plate1_A01_1_1.tif").is_file() or not keep


FRAMES = {t: f"plate1_A01_1_{t}.npy" for t in range(1, 6)}


def _frame_path(plate, t, channel):
    return plate / f"plate1_A01_T{t:04d}F001L01A01Z01C{channel:02d}.tif"


def _frame(plate, t):
    """One frame of field 1; channel ``c`` of frame ``t`` has the background ``1000 * c + 10 * t``."""
    plate.mkdir(parents=True, exist_ok=True)
    for channel in (1, 2):
        image = np.full((96, 96), 1000 * channel + 10 * t, np.uint16)
        image[10:30, 10:30] += 3000
        tifffile.imwrite(_frame_path(plate, t, channel), image)


def _movie(plate, **over):
    _run(plate, **{**dict(timelapse=True, timelapse_mode="iou", timelapse_objects=["cell"],
                          timelapse_displacement=10, timelapse_memory=0, batch_size=5,
                          cell_diameter=20, nucleus_diameter=10), **over})


def _check_movie(plate, times):
    merged = merged_field_arrays(plate)
    assert sorted(merged) == [FRAMES[t] for t in times]
    for t in times:
        field = merged[FRAMES[t]]
        assert [int(np.median(field[..., c])) for c in (0, 1)] == [1000 + 10 * t, 2000 + 10 * t]
        assert (field[..., 2] > 0).any() and (field[..., 3] > 0).any()
    assert len({tuple(np.unique(merged[FRAMES[t]][..., 2])) for t in times}) == 1


@pytest.mark.parametrize("case, keep, layout, extra", [
    ("repaired", True, "v1", {}), ("repaired", True, "v2", {"keep_intermediate": True}),
    ("repaired", False, "v2", {}), ("repaired", False, "v1", {"resume": True}),
    ("appended", True, "v2", {"resume": True}), ("appended", False, "v2", {}),
    ("appended", False, "v1", {"keep_intermediate": True})])
def test_a_new_frame_joins_the_frames_already_stored(
        tmp_path, segmented, keep, layout, case, extra):  # noqa: F811
    plate = tmp_path / "plate1"
    over = dict(extra, keep_original_images=keep, output_layout=layout)
    new = 2 if case == "repaired" else 4
    first = [t for t in (1, 2, 3, 4) if t != new]
    for t in first:
        _frame(plate, t)
    if case == "repaired":
        _frame(plate, new)
        _damage(_frame_path(plate, new, 2))
    _movie(plate, **over)
    _check_movie(plate, first)
    _frame(plate, new)
    _movie(plate, **over)
    _check_movie(plate, [1, 2, 3, 4])
    assert len(_raws(plate)) == (8 if keep else 0)


def test_a_frame_that_stays_damaged_leaves_the_series_as_it_is(tmp_path, segmented):  # noqa: F811
    plate = tmp_path / "plate1"
    for t in (1, 2, 3):
        _frame(plate, t)
    _damage(_frame_path(plate, 2, 1))
    for _attempt in range(2):
        _movie(plate, keep_original_images=False)
        _check_movie(plate, [1, 3])
        assert _raws(plate) == {_frame_path(plate, 2, c).name for c in (1, 2)}


@pytest.mark.parametrize("stop", [OSError("No space left on device"), KeyboardInterrupt()])
@pytest.mark.parametrize("where", ["write_field", "_commit"])
def test_an_interrupted_series_write_loses_no_stored_frame(
        tmp_path, segmented, monkeypatch, stop, where):  # noqa: F811
    """With keep_original_images off the store holds the only copy of the earlier frames."""
    import spacr.image_store as IS
    import spacr.ome_zarr as OZ

    plate = tmp_path / "plate1"
    for t in (1, 3):
        _frame(plate, t)
    over = dict(keep_original_images=False)
    _movie(plate, **over)
    _frame(plate, 2)

    def fail(*args, **kwargs):
        raise stop

    with monkeypatch.context() as patch:
        if where == "_commit":
            patch.setattr(IS.PlateWriter, "_commit", fail)
        else:
            patch.setattr(OZ, "write_ome_zarr", fail)
        try:
            _movie(plate, **over)
        except (Exception, KeyboardInterrupt):
            pass
    _movie(plate, **over)
    _check_movie(plate, [1, 2, 3])


@pytest.mark.parametrize("committed", [False, True])
def test_a_series_write_cut_short_by_a_power_loss_is_put_back(
        tmp_path, segmented, committed):  # noqa: F811
    from spacr.image_store import _image_entries, _merged_store_path

    plate = tmp_path / "plate1"
    for t in (1, 2):
        _frame(plate, t)
    _movie(plate, keep_original_images=False)
    store = _merged_store_path(plate)
    group = store / _image_entries(store)[FRAMES[1]]["key"]
    aside = group.parent / f".{group.name}.previous"
    if committed:
        aside.mkdir()
    else:
        os.replace(group, aside)
    _frame(plate, 3)
    _movie(plate, keep_original_images=False)
    _check_movie(plate, [1, 2, 3])
    assert not aside.exists()


def test_a_damaged_stored_series_stops_before_it_is_rewritten(tmp_path, segmented, capsys):  # noqa: F811
    """The stored planes no longer match their checksums and no raw image is left."""
    from spacr.image_store import _image_entries, _merged_store_path

    plate = tmp_path / "plate1"
    for t in (1, 2):
        _frame(plate, t)
    _movie(plate, keep_original_images=False)
    store = _merged_store_path(plate)
    ledger = next(p for p in store.iterdir() if p.is_file() and "ledger" in p.name.lower()
                  or p.name.endswith(".jsonl"))
    digest = _image_entries(store)[FRAMES[1]]["plane_sha256"][0]
    ledger.write_text(ledger.read_text().replace(digest, "0" * 64))
    _frame(plate, 3)
    capsys.readouterr()
    with pytest.raises(Exception, match="channel check failed"):
        _movie(plate, keep_original_images=False)
    out = capsys.readouterr().out
    assert FRAMES[1][:-4] in out and "was not changed" in out
    assert sorted(merged_field_arrays(plate)) == [FRAMES[1], FRAMES[2]]
    assert {_frame_path(plate, 3, c).name for c in (1, 2)} <= _raws(plate)


def test_an_npy_series_whose_raw_images_are_gone_stops_before_it_writes(
        tmp_path, segmented):  # noqa: F811
    plate = tmp_path / "plate1"
    for t in (1, 2):
        _frame(plate, t)
    over = dict(keep_original_images=False, mask_image_format="npy", output_layout="v1")
    _movie(plate, **over)
    before = merged_field_arrays(plate)
    _frame(plate, 3)
    with pytest.raises(Exception, match="plate1_A01_1.*nothing was written"):
        _movie(plate, **over)
    after = merged_field_arrays(plate)
    assert sorted(after) == sorted(before) == [FRAMES[1], FRAMES[2]]
    assert all(np.array_equal(after[name], before[name]) for name in before)
    assert len(_raws(plate)) == 2


@pytest.mark.parametrize("extra", [{}, {"keep_intermediate": True}])
def test_an_npy_series_with_its_raw_images_is_built_whole_again(
        tmp_path, segmented, extra):  # noqa: F811
    plate = tmp_path / "plate1"
    for t in (1, 3):
        _frame(plate, t)
    over = dict(extra, keep_original_images=True, mask_image_format="npy", output_layout="v1")
    _movie(plate, **over)
    _frame(plate, 2)
    _movie(plate, **over)
    _check_movie(plate, [1, 2, 3])


def test_a_resumed_measure_run_follows_the_longer_series(tmp_path, segmented):  # noqa: F811
    from spacr import measurement_store as ms
    from spacr.measure import measure_crop
    from spacr.settings import get_measure_crop_settings

    plate = tmp_path / "plate1"
    for t in (1, 3):
        _frame(plate, t)
    _movie(plate)

    def measure():
        measure_crop(get_measure_crop_settings({
            "src": str(plate), "channels": [0, 1], "cell_mask_dim": 2, "nucleus_mask_dim": 3,
            "pathogen_mask_dim": None, "organelle_mask_dim": None, "cell_min_size": 0,
            "nucleus_min_size": 0, "cytoplasm_min_size": 0, "timelapse": True,
            "timelapse_objects": "cell", "save_png": False, "save_arrays": False,
            "plot": False, "n_jobs": 1, "resume": True, "test_mode": False}))
        ms.forget_sessions()
        return ms.read(str(plate / "measurements" / "measurements.db"), "cell")

    assert len(measure()) == 2
    _frame(plate, 2)
    _movie(plate)
    cells = measure()
    assert sorted(cells["timeID"].astype(str).str.lstrip("t").astype(int)) == [1, 2, 3]
    assert cells.groupby("timeID").size().tolist() == [1, 1, 1]


def _movie_folders(plate, times):
    """The frames of field 1 as ``1/`` and ``2/``, one folder per channel."""
    for t in times:
        for channel in (1, 2):
            image = np.full((96, 96), 1000 * channel + 10 * t, np.uint16)
            image[10:30, 10:30] += 3000
            (plate / str(channel)).mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(plate / str(channel) / f"plate1_A01_1_{t}.tif", image)


def test_time_lapse_channel_folders_merge_alike_in_both_layouts(tmp_path, segmented):  # noqa: F811
    """A v2 project holds no ``.npy``, so the frames of ``stack/`` become one stored series."""
    fields = {}
    for layout in ("v1", "v2"):
        plate = tmp_path / layout / "plate1"
        _movie_folders(plate, (1, 2, 10))
        _movie(plate, output_layout=layout)
        fields[layout] = merged_field_arrays(plate)
        assert len(_raws(plate)) == 3
    assert sorted(fields["v1"]) == [f"plate1_A01_1_{t}.npy" for t in (1, 10, 2)]
    assert sorted(fields["v2"]) == sorted(fields["v1"])
    for name, field in fields["v1"].items():
        np.testing.assert_array_equal(fields["v2"][name], field)
    assert not list((tmp_path / "v2").rglob("merged/*.npy"))


def test_a_resumed_series_of_channel_folders_keeps_its_earlier_frames(
        tmp_path, segmented):  # noqa: F811
    plate = tmp_path / "plate1"
    _movie_folders(plate, (1, 2))
    _movie(plate)
    _movie_folders(plate, (3,))
    _movie(plate, resume=True)
    _check_movie(plate, [1, 2, 3])


@pytest.mark.parametrize("layout", ["v1", "v2"])
def test_free_file_names_in_channel_folders_need_the_v1_layout(
        tmp_path, segmented, layout):  # noqa: F811
    plate = tmp_path / "plate1"
    _movie_folders(plate, (1, 2))
    for path in plate.rglob("*.tif"):
        path.rename(path.with_name(f"img{path.stem[-1]}.tif"))
    if layout == "v2":
        with pytest.raises(ValueError, match="output_layout v1"):
            _run(plate)
        assert not segmented and not list(plate.rglob("*.npy"))
    else:
        _run(plate, output_layout=layout)
        assert sorted(merged_field_arrays(plate)) == ["img1.npy", "img2.npy"]
    assert all((plate / c / f"img{t}.tif").is_file() for c in "12" for t in (1, 2))
