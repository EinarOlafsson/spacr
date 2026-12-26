"""Item 1244: a Mask run that is repeated, interrupted or limited to some fields gives the right masks."""
from __future__ import annotations

import os
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("zarr")
tifffile = pytest.importorskip("tifffile")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg", force=True)

from tests.conftest import MISSING_CHANNEL_AXIS, check_cellpose_eval_call, merged_field_arrays  # noqa: E402

FIELDS = [f"plate1_A01_{field}_1.npy" for field in (1, 2, 3)]


def _run(src, **over):
    from spacr.core import preprocess_generate_masks
    from spacr.settings import set_default_settings_preprocess_generate_masks

    settings = {
        "src": str(src), "metadata_type": "cellvoyager", "custom_regex": None,
        "channels": [0, 1], "nucleus_channel": 0, "cell_channel": 1,
        "pathogen_channel": None, "organelle_channel": None, "plot": False,
        "batch_size": 1, "test_mode": False, "timelapse": False, "normalize": True,
        "randomize": False, "verbose": False, "preprocess": True, "masks": True,
        "save": True, "adjust_cells": False, "keep_intermediate": False,
        "keep_original_images": True, "n_jobs": 1, "cell_diameter": 40,
        "nucleus_diameter": 20, "magnification": 20}
    settings.update(over)
    preprocess_generate_masks(set_default_settings_preprocess_generate_masks(settings))


def _plate(root, fields=(1, 2, 3), channels=(1, 2), without=()):
    """Raw CellVoyager images of well A01; channel ``c`` has a background near ``1000 * c``."""
    root.mkdir(parents=True, exist_ok=True)
    for field in fields:
        for channel in channels:
            if (field, channel) in without:
                continue
            rng = np.random.default_rng(field * 10 + channel)
            image = rng.integers(100, 200, (96, 96)).astype(np.uint16) + 1000 * channel
            image[10:30, 10:30] += 3000
            tifffile.imwrite(
                root / f"plate1_A01_T0001F{field:03d}L01A01Z01C{channel:02d}.tif", image)
    return root


@pytest.fixture
def segmented(monkeypatch):
    """CPU stand-in for Cellpose: one square whose side is the diameter; lists the diameters used."""
    import torch
    import spacr.object as O

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    calls = []

    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def eval(self, x, batch_size=8, resample=True, channels=None,
                 channel_axis=MISSING_CHANNEL_AXIS, z_axis=None, normalize=True,
                 rescale=None, diameter=None, flow_threshold=0.4,
                 cellprob_threshold=0.0, do_3D=False, anisotropy=None,
                 flow3D_smooth=0, stitch_threshold=0.0, min_size=15,
                 max_size_fraction=0.4, niter=None, augment=False,
                 tile_overlap=0.1, bsize=None, compute_masks=True,
                 progress=None):
            check_cellpose_eval_call(x, channel_axis, z_axis=z_axis,
                                     do_3D=do_3D, stitch_threshold=stitch_threshold)
            side = int(diameter or 10)
            calls.extend([side] * len(x))
            masks = []
            for image in x:
                mask = np.zeros(np.asarray(image).shape[:2], np.uint16)
                mask[5:5 + side, 5:5 + side] = 1
                masks.append(mask)
            return masks, [np.zeros_like(m, np.float32) for m in masks], None

    monkeypatch.setattr(O, "cp_models", types.SimpleNamespace(CellposeModel=Model))
    return calls


def _areas(src, plane):
    return {name: int(np.count_nonzero(field[..., plane]))
            for name, field in merged_field_arrays(src).items()}


@pytest.mark.parametrize("image_format", ["ome-zarr", "npy"])
def test_the_fields_setting_segments_only_the_named_field_and_keeps_the_rest(
        tmp_path, segmented, image_format):
    plate = _plate(tmp_path / "plate1")
    common = dict(mask_image_format=image_format, output_layout="v1")
    _run(plate, **common)
    assert _areas(plate, 2) == dict.fromkeys(FIELDS, 1600)
    segmented.clear()

    _run(plate, fields="f2", cell_diameter=60, **common)

    assert sorted(segmented) == [20, 60]
    assert _areas(plate, 2) == {FIELDS[0]: 1600, FIELDS[1]: 3600, FIELDS[2]: 1600}


def test_the_fields_setting_redraws_masks_an_earlier_run_kept(tmp_path, segmented):
    plate = _plate(tmp_path / "plate1")
    _run(plate, keep_intermediate=True)
    segmented.clear()

    _run(plate, fields=[3], cell_diameter=60, keep_intermediate=True)

    assert sorted(segmented) == [20, 60]
    assert _areas(plate, 2) == {FIELDS[0]: 1600, FIELDS[1]: 1600, FIELDS[2]: 3600}


@pytest.mark.parametrize("layout", ["v1", "v2"])
def test_cells_grown_from_nuclei_are_merged_in_both_layouts(tmp_path, segmented, layout):
    plate = _plate(tmp_path / "plate1")
    _run(plate, cell_channel=None, cell_from_nucleus_expand_px=5,
         cell_from_nucleus_min_nucleus_size=10, output_layout=layout)
    merged = merged_field_arrays(plate)
    assert {name: field.shape[-1] for name, field in merged.items()} == dict.fromkeys(FIELDS, 4)
    assert all((field[..., 2] > 0).sum() > (field[..., 3] > 0).sum() for field in merged.values())


@pytest.mark.parametrize("layout", ["v1", "v2"])
def test_kept_masks_are_found_in_both_layouts(tmp_path, segmented, layout):
    from spacr.image_store import _mask_folders
    from spacr.project_layout import classic_dir

    plate = _plate(tmp_path / "plate1", fields=(1,))
    _run(plate, keep_intermediate=True, output_layout=layout)
    assert list(_mask_folders(classic_dir(str(plate), "masks"))) == [
        "cell_mask_stack", "nucleus_mask_stack"]


def test_organelles_stay_inside_the_cells_when_asked(tmp_path, segmented):
    from scipy.ndimage import binary_dilation

    plate = _plate(tmp_path / "plate1")
    _run(plate, organelle_channel=1, organelle_method="otsu",
         organelle_morphology="irregular", organelle_mask_within_cells=True, cell_diameter=12)
    for field in merged_field_arrays(plate).values():
        cells, organelles = field[..., 2] > 0, field[..., 4] > 0
        assert organelles.any() and not (organelles & ~binary_dilation(cells)).any()


def test_an_ingest_error_is_reported_and_not_called_complete(
        tmp_path, segmented, monkeypatch, capsys):
    import spacr.image_store as IS
    real = IS._write_stack_field

    def full_disk(writer, name, *args, **kwargs):
        if name == FIELDS[1]:
            raise OSError("No space left on device")
        return real(writer, name, *args, **kwargs)

    plate = _plate(tmp_path / "plate1")
    with monkeypatch.context() as patch:
        patch.setattr(IS, "_write_stack_field", full_disk)
        _run(plate)
        out = capsys.readouterr().out
        assert "RUN INCOMPLETE" in out and "No space left on device" in out
        assert "1 field(s) have a stack and 2 do not (plate1_A01_2_1, plate1_A01_3_1)" in out
        with pytest.raises(Exception, match="reading the raw images stopped"):
            _run(plate, strict_errors=True)
    _run(plate)
    assert sorted(merged_field_arrays(plate)) == FIELDS


def test_masks_left_by_an_earlier_role_do_not_drop_new_fields(tmp_path, segmented, capsys):
    plate = _plate(tmp_path / "plate1", fields=(1, 2))
    _run(plate, pathogen_channel=1, keep_intermediate=True, output_layout="v1")
    _plate(plate, fields=(3,))
    capsys.readouterr()

    _run(plate, keep_intermediate=True, output_layout="v1")

    merged = merged_field_arrays(plate)
    assert {name: field.shape[-1] for name, field in merged.items()} == dict.fromkeys(FIELDS, 4)
    assert "the pathogen plane is left out" in capsys.readouterr().out


def test_a_field_without_one_mask_is_named_when_it_is_not_merged(
        tmp_path, segmented, monkeypatch, capsys):
    import spacr.object as O
    real = O._write_mask

    def lose_one(path, mask):
        if "nucleus" in path and path.endswith(FIELDS[1]):
            return path
        return real(path, mask)

    monkeypatch.setattr(O, "_write_mask", lose_one)
    plate = _plate(tmp_path / "plate1")
    _run(plate)
    assert sorted(merged_field_arrays(plate)) == [FIELDS[0], FIELDS[2]]
    out = capsys.readouterr().out
    assert "RUN INCOMPLETE" in out and f"{FIELDS[1]}: no nucleus mask" in out


@pytest.mark.parametrize("resume", [False, True])
def test_an_interrupted_run_is_not_finished_with_other_settings(
        tmp_path, segmented, monkeypatch, resume):
    import spacr.object as O
    real = O._write_mask
    written = []

    def killed(path, mask):
        if len(written) == 2:
            raise KeyboardInterrupt
        written.append(path)
        return real(path, mask)

    plate = _plate(tmp_path / "plate1")
    with monkeypatch.context() as patch:
        patch.setattr(O, "_write_mask", killed)
        with pytest.raises(KeyboardInterrupt):
            _run(plate, cell_diameter=40)
    segmented.clear()

    _run(plate, cell_diameter=60, resume=resume)

    assert _areas(plate, 2) == dict.fromkeys(FIELDS, 3600)
    assert _areas(plate, 3) == dict.fromkeys(FIELDS, 400)


def test_an_interrupted_run_keeps_its_masks_when_the_settings_are_the_same(
        tmp_path, segmented, monkeypatch):
    import spacr.object as O
    real = O._write_mask
    written = []

    def killed(path, mask):
        if len(written) == 4:
            raise KeyboardInterrupt
        written.append(path)
        return real(path, mask)

    plate = _plate(tmp_path / "plate1")
    with monkeypatch.context() as patch:
        patch.setattr(O, "_write_mask", killed)
        with pytest.raises(KeyboardInterrupt):
            _run(plate)
    segmented.clear()
    _run(plate)
    assert len(segmented) == 2
    assert sorted(merged_field_arrays(plate)) == FIELDS


def test_kept_masks_of_a_finished_run_warn_when_the_settings_changed(tmp_path, segmented, capsys):
    plate = _plate(tmp_path / "plate1")
    _run(plate, keep_intermediate=True)
    capsys.readouterr()
    _run(plate, keep_intermediate=True, cell_diameter=60)
    out = capsys.readouterr().out
    assert "3 cell mask(s) kept from an earlier run are reused" in out
    assert "cell_diameter" in out


def test_consolidation_refuses_two_images_with_one_name(tmp_path):
    from spacr.utils import copy_images_to_consolidated, generate_image_path_map

    (tmp_path / "a_b").mkdir()
    (tmp_path / "a").mkdir()
    (tmp_path / "a_b" / "x.tif").write_bytes(b"1")
    (tmp_path / "a" / "b_x.tif").write_bytes(b"2")
    with pytest.raises(ValueError, match="No image was copied"):
        copy_images_to_consolidated(generate_image_path_map(str(tmp_path)), str(tmp_path))
    assert not (tmp_path / "consolidated").exists()


@pytest.mark.parametrize("change", ["separator", "encoding"])
def test_verdicts_that_cannot_be_read_are_kept_aside(tmp_path, change):
    pytest.importorskip("imageio")
    from spacr.qt import mask_engine as engine

    folder = str(tmp_path)
    for index in range(3):
        engine.record_curation(folder, f"/plate/f\u00e4lt{index}.tif", "m.tif", 4, True)
    path = Path(engine.curation_csv_path(folder))
    text = path.read_text(encoding="utf-8")
    saved = (text.replace(",", ";").encode("utf-8") if change == "separator"
             else text.encode("latin-1"))
    path.write_bytes(saved)

    engine.record_curation(folder, "/plate/new.tif", "m.tif", 1, False)

    assert Path(f"{path}.unread").read_bytes() == saved
    assert list(engine.read_curation(folder)) == ["/plate/new.tif"]
    engine.record_curation(folder, "/plate/other.tif", "m.tif", 1, True)
    assert len(engine.read_curation(folder)) == 2
    assert not os.path.exists(f"{path}.unread.1")


def test_a_second_run_merges_the_same_channels_as_the_first(tmp_path, segmented):
    plate = _plate(tmp_path / "plate1", channels=(1, 2, 3))
    _run(plate)
    first = {name: field.shape for name, field in merged_field_arrays(plate).items()}
    _run(plate)
    assert {name: field.shape for name, field in merged_field_arrays(plate).items()} == first


def test_conversion_projects_slices_the_regex_does_not_name(tmp_path, capsys):
    from spacr.io import convert_separate_files_to_yokogawa

    for depth in range(3):
        image = np.zeros((8, 8), np.uint16)
        image[depth] = 100 + depth
        tifffile.imwrite(tmp_path / f"B03_f1_z{depth}_c1.tif", image)
    convert_separate_files_to_yokogawa(
        str(tmp_path), r"(?P<wellID>[A-P]\d+)_f(?P<fieldID>\d+)_z\d+_c(?P<chanID>\d+)\.tif")
    saved = tifffile.imread(tmp_path / "plate1_B03_T0001F001L01C01.tif")
    assert [int(saved[row].max()) for row in range(4)] == [100, 101, 102, 0]
    assert "names no slice" in capsys.readouterr().out


@pytest.mark.parametrize("image_format", ["ome-zarr", "npy"])
def test_a_field_without_its_first_channel_never_lends_another_stain(
        tmp_path, segmented, capsys, image_format):
    plate = _plate(tmp_path / "plate1", channels=(1, 2, 3), without={(2, 1)})
    for _attempt in range(2):
        capsys.readouterr()
        _run(plate, mask_image_format=image_format, output_layout="v1")
        merged = merged_field_arrays(plate)
        assert sorted(merged) == [FIELDS[0], FIELDS[2]]
        for field in merged.values():
            assert [int(np.median(field[..., c])) // 1000 for c in range(3)] == [1, 2, 3]
        out = capsys.readouterr().out
        assert "RUN INCOMPLETE" in out and "plate1_A01_2_1: no image of channel" in out
