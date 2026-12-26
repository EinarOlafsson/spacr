"""One setting per function in Make Masks and Measure (item 1273).

Each setting that was read by nothing, or overridden without a message, is
either gone or named in the log. Each merge keeps one setting, and an old
settings file resolves to the values the run used before the merge.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

from spacr import settings as S


@pytest.fixture
def said(caplog):
    """The spaCR log lines of the test, as one string per call."""
    caplog.set_level(logging.INFO)
    return lambda: "\n".join(record.getMessage() for record in caplog.records)


def _mask(**given):
    """The Make Masks settings the run reads for an old file holding ``given``."""
    return S.set_default_settings_preprocess_generate_masks(dict(given))


# --- settings that were ignored or overridden without a message -------------

@pytest.mark.parametrize("value", [True, False, [False, True, True], [False] * 3])
def test_mask_save_is_gone_and_an_old_file_is_told(value, said):
    assert "save" not in _mask()
    assert "save" not in _mask(save=value)
    assert ("save=" in said()) is (value is not True)


@pytest.mark.parametrize("limits", [[5], [0]])
def test_one_frame_limit_means_no_limit_and_is_said(limits, said):
    """A list of one index never cut a batch; the default is now blank."""
    assert _mask()["timelapse_frame_limits"] is None
    assert not said()
    assert _mask(timelapse_frame_limits=list(limits))["timelapse_frame_limits"] is None
    assert "timelapse_frame_limits" in said()


@pytest.mark.parametrize("limits", [[0, 10], None, [], (0, 2)])
def test_other_frame_limits_are_left_as_they_are(limits, said):
    assert _mask(timelapse_frame_limits=limits)["timelapse_frame_limits"] == limits
    assert not said()


@pytest.mark.parametrize("fraction, budget, expected", [
    (None, None, 20.0), (0.25, None, 6.0), (0.9, None, 20.0),
    (0.5, 4, 4.0), (0.25, 10, 6.0), (None, 10, 10.0)])
def test_the_batch_budget_respects_the_memory_fraction(monkeypatch, fraction, budget, expected):
    """A card of 24 GB with 20 GB free."""
    from spacr import _gpu_governor as governor

    gib = 2 ** 30
    monkeypatch.delenv("SPACR_GPU_VRAM_GB", raising=False)
    monkeypatch.setattr(governor, "_memory", lambda index: (20 * gib, 24 * gib))
    monkeypatch.setattr(governor, "_ledger_others", lambda index: [])
    monkeypatch.setattr(governor, "_pending_elsewhere", lambda others: 0)
    found = governor._vram_budget(
        0, {"gpu_memory_fraction": fraction, "gpu_vram_budget_gb": budget})
    assert found["bytes"] / gib == pytest.approx(expected)


def test_a_tuple_of_percentiles_stretches_like_a_list():
    from spacr.measure import _stretch_crop

    crop = np.random.default_rng(0).integers(100, 4000, (24, 24, 3)).astype(np.uint16)
    as_list = _stretch_crop(crop, [5, 95], "png", None)
    assert np.array_equal(_stretch_crop(crop, (5, 95), "png", None), as_list)
    assert not np.array_equal(_stretch_crop(crop, False, "png", None), as_list)


@pytest.mark.parametrize("given, names", [
    ({"illumination_model": "m.json", "illumination_vendor_profile": "v.xml"},
     ["illumination_vendor_profile"]),
    ({"illumination_estimator": "polynomial", "illumination_dark_per_plate": {"p1": 100}},
     ["illumination_dark_per_plate"]),
    ({"illumination_vendor_profile": "v.xml", "illumination_dark_per_plate": {"p1": 100}},
     ["illumination_dark_per_plate"]),
    ({"illumination_estimator": "nuclear_median", "illumination_dark_per_plate": {"p1": 100}}, []),
    ({}, [])])
def test_an_unused_illumination_setting_is_named(given, names):
    from spacr.illumination import _unused_illumination_settings

    notes = _unused_illumination_settings(given)
    assert len(notes) == len(names)
    assert all(name in note for name, note in zip(names, notes))


def test_a_measure_setting_without_effect_is_named():
    """The relabelling runs for the text 'nucleus' alone; a list is told so.

    A field-wide stretch needs a percentile pair.
    """
    from spacr.measure import _unused_measure_settings

    track = {"timelapse": True, "timelapse_objects": ["nucleus"], "cell_mask_dim": 4}
    assert "timelapse_objects" in "".join(_unused_measure_settings(track))
    for change in ({"timelapse_objects": "nucleus"}, {"timelapse_objects": ["cell"]},
                   {"timelapse": False}, {"cell_mask_dim": None}):
        assert _unused_measure_settings({**track, **change}) == []
    crop = {"save_png": True, "crop_intensity": "stretch", "normalize": False,
            "normalize_by": "fov"}
    assert "normalize_by" in "".join(_unused_measure_settings(crop))
    for change in ({"normalize": [1, 99]}, {"normalize_by": "png"}, {"save_png": False},
                   {"crop_intensity": "auto"}):
        assert _unused_measure_settings({**crop, **change}) == []


def test_calculate_diameters_off_with_a_blank_diameter_is_said():
    from spacr.object_settings_table import _blank_diameter_note

    assert "cell_diameter" in _blank_diameter_note(
        {"calculate_diameters": False, "cell_channel": 0, "cell_diameter": None})
    for quiet in ({"calculate_diameters": True, "cell_channel": 0, "cell_diameter": None},
                  {"calculate_diameters": False, "cell_channel": 0, "cell_diameter": 60},
                  {"calculate_diameters": False, "cell_channel": None, "cell_diameter": None}):
        assert _blank_diameter_note(quiet) == ""


# --- settings that nothing read ---------------------------------------------

DEAD = {"filter": True, "merge_pathogens": False, "cell_restore_type": "denoise",
        "nucleus_restore_type": "denoise", "pathogen_restore_type": "deblur"}


@pytest.mark.parametrize("key", [*DEAD, "save_dtype"])
def test_a_setting_nothing_read_is_gone_everywhere(key):
    from spacr import validate
    from spacr.qt.screens.settings_model import resolve_default_settings

    assert key not in S.expected_types and key not in S.descriptions
    assert all(key not in keys for keys in S.categories.values())
    for app in ("mask", "timelapse"):
        assert key not in resolve_default_settings(app)
    assert key not in S.set_default_settings_preprocess_img_data({})
    assert [p.setting for p in validate._check_retired_keys({key: 1})] == [key]


def test_an_old_file_with_dead_settings_loads_and_each_is_named(said):
    old = {**DEAD, "size_filter_inclusive": False}
    assert _mask(**old) == _mask()
    for key in old:
        assert f"{key}=" in said()


def test_masks_of_an_older_run_are_reused_when_only_dead_settings_differ(tmp_path, capsys):
    """The record beside the masks names the settings they were made with."""
    from spacr import _mask_batches as B

    masks = tmp_path / "masks"
    (masks / "pathogen_mask_stack").mkdir(parents=True)
    np.save(masks / "pathogen_mask_stack" / "f1.npy", np.ones((4, 4), np.uint16))
    settings = _mask(pathogen_channel=0)
    before = {**B._mask_role_settings(settings, "pathogen"),
              "merge_pathogens": True, "pathogen_restore_type": None}
    B._write_role_settings(str(masks), {"pathogen": {"settings": before, "finished": False}})
    B._match_role_settings(str(masks), settings, ["pathogen"])
    assert (masks / "pathogen_mask_stack" / "f1.npy").exists()


# --- merges -----------------------------------------------------------------

@pytest.mark.parametrize("given, expected", [
    ({"test_nr": 3}, 3), ({"test_nr": 3, "test_images": 5}, 5), ({}, 10)])
def test_test_nr_is_test_images(given, expected):
    got = S.get_measure_crop_settings(dict(given))
    assert got["test_images"] == expected and "test_nr" not in got


@pytest.mark.parametrize("keep_original", [True, False])
@pytest.mark.parametrize("save_original", [True, False])
@pytest.mark.parametrize("delete", [True, False])
@pytest.mark.parametrize("keep_masks", [True, False])
def test_the_four_keep_switches_are_two(keep_original, save_original, delete, keep_masks, said):
    from spacr.io import _keep_originals

    got = _mask(keep_original_images=keep_original, save_original_images=save_original,
                delete_intermediate=delete, keep_intermediate=keep_masks)
    assert not {"save_original_images", "delete_intermediate"} & set(got)
    assert _keep_originals(got) is (keep_original and save_original and not delete)
    assert got["keep_intermediate"] is (keep_masks and not delete)
    assert "delete_intermediate=" in said()


@pytest.mark.parametrize("parallel, indices, expected", [
    (False, "", ""), (False, "0,1", ""), (True, "", "all"), (True, None, "all"),
    (True, "0,1", "0,1"), (True, [0, 1], [0, 1]), ("False", "0,1", ""), ("True", "", "all")])
def test_mask_parallel_is_part_of_the_gpu_list(parallel, indices, expected):
    from spacr._mask_workers import _parallel_mask_plan

    got = _mask(mask_parallel=parallel, mask_gpu_indices=indices)
    assert got["mask_gpu_indices"] == expected and "mask_parallel" not in got
    got["mask_workers_per_gpu"] = 1
    assert (_parallel_mask_plan(got, devices=[]) is None) if expected in ("", "all") else True


@pytest.mark.parametrize("style, fields, size, expected", [
    ("streaming_experimental", 3, "auto_vram", 3), ("streaming_experimental", 8, 50, 8),
    ("v1", 3, "auto_vram", "auto_vram"), ("v1", 3, 50, 50)])
def test_batch_fields_is_the_batch_size_of_the_streaming_engine(style, fields, size, expected):
    got = _mask(pipeline_style=style, batch_fields=fields, batch_size=size)
    assert got["batch_size"] == expected and "batch_fields" not in got


@pytest.mark.parametrize("size, fields", [
    ("auto_vram", 8), (0, 8), (None, 8), ("whole", 8), (5, 5), ("5", 5)])
def test_the_streaming_engine_reads_batch_size(size, fields):
    from spacr.core import _streaming_batch_fields

    assert _streaming_batch_fields(size) == fields


@pytest.mark.parametrize("mode, ultrack, displacement, expected", [
    ("ultrack", 33.0, None, 33.0), ("ultrack", 25.0, 60, 25.0),
    ("trackpy", 33.0, None, None), ("btrack", 25.0, 60, 60)])
def test_one_distance_for_every_tracker(mode, ultrack, displacement, expected):
    got = _mask(timelapse_mode=mode, ultrack_max_distance=ultrack,
                timelapse_displacement=displacement)
    assert got["timelapse_displacement"] == expected and "ultrack_max_distance" not in got


@pytest.mark.parametrize("first_old", [None, True, False])
@pytest.mark.parametrize("first_new", [None, True, False])
@pytest.mark.parametrize("second_old", [None, True, False])
@pytest.mark.parametrize("second_new", [None, True, False])
def test_either_organelle_border_switch_removes_as_before(
        first_old, first_new, second_old, second_new):
    """A slot that lacked the second switch took the value of the first slot."""
    from spacr.organelle_types import ALL_ORGANELLE_ROLES

    second = ALL_ORGANELLE_ROLES[1]
    old = {"number_of_organelles": 2, "organelle_remove_border": first_old,
           "organelle_remove_border_objects": first_new,
           f"{second}_remove_border": second_old,
           f"{second}_remove_border_objects": second_new}
    got = _mask(**{key: value for key, value in old.items() if value is not None})
    first = (first_old or False, first_new or False)
    other = (second_old or False,
             first[1] if second_new is None else second_new)
    assert got["organelle_remove_border_objects"] is any(first)
    assert got[f"{second}_remove_border_objects"] is any(other)
    assert not [key for key in got if key.endswith("_remove_border")]


@pytest.mark.parametrize("app", ["mask", "timelapse"])
def test_the_form_shows_only_the_setting_that_stays(app):
    from spacr.qt.screens.app_screen import _translate_legacy_setting_keys
    from spacr.qt.screens.settings_model import resolve_default_settings

    shown = resolve_default_settings(app)
    assert not set(S.MERGED_SETTINGS) & {*shown, *S.expected_types, *S.descriptions}
    loaded = _translate_legacy_setting_keys(
        {"delete_intermediate": True, "keep_original_images": True, "keep_intermediate": True})
    assert loaded == {"keep_original_images": False, "keep_intermediate": False}


def test_a_merged_setting_is_not_reported_as_lost(tmp_path):
    from spacr.cli import MODULES, resolve_settings

    path = tmp_path / "old.csv"
    path.write_text("Key,Value\nsave_original_images,False\nkeep_original_images,True\n"
                    "mask_parallel,True\nmask_gpu_indices,\n")
    got = resolve_settings(MODULES["mask"], str(path))
    assert got["keep_original_images"] is False and got["mask_gpu_indices"] == "all"
