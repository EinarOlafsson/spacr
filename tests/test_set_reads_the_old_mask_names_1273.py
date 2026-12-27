"""``spacr-run --set`` with a Make Masks or Measure name that item 1273 merged does what the old name did."""
from __future__ import annotations

import pytest

from spacr import cli
from spacr.settings import MERGED_SETTINGS, _merged_setting_names


def _applied(settings, *overrides):
    return cli.apply_overrides(dict(settings), list(overrides))


@pytest.mark.parametrize("settings, override, expected", [
    ({"mask_gpu_indices": ""}, "mask_parallel=True", {"mask_gpu_indices": "all"}),
    ({"mask_gpu_indices": "0,1"}, "mask_parallel=False", {"mask_gpu_indices": ""}),
    ({"keep_original_images": True}, "save_original_images=False", {"keep_original_images": False}),
    ({"keep_original_images": True, "keep_intermediate": True}, "delete_intermediate=True",
     {"keep_original_images": False, "keep_intermediate": False}),
    ({"keep_original_images": True, "keep_intermediate": True}, "delete_intermediate=False",
     {"keep_original_images": True, "keep_intermediate": True}),
    ({"timelapse_mode": "ultrack", "timelapse_displacement": 5}, "ultrack_max_distance=12",
     {"timelapse_displacement": 12}),
])
def test_an_old_name_is_applied_under_the_name_that_stays(settings, override, expected):
    after = _applied(settings, override)
    assert {key: after[key] for key in expected} == expected
    assert override.split("=")[0] not in after


def test_an_old_name_that_the_run_would_not_have_read_changes_nothing():
    before = {"timelapse_mode": "trackpy", "timelapse_displacement": 5}
    assert _applied(before, "ultrack_max_distance=12") == before


def test_every_merged_name_is_known_to_the_command_line():
    assert set(MERGED_SETTINGS) <= set(_merged_setting_names())
