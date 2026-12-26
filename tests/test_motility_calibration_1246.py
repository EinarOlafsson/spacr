"""The motility assay uses the acquisition values that are set (item 1246)."""
import pytest

from spacr.timelapse import _motility_calibration


def test_acquisition_values_win_over_the_motility_defaults():
    defaults = {"pixels_per_um": 1.78, "seconds_per_frame": 60}
    assert _motility_calibration(dict(defaults)) == (1.78, 60)
    assert _motility_calibration(dict(defaults, pixel_size_um=0.25, frame_interval_s=600)) \
        == (4.0, 600.0)
    assert _motility_calibration(dict(defaults, frame_interval_s=30)) == (1.78, 30.0)


def test_an_impossible_acquisition_value_is_refused():
    with pytest.raises(ValueError, match="frame_interval_s"):
        _motility_calibration({"frame_interval_s": 0})
