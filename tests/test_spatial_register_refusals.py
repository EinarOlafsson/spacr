"""Refusals and the own-image paths of ops_engine._st_register (synthetic Xenium bundle)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spacr import ops_engine as oe

tifffile = pytest.importorskip("tifffile")
from tests.test_spatial_transcriptomics import xenium_bundle  # noqa: E402


@pytest.fixture
def bundle(tmp_path):
    return oe._st_read_bundle(xenium_bundle(tmp_path / "x"))


def test_a_bundle_without_the_platform_image_is_refused(bundle):
    bundle["images"] = {}
    with pytest.raises(FileNotFoundError, match="The bundle has no morphology image."):
        oe._st_register(bundle, {})


def test_a_window_in_micrometres_needs_the_pixel_size(bundle, monkeypatch):
    real = oe._st_platform_xy

    def no_pixel_size(*args, **kwargs):
        xy, radius, _microns = real(*args, **kwargs)
        return xy, radius, 0.0

    monkeypatch.setattr(oe, "_st_platform_xy", no_pixel_size)
    with pytest.raises(ValueError, match="needs the image's pixel size"):
        oe._st_register(bundle, {"window": "20, 20, 40, 30", "window_unit": "um"})


def test_landmarks_register_the_platform_frame_onto_the_users_image(bundle, tmp_path):
    plain = oe._st_register(bundle, {})
    height, width = plain["image"].shape
    user = str(tmp_path / "user.tif")
    tifffile.imwrite(user, np.zeros((height, width), np.uint16))
    landmarks = str(tmp_path / "landmarks.csv")
    source = np.array([[10.0, 10.0], [90.0, 20.0], [40.0, 80.0], [100.0, 100.0]])
    target = source * 2.0 + [10.0, 5.0]
    pd.DataFrame({"source_x": source[:, 0], "source_y": source[:, 1],
                  "target_x": target[:, 0], "target_y": target[:, 1]}).to_csv(landmarks, index=False)
    got = oe._st_register(bundle, {"image": user, "landmarks": landmarks})
    info = got["registration"]
    assert info["method"] == "landmarks" and info["landmarks"] == 4 and info["rms_px"] < 1e-6
    assert info["frame"] == "user" and info["platform_frame"] == "morphology"
    assert np.allclose(got["xy"], plain["xy"] * 2.0 + [10.0, 5.0])
    assert got["radius"] == pytest.approx(plain["radius"] * 2.0)
    assert got["microns_per_pixel"] == pytest.approx(plain["microns_per_pixel"] / 2.0)
    assert got["image"].shape == (height, width)


def test_without_landmarks_the_users_image_is_registered_by_content(bundle, tmp_path):
    plain = oe._st_register(bundle, {})
    moved = np.roll(np.roll(plain["image"], 6, axis=0), -4, axis=1)
    user = str(tmp_path / "user.tif")
    tifffile.imwrite(user, moved)
    got = oe._st_register(bundle, {"image": user})
    assert got["registration"]["frame"] == "user"
    assert got["matrix"].shape == (3, 3)
    point = oe._st_apply_affine(got["matrix"], np.array([[50.0, 50.0]]))[0]
    # the cells sit on a regular grid, so the column shift is only known up to the pitch
    assert point[1] == pytest.approx(56.0, abs=1.5)
    assert got["image"].shape == moved.shape
