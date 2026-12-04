"""The v2 mask pipeline reads raw TIFFs through the one strict reader (item 1143d).

``pipeline_style='v2'`` (a Make Masks setting, :func:`spacr.core.preprocess_generate_masks`)
reads every source plane with :func:`spacr.pipeline_v2._read_plane`. A
truncated download must fail there naming the file, as it does in the v1
readers and in OPS (:func:`spacr.raw_integrity.strict_tiff_read`, item 1140),
never be segmented as a partial image.
"""
from __future__ import annotations

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

from spacr import pipeline_v2                                         # noqa: E402
from spacr.raw_integrity import RawIntegrityError                    # noqa: E402


def _plane(path, shape=(64, 64)):
    """A valid uint16 TIFF at ``path``."""
    tifffile.imwrite(path, np.arange(np.prod(shape), dtype=np.uint16).reshape(shape))
    return path


def test_an_intact_plane_reads_unchanged(tmp_path):
    path = _plane(tmp_path / "a.tif")
    assert np.array_equal(pipeline_v2._read_plane(str(path)), tifffile.imread(path))
    assert pipeline_v2._read_plane(str(path), calibrated=True).dtype == np.uint16


@pytest.mark.parametrize("calibrated", [False, True])
def test_a_truncated_plane_raises_naming_the_file(tmp_path, calibrated):
    path = _plane(tmp_path / "cut.tif", (256, 256))
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(RawIntegrityError, match="cut.tif"):
        pipeline_v2._read_plane(str(path), calibrated=calibrated)


def test_a_runtime_error_from_tifffile_is_a_raw_integrity_error(tmp_path, monkeypatch):
    path = _plane(tmp_path / "frame.tif")

    def keyframe(*args, **kwargs):
        """tifffile as it fails on one damaged plate file."""
        raise RuntimeError("incompatible keyframe")

    monkeypatch.setattr(tifffile, "imread", keyframe)
    with pytest.raises(RawIntegrityError, match="RuntimeError: incompatible keyframe"):
        pipeline_v2._read_plane(str(path))
