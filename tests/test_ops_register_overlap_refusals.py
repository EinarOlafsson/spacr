"""Refusals of the strip-overlap measurement in spacr.ops_register (synthetic data only)."""
from __future__ import annotations

import numpy as np
import pytest

from spacr import ops_register as reg


def _texture(seed=0, size=96):
    rng = np.random.default_rng(seed)
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(rng.random((size, size)), 1.5)


def test_parabola_vertex_is_zero_when_the_three_values_are_not_a_peak():
    assert reg._parabola_vertex(1.0, 1.0, 1.0) == 0.0
    assert reg._parabola_vertex(0.0, 1.0, 2.0) == 0.0
    assert reg._parabola_vertex(0.0, 1.0, 0.0) == 0.0


def test_parabola_vertex_is_clamped_to_half_a_pixel():
    assert reg._parabola_vertex(-1.0, 1.0, 2.0) == pytest.approx(0.5)
    assert reg._parabola_vertex(2.0, 1.0, -1.0) == pytest.approx(-0.5)


def test_overlap_correction_is_none_for_a_flat_first_crop():
    flat = np.full((40, 40), 7.0)
    assert reg._overlap_correction(flat, _texture(size=40), 4) is None


def test_overlap_correction_is_none_when_no_shift_of_the_second_crop_has_contrast():
    assert reg._overlap_correction(_texture(size=40), np.full((40, 40), 3.0), 4) is None


def test_overlap_shift_is_none_when_the_strips_do_not_overlap():
    strip = _texture()
    assert reg.overlap_shift(strip, strip, (500, 0)) is None


def test_overlap_shift_is_none_for_strips_without_contrast():
    flat = np.full((96, 96), 5.0)
    assert reg.overlap_shift(flat, flat, (0, 0)) is None


def test_overlap_shift_of_identical_strips_is_zero():
    strip = _texture()
    dy, dx = reg.overlap_shift(strip, strip, (0, 0))
    assert abs(dy) < 0.1 and abs(dx) < 0.1


def test_overlap_shift_cuts_the_overlap_again_after_a_correction_over_half_a_pixel():
    strip = _texture(1, 128)
    moved = np.roll(strip, 3, axis=1)
    dy, dx = reg.overlap_shift(strip, moved, (0, 0), search=5)
    assert abs(dy) < 0.5
    assert abs(abs(dx) - 3.0) < 0.5


def _numpy_standing_in_for_cupy():
    from types import SimpleNamespace

    return SimpleNamespace(fft=np.fft, asarray=np.asarray, conj=np.conj, abs=np.abs,
                           maximum=np.maximum, where=np.where, asnumpy=np.asarray)


def test_cupy_surface_matches_the_numpy_surface(monkeypatch):
    first, second = _texture(2, 32), _texture(3, 32)
    monkeypatch.setattr(reg, "_cupy", _numpy_standing_in_for_cupy)
    got = reg._surface_cupy(first, second)
    expected = reg._SURFACES["numpy"](first, second)
    assert got.shape == first.shape
    assert np.unravel_index(got.argmax(), got.shape) == np.unravel_index(
        expected.argmax(), expected.shape)


def test_cupy_surface_refuses_a_machine_without_a_usable_cupy(monkeypatch):
    monkeypatch.setattr(reg, "_cupy", lambda: None)
    with pytest.raises(RuntimeError, match="cupy is not usable on this machine"):
        reg._surface_cupy(_texture(size=16), _texture(size=16))
