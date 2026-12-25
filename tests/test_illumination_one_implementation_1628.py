"""Train 1628 port 3: the classic illumination paths are the OPS flat-field operations.

The estimate bins fields with :func:`spacr.ops_flatfield.field_blocks` and the
correction of a whole field, a crop window and a Measure hook is
:func:`spacr.ops_flatfield.correct_field`: ``(I - b) / flat + b``.
"""
from __future__ import annotations

import types

import numpy as np

from spacr import illumination as il
from spacr import ops_flatfield


def _field(dark=(120.0, 40.0)):
    rng = np.random.default_rng(3)
    flat = rng.uniform(0.6, 1.3, size=(2, 32, 48)).astype(np.float32)
    return il.IlluminationField(
        plate="P1", channels=(0, 2), flatfield=flat,
        dark=np.asarray(dark, np.float32), n_fields=4, estimator="polynomial",
        degree=2, bin_size=4)


def _stack():
    return np.random.default_rng(5).integers(150, 4000, size=(32, 48, 2)).astype(np.float32)


def _ops(item, stack):
    planes = {c: item.flatfield[i] for i, c in enumerate(item.channels)}
    offsets = {c: item.dark[i] for i, c in enumerate(item.channels)}
    return ops_flatfield.correct_field(stack, planes, offsets, list(item.channels))


def test_a_field_is_corrected_by_the_ops_correction_with_the_offset_added_back():
    item = _field()
    stack = _stack()
    np.testing.assert_array_equal(item.correct_field(stack, [0, 2]), _ops(item, stack))


def test_a_window_gets_the_pixels_the_whole_field_gets():
    item = _field()
    stack = _stack()
    whole = _ops(item, stack)
    window = item.correct_window(stack[5:21, 30:46], [0, 2], y0=5, x0=30)
    np.testing.assert_array_equal(window, whole[5:21, 30:46])


def test_the_measure_hook_corrects_with_the_ops_correction():
    item = _field()
    stack = _stack()
    model = il.IlluminationModel(fields={il.ALL_PLATES: item})
    corrector = il.IlluminationCorrector(model, verbose=False)
    context = types.SimpleNamespace(file_name="P1_B02_1.npy", channels=[0, 2])
    got = corrector(stack, context)
    np.testing.assert_array_equal(got, _ops(item, stack))


def test_the_estimate_bins_a_field_into_the_ops_block_means():
    plane = np.random.default_rng(9).uniform(0, 1000, size=(37, 50)).astype(np.float32)
    np.testing.assert_array_equal(il._bin_image(plane, 4),
                                  ops_flatfield.field_blocks(plane, 4)[..., 0])
