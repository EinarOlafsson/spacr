"""Item 1202b: weighted Hu invariants are NaN only where the arithmetic fails.

Item 1202 set NaN on a mean weight below 2^-16, on signed weights whose net
was under half their absolute sum, and on fewer than two positive pixels.
The plate B acceptance check found that this turned ordinary values
(1e-6 to 0.7) of dim and background-subtracted objects into NaN, set the
mask Hu of one-pixel objects and about 60 mass displacements per well from
0 to NaN, and that the cytoplasm flag never reached the OPS table (the left
join made the bool column ``object`` and the numeric filter dropped it).
RATCHET: dim and background-subtracted objects keep their pre-1202 values
bit for bit; only a weight that is not finite, a net weight not above 0
(the pre-1202 guard), or a moment or invariant that is not finite or lies
beyond float32 gives NaN, and the flag is True exactly there; mask Hu and
mass displacement keep their pre-1202 values; the cytoplasm flag reaches
the OPS table and agrees with Measure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spacr import measure as M
from tests.test_weighted_hu_degenerate_objects_1202 import _pandas_three_strings


@pytest.fixture(autouse=True)
def _cpu_only_for_this_module(monkeypatch):
    """Hide the GPU from this module's tests only."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


HU = [f"channel_0_weighted_hu_{k}" for k in range(7)]
FLAG = "channel_0_weighted_hu_degenerate"
REASON = "channel_0_weighted_hu_reason"


def _squares(count, side=10):
    """``count`` separate ``side`` x ``side`` objects in one row."""
    labels = np.zeros((side + 4, count * (side + 2) + 2), np.int64)
    for index in range(count):
        start = 2 + index * (side + 2)
        labels[2:2 + side, start:start + side] = index + 1
    return labels


def _pre_1202(labels, weights_image):
    """Hu invariants and mass displacement as the code before item 1202 computed them."""
    flat, rows, cols, inside, size = M._foreground(labels)
    weights = weights_image.ravel()[inside]
    present = np.unique(flat)
    centre_r, centre_c, mu00 = M._weighted_centre(flat, rows, cols, weights, size)
    sums = np.zeros((7, size))
    M._compiled(M._central_moments_kernel)(
        flat, rows, cols, np.ascontiguousarray(weights, dtype=np.float64),
        centre_r, centre_c, sums)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        m = [[None] * 4 for _ in range(4)]
        for k, (p, q) in enumerate(M._CENTRAL_MOMENT_ORDERS):
            m[p][q] = (sums[k] / mu00 ** ((p + q) / 2 + 1))[present]
        hu = np.column_stack(M._hu_from_moments(m))
        hu[~(mu00[present] > 0)] = np.nan
        area = np.bincount(flat, None, size).astype(np.float64)
        shift = np.hypot(
            centre_r[present] - (np.bincount(flat, rows, size) / area)[present],
            centre_c[present] - (np.bincount(flat, cols, size) / area)[present])
    return hu, shift


def _background_subtracted(count=8, seed=11):
    """Objects of a background-subtracted image: some pixels below 0, net weight above 0."""
    labels = _squares(count)
    rng = np.random.default_rng(seed)
    image = rng.gamma(3.0, 40.0, labels.shape) - 100.0
    for label in range(1, count + 1):
        spot = np.argwhere(labels == label)[label * 7]
        image[spot[0], spot[1]] += 400.0
    return labels, image


def test_background_subtracted_objects_keep_their_exact_values():
    labels, image = _background_subtracted()
    flat, _rows, _cols, inside, size = M._foreground(labels)
    weights = image.ravel()[inside]
    negative = np.bincount(flat, weights < 0, size)[1:]
    net = np.bincount(flat, weights, size)[1:]
    absolute = np.bincount(flat, np.abs(weights), size)[1:]
    assert (negative > 0).all() and (net > 0).all()
    assert (net < 0.5 * absolute).any()
    table = M.measure_intensity_moments(labels, image[..., None])
    old, _shift = _pre_1202(labels, image)
    np.testing.assert_array_equal(table[HU].to_numpy(float), old)
    assert np.isfinite(old).all()
    assert not table[FLAG].any()


@pytest.mark.parametrize("scale", [1e-3, 2.0 ** -18, 1e-7])
def test_dim_objects_keep_their_exact_values(scale):
    labels = _squares(4)
    rng = np.random.default_rng(5)
    image = rng.gamma(3.0, 1.0, labels.shape) * scale
    table = M.measure_intensity_moments(labels, image[..., None])
    old, _shift = _pre_1202(labels, image)
    np.testing.assert_array_equal(table[HU].to_numpy(float), old)
    assert not table[FLAG].any()


def test_the_absurd_case_is_nan_with_the_flag():
    labels = _squares(2)
    rng = np.random.default_rng(1202)
    image = rng.gamma(3.0, 40.0, labels.shape)
    image[labels == 2] *= 1e-21
    old, _shift = _pre_1202(labels, image)
    assert np.abs(old[1]).max() > 1e39
    table = M.measure_intensity_moments(labels, image[..., None])
    assert table.loc[1, HU].isna().all() and bool(table.loc[1, FLAG])
    np.testing.assert_array_equal(table.loc[0, HU].to_numpy(float), old[0])
    reasons = M._weighted_hu_reasons(labels, image[..., None])
    assert reasons[REASON].tolist() == [None, "beyond_float32"]
    with _pandas_three_strings():
        reasons = M._weighted_hu_reasons(labels, image[..., None])
        assert reasons[REASON].tolist() == [None, "beyond_float32"]


def test_the_flag_is_true_exactly_where_the_values_are_nan():
    labels = _squares(7)
    rng = np.random.default_rng(9)
    image = rng.gamma(3.0, 40.0, labels.shape)
    image[labels == 2] = 0.0
    image[labels == 3] *= 1e-21
    image[labels == 4] = -rng.gamma(3.0, 40.0, (labels == 4).sum())
    image[np.argwhere(labels == 5)[3][0], np.argwhere(labels == 5)[3][1]] = np.inf
    image[labels == 6] -= 120.0
    image[labels == 7] *= 1e-9
    table = M.measure_intensity_moments(labels, image[..., None])
    nan = table[HU].isna()
    assert (nan.all(axis=1) | ~nan.any(axis=1)).all()
    assert table[FLAG].tolist() == nan.all(axis=1).tolist()
    reasons = M._weighted_hu_reasons(labels, image[..., None])[REASON]
    assert reasons.notna().tolist() == table[FLAG].tolist()
    assert set(reasons.dropna()) <= set(M._HU_DEGENERATE_REASONS)
    values = table[HU].to_numpy(float)
    assert not (np.abs(values[np.isfinite(values)]) > M._HU_LARGEST).any()


def test_each_criterion_is_reported():
    broken = np.array([True, False, False, False])
    mu00 = np.array([np.nan, -1.0, 2.0, 2.0])
    moments = [np.array([np.nan, np.nan, np.inf, 1.0])] * 7
    hu = [np.array([np.nan, np.nan, np.nan, 1e39])] * 7
    found = M._hu_degenerate_criteria(broken, mu00, moments, hu)
    assert list(found) == list(M._HU_DEGENERATE_REASONS)
    stacked = np.vstack(list(found.values()))
    assert (stacked.sum(axis=0) == 1).all()
    assert [M._HU_DEGENERATE_REASONS[i] for i in stacked.argmax(axis=0)] == list(
        M._HU_DEGENERATE_REASONS)


def test_mask_hu_keeps_its_pre_1202_values():
    labels = _squares(3)
    labels[1, 1] = 4
    labels[0, 5:8] = 5
    table = M.measure_shape_extended(labels)
    old, _shift = _pre_1202(labels, np.ones(labels.shape))
    np.testing.assert_array_equal(
        table[[f"hu_{k}" for k in range(7)]].to_numpy(float), old)
    assert (old[3] == 0.0).all()


def test_mass_displacement_keeps_its_pre_1202_values():
    """Negative-net and cancelling objects keep the formula's value; a zero sum is NaN."""
    labels = _squares(4)
    labels[1, 1] = 5
    rng = np.random.default_rng(21)
    image = rng.gamma(3.0, 40.0, labels.shape)
    image[labels == 2] = rng.normal(0.0, 1.0, (labels == 2).sum())
    image[labels == 3] = -rng.gamma(3.0, 40.0, (labels == 3).sum())
    image[labels == 4] = 0.0
    image[1, 1] = -7.0
    table = M.measure_mass_displacement(labels, image[..., None])
    _hu, old = _pre_1202(labels, image)
    values = table["channel_0_mass_displacement"].to_numpy(float)
    kept = np.isfinite(old)
    np.testing.assert_array_equal(values[kept], old[kept])
    assert kept.tolist() == [True, True, True, False, True]
    assert np.isnan(values[3]) and values[4] == 0.0


def test_the_rule_is_deterministic():
    labels, image = _background_subtracted()
    image[labels == 3] *= 1e-21
    first = M.measure_intensity_moments(labels, image[..., None])
    second = M.measure_intensity_moments(labels, image[..., None])
    pd.testing.assert_frame_equal(first, second)


def test_the_cytoplasm_flag_reaches_the_ops_table_and_agrees_with_measure():
    from spacr.ops_sample import measure_phenotype_field

    cells = np.zeros((70, 100), np.int32)
    nuclei = np.zeros_like(cells)
    cells[5:35, 5:35] = 1
    cells[35:65, 30:65] = 2
    cells[10:20, 70:80] = 3
    nuclei[12:26, 12:26] = 1
    nuclei[43:57, 40:55] = 2
    nuclei[10:20, 70:80] = 3
    rng = np.random.default_rng(7)
    image = rng.gamma(3.0, 40.0, size=(70, 100, 2))
    image[35:65, 30:65, 1] *= 1e-21
    image = image.astype(np.float32)
    ops = measure_phenotype_field(nuclei, cells, image, ["DAPI", "AF750"],
                                  profile_features=["intensity_moments"])
    ops = ops.set_index("label")
    cytoplasm = M._derive_cytoplasm(cells, [nuclei])
    assert set(np.unique(cytoplasm[cytoplasm > 0])) == {1, 2}
    measure = M.measure_intensity_moments(cytoplasm, image).set_index("label")
    for ch, name in enumerate(("dapi", "af750")):
        flag = ops[f"cytoplasm_{name}_weighted_hu_degenerate"]
        assert flag.dtype == "boolean"
        assert pd.isna(flag.loc[3])
        assert flag.loc[[1, 2]].astype(bool).tolist() == measure.loc[
            [1, 2], f"channel_{ch}_weighted_hu_degenerate"].tolist()
        assert ops[f"cell_{name}_weighted_hu_degenerate"].notna().all()
        for k in range(7):
            np.testing.assert_allclose(
                ops.loc[[1, 2], f"cytoplasm_{name}_weighted_hu_{k}"].to_numpy(float),
                measure.loc[[1, 2], f"channel_{ch}_weighted_hu_{k}"].to_numpy(float),
                rtol=1e-12, equal_nan=True)
    assert bool(ops.loc[2, "cytoplasm_af750_weighted_hu_degenerate"])
    assert not bool(ops.loc[1, "cytoplasm_af750_weighted_hu_degenerate"])


def test_the_screen_export_keeps_a_bool_flag():
    from spacr.screen_staging import _numeric

    frame = pd.DataFrame({
        "prcf": ["a", "a"], "object_label": [1, 2],
        "cytoplasm_channel_1_weighted_hu_4": [0.1, np.nan],
        "cytoplasm_channel_1_weighted_hu_degenerate": pd.array(
            [False, None], dtype="boolean")})
    out = _numeric(frame, ["prcf"])
    flag = out["cytoplasm_channel_1_weighted_hu_degenerate"]
    assert flag.iloc[0] == 0.0 and np.isnan(flag.iloc[1])
