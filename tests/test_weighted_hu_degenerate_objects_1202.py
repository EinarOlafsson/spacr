"""Item 1202: weighted Hu invariants of a degenerate object are NaN, not 1e68.

Production failure (paper plate B, code f914): the intensity-weighted Hu
invariants 4 to 6 of the AF750 channel came out finite but as large as
3.4e68 in seven objects, beyond float32, because the scale normalisation
``eta_pq = mu_pq / mu00 ** (1 + (p + q) / 2)`` divides by a power of a net
weight close to 0. RATCHET: an all-zero object, near-zero weights and a
non-finite weight give NaN and ``weighted_hu_degenerate`` True; a normal
object, a single bright pixel and positive-net signed weights keep their
exact values (item 1202b narrowed the rule to numerical instability, see
``test_weighted_hu_narrowed_rule_1202b.py``); Measure and the OPS phenotype
path agree; the store accepts the new flag column into a table written
before it.
"""
from __future__ import annotations

import contextlib

import numpy as np
import pandas as pd
import pytest

from spacr import measure as M
from spacr import store_columns


@pytest.fixture(autouse=True)
def _cpu_only_for_this_module(monkeypatch):
    """Hide the GPU from this module's tests only."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


HU = [f"channel_0_weighted_hu_{k}" for k in range(7)]
FLAG = "channel_0_weighted_hu_degenerate"


def _squares(count, side=10):
    """``count`` separate ``side`` x ``side`` objects in one row."""
    labels = np.zeros((side + 4, count * (side + 2) + 2), np.int64)
    for index in range(count):
        start = 2 + index * (side + 2)
        labels[2:2 + side, start:start + side] = index + 1
    return labels


def _degenerate_field():
    """Object 1 normal, 2 all zero, 3 one bright pixel, 4 near zero, 5 cancelling, 6 NaN pixel."""
    labels = _squares(6)
    rng = np.random.default_rng(1202)
    image = np.zeros(labels.shape + (1,))
    inside = {label: labels == label for label in range(1, 7)}
    image[inside[1], 0] = rng.gamma(3.0, 40.0, inside[1].sum())
    spot = np.argwhere(inside[3])[13]
    image[spot[0], spot[1], 0] = 5000.0
    image[inside[4], 0] = rng.gamma(2.0, 1.0, inside[4].sum()) * 1e-21
    image[inside[5], 0] = rng.normal(0.0, 1.0, inside[5].sum())
    image[inside[6], 0] = rng.gamma(3.0, 40.0, inside[6].sum())
    nan_at = np.argwhere(inside[6])[5]
    image[nan_at[0], nan_at[1], 0] = np.nan
    return labels, image


def _pre_1202_hu(labels, image):
    """The weighted Hu invariants as the code before item 1202 computed them."""
    flat, rows, cols, inside, size = M._foreground(labels)
    weights = image[..., 0].ravel()[inside]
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
        return np.column_stack(M._hu_from_moments(m))


def test_near_zero_weights_blew_up_before_the_fix():
    labels, image = _degenerate_field()
    old = _pre_1202_hu(labels, image)
    assert np.nanmax(np.abs(old[3])) > 1e30


@pytest.mark.parametrize("label", [2, 4, 6])
def test_a_degenerate_object_gets_nan_and_the_flag(label):
    labels, image = _degenerate_field()
    table = M.measure_intensity_moments(labels, image).set_index("label")
    values = table.loc[label, HU].to_numpy(float)
    assert np.isnan(values).all(), (label, values)
    assert bool(table.loc[label, FLAG])


def test_no_weighted_hu_value_is_huge():
    labels, image = _degenerate_field()
    table = M.measure_intensity_moments(labels, image)
    values = table[HU].to_numpy(float)
    assert not (np.abs(values[np.isfinite(values)]) > 1e30).any()


@pytest.mark.parametrize("label", [1, 3, 5])
def test_a_normal_object_keeps_its_exact_values(label):
    """1 ordinary, 3 one bright pixel (all 0), 5 signed weights with a positive net."""
    labels, image = _degenerate_field()
    table = M.measure_intensity_moments(labels, image).set_index("label")
    old = _pre_1202_hu(labels, image)
    np.testing.assert_array_equal(table.loc[label, HU].to_numpy(float),
                                  old[label - 1])
    assert not bool(table.loc[label, FLAG])
    assert table[FLAG].dtype == bool


def test_a_dim_but_real_object_is_kept():
    """A mean weight of a few 16-bit grey levels on the 0..1 scale is signal."""
    labels = _squares(1)
    rng = np.random.default_rng(3)
    image = rng.gamma(3.0, 1.0, labels.shape + (1,)) * 1e-3
    table = M.measure_intensity_moments(labels, image)
    assert np.isfinite(table[HU].to_numpy(float)).all()
    assert not table[FLAG].any()


def test_the_reason_of_each_degenerate_object():
    labels, image = _degenerate_field()
    reasons = M._weighted_hu_reasons(labels, image).set_index("label")
    assert reasons["channel_0_weighted_hu_reason"].to_dict() == {
        1: None, 2: "net_weight_not_positive", 3: None, 4: "beyond_float32",
        5: None, 6: "weight_not_finite"}


def _pandas_three_strings():
    """pandas 3 string inference on pandas 2, where it is the opt-in ``future.infer_string``.

    pandas 3 reads an object array of strings and None as its ``str`` dtype
    and turns the None into NaN; CI (pandas 3.1.2) failed the test above that
    way while the workstation (pandas 2.3.3) passed it.
    """
    if int(pd.__version__.split(".")[0]) >= 3:
        return contextlib.nullcontext()
    return pd.option_context("future.infer_string", True)


def test_a_kept_object_has_the_reason_none_under_pandas_three_strings():
    labels, image = _degenerate_field()
    with _pandas_three_strings():
        reasons = M._weighted_hu_reasons(labels, image).set_index("label")
        column = reasons["channel_0_weighted_hu_reason"]
        assert column.dtype == object
        assert [column.loc[label] for label in (1, 3, 5)] == [None, None, None]
        assert column.loc[4] == "beyond_float32"


def test_mass_displacement_is_nan_only_where_the_centre_is_undefined():
    labels, image = _degenerate_field()
    shift = M.measure_mass_displacement(labels, image).set_index("label")
    values = shift["channel_0_mass_displacement"]
    assert values.loc[[2, 6]].isna().all()
    assert values.loc[[1, 3, 4, 5]].notna().all()
    flat, rows, cols, _inside, _size = M._foreground(labels)
    pixels = flat == 3
    assert values.loc[3] == pytest.approx(np.hypot(
        rows[pixels][13] - rows[pixels].mean(),
        cols[pixels][13] - cols[pixels].mean()))


def test_shape_hu_of_a_one_pixel_object_is_0_and_others_unchanged():
    from skimage.measure import moments_central, moments_hu, moments_normalized

    labels = _squares(2)
    labels[1, 1] = 3
    table = M.measure_shape_extended(labels).set_index("label")
    shape = [f"hu_{k}" for k in range(7)]
    assert (table.loc[3, shape].to_numpy(float) == 0.0).all()
    for label in (1, 2):
        want = moments_hu(moments_normalized(moments_central(
            (labels == label).astype(float))))
        np.testing.assert_allclose(table.loc[label, shape].to_numpy(float),
                                   want, rtol=1e-8, atol=1e-14)


def test_measure_and_the_ops_path_agree_on_degenerate_objects():
    from spacr.ops_sample import measure_phenotype_field

    cells = np.zeros((70, 70), np.int32)
    nuclei = np.zeros_like(cells)
    cells[5:35, 5:35] = 1
    cells[35:65, 30:65] = 2
    nuclei[12:26, 12:26] = 1
    nuclei[43:57, 40:55] = 2
    rng = np.random.default_rng(7)
    image = rng.gamma(3.0, 40.0, size=(70, 70, 2))
    image[35:65, 30:65, 1] *= 1e-21
    image = image.astype(np.float32)
    ops = measure_phenotype_field(nuclei, cells, image, ["DAPI", "AF750"],
                                  profile_features=["intensity_moments"])
    ops = ops.set_index("label")
    measure = M.measure_intensity_moments(cells, image).set_index("label")
    for ch, name in enumerate(("dapi", "af750")):
        pd.testing.assert_series_equal(
            ops[f"cell_{name}_weighted_hu_degenerate"].astype(bool),
            measure[f"channel_{ch}_weighted_hu_degenerate"].astype(bool),
            check_names=False, check_index_type=False)
        for k in range(7):
            np.testing.assert_allclose(
                ops[f"cell_{name}_weighted_hu_{k}"].to_numpy(float),
                measure.loc[ops.index, f"channel_{ch}_weighted_hu_{k}"]
                .to_numpy(float), rtol=1e-12, equal_nan=True)
    assert bool(ops.loc[2, "cell_af750_weighted_hu_degenerate"])
    assert not bool(ops.loc[1, "cell_af750_weighted_hu_degenerate"])
    assert ops.loc[2, [f"cell_af750_weighted_hu_{k}" for k in range(7)]].isna().all()


def test_the_flag_is_declared_for_the_object_tables():
    for table in ("cell", "nucleus", "cytoplasm", "cell_wide", "pathogen"):
        assert store_columns.declared_type(
            table, "cell_af750_weighted_hu_degenerate") == "bool"
        assert store_columns.declared_type(table, "cell_af750_weighted_hu_4") is None
    assert store_columns.added_columns(
        "cell", ["cell_dapi_weighted_hu_degenerate", "debug"])[-1] == (
            "cell_dapi_weighted_hu_degenerate")
    assert store_columns.declared_type("merge", "x_weighted_hu_degenerate") is None


def test_a_store_written_before_the_flag_takes_it(tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    from spacr import store

    project = str(tmp_path / "store")
    base = pd.DataFrame({"object_id": np.arange(1, 4, dtype=np.int64),
                         "cell_af750_weighted_hu_4": [0.1, 0.2, 0.3]})
    for well in ("A1", "A2"):
        store.write_table(project, "cell", base, plate="p1", well=well,
                          sort_by=())
    store.register(project)
    new = base.assign(cell_af750_weighted_hu_4=[0.1, np.nan, 0.3],
                      cell_af750_weighted_hu_degenerate=[False, True, False])
    store.write_table(project, "cell", new, plate="p1", well="B1", sort_by=())
    store.register(project)
    with store.open(project) as opened:
        rows = opened.sql('SELECT * FROM "cell" ORDER BY well, object_id')
    flag = rows["cell_af750_weighted_hu_degenerate"]
    assert flag[rows["well"] != "B1"].isna().all()
    assert flag[rows["well"] == "B1"].astype(bool).tolist() == [False, True, False]
