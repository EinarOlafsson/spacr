"""Item 1173b: whitening never writes into the array it is given.

* ``_row_scaler`` (and so ``tvn_on_controls`` without ``block``,
  ``ops_cluster_search._whiten`` and both automatic whitening choices)
  leaves its input bit-identical, at ``whiten_epsilon`` 0 as at any other;
* every candidate of the known-pairs grid scores exactly what whitening a
  fresh copy scores, so every candidate starts from the same input;
* ``build_inputs`` hands the raw PCA on as ``pca99``, not control-scaled PCA;
* on a planted case with control-quiet axes, the in-place behaviour made the
  known-pairs choice keep epsilon 0 and lose the planted pairs; the fix
  picks a regularising epsilon and recovers them.
"""
import contextlib

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from spacr import ops_cluster_search as ocs
from spacr import ops_settings as OS
from spacr import ops_tvn as T
from spacr.ops_clusters import benchmark_rows, embed_profiles
from tests.test_cluster_search import planted
from tests.test_guide_tvn_tuning_leakage_1173 import _known_biology, _pair_auroc, _planted
from tests.test_ops_cluster_search import FEATURES, _tables


def _inplace_row_scaler(reference, epsilon):
    """The ``_row_scaler`` before item 1173b: ``epsilon`` 0 scaled the given rows in place."""
    scaler = StandardScaler(copy=False).fit(reference)
    if epsilon <= 0:
        return scaler.transform
    scale = np.sqrt(scaler.var_ + epsilon)
    return lambda values: ((values - scaler.mean_) / scale).astype(values.dtype, copy=False)


@contextlib.contextmanager
def _before_1173b(monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(T, "_row_scaler", _inplace_row_scaler)
        yield


def _guide_case(seed=0):
    genes, guides, pcs = _planted(seed=seed)
    x = np.vstack([guides[pcs].to_numpy(float), genes[pcs].to_numpy(float)])
    control = guides.gene.str.startswith("nontargeting").to_numpy()
    reference = np.concatenate([control, np.zeros(len(genes), bool)])
    target = np.concatenate([np.zeros(len(guides), bool), ~genes.gene.str.startswith("nontargeting").to_numpy()])
    kb = _known_biology(genes.gene[target[len(guides):]])
    return x, reference, target, kb


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("eps", [0.0, 3.0])
def test_whiten_leaves_its_input_bit_identical(dtype, eps):
    x, reference, _target, _kb = _guide_case()
    x = x.astype(dtype)
    before = x.copy()
    ocs._whiten(x, reference, 10, eps)
    T.tvn_on_controls(x, reference, None, whiten_epsilon=eps)
    T._scale_rows(x, x[reference], eps)
    assert x.dtype == before.dtype and np.array_equal(x, before)


def test_choose_whitening_leaves_its_input_bit_identical():
    x, reference, target, kb = _guide_case()
    before = x.copy()
    ocs.choose_whitening(x, reference, target, kb, n_pc=x.shape[1], seed=0, boot=20)
    ocs.resolve_whitening(x, reference, target, kb, n_pc=x.shape[1], epsilon=0.0, seed=0)
    assert np.array_equal(x, before)


def test_every_grid_candidate_equals_whitening_a_fresh_copy():
    x, reference, target, kb = _guide_case()
    pristine = x.copy()
    chosen = ocs.choose_whitening(x, reference, target, kb, n_pc=x.shape[1], seed=0, boot=20)
    test = ocs._pair_test(ocs._known_pairs(kb), np.asarray(kb.train, bool), 0)
    assert chosen["grid"] and any(r["whiten_epsilon"] == 0 for r in chosen["grid"])
    for row in chosen["grid"]:
        fresh = ocs._whiten(pristine.copy(), reference, row["components"], row["whiten_epsilon"])[target]
        assert row["dev_auroc"] == ocs._test_auroc(fresh, test), row


def test_the_inplace_scaler_did_change_later_candidates(monkeypatch):
    x, reference, target, kb = _guide_case()
    fixed = ocs.choose_whitening(x.copy(), reference, target, kb, n_pc=x.shape[1], seed=0, boot=20)
    with _before_1173b(monkeypatch):
        y = x.copy()
        old = ocs.choose_whitening(y, reference, target, kb, n_pc=x.shape[1], seed=0, boot=20)
    assert not np.array_equal(y, x)
    assert [r["dev_auroc"] for r in old["grid"]] != [r["dev_auroc"] for r in fixed["grid"]]


@pytest.mark.parametrize("eps", ["auto", 0.0])
def test_build_inputs_pca99_is_the_raw_pca(eps):
    fx = planted()
    genes, guides = _tables(fx)
    rows = benchmark_rows(genes, guides, FEATURES, min_cells=10)
    settings = OS.ops_defaults({"ops_cluster_search_whiten_epsilon": eps})
    inputs, map_inputs, target, _info = ocs.build_inputs(rows, FEATURES, settings, fx["kb"])
    pca, _n, _used = embed_profiles(rows, FEATURES, variance=0.99, seed=int(settings["ops_cluster_search_seed"]))
    assert np.array_equal(inputs["pca99"], pca[target])
    assert np.array_equal(map_inputs["pca99"], pca[target])
    assert np.array_equal(map_inputs["pca99_top50"], pca[target][:, :50])


def test_known_pairs_choice_on_quiet_axes_before_and_after(monkeypatch):
    genes, guides, pcs = _planted()
    recipe = T.profile_recipe({"agg": "guide"})
    options = {"whiten_epsilon": None, "criterion": "known_pairs", "known_biology": _known_biology}
    with _before_1173b(monkeypatch):
        g_old, _, old = T._guide_level_tvn(genes, guides, pcs, recipe, "nontargeting", dict(options))
    g_new, _, new = T._guide_level_tvn(genes, guides, pcs, recipe, "nontargeting", dict(options))
    assert old["whiten_epsilon"] == 0.0 and new["whiten_epsilon"] > 0
    assert _pair_auroc(g_old) < 0.6 < 0.9 < _pair_auroc(g_new)


def test_blocked_tvn_still_matches_whole_array_tvn():
    """Blocked equals whole up to the rounding of the matrix product (the rule of the 1159 block test).

    BLAS takes a different kernel for a 7-row block than for the whole array on some CPUs (the hosted runners
    differed in the last bits), so float32 is held to atol 30 eps(float32) max|x| and float64 to rtol 1e-6,
    atol 1e-9, as in ``test_out_of_core_profiles_1159``.
    """
    x, reference, _target, _kb = _guide_case()
    for dtype in (np.float64, np.float32):
        y = x.astype(dtype)
        whole, _ = T.tvn_on_controls(y.copy(), reference, None, whiten_epsilon=0.0)
        blocked, _ = T.tvn_on_controls(np.ascontiguousarray(y.copy()), reference, None, whiten_epsilon=0.0,
                                       block=7)
        assert whole.dtype == blocked.dtype
        atol = 30 * np.finfo(np.float32).eps * float(np.abs(whole).max()) if dtype is np.float32 else 1e-9
        np.testing.assert_allclose(whole, blocked, rtol=1e-6, atol=atol)


def _cells(seed=0, wells=3, n=150, d=12):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((wells * n, d)) * np.linspace(0.2, 3.0, d) + rng.standard_normal(d)
    batches = np.repeat([f"w{i}" for i in range(wells)], n)
    control = np.zeros(len(x), bool)
    control[::4] = True
    return x, batches, control


@pytest.mark.parametrize("eps", [0.0, 3.0])
def test_every_tvn_entry_point_leaves_its_input_bit_identical(eps):
    x, batches, control = _cells()
    for dtype in (np.float64, np.float32):
        values = x.astype(dtype)
        before = values.copy()
        T.tvn_on_controls(values, control, batches, whiten_epsilon=eps)
        T.tvn_on_controls(values, control, None, whiten_epsilon=eps, rotation="brieflow")
        T.tvn_in_memory(values, batches, control, whiten_epsilon=max(eps, 0.0))
        reference = values[control]
        T._scale_rows(values, reference, eps)
        T._row_scaler(reference, eps)(values)
        assert np.array_equal(values, before) and np.array_equal(reference, before[control])
    data = {w: (x[batches == w], control[batches == w], np.ones(int((batches == w).sum()), bool))
            for w in pd.unique(batches)}
    before = {w: v[0].copy() for w, v in data.items()}
    model = T.fit_tvn_streamed(list(data), lambda w: data[w], pca_sample=200, whiten_epsilon=max(eps, 0.0))
    for w in data:
        model.transform(data[w][0], w)
        assert np.array_equal(data[w][0], before[w])


def test_guide_level_tvn_leaves_its_tables_unchanged():
    genes, guides, pcs = _planted()
    g0, u0 = genes.copy(), guides.copy()
    recipe = T.profile_recipe({"agg": "guide"})
    for options in ({"whiten_epsilon": 0.0}, {"whiten_epsilon": None, "criterion": "guide_replicates"},
                    {"whiten_epsilon": None, "criterion": "known_pairs", "known_biology": _known_biology}):
        T._guide_level_tvn(genes, guides, pcs, recipe, "nontargeting", options)
        pd.testing.assert_frame_equal(genes, g0)
        pd.testing.assert_frame_equal(guides, u0)
