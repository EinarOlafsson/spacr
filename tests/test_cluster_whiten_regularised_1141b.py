"""Item 1141b: the cluster-search whitening is chosen from data with controls, not left unregularised."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spacr import ops_cluster_search as ocs
from spacr import ops_settings as OS
from spacr.cluster_search import KnownBiology


def _planted(seed=0, n_genes=400, d=150, n_nt=50, size=6, n_cx=40, signal=1.5, nt_noise=0.5, tau=30.0, sdim=10):
    """Genes in planted complexes plus ~50 NT rows in high dimension, mixed into correlated features.

    The noise spectrum decays steeply (time constant ``tau`` over the latent axes) and the complex signal sits on the
    leading ``sdim`` axes; NT rows are quieter than the genes, so whitening on all n_NT - 1 control axes with no
    epsilon blows up the weak axes where the genes carry only noise.
    """
    rng = np.random.default_rng(seed)
    scale = 4 * np.exp(-np.arange(d) / tau) + 0.05
    mix = np.linalg.qr(rng.normal(size=(d, d)))[0]
    names = np.array([f"G{i}" for i in range(n_genes)])
    truth = -np.ones(n_genes, int)
    truth[:n_cx * size] = np.repeat(np.arange(n_cx), size)
    centres = rng.normal(size=(n_cx, d)) * scale * (np.arange(d) < sdim)
    x = rng.normal(size=(n_genes, d)) * scale
    x[truth >= 0] += signal * centres[truth[truth >= 0]]
    nt = rng.normal(size=(n_nt, d)) * scale * nt_noise
    features = [f"PC_{i}" for i in range(d)]
    rows = pd.DataFrame(np.vstack([x, nt]) @ mix, columns=features)
    rows.insert(0, "gene", list(names) + [f"nontargeting_{i}" for i in range(n_nt)])
    pairs = np.array([(i, j) for c in range(n_cx) for k, i in enumerate(np.flatnonzero(truth == c))
                      for j in np.flatnonzero(truth == c)[k + 1:]])
    train = np.array([ocs._parity(n) for n in names])
    kb = KnownBiology({"CORUM": (pairs, np.ones(len(pairs), bool))}, {}, train=train, evaluate=~train)
    return rows, features, kb


@pytest.fixture(scope="module")
def auto():
    rows, features, kb = _planted()
    inputs, _maps, target, info = ocs.build_inputs(rows, features, OS.ops_defaults({}), kb=kb)
    return rows, features, kb, inputs, target, info


def test_default_is_auto_and_old_stamps_replay_zero():
    from spacr import settings as S
    from spacr.cli import _in_its_own_era

    assert OS.OPS_DEFAULTS["ops_cluster_search_whiten_epsilon"] == "auto"
    assert S.SETTINGS_SCHEMA_VERSION >= 1006
    assert S.DEFAULT_CHANGES[1006] == {"ops_cluster_search_whiten_epsilon": 0.0}
    old = _in_its_own_era({S.SETTINGS_VERSION_KEY: 1005}, set(OS.OPS_DEFAULTS))
    assert old["ops_cluster_search_whiten_epsilon"] == 0.0
    now = _in_its_own_era({S.SETTINGS_VERSION_KEY: 1006}, set(OS.OPS_DEFAULTS))
    assert "ops_cluster_search_whiten_epsilon" not in now
    assert ocs.whiten_setting(OS.ops_defaults(old)) == 0.0
    assert ocs.whiten_setting(OS.ops_defaults({})) is None


@pytest.mark.parametrize("bad", ["often", -1.0])
def test_bad_values_are_refused(bad):
    with pytest.raises(ValueError, match="'auto' or a number"):
        ocs.whiten_setting({"ops_cluster_search_whiten_epsilon": bad})


def test_unregularised_whitening_collapses_and_auto_recovers(auto):
    _rows, _features, _kb, _inputs, _target, info = auto
    w = info["whitening"]
    grid = pd.DataFrame(w["grid"])
    assert w["mode"] == "auto" and w["reason"] == "chosen by data"
    assert len(grid) == len(ocs.WHITEN_EPSILONS) * len(ocs.WHITEN_CAPS)
    unregularised = w["controls"]["unregularised_auroc"]
    chosen = grid[grid["chosen"]].iloc[0]
    assert unregularised < 0.7
    assert chosen["dev_auroc"] > unregularised + 0.15
    assert chosen["heldout_auroc"] > unregularised + 0.15
    assert (chosen["whiten_epsilon"], chosen["components"]) != (0.0, grid["components"].max())
    assert chosen["dev_auroc"] >= w["best"]["interval"][0]
    assert info["components_whitened"] == w["components"] == chosen["components"]


def test_rule_takes_the_least_regularised_setting_within_the_best_interval(auto):
    w = auto[-1]["whitening"]
    grid = pd.DataFrame(w["grid"])
    eligible = grid[grid["within_best_interval"]].sort_values(["whiten_epsilon", "components"],
                                                              ascending=[True, False])
    first = eligible.iloc[0]
    assert (first["whiten_epsilon"], first["components"]) == (w["whiten_epsilon"], w["components"])
    assert "least regularised" in w["rule"]


def test_shuffled_genes_stay_at_chance_and_unwhitened_is_the_positive_control(auto):
    controls = auto[-1]["whitening"]["controls"]
    assert abs(controls["shuffled_genes_auroc"] - 0.5) < 0.07
    assert controls["unwhitened_auroc"] > 0.75


def test_choice_reads_development_genes_only(auto):
    rows, features, kb, _inputs, _target, info = auto
    names = rows["gene"].astype(str).to_numpy()[:len(kb.train)]
    rng = np.random.default_rng(1)
    pairs = kb.pairs["CORUM"][0]
    held = ~kb.train[pairs[:, 0]] & ~kb.train[pairs[:, 1]]
    scrambled = pairs.copy()
    heldout_genes = np.flatnonzero(~kb.train[:len(names)])
    scrambled[held] = heldout_genes[rng.integers(0, len(heldout_genes), (int(held.sum()), 2))]
    scrambled = scrambled[scrambled[:, 0] != scrambled[:, 1]]
    dev_pairs = kb.train[pairs[:, 0]] & kb.train[pairs[:, 1]]
    assert (kb.train[scrambled[:, 0]] & kb.train[scrambled[:, 1]]).sum() == dev_pairs.sum()
    other = KnownBiology({"CORUM": (scrambled, np.ones(len(scrambled), bool))}, {}, train=kb.train,
                         evaluate=kb.evaluate)
    _i, _m, _t, again = ocs.build_inputs(rows, features, OS.ops_defaults({}), kb=other)
    assert (again["whitening"]["whiten_epsilon"], again["whitening"]["components"]) == (
        info["whitening"]["whiten_epsilon"], info["whitening"]["components"])


def test_fixed_values_and_the_fallback(auto):
    rows, features, kb, _inputs, _target, _info = auto
    _i, _m, _t, fixed = ocs.build_inputs(rows, features, OS.ops_defaults({"ops_cluster_search_whiten_epsilon": 0}),
                                         kb=kb)
    assert fixed["whitening"] == {"mode": "fixed", "whiten_epsilon": 0.0, "components": 49}
    _i, _m, _t, bare = ocs.build_inputs(rows, features, OS.ops_defaults({}))
    assert bare["whitening"]["mode"] == "auto" and bare["whitening"]["whiten_epsilon"] == ocs.WHITEN_FALLBACK[0]
    assert "no known biology" in bare["whitening"]["reason"]
