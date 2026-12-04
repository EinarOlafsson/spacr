"""Item 1155: gene-bootstrap draws of an arbitrary per-gene statistic."""
import numpy as np
import pytest

from spacr import ops_clusters as oc

REFERENCE = [-0.005150907384742569, -0.004080149764510104, 0.006329068605593191, 0.00824068286094146,
             0.0025322250601726225, -0.0061637927629638175, 0.009316937223903619, -0.00028808935124973963,
             -0.00010502200718971026, 0.0008100315063281386]
G = np.random.default_rng(7).normal(0.01, 0.05, 60)


def stat(w):
    return float((w * G).sum() / w.sum())


def test_reference_draws_bit_identical():
    d = oc.gene_bootstrap_draws(stat, 60, 10, 0)
    assert d.tolist() == REFERENCE


def test_stat_kind_routes():
    d = oc.two_level_draws(None, "stat", {"n": 60}, draws=10, seed=0, stat_fn=stat)
    assert d.tolist() == REFERENCE


def test_gene_stat_test_matches_reference_function():
    d = np.array(REFERENCE)
    lo, hi, p = oc.gene_stat_test(stat, 60, 10, 0)
    assert (lo, hi, p) == (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(oc.two_level_p(d)))


def test_prefix_independent_of_B():
    assert oc.gene_bootstrap_draws(stat, 60, 4, 0).tolist() == REFERENCE[:4]


def test_existing_kinds_unchanged():
    rng = np.random.default_rng(3)
    n = 12
    ref = {"n": n, "pi": np.array([0, 1, 2, 3]), "pj": np.array([4, 5, 6, 7]), "pgenes": np.arange(6),
           "cx_members": [[0, 1, 2], [3, 4], [5, 6, 7, 8]]}
    for kind, units in (("pr", 4), ("gm", 6), ("cx", 3)):
        diff = rng.normal(size=(3, units))
        a = oc.two_level_draws(diff, kind, ref, draws=20, seed=5, unit="gene")
        # independent recomputation of the gene unit
        r = np.random.default_rng(5)
        genes, picks = [], []
        for _ in range(20):
            genes.append(r.integers(0, n, n))
            picks.append(r.integers(0, 3, 3))
        exp = []
        for g_, p_ in zip(genes, picks):
            w = np.bincount(g_, minlength=n).astype(float)
            if kind == "pr":
                wt = w[ref["pi"]] * w[ref["pj"]]
            elif kind == "gm":
                wt = w[ref["pgenes"]]
            else:
                wt = np.array([w[m].mean() for m in ref["cx_members"]])
            c = np.bincount(p_, minlength=3).astype(float)
            exp.append((c * (wt @ diff.T)).sum() / 3 / max(wt.sum(), 1e-12))
        assert np.allclose(a, exp, rtol=0, atol=1e-15)


@pytest.mark.parametrize("args", [(stat, 60, 0), (stat, 0, 5), (None, 60, 5), (3, 60, 5)])
def test_validation(args):
    with pytest.raises(ValueError):
        oc.gene_bootstrap_draws(args[0], args[1], args[2], 0)
