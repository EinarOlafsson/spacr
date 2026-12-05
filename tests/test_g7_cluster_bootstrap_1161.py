"""Item 1161: calibrated plate-level test of a mean per-query difference (G7 mAP)."""
import numpy as np
import pytest

from spacr import ops_clusters as oc

N_CLUSTERS, SIZE = 40, 6
CLUSTERS = np.repeat(np.arange(N_CLUSTERS), SIZE)


def correlated_null(i):
    """Per-query differences with a shared cluster effect and no overall effect."""
    rng = np.random.default_rng(116100 + i)
    return rng.normal(0, 1.0, N_CLUSTERS)[CLUSTERS] + rng.normal(0, 0.3, len(CLUSTERS))


def mean_stat(d):
    return lambda w: float((w * d).sum() / w.sum())


def test_gene_bootstrap_liberal_wild_cluster_calibrated():
    nulls = [correlated_null(i) for i in range(120)]
    gene = [oc.gene_stat_test(mean_stat(d), len(d), 400, i)[2] for i, d in enumerate(nulls)]
    wild = [oc.per_query_cluster_test(d, CLUSTERS, 400, i)[3] for i, d in enumerate(nulls)]
    gene_rate, wild_rate = np.mean(np.array(gene) < 0.05), np.mean(np.array(wild) < 0.05)
    assert gene_rate > 0.3
    assert wild_rate <= 0.10  # 9 of 120 at these seeds; the gene bootstrap 44 of 120


def test_detects_a_real_shift():
    d = correlated_null(0) + 1.5
    est, lo, hi, p, _, _ = oc.per_query_cluster_test(d, CLUSTERS, 2000, 0)
    assert p < 0.01 and lo > 0 and lo < est < hi


@pytest.mark.parametrize("scheme", ["wild", "pairs"])
def test_ci_and_p_from_the_same_draws(scheme):
    for i in range(6):
        d = correlated_null(i) + 0.15 * i
        draws = oc.per_query_cluster_bootstrap(d, CLUSTERS, 1000, i, scheme)
        est, lo, hi, p, method, unit = oc.per_query_cluster_test(d, CLUSTERS, 1000, i, scheme)
        assert (lo, hi) == (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))
        assert p == oc.two_level_p(draws)
        assert est == pytest.approx(d.mean())
        assert method == oc.QUERY_CLUSTER_CI_METHODS[scheme] and unit == "query_cluster"
        if abs(p - 0.05) > 0.01:
            assert (p < 0.05) == (lo > 0 or hi < 0)


def test_deterministic_by_seed():
    d = correlated_null(3)
    a = oc.per_query_cluster_bootstrap(d, CLUSTERS, 300, 5)
    assert a.tolist() == oc.per_query_cluster_bootstrap(d, CLUSTERS, 300, 5).tolist()
    assert a.tolist() != oc.per_query_cluster_bootstrap(d, CLUSTERS, 300, 6).tolist()
    assert oc.per_query_cluster_test(d, CLUSTERS, 300, 5) == oc.per_query_cluster_test(d, CLUSTERS, 300, 5)


def test_wild_draws_are_the_estimate_minus_signflips():
    d = correlated_null(1)
    null = oc.cluster_bootstrap_draws(d[None, :], CLUSTERS, draws=200, seed=2, scheme="wild")
    assert np.allclose(oc.per_query_cluster_bootstrap(d, CLUSTERS, 200, 2), d.mean() - null)
    rng = np.random.default_rng(2)
    rng.integers(0, 1, 1)
    s = 2 * rng.integers(0, 2, N_CLUSTERS) - 1
    assert null[0] == pytest.approx((s[CLUSTERS] * d).mean())


def test_pairs_default_unchanged():
    rng = np.random.default_rng(4)
    d = rng.normal(0.01, 0.05, (5, 30))
    a = oc.cluster_bootstrap_draws(d, None, draws=50, seed=1)
    assert a.tolist() == oc.cluster_bootstrap_draws(d, None, draws=50, seed=1, scheme="pairs").tolist()
    assert a.tolist() == oc.cluster_bootstrap_draws(d, np.arange(30), draws=50, seed=1).tolist()
    x = correlated_null(2)
    assert oc.per_query_cluster_bootstrap(x, CLUSTERS, 50, 1, "pairs").tolist() == \
        oc.cluster_bootstrap_draws(x[None, :], CLUSTERS, draws=50, seed=1).tolist()


def test_non_finite_dropped():
    d = correlated_null(0)
    x = d.copy()
    x[[0, 7]] = np.nan
    keep = np.isfinite(x)
    est, *_ = oc.per_query_cluster_test(x, CLUSTERS, 100, 0)
    assert est == pytest.approx(d[keep].mean())
    assert oc.per_query_cluster_bootstrap(x, CLUSTERS, 100, 0).tolist() == \
        oc.per_query_cluster_bootstrap(d[keep], CLUSTERS[keep], 100, 0).tolist()


def test_query_clusters_rules():
    queries = ["a", "b", "c", "d", "e"]
    complexes = {"x": ["a", "b", "f"], "y": ["b", "c"], "z": ["d", "z1"]}
    assert oc.query_clusters(queries, complexes, "primary").tolist() == [0, 0, 1, 2, 3]
    assert oc.query_clusters(queries, complexes, "component").tolist() == [0, 0, 0, 1, 2]
    assert oc.query_clusters(queries, list(complexes.values()), "primary").tolist() == [0, 0, 1, 2, 3]


def test_bad_arguments():
    with pytest.raises(ValueError):
        oc.query_clusters(["a"], {"x": ["a"]}, "nope")
    with pytest.raises(ValueError):
        oc.per_query_cluster_bootstrap(np.zeros(3), [0, 1], 10, 0)
    with pytest.raises(ValueError):
        oc.cluster_bootstrap_draws(np.zeros((1, 3)), None, draws=10, scheme="nope")


def test_endpoint_tests_documented():
    assert oc.ENDPOINT_TESTS["cx"] == "complex_cluster_bootstrap"
    assert "per_query_cluster_test" in oc.ENDPOINT_TESTS["g7_map"]
