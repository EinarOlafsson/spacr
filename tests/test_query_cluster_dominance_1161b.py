"""Item 1161b: CORUM query clusters without a dominant component; guards for dominant clusters and raw wild draws."""
import warnings

import numpy as np
import pytest

from spacr import ops_clusters as oc


def chain_structure(n=240, share=0.84):
    """A synthetic CORUM: one chain of 8-member complexes (overlap 2) holding ``share``, the rest small."""
    genes = [f"g{i:04d}" for i in range(n)]
    big = int(round(share * n))
    complexes, start = {}, 0
    while start + 2 < big:
        complexes[f"chain{start:04d}"] = genes[start:min(start + 8, big)]
        start += 6
    at, k = big, 0
    while at < n:
        size = min((2, 3, 4, 5, 6)[k % 5], n - at)
        complexes[f"solo{at:04d}"] = genes[at:at + size]
        at, k = at + size, k + 1
    return genes, complexes


def null_d(genes, complexes, i, tau=0.5, sigma=1.0):
    rng = np.random.default_rng(11612000 + i)
    index = {g: j for j, g in enumerate(genes)}
    d = rng.normal(0, sigma, len(genes))
    for name in sorted(complexes):
        d[[index[g] for g in complexes[name]]] += rng.normal(0, tau)
    return d


def test_split_caps_the_largest_share_and_keeps_small_components():
    genes, cx = chain_structure()
    comp = oc.query_clusters(genes, cx, "component")
    split = oc.query_clusters(genes, cx, "split")
    assert oc.largest_cluster_share(comp) > 0.8
    assert oc.largest_cluster_share(split) <= oc.QUERY_CLUSTER_SHARE_CAP
    small = comp != np.argmax(np.bincount(comp))
    # small components are kept whole and not merged with each other
    for c in np.unique(comp[small]):
        assert len(np.unique(split[comp == c])) == 1
    assert len(np.unique(split[small])) == len(np.unique(comp[small]))
    assert split.tolist() == oc.query_clusters(genes, cx, "split").tolist()       # deterministic
    tighter = oc.query_clusters(genes, cx, "split", share_cap=0.05)
    assert oc.largest_cluster_share(tighter) <= 0.05


def test_split_equals_component_without_a_dominant_component():
    queries = ["a", "b", "c", "d", "e"]
    complexes = {"x": ["a", "b", "f"], "y": ["b", "c"], "z": ["d", "z1"]}
    assert oc.query_clusters(queries, complexes, "split", share_cap=0.9).tolist() == \
        oc.query_clusters(queries, complexes, "component").tolist()
    assert len(oc.query_clusters(queries, complexes, "community")) == 5


@pytest.mark.parametrize("seed", range(8))
def test_p_below_alpha_iff_ci_excludes_zero(seed):
    rng = np.random.default_rng(seed)
    clusters = np.repeat(np.arange(30), 5)
    d = rng.normal(0, 1, 30)[clusters] * 0.3 + rng.normal(0, 1, 150) + 0.12 * seed
    for scheme in ("wild", "pairs"):
        est, lo, hi, p, *_ = oc.per_query_cluster_test(d, clusters, 2000, seed, scheme)
        if abs(p - 0.05) > 0.005:
            assert (p < 0.05) == (lo > 0 or hi < 0)


def test_dominant_component_loses_power_and_the_guard_fires():
    genes, cx = chain_structure()
    comp = oc.query_clusters(genes, cx, "component")
    split = oc.query_clusters(genes, cx, "split")
    # a real effect: every query shifted, the small components carry a weaker version
    big = comp == np.argmax(np.bincount(comp))
    d = null_d(genes, cx, 0) + np.where(big, 1.0, 0.1)
    with pytest.raises(ValueError, match="DOMINANT_CLUSTER_SHARE"):
        oc.per_query_cluster_test(d, comp, 500, 0)
    with pytest.raises(ValueError, match="query_clusters"):
        oc.cluster_bootstrap_draws(d[None, :], comp, draws=10, scheme="wild")
    with pytest.warns(RuntimeWarning, match="largest cluster"):
        old = oc.per_query_cluster_test(d, comp, 2000, 0, on_dominant="warn")
    new = oc.per_query_cluster_test(d, split, 2000, 0)
    assert old[3] > 0.2            # the old clustering: no rejection of a clear effect
    assert new[3] < 0.01 and new[1] > 0
    # the pairs scheme has no guard and is unchanged
    oc.per_query_cluster_test(d, comp, 50, 0, "pairs")
    with pytest.raises(ValueError):
        oc.per_query_cluster_test(d, comp, 10, 0, on_dominant="nope")


def test_guard_quiet_at_or_below_threshold():
    clusters = np.r_[np.zeros(50, int), np.arange(1, 51)]
    assert oc.largest_cluster_share(clusters) == 0.5 == oc.DOMINANT_CLUSTER_SHARE
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        oc.per_query_cluster_test(np.random.default_rng(0).normal(size=100), clusters, 50, 0)


def test_split_calibrated_on_a_small_synthetic_null():
    genes, cx = chain_structure()
    split = oc.query_clusters(genes, cx, "split")
    ps = np.array([oc.per_query_cluster_test(null_d(genes, cx, i), split, 400, i)[3] for i in range(120)])
    assert np.mean(ps < 0.05) <= 0.10     # Clopper-Pearson upper end of 5 % at n = 120 is about 10.6 %


def test_raw_wild_draws_refused_by_two_level_p():
    clusters = np.repeat(np.arange(20), 3)
    d = np.random.default_rng(1).normal(0.2, 1, 60)
    raw = oc.cluster_bootstrap_draws(d[None, :], clusters, draws=100, seed=0, scheme="wild")
    assert isinstance(raw, oc.WildNullDraws)
    with pytest.raises(TypeError, match="per_query_cluster_test"):
        oc.two_level_p(raw)
    with pytest.raises(TypeError):
        oc.two_level_p(raw[:50])
    assert 0 < oc.two_level_p(np.asarray(raw)) <= 1          # explicit opt-out
    shifted = oc.per_query_cluster_bootstrap(d, clusters, 100, 0)
    assert type(shifted) is np.ndarray
    assert np.allclose(shifted, d.mean() - np.asarray(raw))


def test_pairs_and_two_level_draws_outputs_plain_and_unchanged():
    rng = np.random.default_rng(4)
    d = rng.normal(0.01, 0.05, (5, 30))
    out = oc.cluster_bootstrap_draws(d, None, draws=50, seed=1)
    assert type(out) is np.ndarray
    # the 1151b loop, bit for bit
    gen = np.random.default_rng(1)
    loop = []
    for _ in range(50):
        dU = d[gen.integers(0, 5, 5)].mean(0)
        w = np.bincount(gen.integers(0, 30, 30), minlength=30)
        loop.append((w * dU).sum() / max(w.sum(), 1e-12))
    assert np.allclose(out, loop, rtol=0, atol=1e-15)
    ref = {"n": 30, "cx_members": [np.array([i, (i + 1) % 30]) for i in range(30)], "pgenes": np.arange(30),
           "pi": np.arange(29), "pj": np.arange(1, 30)}
    two = oc.two_level_draws(d, "gm", ref, draws=40, seed=3, unit="gene")
    assert type(two) is np.ndarray
    oc.two_level_p(two)


def test_endpoint_tests_name_the_split_rule():
    assert "rule='split'" in oc.ENDPOINT_TESTS["g7_map"]
    assert "split" in oc.QUERY_CLUSTER_RULES and 0 < oc.QUERY_CLUSTER_SHARE_CAP < oc.DOMINANT_CLUSTER_SHARE
