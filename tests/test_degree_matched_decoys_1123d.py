"""Item 1123d: degree-matched decoys for the pairwise gene-pair tests (ParaScape contract)."""
import numpy as np

from spacr import sp_stats
from spacr.sp_stats import degree_matched_decoys, heldout_pair_mask, degree_matched_pair_test


def reference(P, known, n_genes, rng, per_positive=5):
    degree = np.zeros(n_genes, int)
    for a, b in known: degree[a] += 1; degree[b] += 1
    bins = np.digitize(degree, [1, 2, 4, 8, 16, 32, 64])
    allg = np.arange(n_genes); by_bin = {k: allg[bins == k] for k in np.unique(bins)}
    out = []
    for a, b in np.asarray(P, int):
        pool = by_bin.get(bins[b], allg)
        for _ in range(per_positive):
            for _try in range(20):
                c = int(pool[rng.integers(len(pool))])
                if c != a and (min(a, c), max(a, c)) not in known: out.append((a, c)); break
    return np.array(out, int).reshape(-1, 2)


def toy():
    # genes 0 and 1 are hubs (degree 20 and 12); 2..39 leaves; 40..79 have degree 0
    known = set()
    for g in range(2, 22):
        known.add((0, g))
    for g in range(22, 34):
        known.add((1, g))
    known.add((34, 35))
    P = np.array(sorted(known))
    return P, known, 80


def test_matches_reference_for_fixed_rng():
    P, known, n = toy()
    a = degree_matched_decoys(P, known, n, np.random.default_rng(3))
    b = reference(P, known, n, np.random.default_rng(3))
    assert a.shape == b.shape and (a == b).all()
    assert DECOYS_OK(a, P)


def DECOYS_OK(a, P):
    return sp_stats.DECOYS == 5 and len(a) <= 5 * len(P)


def test_exclusions_and_bins():
    P, known, n = toy()
    D = degree_matched_decoys(P, known, n, np.random.default_rng(0))
    assert all(a != c and (min(a, c), max(a, c)) not in known for a, c in D)
    degree = np.zeros(n, int)
    for a, b in known:
        degree[a] += 1; degree[b] += 1
    bins = np.digitize(degree, [1, 2, 4, 8, 16, 32, 64])
    assert bins[40] == 0 and bins[0] == 5 and bins[1] == 4 and bins[2] == 1
    # each decoy keeps the first gene and its second gene sits in the bin of the replaced partner
    pos = [bins[b] for a, b in P for _ in range(5)]
    got = [bins[c] for a, c in D]
    assert sorted(set(got)) <= sorted(set(pos))
    assert (np.unique(D[:, 1][bins[D[:, 1]] == 5]) == [0]).all() or not (bins[D[:, 1]] == 5).any()


def test_degree_zero_bin_is_used():
    # gene 5 has degree 0, so its decoys come from the degree-0 genes 2..9 (never 0 or 1, the degree-1 genes)
    P = np.array([[0, 5]]); known = {(0, 1)}
    D = degree_matched_decoys(P, known, 10, np.random.default_rng(1))
    assert len(D) == 5 and (D[:, 0] == 0).all() and (D[:, 1] >= 2).all()


def test_gives_up_after_20_tries_and_drops():
    # complete graph on 4 genes: every candidate pair is known, so nothing can be drawn
    known = {(a, b) for a in range(4) for b in range(a + 1, 4)}
    P = np.array(sorted(known))
    D = degree_matched_decoys(P, known, 4, np.random.default_rng(0))
    assert len(D) == 0 and D.shape == (0, 2)
    # partly impossible: fewer than 5 per positive
    P, known, n = toy()
    # 2 genes only, both in the one known pair: the only candidate for either is known or a self pair
    D = degree_matched_decoys(np.array([[0, 1]] * 3), {(0, 1)}, 2, np.random.default_rng(0))
    assert len(D) == 0 < 5 * 3


def test_gene_split_touches_no_development_gene():
    P = np.array([[0, 1], [2, 3], [4, 5]])
    dev = np.zeros(6, bool); dev[[1, 4]] = True
    assert heldout_pair_mask(P, dev).tolist() == [False, True, False]


def test_pair_test_reports_floor_and_heldout():
    P, known, n = toy()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 6))
    X[40:] += 0  # noise
    sims = X @ X.T
    pos = np.zeros((n, n), bool)
    for a, b in known:
        pos[a, b] = pos[b, a] = True
    controls = np.zeros(n, bool)
    dev = np.arange(n) % 2 == 0
    r = degree_matched_pair_test(sims, pos, controls=controls, dev_genes=dev, seed=1)
    assert r["chance_auroc"] == 0.5 and abs(r["precision_floor"] - 1 / 6) < 1e-12
    assert r["pairs"] == len(known) and r["decoys"] <= 5 * r["pairs"]
    assert r["heldout_pairs"] < r["pairs"]
    # pairs that share a profile score high
    X2 = X.copy()
    for a, b in known:
        X2[b] = X2[a] * 5
    r2 = degree_matched_pair_test(X2 @ X2.T, pos, controls=controls, seed=1)
    assert r2["AUROC"] > 0.5
