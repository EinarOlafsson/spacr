"""Item 1123c: spacr.cluster_search scores exactly as ParaScape's cluster_search does (the scoring contract).

Every expected number here is recomputed in the test from the contract's formulas on a small fixed toy dataset
(ParaScape itself is not imported). Resume: a run killed after a stage resumes from the completed stages.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from spacr import cluster_search as cs


# ---------------------------------------------------------------------------------------------- toy data
def toy(seed: int = 3, k: int = 12, size: int = 15, dim: int = 12):
    """k planted clusters of `size` genes plus 30 background genes; pairs inside the first 4 clusters."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 6, (k, dim))
    X = np.vstack([centres[c] + rng.normal(0, 1, (size, dim)) for c in range(k)] + [rng.normal(0, 4, (30, dim))])
    truth = np.r_[np.repeat(np.arange(k), size), np.full(30, -1)]
    n = len(X)
    dev = (np.arange(n) % 2) == 0
    P = []
    for c in range(4):
        m = np.flatnonzero(truth == c)
        P += [(a, b) for i, a in enumerate(m) for b in m[i + 1:]]
    P = np.array(P)
    groups = [(np.flatnonzero(truth == c), c < k // 2) for c in range(k)]
    kb = cs.KnownBiology({"CORUM": (P[::2], dev[P[::2, 0]] & dev[P[::2, 1]]),
                          "STRING": (P[1::2], dev[P[1::2, 0]] & dev[P[1::2, 1]])},
                         {"CORUM": groups}, None, train=dev, evaluate=~dev)
    return {"X": X, "truth": truth, "dev": dev, "P": P, "kb": kb}


@pytest.fixture(scope="module")
def tx():
    return toy()


# ---------------------------------------------------------------------------------------------- constants
def test_contract_constants():
    assert cs.CONSENSUS == 5 and cs.MAX_LARGEST == 0.10 and cs.F1_KEEP == 0.97 and cs.MAP_AUC_TIE == 0.02
    assert cs.LEADERS == 6 and cs.EXTRA_SEEDS == 2
    assert cs.BASELINE == {"input": "whitened", "method": "leiden", "knn": 10, "param": 4.0}
    assert cs.BRIEFLOW == {"input": "whitened", "method": "brieflow_phate", "knn": 10, "param": 12.0}
    assert cs.E24_DEFAULT == {"input": "whitened", "method": "leiden_cpm", "knn": 15, "param": 0.005}
    assert cs.RES_GRID["leiden"] == (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)
    assert cs.RES_GRID["leiden_cpm"] == (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
    assert cs.RES_GRID["brieflow_phate"] == (1.0, 2.0, 5.0, 12.0, 20.0) and cs.PHATE_GRAPH_KNNS == (5, 10, 30)
    assert cs.canonical_method("nsbm") == "sbm" and cs.canonical_method("leiden_phate") == "brieflow_phate"
    assert set(cs.SECONDARY) == {"trustworthiness_10", "trustworthiness_30", "continuity_10", "continuity_30",
                                 "knn10_preserved", "intercluster_dist_spearman", "island_silhouette"}


# ---------------------------------------------------------------------------------------------- primary score
def test_primary_score_reproduces_the_formulas(tx):
    p = np.where(tx["truth"] >= 0, tx["truth"], -1).astype(int)
    p[p == 11] = 10                                                    # one merged cluster, so sizes differ
    kb = tx["kb"]
    got = cs.score_partition(p, kb)
    n = len(p)
    c = np.bincount(p[p >= 0]).astype(float)
    null = (c * (c - 1)).sum() / (n * (n - 1))
    assert got["null_same_cluster"] == pytest.approx(null, abs=1e-12)
    ex = {"dev": [], "heldout": []}
    for name in ("CORUM", "STRING"):
        P, dv = kb.pairs[name]
        same = (p[P[:, 0]] == p[P[:, 1]]) & (p[P[:, 0]] >= 0)
        for part, m in (("dev", dv), ("heldout", ~dv)):
            ex[part].append(same[m].mean() - null)
            assert got[f"pairs_{part} | {name}"] == pytest.approx(same[m].mean() - null, abs=1e-12)
    for part in ex:
        assert got[f"pairs_{part}"] == pytest.approx(np.mean(ex[part]), abs=1e-12)
    sets = {"dev": [], "heldout": []}
    for members, flag in kb.groups["CORUM"]:
        q = p[members]
        q = q[q >= 0]
        cc = np.bincount(q).astype(float)
        s = (cc * (cc - 1) / 2).sum() / (len(members) * (len(members) - 1) / 2)
        sets["dev" if flag else "heldout"].append(s - null)
    for part in sets:
        assert got[f"sets_{part}"] == pytest.approx(np.mean(sets[part]), abs=1e-12)
    sizes = np.bincount(p[p >= 0])
    assert got["largest_share"] == pytest.approx(sizes.max() / n)
    for col in ("f1_dev", "precision_dev", "recall_dev", "f1_heldout", "tiny_clusters"):
        assert col in got
    assert got["tiny_clusters"] == int((sizes[sizes > 0] < 5).sum())


def test_combine_guard_then_choose():
    base = {"set": "base", "method": "leiden", "pairs_dev": 0.4, "sets_dev": 0.2, "f1_dev": 0.3,
            "pairs_heldout": 0.38, "sets_heldout": 0.19, "f1_heldout": 0.29, "largest_share": 0.05}
    rows = [dict(base),
            {**base, "set": "giant", "pairs_dev": 0.95, "sets_dev": 0.9, "f1_dev": 0.4, "largest_share": 0.35},
            {**base, "set": "lossy", "pairs_dev": 0.9, "sets_dev": 0.5, "f1_dev": 0.97 * 0.3 - 1e-6,
             "largest_share": 0.04},
            {**base, "set": "edge", "pairs_dev": 0.5, "sets_dev": 0.25, "f1_dev": 0.97 * 0.3, "largest_share": 0.10},
            {**base, "set": "good", "pairs_dev": 0.48, "sets_dev": 0.24, "f1_dev": 0.31, "largest_share": 0.06}]
    df = cs.combine(pd.DataFrame(rows), base)
    for part in ("dev", "heldout"):
        want = np.mean([df[f"{m}_{part}"] / base[f"{m}_{part}"] for m in ("pairs", "sets", "f1")], axis=0)
        assert np.allclose(df[f"combined_{part}"], want)
    g = cs.guard(df, base, cs.MAX_LARGEST, cs.F1_KEEP)
    want = (df["largest_share"] <= 0.10) & (df["f1_dev"] >= 0.97 * base["f1_dev"])
    assert g["eligible"].tolist() == want.tolist()
    assert g.set_index("set").loc[["giant", "lossy"], "eligible"].tolist() == [False, False]
    # the unconstrained best is the giant one; the guard comes first, so the best eligible set wins
    assert df.sort_values("combined_dev").iloc[-1]["set"] == "giant"
    elig = g[g["eligible"]].sort_values("combined_dev", ascending=False)
    assert cs.select(g, "base", score="combined_dev", tol=0.0) == elig.iloc[0]["set"] == "edge"


# ---------------------------------------------------------------------------------------------- consensus
def test_consensus_is_five_seeds_on_one_graph(tx, monkeypatch):
    pytest.importorskip("leidenalg")
    built = []
    real = cs.knn_graph

    def counting(X, k):
        built.append(k)
        return real(X, k)
    monkeypatch.setattr(cs, "knn_graph", counting)
    got, _conf, _coh = cs.consensus_partition(tx["X"], "leiden", knn=10, param=4.0, seed=7)
    assert built == [10]
    A = real(tx["X"], 10)
    want, _c, _h = cs.consensus([cs.partition(A, "leiden", 4.0, 7 + 97 * b) for b in range(cs.CONSENSUS)])
    assert np.array_equal(got, want)


# ---------------------------------------------------------------------------------------------- maps
def _expected_pair_auc(Y, kb, seed=0):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    out = {"dev": [], "heldout": []}
    for name in kb.pair_sources:
        P, dv = kb.pairs[name]
        R = rng.integers(0, len(Y), size=(len(P) * 5, 2))
        R = R[R[:, 0] != R[:, 1]]
        dr = np.linalg.norm(Y[R[:, 0]] - Y[R[:, 1]], axis=1)
        dp = np.linalg.norm(Y[P[:, 0]] - Y[P[:, 1]], axis=1)
        for part, m in (("dev", dv), ("heldout", ~dv)):
            if m.sum() < 10:
                continue
            out[part].append(roc_auc_score([1] * int(m.sum()) + [0] * len(dr), -np.concatenate([dp[m], dr])))
    return {k: float(np.mean(v)) for k, v in out.items()}


def test_map_scores_reproduce_the_formulas(tx):
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr
    from sklearn.manifold import trustworthiness
    from sklearn.metrics import silhouette_score
    from sklearn.neighbors import NearestNeighbors
    X, kb = tx["X"], tx["kb"]
    p = np.where(tx["truth"] >= 0, tx["truth"], -1)
    rng = np.random.default_rng(11)
    Y = X[:, :2] * 0.3 + rng.normal(0, 0.5, (len(X), 2))              # a fixed, imperfect 2-D map
    got = cs.score_map(X, Y, p, kb, sample=5000, seed=0)
    want = _expected_pair_auc(Y, kb)
    assert got["pair_auc_dev"] == pytest.approx(want["dev"], abs=1e-12)
    assert got["pair_auc_heldout"] == pytest.approx(want["heldout"], abs=1e-12)
    assert got["pair_auc_dev"] > 0.5                                    # the negation: close partners score high
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    for k in (10, 30):
        assert got[f"trustworthiness_{k}"] == pytest.approx(trustworthiness(Xn, Y, n_neighbors=k), abs=1e-12)
        assert got[f"continuity_{k}"] == pytest.approx(trustworthiness(Y, Xn, n_neighbors=k), abs=1e-12)
    _, iX = NearestNeighbors(n_neighbors=11).fit(Xn).kneighbors(Xn)
    _, iY = NearestNeighbors(n_neighbors=16).fit(Y).kneighbors(Y)
    knn = np.mean([len(set(a[1:]) & set(b[1:11])) / 10 for a, b in zip(iX, iY)])
    assert got["knn10_preserved"] == pytest.approx(knn, abs=1e-12)
    sizes = np.bincount(p[p >= 0])
    big = np.flatnonzero(sizes >= 5)
    cX = np.array([Xn[p == c].mean(0) for c in big])
    cY = np.array([Y[p == c].mean(0) for c in big])
    assert got["intercluster_dist_spearman"] == pytest.approx(
        spearmanr(pdist(cX, "cosine"), pdist(cY)).correlation, abs=1e-12)
    isl = np.isin(p, np.flatnonzero(sizes >= 15))
    assert got["island_silhouette"] == pytest.approx(silhouette_score(Y[isl], p[isl]), abs=1e-12)
    stray = (p[iY[:, 1:]] == p[:, None]).mean(1) < 0.5
    assert got["stray_share"] == pytest.approx(stray[isl].mean(), abs=1e-12)


def test_map_rank_scores_formula():
    rng = np.random.default_rng(5)
    M = pd.DataFrame({"map": [f"m{i}" for i in range(6)], "method": list("aabbcc"),
                      **{c: rng.random(6) for c in (*cs.SECONDARY, "stray_share", "pair_auc_dev", "pair_auc_heldout")}})
    R = cs.map_rank_scores(M)
    sec = np.mean([M[c].rank(pct=True) for c in cs.SECONDARY] + [(-M["stray_share"]).rank(pct=True)], axis=0)
    assert np.allclose(R["secondary_score"], sec)
    assert np.allclose(R["map_score_dev"], (sec + M["pair_auc_dev"].rank(pct=True)) / 2)


def test_choose_map_worked_example_picks_mde():
    M = pd.DataFrame([
        {"map": "w__densmap__a", "method": "densmap", "map_score_dev": 0.862, "pair_auc_heldout": 0.822,
         "trustworthiness_30": 0.932},
        {"map": "w__densmap__b", "method": "densmap", "map_score_dev": 0.700, "pair_auc_heldout": 0.900,
         "trustworthiness_30": 0.990},                                  # not its method's best setting
        {"map": "w__mde__a", "method": "mde", "map_score_dev": 0.858, "pair_auc_heldout": 0.831,
         "trustworthiness_30": 0.956},
        {"map": "w__umap__a", "method": "umap", "map_score_dev": 0.500, "pair_auc_heldout": 0.700,
         "trustworthiness_30": 0.999}])                                 # far from the leader's AUROC
    assert cs.choose_map(M) == "w__mde__a"
    # outside the margin the leader stands
    far = M.copy()
    far.loc[far["map"] == "w__mde__a", "pair_auc_heldout"] = 0.822 + 0.03
    assert cs.choose_map(far) == "w__densmap__a"


# ---------------------------------------------------------------------------------------------- the search
GRID = {"inputs": ["whitened"], "methods": ["leiden", "leiden_cpm"], "knn": [10, 15],
        "resolutions": {"leiden": [1.0, 4.0], "leiden_cpm": [0.05, 0.2]}, "consensus": 3, "leaders": 2,
        "extra_seeds": 1, "maps": ["umap"], "default": {"input": "whitened", "method": "leiden_cpm", "knn": 15,
                                                         "param": 0.2}}


@pytest.fixture(scope="module")
def full(tx, tmp_path_factory):
    pytest.importorskip("leidenalg")
    pytest.importorskip("umap")
    d = tmp_path_factory.mktemp("full")
    return cs.run_search({"whitened": tx["X"]}, tx["kb"], GRID, str(d), workers=1, log=lambda *a: None)


def test_search_uses_parascape_baseline_and_seeds_every_leader(full):
    info, G = full["info"], full["grid"]
    assert info["base"]["set"] == "whitened__leiden__k10__r4"
    C = G[(G["kind"] == "clustering") & (G["stage"] == "consensus")]
    assert (C.groupby("set")["seed_base"].nunique() == 2).all()        # seed 0 + 1 extra seed for every leader
    assert "whitened__leiden_cpm__k15__r0.2" in set(C["set"])          # the default always runs
    row = G[(G["kind"] == "clustering") & G["chosen"]].iloc[0]
    assert row["eligible"]
    assert row["parascape_set"].startswith("a_whitened424__")
    for col in ("precision_dev", "recall_dev", "tiny_clusters", "largest_share", "f1_dev"):
        assert col in G
    maps = G[G["kind"] == "map"]
    assert int(maps["chosen"].sum()) == 1 and maps["map_score_dev"].notna().any()


def test_figure_comes_from_the_module(full, tmp_path):
    pytest.importorskip("matplotlib")
    from spacr.ops_cluster_search import figure_hyperparameter_search

    fig = figure_hyperparameter_search(full["grid"], full["coords"], full["partition"],
                                          str(tmp_path / "fig.png"))
    assert len(fig.axes) == 5 and os.path.exists(tmp_path / "fig.png") and os.path.exists(tmp_path / "fig.pdf")


def test_parascape_method_names_are_accepted(tx):
    pytest.importorskip("leidenalg")
    A = cs.knn_graph(tx["X"], 10)
    assert cs.unavailable(["nsbm"]).get("nsbm", "") in ("", "graph-tool not installed")
    cfg = cs._config({"methods": ["leiden", "leiden_phate", "nsbm"]}, {"whitened": tx["X"]})
    assert cfg["methods"] == ["leiden", "brieflow_phate", "sbm"] and cfg["unknown_methods"] == []
    assert len(cs.partition(A, "leiden", 4.0, 0)) == len(tx["X"])


class Killed(Exception):
    pass


def test_a_run_killed_after_a_stage_resumes_from_it(tx, full, tmp_path, monkeypatch):
    pytest.importorskip("leidenalg")
    pytest.importorskip("umap")
    d = str(tmp_path)

    def die(*a, **k):
        raise Killed("killed while drawing maps")
    monkeypatch.setattr(cs, "_t_map", die)
    with pytest.raises(Killed):
        cs.run_search({"whitened": tx["X"]}, tx["kb"], GRID, d, workers=1, log=lambda *a: None)
    for stage in ("screen", "consensus", "extra_seeds"):
        assert os.path.exists(os.path.join(d, stage + ".DONE")), stage
    assert not os.path.exists(os.path.join(d, "maps.DONE"))
    monkeypatch.undo()
    work = {}
    for name in ("_t_screen", "_t_consensus"):
        real = getattr(cs, name)

        def wrapped(dd, spec, _real=real, _name=name):
            done = _real(dd, spec)
            work.setdefault(_name, []).extend(done)
            return done
        monkeypatch.setattr(cs, name, wrapped)
    out = cs.run_search({"whitened": tx["X"]}, tx["kb"], GRID, d, workers=1, log=lambda *a: None)
    assert not any(work.values()), work                                # nothing from a completed stage re-ran
    assert os.path.exists(os.path.join(d, "search.DONE"))
    assert out["chosen_set"] == full["chosen_set"] and out["chosen_map"] == full["chosen_map"]
    assert np.array_equal(out["partition"], full["partition"])


# ---------------------------------------------------------------------------------------------- real optional maps
REAL = {"inputs": ["whitened"], "methods": ["leiden", "infomap"], "knn": [10],
        "resolutions": {"leiden": [4.0], "infomap": [1.0]}, "consensus": 2, "leaders": 2, "extra_seeds": 0,
        "maps": ["densmap", "mde", "pacmap", "trimap"], "default": None, "control": False}


def test_real_maps_and_infomap_are_scored_and_chosen_by_the_contract(tx, tmp_path):
    for pkg in ("leidenalg", "umap", "infomap", "pymde", "pacmap", "trimap"):
        pytest.importorskip(pkg)
    out = cs.run_search({"whitened": tx["X"]}, tx["kb"], REAL, str(tmp_path), workers=1, log=lambda *a: None)
    G = out["grid"]
    inf = G[(G["kind"] == "clustering") & (G["method"] == "infomap") & (G["stage"] == "screen")]
    assert len(inf) and inf["skipped_reason"].isna().all() and inf["f1_dev"].notna().all()
    maps = G[(G["kind"] == "map") & G["skipped_reason"].isna()]
    assert {"densmap", "mde", "pacmap", "trimap"} <= set(maps["method"])
    assert maps[["pair_auc_dev", "pair_auc_heldout", "trustworthiness_30", "map_score_dev"]].notna().all().all()
    assert (maps["pair_auc_dev"] > 0.5).all()                         # planted partners lie close on every map
    # the chosen map is exactly what choose_map returns on the grid's own map rows
    assert out["chosen_map"] == cs.choose_map(maps)
    # the worked example on these real maps: the best densMAP vs the best MDE setting decided by the contract
    two = maps[maps["method"].isin(["densmap", "mde"])]
    best = two.sort_values("map_score_dev").groupby("method").tail(1).sort_values("map_score_dev", ascending=False)
    lead, other = best.iloc[0], best.iloc[1]
    want = (other if abs(other["pair_auc_heldout"] - lead["pair_auc_heldout"]) <= cs.MAP_AUC_TIE
            and other["trustworthiness_30"] > lead["trustworthiness_30"] else lead)["map"]
    assert cs.choose_map(two) == want
