"""Item 1123: the shared cluster-search module (spacr/cluster_search.py), functional tests on a planted fixture."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from spacr import cluster_search as cs

E24 = "/media/carruthers/mnt2/parascape/infer_bench/E24_2026_12_01/run"
SOURCE = os.path.join(os.path.dirname(os.path.abspath(cs.__file__)), "cluster_search.py")


def _parity(name: str) -> bool:
    """Seed-free split of a gene symbol: True = A (train / development)."""
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 2 == 0


def planted(seed: int = 0, decoy: float = 0.1):
    """600 targeting genes = 12 planted clusters x 40 in 30-D + 120 background genes; 60 NT rows."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 6, (12, 30))
    parts = [centres[c] + rng.normal(0, 1, (40, 30)) for c in range(12)]
    bg = rng.normal(0, 4, (120, 30))
    X = np.vstack(parts + [bg])
    truth = np.r_[np.repeat(np.arange(12), 40), np.full(120, -1)]
    nt = rng.normal(0, 4, (60, 30))
    names = np.array([f"g{i}" for i in range(len(X))])
    dev = np.array([_parity(x) for x in names])
    groups = [(np.flatnonzero(truth == c), c < 6) for c in range(12)]
    P = []
    for c in range(8):
        m = np.flatnonzero(truth == c)
        P += [(a, b) for i, a in enumerate(m) for b in m[i + 1:]]
    P = np.array(P)
    k = int(len(P) * decoy)
    pool = np.flatnonzero((truth >= 0) & (truth < 8))
    D = np.array([rng.choice(pool, 2, replace=False) for _ in range(k)])
    D = D[truth[D[:, 0]] != truth[D[:, 1]]]
    P = np.vstack([P, D])
    kb = cs.KnownBiology({"planted": (P, dev[P[:, 0]] & dev[P[:, 1]])}, {"planted": groups}, None,
                         train=dev, evaluate=~dev)
    return {"X": X, "nt": nt, "truth": truth, "names": names, "kb": kb, "dev": dev, "pairs": P}


@pytest.fixture(scope="module")
def fx():
    return planted()


SMALL = {"inputs": ["whitened"], "methods": ["leiden", "leiden_cpm", "louvain"], "knn": [10, 15, 30],
         "resolutions": {"leiden": [4.0], "leiden_cpm": [0.2], "louvain": [2.0]}, "consensus": 3, "leaders": 2,
         "extra_seeds": 1, "top_extra": 1, "maps": ["umap"],
         "base": {"input": "whitened", "method": "leiden_cpm", "knn": 15, "param": 0.2}}


def _needs(method: str = "leiden_cpm") -> None:
    """Skip when ``method`` cannot run: leiden and leiden_cpm (the search's
    base set) need igraph + leidenalg, the ``clustering`` extra, which the
    coverage shards do not install (same rule as tests/test_ops_cluster_options_1123.py)."""
    if not cs.available()[method]:
        pytest.skip(cs.unavailable([method])[method])


@pytest.fixture(scope="module")
def run(fx, tmp_path_factory):
    _needs()
    d = tmp_path_factory.mktemp("search")
    out = cs.run_search({"whitened": fx["X"]}, fx["kb"], SMALL, str(d), workers=1, budget_minutes=60, seed=0,
                        log=lambda *a: None, names=fx["names"])
    return out, str(d)


# ---------------------------------------------------------------------------------------------- 1-6
def test_knn_graph_is_binary_symmetric_and_sparse(fx):
    k, n = 10, len(fx["X"])
    A = cs.knn_graph(fx["X"], k)
    assert A.format == "csr"
    assert (A != A.T).nnz == 0
    assert set(np.unique(A.data)) == {1.0}
    assert A.nnz <= 2 * k * n
    assert A.diagonal().sum() == 0


def _cluster_all_rule(runs):
    """Verbatim copy of the consensus rule of ParaScape cluster_all.consensus_partition."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    n = len(runs[0])
    C = np.zeros((n, n), np.float32)
    for lab in runs:
        C += lab[:, None] == lab[None, :]
    C /= len(runs)
    kk = max(int(np.median([len(np.unique(lab)) for lab in runs])), 2)
    D = 1.0 - C
    np.fill_diagonal(D, 0.0)
    part = fcluster(linkage(squareform(D, checks=False), method="average"), t=kk, criterion="maxclust") - 1
    order = np.argsort(-np.bincount(part), kind="stable")
    new = np.empty_like(order)
    new[order] = np.arange(len(order))
    return new[part]


def test_consensus_follows_the_cluster_all_rule(fx):
    _needs("leiden")
    A = cs.knn_graph(fx["X"], 10)
    runs = [cs.partition(A, "leiden", 1.0, 97 * b) for b in range(5)]
    labels, conf, coh = cs.consensus(runs)
    assert np.array_equal(labels, _cluster_all_rule(runs))
    assert np.bincount(labels).argmax() == 0
    assert np.all(np.diff(np.bincount(labels)) <= 0)
    assert set(coh) == set(np.unique(labels))
    one, _c, _h = cs.consensus(runs[:1])
    assert np.bincount(one).argmax() == 0


def _ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    m = a >= 0
    return adjusted_rand_score(a[m], b[m])


@pytest.mark.parametrize("method,param", [("leiden", 1.0), ("leiden_cpm", 0.2), ("louvain", 1.0),
                                          ("hdbscan", 20), ("infomap", 1.0), ("sbm", 1)])
def test_each_method_recovers_planted_clusters(fx, method, param):
    if not cs.available()[method]:
        pytest.skip(f"{method} is not installed")
    A = None if method == "hdbscan" else cs.knn_graph(fx["X"], 10)
    p = cs.partition(A, method, param, 0, X=fx["X"])
    assert _ari(fx["truth"], p) > 0.8


def test_random_pair_rate_formula():
    assert cs._null(np.array([0, 0, 0, 1, 1, 2])) == pytest.approx(8 / 30)
    assert cs._null(np.array([0, 0, 0, 1, 1, -1])) == pytest.approx(8 / 30)


def test_pair_excess_planted_vs_random(fx):
    good = cs.score_partition(np.where(fx["truth"] >= 0, fx["truth"], -1), fx["kb"])
    assert good["pairs_dev"] > 0.5
    rnd = np.random.default_rng(1).integers(0, 12, len(fx["truth"]))
    r = cs.score_partition(rnd, fx["kb"])
    assert abs(r["pairs_dev"]) < 0.03


def _recovery_f1_reference(c_full, y, train, val):
    """Test copy of e11_optimize.recovery_f1 (ParaScape), kind 'multi'."""
    from scipy.stats import hypergeom
    tr = train & pd.notna(y) & (c_full >= 0)
    counts = pd.Series(y[tr]).value_counts()
    classes = list(counts.index)
    N = int(tr.sum())
    keys, ps = [], []
    for k in np.unique(c_full[tr]):
        m = tr & (c_full == k)
        nn = int(m.sum())
        for cls in classes:
            x = int((y[m] == cls).sum())
            if x:
                keys.append((k, cls))
                ps.append(hypergeom.sf(x - 1, N, int(counts[cls]), nn))
    ps = np.array(ps)
    order = np.argsort(ps)
    q = np.empty(len(ps))
    q[order] = np.minimum(np.minimum.accumulate((ps[order] * len(ps) / (np.arange(len(ps)) + 1))[::-1])[::-1], 1)
    enr = {}
    for (k, cls), qq in zip(keys, q):
        if qq < 0.05:
            enr.setdefault(cls, set()).add(k)
    va = val & pd.notna(y)
    per = {}
    for cls in classes:
        truth = va & (y == cls)
        pred = va & np.isin(c_full, list(enr.get(cls, set())))
        tp = int((truth & pred).sum())
        p = tp / pred.sum() if pred.sum() else 0.0
        r = tp / truth.sum() if truth.sum() else np.nan
        per[cls] = 2 * p * r / (p + r) if (p + r) and np.isfinite(r) else 0.0
    vals = [v for v in per.values() if np.isfinite(v)]
    return float(np.mean(vals))


def test_membership_f1_equals_single_label_reference(fx):
    _needs("leiden")
    A = cs.knn_graph(fx["X"], 10)
    p = cs.partition(A, "leiden", 0.5, 0)               # coarse enough to leave some groups poorly recovered
    y = np.array([None if t < 0 else int(t) for t in fx["truth"]], object)
    items = [(np.flatnonzero(fx["truth"] == c), None) for c in range(12)]
    train, ev = fx["dev"], ~fx["dev"]
    mine = cs._f1_source(p, items, train, ev, 1, 1)
    ref = _recovery_f1_reference(p, y, train, ev)
    assert mine == pytest.approx(ref, abs=1e-12)
    assert 0 < mine < 1.0 or mine == pytest.approx(1.0)


# ---------------------------------------------------------------------------------------------- 7-10
def _frame(rows):
    df = pd.DataFrame(rows)
    df["method"] = df.get("method", "leiden")
    return df


def _base_row():
    return {"set": "base", "method": "leiden_cpm", "pairs_dev": 0.4, "sets_dev": 0.2, "f1_dev": 0.3,
            "pairs_heldout": 0.4, "sets_heldout": 0.2, "f1_heldout": 0.3, "largest_share": 0.02}


def test_guard_rejects_giant_cluster():
    base = _base_row()
    rows = [dict(base),
            {**base, "set": "giant", "pairs_dev": 0.9, "sets_dev": 0.9, "f1_dev": 0.31, "largest_share": 0.4},
            {**base, "set": "fine", "pairs_dev": 0.5, "sets_dev": 0.25, "f1_dev": 0.31, "largest_share": 0.05}]
    df = cs.combine(_frame(rows), base)
    assert df.loc[df["set"] == "giant", "combined_dev"].iloc[0] > df.loc[df["set"] == "fine", "combined_dev"].iloc[0]
    g = cs.guard(df, base, 0.10, 0.97)
    assert not g.loc[g["set"] == "giant", "eligible"].iloc[0]
    assert "largest" in g.loc[g["set"] == "giant", "guard_reason"].iloc[0]
    assert cs.select(g, "base") == "fine"


def test_guard_rejects_f1_loss():
    base = _base_row()
    rows = [dict(base), {**base, "set": "lossy", "pairs_dev": 0.9, "f1_dev": 0.9 * base["f1_dev"]}]
    g = cs.guard(cs.combine(_frame(rows), base), base, 0.10, 0.97)
    r = g[g["set"] == "lossy"].iloc[0]
    assert not r["eligible"] and "f1_dev" in r["guard_reason"]
    assert cs.select(g, "base") == "base"


def test_selection_falls_back_to_default_when_none_eligible():
    base = _base_row()
    rows = [{**base, "set": "a", "largest_share": 0.5}, {**base, "set": "b", "largest_share": 0.6}]
    g = cs.guard(cs.combine(_frame(rows), base), base, 0.10, 0.97)
    assert not g["eligible"].any()
    assert cs.select(g, "base") == "base"


def test_ties_go_to_the_smaller_cluster_then_the_earlier_method():
    base = _base_row()
    rows = [{**base, "set": "x", "method": "louvain", "pairs_dev": 0.5, "largest_share": 0.08},
            {**base, "set": "y", "method": "leiden", "pairs_dev": 0.5, "largest_share": 0.05},
            {**base, "set": "z", "method": "louvain", "pairs_dev": 0.5, "largest_share": 0.05}]
    g = cs.guard(cs.combine(_frame(rows), base), base, 0.10, 0.97)
    assert cs.select(g, "base") == "z"                 # louvain precedes leiden in METHODS


def test_heldout_never_changes_the_choice(run):
    out, _d = run
    G = out["grid"]
    C = G[(G["stage"] == "consensus") & (G["seed_base"] == 0) & (G["kind"] == "clustering")].copy()
    before = cs.select(C, out["info"]["base"]["set"], score="combined_dev_mean")
    rng = np.random.default_rng(0)
    for c in [c for c in C.columns if "heldout" in c]:
        C[c] = rng.permutation(C[c].to_numpy())
    assert cs.select(C, out["info"]["base"]["set"], score="combined_dev_mean") == before


# ---------------------------------------------------------------------------------------------- 11-18
def test_shuffled_control_scores_near_zero(run):
    G = run[0]["grid"]
    ctrl = G[G["kind"] == "control"]
    assert len(ctrl) >= 1
    assert (ctrl["pairs_dev"].abs() < 0.05).all()


def test_map_pair_auc_planted_and_shuffled(fx):
    p = np.where(fx["truth"] >= 0, fx["truth"], -1)
    Y = cs.embed_map(fx["X"], "umap", {"n_neighbors": 15, "min_dist": 0.1}, 0)
    good = cs.score_map(fx["X"], Y, p, fx["kb"], sample=300)
    assert good["pair_auc_dev"] > 0.9
    rng = np.random.default_rng(0)
    Xs = fx["X"].copy()
    for j in range(Xs.shape[1]):
        Xs[:, j] = Xs[rng.permutation(len(Xs)), j]
    Ys = cs.embed_map(Xs, "umap", {"n_neighbors": 15, "min_dist": 0.1}, 0)
    assert 0.4 < cs.score_map(Xs, Ys, p, fx["kb"], sample=300)["pair_auc_dev"] < 0.6


def test_grid_csv_has_one_chosen_row_per_kind_and_every_score_column(run):
    out, d = run
    G = pd.read_csv(os.path.join(d, "hyperparameter_grid.csv"))
    assert int(G[G["kind"] == "clustering"]["chosen"].sum()) == 1
    assert int(G[G["kind"] == "map"]["chosen"].sum()) == 1
    for col in ("combined_dev", "combined_heldout", "pairs_dev", "pairs_heldout", "sets_dev", "sets_heldout",
                "f1_dev", "f1_heldout", "pairs_dev | planted", "sets_heldout | planted", "f1_dev | planted",
                "null_same_cluster", "clusters", "assigned_share", "largest_share", "size_median",
                "clusters_15_150", "eligible", "guard_reason", "is_current_default", "is_brieflow_recipe",
                "pair_auc_dev", "pair_auc_heldout", "trustworthiness_10", "seconds", "skipped_reason", "stage",
                "seed_base", "knn", "param", "input", "method"):
        assert col in G.columns, col
    info = json.load(open(os.path.join(d, "chosen.json")))
    assert info["chosen"]["set"] == out["chosen_set"]
    assert {"chosen_map", "base", "guard", "budget", "sample", "versions", "available"} <= set(info)
    part = pd.read_csv(os.path.join(d, "partition_chosen.csv"))
    assert list(part.columns) == ["gene", "cluster", "confidence"] and len(part) == 600
    assert list(pd.read_csv(os.path.join(d, "map_chosen.csv")).columns) == ["gene", "x", "y", "cluster"]


def test_the_search_finds_the_planted_structure(run, fx):
    out, _d = run
    assert _ari(fx["truth"], out["partition"]) > 0.8
    G = out["grid"]
    row = G[(G["kind"] == "clustering") & G["chosen"]].iloc[0]
    assert row["eligible"] and row["largest_share"] <= 0.10


def test_resume_reads_files_and_recomputes_nothing(run, fx, monkeypatch):
    out, d = run

    def boom(*a, **k):
        raise AssertionError("recomputed")
    monkeypatch.setattr(cs, "partition", boom)
    monkeypatch.setattr(cs, "embed_map", boom)
    monkeypatch.setattr(cs, "score_partition", boom)
    again = cs.run_search({"whitened": fx["X"]}, fx["kb"], SMALL, d, workers=1, log=lambda *a: None,
                          names=fx["names"])
    assert again["chosen_set"] == out["chosen_set"] and again["chosen_map"] == out["chosen_map"]
    assert np.array_equal(again["partition"], out["partition"])


def test_budget_drops_are_recorded(fx, tmp_path):
    _needs()
    out = cs.run_search({"whitened": fx["X"]}, fx["kb"], SMALL, str(tmp_path), workers=1, budget_minutes=1e-9,
                        log=lambda *a: None, names=fx["names"])
    G = out["grid"]
    dropped = G[G["skipped_reason"] == "budget"]
    assert len(dropped) >= 1
    assert {"louvain"} <= set(dropped["method"].dropna())
    assert out["info"]["budget"]["drops"]
    assert (G[(G["kind"] == "clustering")]["chosen"]).sum() == 1


def test_missing_optional_map_is_a_skipped_row(fx, tmp_path, monkeypatch):
    _needs()
    monkeypatch.setitem(sys.modules, "pacmap", None)
    grid = {**SMALL, "maps": ["umap", "pacmap"], "knn": [15], "methods": ["leiden_cpm"]}
    out = cs.run_search({"whitened": fx["X"]}, fx["kb"], grid, str(tmp_path), workers=1, log=lambda *a: None,
                        names=fx["names"])
    G = out["grid"]
    pm = G[(G["kind"] == "map") & (G["method"] == "pacmap")]
    assert len(pm) >= 1 and pm["skipped_reason"].str.contains("not installed").all()
    assert out["chosen_map"].split("__")[1] == "umap"


def test_sample_plan_keeps_known_genes(fx):
    kb = fx["kb"]
    idx = cs.sample_plan(kb, 600, 450, seed=0)
    assert len(idx) == 450 and len(np.unique(idx)) == 450
    in_dev_pair = np.zeros(600, bool)
    for P, dev in kb.pairs.values():
        in_dev_pair[P[dev].ravel()] = True
    assert in_dev_pair.sum() > 0 and set(np.flatnonzero(in_dev_pair)) <= set(idx.tolist())
    assert np.array_equal(idx, cs.sample_plan(kb, 600, 450, seed=0))
    assert np.array_equal(cs.sample_plan(kb, 600, 900), np.arange(600))
    sub = kb.subset(idx)
    assert sub.n == 450 and sub.pairs["planted"][0].max() < 450


def test_a_sampled_search_reruns_the_chosen_set_on_all_genes(fx, tmp_path):
    _needs()
    grid = {**SMALL, "knn": [15], "methods": ["leiden_cpm"], "maps": ["umap"], "control": False}
    out = cs.run_search({"whitened": fx["X"]}, fx["kb"], grid, str(tmp_path), workers=1, max_genes=450,
                        log=lambda *a: None, names=fx["names"])
    assert out["info"]["sample"] == {"genes": 600, "searched_on": 450, "sampled": True}
    assert len(out["partition"]) == 600 and out["coords"].shape == (600, 2)
    G = out["grid"]
    assert G[(G["kind"] == "clustering") & G["chosen"]].iloc[0]["stage"] == "final"


def test_figure_has_five_panels_and_writes_png(run, tmp_path):
    from spacr.ops_cluster_search import figure_hyperparameter_search

    out, _d = run
    fig = figure_hyperparameter_search(out["grid"], out["coords"], out["partition"], str(tmp_path / "f.png"))
    assert len(fig.axes) == 5
    assert (tmp_path / "f.png").stat().st_size > 1000 and (tmp_path / "f.pdf").exists()


def test_figure_panels_are_plain_tables_and_draw_nothing(run):
    """The standalone module selects the figure's rows; spaCR draws them (item 1123, figure rules)."""
    out, _d = run
    panels = cs.figure_panels(out["grid"])
    assert {"A", "A_chosen", "B", "C", "D", "methods", "max_largest"} <= panels.keys()
    assert all(isinstance(panels[k], pd.DataFrame) for k in ("A", "A_chosen", "B", "C", "D"))
    assert len(panels["A_chosen"]) == 1 and set(panels["B"]["pick"]) >= {"chosen"}
    assert set(panels["B"]["metric"]) == {"pairs", "sets", "F1"}
    assert not hasattr(cs, "figure_hyperparameter_search")


# ---------------------------------------------------------------------------------------------- 19-21
def test_core_import_pulls_no_optional_packages():
    code = ("import sys, importlib.util\n"
            f"spec = importlib.util.spec_from_file_location('cluster_search', {SOURCE!r})\n"
            "m = importlib.util.module_from_spec(spec); sys.modules['cluster_search'] = m; spec.loader.exec_module(m)\n"
            "m.available()\n"
            "bad = [x for x in ('torch', 'pymde', 'phate', 'leidenalg', 'igraph', 'umap', 'pacmap', 'trimap', 'infomap',"
            " 'graph_tool', 'matplotlib', 'networkx', 'joblib', 'threadpoolctl', 'spacr') if x in sys.modules]\n"
            "print('BAD', bad)\n")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr
    assert "BAD []" in res.stdout, res.stdout


def test_cluster_search_is_standalone():
    tree = ast.parse(open(SOURCE).read())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import"
            assert (node.module or "").split(".")[0] not in ("spacr", "parascape"), node.module
        elif isinstance(node, ast.Import):
            for a in node.names:
                assert a.name.split(".")[0] not in ("spacr", "parascape"), a.name
    top = {n.names[0].name.split(".")[0] for n in tree.body if isinstance(n, ast.Import)} | \
          {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom)}
    assert top <= {"__future__", "importlib", "json", "math", "os", "pickle", "time", "numpy", "pandas", "scipy"}


@pytest.mark.skipif(not os.path.isdir(E24), reason="E24 run files not present")
def test_e24_parity():
    M = pickle.load(open(os.path.join(E24, "meta.pkl"), "rb"))
    res = json.load(open(os.path.join(E24, "results.json")))
    pair_sets = ("crosslink (XL-MS, measured)", "STRING, measured in Toxoplasma", "CORUM, copied by orthology")
    kb = cs.KnownBiology.from_labels(M["labels"], M["pairs"], M["dev"], M["fin"], M["folds"], rows=M["rows"],
                                     pair_sources=pair_sets)
    win = res["winner"]
    p = np.load(os.path.join(E24, "parts", win + ".npy"))
    ref = json.load(open(os.path.join(E24, "scores", win + ".json")))
    got = cs.score_partition(p, kb)
    for col in ("pairs_dev", "sets_dev", "pairs_heldout", "sets_heldout", "null_same_cluster", "largest_share"):
        assert got[col] == pytest.approx(ref[col], abs=1e-9), col
    # combine + guard on the E24 grid pick the same winner
    G = pd.read_csv(os.path.join(E24, "hyperparameter_grid.csv"))
    G = G[(G["kind"] == "clustering") & (G["seed"] == 0)].copy()
    base = G[G["is_current_default"].astype(bool)].iloc[0]
    G = cs.guard(G, base, cs.MAX_LARGEST, cs.F1_KEEP)
    assert cs.select(G, str(base["set"])) == win
    assert win.startswith("a_whitened424__leiden_cpm__k15__r0.005")
