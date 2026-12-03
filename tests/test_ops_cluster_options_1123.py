"""Item 1123: OPS clustering + map options (methods, inputs, skip notes, grid table, positive control, figure).

Synthetic gene profiles with planted complexes (``tests.test_cluster_search.planted``: 12 planted clusters x 40 genes
plus 120 background genes); everything runs on 600 genes, single-threaded.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

from spacr import cluster_search as cs
from spacr import ops_cluster_search as ocs
from tests.test_cluster_search import planted
from tests.test_ops_cluster_search import _references, _settings, _tables

OPTIONAL = ("infomap", "graph_tool", "pacmap", "trimap", "pymde")


@pytest.fixture(scope="module")
def fx():
    return planted()


def _needs_the_base_method():
    """The search's default set is Leiden CPM; without igraph + leidenalg (the
    ``clustering`` extra, absent from the coverage shards) there is no base."""
    if not cs.available()["leiden_cpm"]:
        pytest.skip(cs.unavailable(["leiden_cpm"])["leiden_cpm"])


def _ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    m = np.asarray(a) >= 0
    return adjusted_rand_score(np.asarray(a)[m], np.asarray(b)[m])


PARAM = {"louvain": 2.0, "leiden": 4.0, "leiden_cpm": 0.2, "infomap": 1.0, "hdbscan": (20, 0),
         "brieflow_phate": 1.0, "sbm": 0}


# ------------------------------------------------------------------------------------------ every available method
@pytest.mark.parametrize("method", cs.METHODS)
def test_each_available_clustering_method_runs(fx, method):
    if not cs.available()[method]:
        assert "not installed" in cs.unavailable([method])[method]
        pytest.skip(cs.unavailable([method])[method])
    labels, conf, _coh = cs.consensus_partition(fx["X"], method, knn=15, param=PARAM[method], consensus_runs=2)
    assert len(labels) == len(fx["X"]) and labels.max() >= 1
    assert _ari(fx["truth"], labels) > 0.5, method


@pytest.mark.parametrize("name", cs.MAPS)
def test_each_available_map_runs(fx, name):
    if not cs.available()[name]:
        assert "not installed" in cs.unavailable([name])[name]
        pytest.skip(cs.unavailable([name])[name])
    Y = cs.embed_map(fx["X"], name, {"n_neighbors": 15, "knn": 10}, seed=0)
    assert Y.shape == (len(fx["X"]), 2) and np.isfinite(Y).all()
    p = np.where(fx["truth"] >= 0, fx["truth"], -1)
    assert cs.score_map(fx["X"], Y, p, fx["kb"], sample=300)["pair_auc_dev"] > 0.8, name


def test_unavailable_names_the_missing_package(monkeypatch):
    for mod in OPTIONAL:
        monkeypatch.setitem(sys.modules, mod, None)
    notes = cs.unavailable()
    assert notes["mde"].startswith("pymde") and notes["sbm"] == "graph-tool not installed"
    assert {"infomap", "pacmap", "trimap"} <= set(notes)
    expected = {"nonsense": "unknown method or map"}
    if not cs.available()["leiden"]:
        expected["leiden"] = cs.unavailable(["leiden"])["leiden"]
        assert "not installed" in expected["leiden"]
    assert cs.unavailable(["leiden", "nonsense"]) == expected


# ------------------------------------------------------------------------------------------ the grid table
GRID = {"inputs": ["whitened", "pca99", "not_built"],
        "methods": ["leiden", "leiden_cpm", "louvain", "infomap", "hdbscan", "brieflow_phate", "sbm", "nonsense"],
        "knn": [15], "resolutions": {"leiden": [4.0], "leiden_cpm": [0.2], "louvain": [2.0], "infomap": [1.0],
                                     "brieflow_phate": [1.0], "sbm": [0]},
        "consensus": 2, "leaders": 3, "extra_seeds": 0, "top_extra": 1, "hdbscan_input": "whitened",
        "brieflow_input": "whitened", "maps": ["umap", "pacmap", "trimap", "mde", "tsne"],
        "base": {"input": "whitened", "method": "leiden_cpm", "knn": 15, "param": 0.2}}


@pytest.fixture(scope="module")
def run(fx, tmp_path_factory):
    _needs_the_base_method()
    mp = pytest.MonkeyPatch()
    for mod in OPTIONAL:                                       # the skip path, whatever this env has installed
        mp.setitem(sys.modules, mod, None)
    d = tmp_path_factory.mktemp("options")
    rng = np.random.default_rng(1)
    pca = fx["X"] @ rng.normal(size=(30, 30))
    try:
        out = cs.run_search({"whitened": fx["X"], "pca99": pca}, fx["kb"], GRID, str(d), workers=1, seed=0,
                            log=lambda *a: None, names=fx["names"])
    finally:
        mp.undo()
    return out, str(d)


def test_grid_has_one_row_per_set_with_score_and_one_chosen(run):
    out, d = run
    G = pd.read_csv(os.path.join(d, "hyperparameter_grid.csv"))
    clus = G[G["kind"] == "clustering"]
    screen = clus[clus["stage"] == "screen"]
    assert not screen["set"].duplicated().any()
    scored = screen[screen["skipped_reason"].isna()]
    assert scored["combined_dev"].notna().all() and scored["pairs_dev"].notna().all()
    ran = set(scored["method"])
    assert {"leiden", "leiden_cpm", "louvain", "hdbscan", "brieflow_phate"} <= ran
    assert {"whitened", "pca99"} <= set(scored["input"])
    assert int(clus["chosen"].sum()) == 1 and int(G[G["kind"] == "map"]["chosen"].sum()) == 1
    chosen = clus[clus["chosen"]].iloc[0]
    assert chosen["set"] == out["chosen_set"] and bool(chosen["eligible"])
    assert json.load(open(os.path.join(d, "chosen.json")))["chosen"]["set"] == out["chosen_set"]


def test_missing_packages_and_unknown_names_are_skipped_rows(run):
    out, d = run
    G = pd.read_csv(os.path.join(d, "hyperparameter_grid.csv"))
    for method, kind in (("infomap", "clustering"), ("sbm", "clustering"), ("pacmap", "map"), ("trimap", "map"),
                         ("mde", "map")):
        rows = G[(G["method"] == method) & (G["kind"] == kind)]
        assert len(rows) >= 1, method
        assert rows["skipped_reason"].str.contains("not installed").all(), method
    assert G[G["method"] == "mde"]["skipped_reason"].str.startswith("pymde").all()
    assert G[G["method"] == "nonsense"]["skipped_reason"].str.contains("unknown clustering method").all()
    assert G[G["method"] == "tsne"]["skipped_reason"].str.contains("unknown map").all()
    assert G[G["input"] == "not_built"]["skipped_reason"].str.contains("not built").all()
    skipped = out["info"]["skipped"]
    assert {"infomap", "sbm", "pacmap", "trimap", "mde", "input not_built"} <= set(skipped)


def test_positive_control_ranks_planted_structure_above_shuffled_null(run, fx):
    out, _d = run
    G = out["grid"]
    chosen = G[(G["kind"] == "clustering") & G["chosen"]].iloc[0]
    ctrl = G[(G["kind"] == "control") & (G["control_of"] == out["chosen_set"])].iloc[0]
    assert chosen["pairs_dev"] > 0.3 and abs(ctrl["pairs_dev"]) < 0.05
    assert chosen["sets_dev"] > ctrl["sets_dev"] + 0.3
    # the same ranking straight from the score: planted labels against shuffled labels
    truth = np.where(fx["truth"] >= 0, fx["truth"], -1)
    real = cs.score_partition(truth, fx["kb"])
    shuffled = cs.score_partition(np.random.default_rng(0).permutation(truth), fx["kb"])
    for key in ("pairs_dev", "sets_dev", "pairs_heldout", "sets_heldout"):
        assert real[key] > shuffled[key] + 0.3, key
    assert abs(shuffled["pairs_dev"]) < 0.05


def test_no_map_package_leaves_the_clustering_standing(fx, tmp_path, monkeypatch):
    _needs_the_base_method()
    monkeypatch.setitem(sys.modules, "pymde", None)
    grid = {**GRID, "inputs": ["whitened"], "methods": ["leiden_cpm"], "maps": ["mde"]}
    out = cs.run_search({"whitened": fx["X"]}, fx["kb"], grid, str(tmp_path), workers=1, log=lambda *a: None,
                        names=fx["names"])
    assert out["chosen_map"] is None and out["coords"] is None and out["info"]["chosen_map"] is None
    assert out["info"]["notes"] and not os.path.exists(tmp_path / "map_chosen.csv")
    assert _ari(fx["truth"], out["partition"]) > 0.8
    fig = ocs.figure_hyperparameter_search(out["grid"], None, None, str(tmp_path / "fig.png"))
    assert len(fig.axes) == 5 and os.path.getsize(tmp_path / "fig.png") > 0


def test_figure_draws_to_a_file(run, tmp_path):
    out, _d = run
    path = tmp_path / "supp" / "cluster_search.png"
    path.parent.mkdir()
    fig = ocs.figure_hyperparameter_search(out["grid"], out["coords"], out["partition"], str(path))
    assert len(fig.axes) == 5
    assert os.path.getsize(path) > 10000 and os.path.getsize(path.with_suffix(".pdf")) > 0


# ------------------------------------------------------------------------------------------ the OPS phase
def test_ops_phase_searches_pca99_and_raw_inputs(fx, tmp_path, monkeypatch):
    _needs_the_base_method()
    monkeypatch.setitem(sys.modules, "pacmap", None)
    genes, guides = _tables(fx)
    folder = _references(tmp_path / "refs", fx)
    s = _settings(tmp_path, folder)
    s.update({"ops_cluster_search_inputs": ["whitened", "pca99", "raw"], "ops_cluster_search_maps": ["umap", "pacmap"]})
    out = ocs.cluster_search_phase(s, genes, guides, str(tmp_path / "dst"), report=lambda *a: None)
    grid = pd.read_csv(out["outputs"]["cluster_search_grid"])
    scored = grid[(grid["kind"] == "clustering") & (grid["stage"] == "screen") & grid["skipped_reason"].isna()]
    assert {"whitened", "pca99", "raw"} <= set(scored["input"])
    assert int(grid[grid["kind"] == "clustering"]["chosen"].sum()) == 1
    assert grid[grid["method"] == "pacmap"]["skipped_reason"].str.contains("not installed").all()
    info = out["info"]
    assert info["skipped"]["pacmap"] == "pacmap not installed" and info["chosen"]["set"]
    assert os.path.getsize(out["outputs"]["cluster_search_figure"]) > 0


def test_search_stays_off_by_default():
    from spacr import ops_settings as OS
    assert OS.OPS_DEFAULTS["ops_cluster_search_enabled"] is False
    assert OS.OPS_DEFAULTS["ops_cluster_search_apply"] is False


# ------------------------------------------------------------------------------------------ installed extras are scored
# spacr[cluster]: when the optional package imports, its rows are run and scored, not skipped (skips in envs without it)
@pytest.mark.parametrize("name,kind,modules", [("mde", "map", ("pymde", "torch")), ("pacmap", "map", ("pacmap",)),
                                               ("trimap", "map", ("trimap",)),
                                               ("infomap", "clustering", ("infomap",))])
def test_an_installed_optional_package_is_scored_not_skipped(fx, tmp_path, name, kind, modules):
    for mod in modules:
        pytest.importorskip(mod)
    grid = {**GRID, "inputs": ["whitened"], "methods": ["leiden_cpm"] + (["infomap"] if kind == "clustering" else []),
            "maps": ["umap"] + ([name] if kind == "map" else [])}
    out = cs.run_search({"whitened": fx["X"]}, fx["kb"], grid, str(tmp_path), workers=1, seed=0,
                        log=lambda *a: None, names=fx["names"])
    G = out["grid"]
    rows = G[(G["method"] == name) & (G["kind"] == kind)]
    assert len(rows) >= 1 and rows["skipped_reason"].isna().all(), rows["skipped_reason"].tolist()
    score = "pair_auc_dev" if kind == "map" else "combined_dev"
    assert rows[score].notna().all()
    assert name not in out["info"]["skipped"]
