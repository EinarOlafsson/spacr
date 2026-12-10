"""Item 1191: ``spacr.cluster_search`` on the edges its search tests leave out.

Small synthetic gene matrices; no network and no mock of the clustering itself.
"""
from __future__ import annotations

import sys

import numpy as np
import pytest

from spacr import cluster_search as cs


def _blobs(n=40, dim=6, seed=0):
    """Two well separated groups of ``n`` genes in ``dim`` dimensions."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n // 2, dim)) + 5.0
    b = rng.normal(size=(n // 2, dim)) - 5.0
    return np.vstack([a, b])


def test_a_module_that_cannot_be_looked_up_is_reported_as_missing():
    assert cs._have("numpy") is True
    assert cs._have("no_such_parent.child") is False
    assert cs._have("") is False
    assert cs._missing("umap") in ("", "umap-learn not installed")
    assert cs.unavailable(["nonsense"]) == {"nonsense": "unknown method or map"}


def test_capping_threads_does_not_fail_without_threadpoolctl(monkeypatch):
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)
    assert cs._limit(1) is None


def test_a_failure_is_reported_as_the_missing_package_or_the_error():
    assert cs._problem(ImportError("x", name="graph_tool")) == "graph-tool not installed"
    assert cs._problem(ImportError("plain text")) == "plain text not installed"
    assert cs._problem(ValueError("bad value")) == "error: ValueError: bad value"


def test_hdbscan_takes_a_size_or_a_size_and_a_sample_count_and_needs_the_matrix():
    X = _blobs()
    labels = cs.partition(None, "hdbscan", 5, X=X)
    assert len(labels) == len(X) and set(labels[labels >= 0]) >= {0}
    again = cs.partition(None, "hdbscan", (5, 3), X=X)
    assert len(again) == len(X)
    with pytest.raises(ValueError, match="hdbscan needs X"):
        cs.partition(None, "hdbscan", 5)
    with pytest.raises(ValueError, match="unknown clustering method"):
        cs.partition(None, "no-such-method", 1.0)


def test_labels_are_numbered_by_cluster_size_and_noise_stays_minus_one():
    labels = cs._renumber(np.array([2, 2, 2, 0, 0, 1, -1]))
    assert labels.tolist() == [0, 0, 0, 1, 1, 2, -1]


def test_a_consensus_of_one_run_keeps_it_and_of_several_agrees_with_them():
    one = np.array([0, 0, 1, 1, 1, -1])
    labels, confidence, cohesion = cs.consensus([one])
    assert labels.tolist() == [1, 1, 0, 0, 0, -1] and np.isnan(confidence[-1])
    runs = [np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0])]
    labels, confidence, cohesion = cs.consensus(runs)
    assert labels[0] == labels[1] != labels[2] == labels[3]
    assert set(cohesion) == {0, 1} and np.isfinite(confidence).all()
    single = cs.consensus([np.array([0, 1, 1, 1]), np.array([0, 1, 1, 1])])
    assert np.isnan(single[2][single[0][0]])


def test_the_consensus_partition_refuses_unknown_arguments_and_methods():
    X = _blobs()
    with pytest.raises(TypeError, match="unexpected arguments"):
        cs.consensus_partition(X, "louvain", bogus=1)
    with pytest.raises(ValueError, match="unknown clustering method"):
        cs.consensus_partition(X, "no-such-method")
    labels, confidence, cohesion = cs.consensus_partition(X, "louvain", knn=6, param=1.0, consensus=2)
    assert len(labels) == len(X) and len(np.unique(labels)) >= 2
    assert cs._default_knn("louvain") == cs.DEFAULT_KNN.get("louvain", cs.DEFAULT_KNN_OTHER)
    assert cs._default_knn("unheard-of") == cs.DEFAULT_KNN_OTHER


def test_a_map_of_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="unknown map"):
        cs.embed_map(_blobs(), "no-such-map")


def test_benjamini_hochberg_keeps_the_input_order_and_an_empty_input():
    q = cs._bh([0.04, 0.001, 0.03])
    assert q[1] < q[2] <= q[0] and np.all(q <= 1.0)
    assert len(cs._bh([])) == 0


def _grid_config(**grid):
    """The search configuration for two whitened inputs with the given grid overrides."""
    inputs = {"whitened": None, "top50": None}
    return cs._config(grid, inputs), inputs


def test_the_grid_names_each_set_once_and_adds_hdbscan_and_brieflow_sets():
    cfg, inputs = _grid_config(methods=["leiden", "sbm", "hdbscan", "brieflow_phate"], knn=[10, 5],
                               brieflow_param=2.0, brieflow_extra_param=3.0, phate_knn=(5,))
    cfg["hdbscan_input"] = cfg["brieflow_input"] = "whitened"
    grid = cs._make_grid(cfg, inputs)
    names = [s["set"] for s in grid]
    assert len(names) == len(set(names))
    kinds = {s["kind"] for s in grid}
    assert kinds == {"graph", "hdb", "phate"}
    hdb = [s for s in grid if s["kind"] == "hdb"]
    assert len(hdb) == len(cs.HDB_MCS) * len(cs.HDB_MS)
    phate = [s for s in grid if s["kind"] == "phate"]
    assert {s["knn"] for s in phate} == {5, cs.PHATE_GRAPH_KNN}
    assert {s["param"] for s in phate} >= {2.0, 3.0}
    assert all(s["method"] == "sbm" for s in grid if s["method"] == "sbm" and s["knn"] in cs.SBM_KNN)
    assert cs._brieflow_recipe(cfg) == cs._set_name("whitened", "brieflow_phate", cs.PHATE_GRAPH_KNN, 2.0)


def test_the_grid_has_no_brieflow_recipe_without_the_method_or_its_parameter():
    cfg, _inputs = _grid_config(methods=["leiden"])
    assert cs._brieflow_recipe(cfg) is None
    cfg, _inputs = _grid_config(methods=["brieflow_phate"], brieflow_param=None)
    assert cs._brieflow_recipe(cfg) is None
