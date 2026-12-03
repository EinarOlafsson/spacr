"""Item 1135: the Leiden resolution search brackets a target outside the list."""
import warnings

import numpy as np
import pytest

from spacr import ops_clusters as oc

pytest.importorskip("leidenalg")
igraph = pytest.importorskip("igraph")

DEFAULT = oc.DEFAULT_RESOLUTIONS


@pytest.fixture(scope="module")
def graph():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 5))
    d = ((x[:, None] - x[None]) ** 2).sum(-1)
    edges = {}
    for i in range(len(x)):
        for j in np.argsort(d[i])[1:8]:
            edges[tuple(sorted((i, int(j))))] = 1.0
    g = igraph.Graph(n=len(x), edges=list(edges), directed=False)
    g.es["weight"] = list(edges.values())
    return g


def _fn(graph):
    def run(r):
        labels = oc.leiden_partitions(graph, [r], [1])[(1, r)]
        return labels, len(np.unique(labels))
    return run


def _counts(graph, resolutions):
    fn = _fn(graph)
    return {r: fn(r)[1] for r in resolutions}


def test_target_above_default_list_is_reached(graph):
    counts = _counts(graph, DEFAULT)
    target = max(counts.values()) + 40
    new, info = oc.search_resolution_to_target(_fn(graph), counts, target)
    assert new and info["resolution_bracketed"]
    assert abs(info["reached_count"] - target) <= 1 or info["reached_count"] >= target - 3


def test_target_inside_list_is_unchanged(graph):
    counts = _counts(graph, DEFAULT)
    target = sorted(counts.values())[len(counts) // 2]
    new, info = oc.search_resolution_to_target(_fn(graph), counts, target)
    assert new == {} and info["resolution_bracketed"] and info["steps"] == 0
    assert info["reached_resolution"] == oc.closest_resolution(counts, target)


def test_unattainable_target_warns_and_records(graph):
    counts = _counts(graph, DEFAULT)
    with pytest.warns(RuntimeWarning, match="did not reach"):
        new, info = oc.search_resolution_to_target(_fn(graph), counts, 10 ** 6, max_steps=4)
    assert info["resolution_bracketed"] is False
    assert info["reached_count"] == max(
        [c for c, _ in [(v[1], 0) for v in new.values()]] + list(counts.values()))
    assert info["reached_resolution"] is not None


def _sweep(tmp_path, counts):
    import pandas as pd
    d = tmp_path / "results" / "ops_clusters"
    d.mkdir(parents=True)
    pd.DataFrame({"control": "real", "graph": "phate", "resolution": list(counts),
                  "clusters mean": list(counts.values())}).to_csv(d / "sweep_summary.csv", index=False)


def test_sweep_inside_range_no_warning(tmp_path):
    from spacr import ops_cluster_search as ocs
    _sweep(tmp_path, {5: 100, 10: 200, 20: 300})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res, rec = ocs._sweep_resolution_record(str(tmp_path), 210)
    assert res == 10 and rec["resolution_bracketed"] is True


def test_sweep_outside_range_warns_and_records(tmp_path):
    from spacr import ops_cluster_search as ocs
    _sweep(tmp_path, {5: 100, 10: 200, 20: 300})
    with pytest.warns(RuntimeWarning, match="does not reach"):
        res, rec = ocs._sweep_resolution_record(str(tmp_path), 900)
    assert res == 20 and rec == {"resolution_bracketed": False, "target": 900,
                                 "reached_resolution": 20.0, "reached_count": 300.0}
