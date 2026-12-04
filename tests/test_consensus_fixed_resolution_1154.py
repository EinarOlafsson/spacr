"""Item 1154: an optional fixed Leiden resolution per target count in the guide-bootstrap consensus."""
import numpy as np
import pytest

pytest.importorskip("igraph")
pytest.importorskip("leidenalg")

from spacr import ops_clusters as oc  # noqa: E402


def _graph_of(rows, seed):
    import igraph

    rng = np.random.default_rng(seed)
    n = len(rows)
    i, j = np.triu_indices(n, 1)
    sim = np.clip(rows @ rows.T, 1e-6, None)[i, j]
    keep = (sim > np.quantile(sim, 0.8)) | (rng.random(len(sim)) < 0.01)
    graph = igraph.Graph(n=n, edges=list(zip(i[keep].tolist(), j[keep].tolist())), directed=False)
    graph.es["weight"] = sim[keep].tolist()
    return graph


@pytest.fixture
def rows():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(5, 6))
    x = np.vstack([c + 0.2 * rng.normal(size=(8, 6)) for c in centres])
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _run(rows, **kw):
    draws = [rows + 0.01 * np.random.default_rng(b).normal(size=rows.shape) for b in range(3)]
    return oc.guide_bootstrap_consensus(draws, 3, 5, seed=3, graph_of=_graph_of, match=False, **kw)


def test_default_is_unchanged_and_matched(rows):
    base = _run(rows)
    again = _run(rows, resolutions=None)
    assert np.array_equal(base["labels"], again["labels"])
    assert np.array_equal(base["cooc"], again["cooc"])
    assert base["resolution_mode"] == "matched"
    assert {r["resolution_mode"] for r in base["runs"]} == {"matched"}
    # matched resolutions reproduce the bisection exactly
    assert [r["resolution"] for r in base["runs"]] == [r["resolution"] for r in again["runs"]]
    # a mapping without this k also leaves it alone
    assert _run(rows, resolutions={7: 1.0})["resolution_mode"] == "matched"


def test_fixed_skips_bisection_and_uses_the_resolution(rows, monkeypatch):
    calls = []
    real = oc.match_resolution
    monkeypatch.setattr(oc, "match_resolution", lambda *a, **k: calls.append(1) or real(*a, **k))
    out = _run(rows, resolutions={5: 0.8})
    assert not calls
    assert [r["resolution"] for r in out["runs"]] == [0.8] * 3
    assert out["resolution_mode"] == "fixed"
    assert {r["resolution_mode"] for r in out["runs"]} == {"fixed"}
    _run(rows)
    assert len(calls) == 3


def test_fixed_equals_matched_when_given_the_matched_value(rows):
    base = _run(rows)
    res = base["runs"][0]["resolution"]
    out = _run(rows, resolutions={5: res})
    seeds = [r["seed"] for r in out["runs"]]
    assert seeds == [r["seed"] for r in base["runs"]]
    assert out["runs"][0]["clusters"] == base["runs"][0]["clusters"]


def test_helper_returns_one_resolution_per_k(rows, monkeypatch):
    calls = []
    real = oc.match_resolution
    monkeypatch.setattr(oc, "match_resolution", lambda *a, **k: calls.append(a[1]) or real(*a, **k))
    got = oc.fixed_resolutions(rows, [3, 5, 5], graph_of=_graph_of)
    assert sorted(got) == [3, 5] and calls == [3, 5]
    assert all(v > 0 for v in got.values())
    assert got[5] == real(_graph_of(rows, 42), 5, 42)[1]


def test_setting_parsing():
    f = oc._fixed_resolution_setting
    assert f(None) is None and f("auto") == "auto" and f(2) == 2.0
    with pytest.raises(ValueError):
        f(-1)
    with pytest.raises(ValueError):
        f("x")
    assert oc._consensus_options({}, 100).resolution is None
    assert oc._consensus_options({"ops_consensus_resolution": 1.5}, 100).resolution == 1.5
