"""Item 1182: the consensus clustering takes 20 guide bootstraps by default (a stability default).

* ``ops_consensus_bootstraps`` defaults to 20 in ``OPS_DEFAULTS``, the one
  source of truth: the consensus phase and the max-projection consensus read
  it through ``ops_setting``, with no second literal default;
* settings schema 1159: files stamped before keep 10;
* the tooltip calls it a stability default, says what it costs and makes no
  accuracy claim;
* the consensus records the adjusted Rand index of each draw to the consensus
  (additive metadata).
"""
import ast
import inspect

import numpy as np
import pytest

from spacr import settings as S
from spacr.ops_settings import OPS_DEFAULTS, OPS_TOOLTIPS, ops_defaults


def test_default_is_twenty_on_a_new_stamp():
    assert OPS_DEFAULTS["ops_consensus_bootstraps"] == 20
    current = {"plate": "P1"}
    S._fold_older_defaults(current, S.SETTINGS_SCHEMA_VERSION)
    assert "ops_consensus_bootstraps" not in current
    assert ops_defaults(current)["ops_consensus_bootstraps"] == 20


def test_files_stamped_before_1159_keep_ten():
    assert S.SETTINGS_SCHEMA_VERSION >= 1159
    assert S.DEFAULT_CHANGES[1159] == {"ops_consensus_bootstraps": 10}
    assert max(k for k in S.DEFAULT_CHANGES if k not in (1159, 1160, 1161, 1162, 1163, 1164, 1165, 1166, 1168, 1169, 1170, 1171, 1172, 1173, 1174, 1175, 1176, 1177, 1179, 1181, 1182, 1183)) < 1159
    old = {"plate": "P1"}
    S._fold_older_defaults(old, 1158)
    assert old["ops_consensus_bootstraps"] == 10
    assert ops_defaults(old)["ops_consensus_bootstraps"] == 10
    unstamped = {"plate": "P1"}
    S._fold_older_defaults(unstamped, 0)
    assert unstamped["ops_consensus_bootstraps"] == 10
    explicit = {"plate": "P1", "ops_consensus_bootstraps": 30}
    S._fold_older_defaults(explicit, 1158)
    assert explicit["ops_consensus_bootstraps"] == 30


def test_tooltip_is_a_stability_default_without_an_accuracy_claim():
    tip = OPS_TOOLTIPS["ops_consensus_bootstraps"]
    assert tip.startswith("(int) - ")
    assert len(tip) <= 600
    assert "Default 20" in tip and "stability default" in tip
    assert "not an accuracy one" in tip and "proportion" in tip
    assert "1159" in tip and "keep 10" in tip and "Alpha" not in tip
    assert "the value benchmarked" not in tip


def _literal_defaults(function):
    found = []
    for node in ast.walk(ast.parse(inspect.getsource(function).lstrip())):
        if isinstance(node, ast.Call) and any(
                isinstance(a, ast.Constant) and a.value == "ops_consensus_bootstraps" for a in node.args):
            found.append(node)
    return found


def test_readers_take_the_one_default():
    from spacr import ops_clusters as oc
    from spacr import ops_maxproj as om

    for function in (oc._consensus_options, om._options):
        calls = _literal_defaults(function)
        assert calls, function.__name__
        for call in calls:
            name = call.func.id if isinstance(call.func, ast.Name) else getattr(call.func, "attr", "")
            assert name == "ops_setting", (function.__name__, ast.dump(call))
    assert oc._consensus_options({}, 100).n_boot == 20
    assert oc._consensus_options({"ops_consensus_bootstraps": 10}, 100).n_boot == 10


def test_draw_agreement_spread():
    from spacr import ops_clusters as oc

    labels = np.array([0, 0, 1, 1, 2, 2])
    same = oc._draw_agreement([labels, labels], labels)
    assert same["draws"] == 2 and same["per_draw"] == [1.0, 1.0]
    assert same["mean"] == 1.0 and same["sd"] == 0.0
    off = oc._draw_agreement([labels, np.array([0, 1, 0, 1, 2, 2])], labels)
    assert off["min"] < off["max"] == 1.0 and off["sd"] > 0
    masked = oc._draw_agreement([np.array([0, 0, 1, 1, 5, 6])], labels,
                                np.array([True, True, True, True, False, False]))
    assert masked["per_draw"] == [1.0] and masked["sd"] == 0.0


def test_consensus_records_each_draw_agreement():
    pytest.importorskip("igraph")
    pytest.importorskip("leidenalg")
    import igraph

    from spacr import ops_clusters as oc

    def graph_of(rows, seed):
        n = len(rows)
        i, j = np.triu_indices(n, 1)
        sim = np.clip(rows @ rows.T, 1e-6, None)[i, j]
        keep = sim > np.quantile(sim, 0.8)
        graph = igraph.Graph(n=n, edges=list(zip(i[keep].tolist(), j[keep].tolist())), directed=False)
        graph.es["weight"] = sim[keep].tolist()
        return graph

    rng = np.random.default_rng(0)
    centres = rng.normal(size=(5, 6))
    x = np.vstack([c + 0.2 * rng.normal(size=(8, 6)) for c in centres])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    draws = [x + 0.01 * np.random.default_rng(b).normal(size=x.shape) for b in range(3)]
    out = oc.guide_bootstrap_consensus(draws, 3, 5, seed=3, graph_of=graph_of, match=False)
    agreement = out["draw_agreement"]
    assert agreement["draws"] == 3 and len(agreement["per_draw"]) == 3
    assert [r["ari_to_consensus"] for r in out["runs"]] == agreement["per_draw"]
    assert -1.0 <= agreement["min"] <= agreement["mean"] <= agreement["max"] <= 1.0
