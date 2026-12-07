"""Item 1123: the cluster_search phase of the OPS profile path (glue around spacr.cluster_search), alpha."""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd
import pytest

from spacr import cluster_search as cs
from spacr import ops_cluster_search as ocs
from spacr import ops_settings as OS
from tests.test_cluster_search import planted

KEYS = [k for k in OS.OPS_DEFAULTS if k.startswith("ops_cluster_search_")]
FEATURES = [f"PC_{i}" for i in range(30)]


def _tables(fx):
    genes = pd.DataFrame(fx["X"], columns=FEATURES)
    genes.insert(0, "n_cells", 100)
    genes.insert(0, "gene", fx["names"])
    guides = pd.DataFrame(fx["nt"], columns=FEATURES)
    guides.insert(0, "n_cells", 100)
    guides.insert(0, "gene", "nontargeting")
    guides.insert(0, "guide", [f"nt{i}" for i in range(len(guides))])
    return genes, guides


def _references(folder, fx):
    folder.mkdir(parents=True, exist_ok=True)
    names, truth = fx["names"], fx["truth"]
    rows = [(names[i], f"complex{truth[i]}") for i in range(len(names)) if truth[i] >= 0]
    pd.DataFrame(rows, columns=["gene_name", "group"]).to_csv(folder / "corum_group_benchmark.tsv", sep="\t",
                                                              index=False)
    half = [(names[i], f"pathway{truth[i]}_{k % 2}") for k, i in enumerate(np.flatnonzero(truth >= 0))]
    pd.DataFrame(half, columns=["gene_name", "group"]).to_csv(folder / "kegg_group_benchmark.tsv", sep="\t",
                                                              index=False)
    pairs = []
    for c in range(8):
        m = sorted(names[truth == c])
        pairs += [(a, b, 900) for i, a in enumerate(m) for b in m[i + 1:]]
    pd.DataFrame(pairs, columns=["a", "b", "combined_score"]).to_parquet(folder / "string_v12_ge400.parquet")
    return folder


def _settings(tmp_path, folder):
    s = OS.ops_defaults({"dst_root": str(tmp_path / "dst"), "ops_cluster_reference_dir": str(folder)})
    s.update({"ops_cluster_search_inputs": ["whitened"], "ops_cluster_search_methods": ["leiden", "leiden_cpm"],
              "ops_cluster_search_knn": [15],
              "ops_cluster_search_resolutions": {"leiden": [4.0], "leiden_cpm": [0.2]},
              "ops_cluster_search_consensus": 3, "ops_cluster_search_leaders": 2,
              "ops_cluster_search_maps": ["umap"], "ops_cluster_search_workers": 1})
    return s


@pytest.fixture(scope="module")
def fx():
    return planted()


def test_whitened_input_has_identity_control_covariance(fx):
    genes, guides = _tables(fx)
    from spacr.ops_clusters import benchmark_rows
    rows = benchmark_rows(genes, guides, FEATURES, min_cells=10)
    inputs, map_inputs, target, info = ocs.build_inputs(
        rows, FEATURES, OS.ops_defaults({"ops_cluster_search_whiten_epsilon": 0.0}))
    assert target.sum() == 600 and info["whiten_reference"] == "controls" and info["control_rows"] == 60
    assert info["reference_covariance_error"] < 0.05
    assert set(inputs) == {"whitened", "rescaled_whitened", "top50", "pca99", "raw"}
    assert set(map_inputs) == {"pca99", "pca99_top50"}
    assert inputs["top50"].shape[1] == min(50, inputs["whitened"].shape[1])
    assert all(len(v) == 600 for v in {**inputs, **map_inputs}.values())


def test_few_controls_whiten_on_all_genes(fx):
    genes, guides = _tables(fx)
    from spacr.ops_clusters import benchmark_rows
    rows = benchmark_rows(genes, guides.iloc[:5], FEATURES, min_cells=10)
    _i, _m, _t, info = ocs.build_inputs(rows, FEATURES, OS.ops_defaults({}))
    assert info["whiten_reference"] == "all genes"


def test_phase_writes_grid_chosen_and_figure(fx, tmp_path):
    if not cs.available()["leiden_cpm"]:
        pytest.skip(cs.unavailable(["leiden_cpm"])["leiden_cpm"])
    genes, guides = _tables(fx)
    folder = _references(tmp_path / "refs", fx)
    out = ocs.cluster_search_phase(_settings(tmp_path, folder), genes, guides, str(tmp_path / "dst"),
                                   report=lambda *a: None)
    d = os.path.join(str(tmp_path / "dst"), "results", "ops_clusters", "search", "A")
    for name in ("hyperparameter_grid.csv", "chosen.json", "partition_chosen.csv", "map_chosen.csv",
                 "figure_cluster_search.png", "figure_cluster_search.pdf"):
        assert os.path.getsize(os.path.join(d, name)) > 0, name
    info = out["info"]
    assert info["chosen"]["set"] and info["chosen_map"]["map"] and info["guard"]["max_largest"] == 0.10
    stored = json.load(open(os.path.join(d, "chosen.json")))
    assert set(stored["record"]["references"]) >= {"CORUM@SELECT", "CORUM@REPORT"}
    assert all(len(v["md5"]) == 32 for v in stored["record"]["references"].values())
    assert stored["inputs"]["whiten_reference"] == "controls"
    grid = pd.read_csv(os.path.join(d, "hyperparameter_grid.csv"))
    assert int(grid[grid["kind"] == "clustering"]["chosen"].sum()) == 1
    assert set(out["outputs"]) >= {"cluster_search_grid", "cluster_search_figure"}


def test_phase_stops_without_known_biology(fx, tmp_path):
    genes, guides = _tables(fx)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError) as error:
        ocs.cluster_search_phase(_settings(tmp_path, empty), genes, guides, str(tmp_path / "dst"))
    assert "corum_group_benchmark.tsv" in str(error.value) and "development pairs" in str(error.value)


def test_phase_needs_the_profile_tables(tmp_path):
    with pytest.raises(ValueError, match="profile phase"):
        ocs.cluster_search_phase(OS.ops_defaults({"dst_root": str(tmp_path)}), None, None, str(tmp_path))


def _run_phases(monkeypatch, tmp_path, phases, **extra):
    from spacr import ops_clusters, ops_cluster_search, ops_tvn
    called = []
    monkeypatch.setattr(ops_clusters, "cluster_sweep_phase",
                        lambda *a, **k: {"outputs": {}, "rows": 0, "graphs": []})
    monkeypatch.setattr(ops_cluster_search, "cluster_search_phase",
                        lambda *a, **k: called.append(1) or {"outputs": {}, "info": {}})
    ops_tvn.run_profile_phases({"dst_root": str(tmp_path), "ops_profile_run": "T",
                                "ops_consensus_enabled": False, **extra}, phases)
    return called


def test_profile_phases_skip_search_by_default(monkeypatch, tmp_path):
    assert _run_phases(monkeypatch, tmp_path, ["cluster_sweep"]) == []


def test_the_search_runs_after_the_sweep_when_enabled_or_named(monkeypatch, tmp_path):
    assert _run_phases(monkeypatch, tmp_path / "a", ["cluster_sweep"], ops_cluster_search_enabled=True) == [1]
    assert _run_phases(monkeypatch, tmp_path / "b", ["cluster_search"]) == [1]


def test_search_phase_sits_between_sweep_and_consensus():
    from spacr.ops_engine import _PROFILE_PHASES
    i = _PROFILE_PHASES.index("cluster_search")
    assert _PROFILE_PHASES.index("cluster_sweep") < i < _PROFILE_PHASES.index("cluster_consensus")


def test_settings_are_registered_once():
    assert len(KEYS) == 18
    for key in KEYS:
        assert key in OS.OPS_TYPES and key in OS.OPS_TOOLTIPS, key
        assert OS.OPS_TOOLTIPS[key].endswith("Alpha."), key
    holders = [c for c, keys in OS.OPS_CATEGORIES.items() if set(keys) & set(KEYS)]
    assert holders == ["Cluster search"] and sorted(OS.OPS_CATEGORIES["Cluster search"]) == sorted(KEYS)
    d = OS.OPS_DEFAULTS
    assert d["ops_cluster_search_enabled"] is False and d["ops_cluster_search_apply"] is False
    # the module constants and the settings agree, and nothing else spells a default
    assert d["ops_cluster_search_max_largest"] == cs.MAX_LARGEST and d["ops_cluster_search_f1_keep"] == cs.F1_KEEP
    assert d["ops_cluster_search_consensus"] == cs.CONSENSUS
    assert set(d["ops_cluster_search_methods"]) == set(cs.METHODS) - {"sbm"}
    assert d["ops_cluster_search_maps"] == list(cs.MAPS)
    src = open(ocs.__file__).read()
    assert not re.search(r"get\(\s*[\"']ops_cluster_search_\w+[\"']\s*,", src)
    assert not re.search(r"ops_cluster_search_\w+[\"']\]\s*or\s", src)
    from spacr.settings import ALPHA_FEATURES
    assert set(ALPHA_FEATURES[1123]["settings"]) == set(KEYS)
