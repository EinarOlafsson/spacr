"""Item 1178: evaluate the consensus defaults k and draws on held-out references (an evaluation tool only).

* the references are split by complex; nothing held out was seen in tuning;
* on a planted case with a too-small default k the tool picks the planted k
  on the tuning half, wins on the held-out half beyond the interval and
  recommends it; with the planted k as the default it recommends nothing;
  on structureless profiles it recommends nothing;
* the draw-to-draw variance (item 1182) is reported per grid cell;
* it never applies anything: the settings and ``OPS_DEFAULTS`` are unchanged
  and the default consensus output is byte-identical to ops_clusters before
  item 1178 (``git show`` of ws-batchA 2ead5f39dd);
* the JSON/CSV report and the command-line tool.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("igraph")
pytest.importorskip("leidenalg")

from spacr import ops_clusters as oc  # noqa: E402
from spacr.ops_settings import OPS_DEFAULTS  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEFORE_1178 = "2ead5f39dd"


def _knn_graphs(monkeypatch):
    """Every consensus draw clusters a cosine k-nearest-neighbour graph instead of PHATE (fast, deterministic)."""
    real = oc.gene_graph

    def knn(rows, kind="phate", k=12, seed=42, **kwargs):
        """The 'knn' gene graph whatever kind is asked for."""
        return real(rows, "knn", k=5)

    monkeypatch.setattr(oc, "gene_graph", knn)


def _planted(tmp_path, n_blocks=16, size=6, guides=4, dims=24, noise=0.05, seed=0, structured=True, **extra):
    """Rows of planted complexes with their guide rows, as ready rows and a guide table; and the complexes."""
    rng = np.random.default_rng(seed)
    names, rows, g_rows, g_genes, complexes = [], [], [], [], {}
    for b in range(n_blocks):
        centre = rng.standard_normal(dims) if structured else None
        for i in range(size):
            name = f"G{b}_{i}"
            own = centre if structured else rng.standard_normal(dims)
            members = own + noise * rng.standard_normal((guides, dims))
            names.append(name)
            rows.append(members.mean(0))
            g_rows.append(members)
            g_genes += [name] * guides
            complexes.setdefault(f"cx{b}", []).append(name)
    for c in range(4):
        names.append(f"nontargeting_{c}")
        rows.append(rng.standard_normal(dims))
    columns = [f"c{j}" for j in range(dims)]
    table = pd.DataFrame(np.vstack(rows), columns=columns)
    table.insert(0, "gene", names)
    table.insert(1, "n_cells", 80)
    table.to_parquet(tmp_path / "rows.parquet", index=False)
    guide_table = pd.DataFrame(np.vstack(g_rows), columns=columns)
    guide_table.insert(0, "gene", g_genes)
    guide_table.insert(1, "n_cells", 20.0)
    guide_table.to_parquet(tmp_path / "guides.parquet", index=False)
    settings = {"ops_cluster_rows": str(tmp_path / "rows.parquet"),
                "ops_consensus_guides": str(tmp_path / "guides.parquet"), **extra}
    return settings, complexes


def test_the_split_is_by_complex_and_holds_out_unseen_pairs():
    genes = [f"g{i}" for i in range(10)]
    complexes = {"a": ["g0", "g1", "g2"], "b": ["g1", "g2", "g3"], "c": ["g4", "g5"], "d": ["g6", "g7"],
                 "e": ["g8", "nope"], "f": ["g8", "g9"]}
    split = oc.split_reference_complexes(complexes, genes, seed=0)
    tuning = {n for n, _p in split["tuning"]}
    held = {n for n, _p in split["held_out"]}
    assert not tuning & held and "e" not in tuning | held
    seen = {tuple(p) for _n, pairs in split["tuning"] for p in pairs.tolist()}
    assert not any(tuple(p) in seen for _n, pairs in split["held_out"] for p in pairs.tolist())
    assert oc.split_reference_complexes(complexes, genes, seed=0)["tuning"][0][0] == split["tuning"][0][0]


def test_coclustering_units_are_points_above_size_matched_chance():
    labels = np.array([0, 0, 0, 1, 1, 1])
    units = [("together", np.array([[0, 1], [1, 2]])), ("apart", np.array([[0, 3]]))]
    chance = (3 * 2 + 3 * 2) / (6 * 5)
    np.testing.assert_allclose(oc.complex_coclustering_units(labels, units), [100 * (1 - chance), -100 * chance])


def test_a_planted_k_wins_on_held_out_references_and_is_recommended(monkeypatch, tmp_path):
    _knn_graphs(monkeypatch)
    settings, complexes = _planted(tmp_path, ops_consensus_k=4, ops_consensus_bootstraps=2)
    before = copy.deepcopy(settings)
    defaults = dict(OPS_DEFAULTS)
    report = oc.evaluate_consensus_defaults(settings, None, None, complexes, ks=[4, 16], draws=[2, 3],
                                            repeats=2, resamples=500)
    assert settings == before and dict(OPS_DEFAULTS) == defaults
    assert report["applied"] is False
    assert report["default"]["k"] == 4 and report["default"]["draws"] == 2
    assert report["best"]["k"] == 16
    assert report["best"]["held_out_score"] > report["default"]["ci_high"]
    assert report["recommendation"]["change"] is True
    assert report["recommendation"]["k"] == 16 and report["recommendation"]["difference_ci_low"] > 0
    assert "by hand" in report["recommendation"]["how"]
    assert len(report["grid"]) == 4 and sum(row["is_default"] for row in report["grid"]) == 1
    for row in report["grid"]:
        assert len(row["held_out_by_repeat"]) == 2
        assert row["held_out_repeat_sd"] >= 0 and row["held_out_repeat_range"] >= 0
        assert 0 <= row["draw_ari_mean"] <= 1 and row["draw_ari_sd"] >= 0
    assert report["split"]["tuning_complexes"] == 8 and report["split"]["held_out_complexes"] == 8
    paths = oc.write_consensus_evaluation(report, str(tmp_path / "out"))
    saved = json.loads(open(paths["json"], encoding="utf-8").read())
    assert saved["recommendation"]["change"] is True and saved["applied"] is False
    grid = pd.read_csv(paths["grid"])
    assert {"k", "draws", "tuning_score", "held_out_score", "held_out_repeat_sd", "draw_ari_sd"} <= set(grid)


def test_the_planted_k_as_default_is_kept(monkeypatch, tmp_path):
    _knn_graphs(monkeypatch)
    settings, complexes = _planted(tmp_path, ops_consensus_k=16, ops_consensus_bootstraps=2)
    report = oc.evaluate_consensus_defaults(settings, None, None, complexes, ks=[4, 16], draws=[2], repeats=2,
                                            resamples=500)
    assert report["best"]["k"] == 16 and report["recommendation"]["change"] is False
    assert report["recommendation"]["reason"] == "the best tuning cell is the current default"


def test_structureless_profiles_recommend_nothing(monkeypatch, tmp_path):
    _knn_graphs(monkeypatch)
    settings, complexes = _planted(tmp_path, structured=False, ops_consensus_k=8, ops_consensus_bootstraps=2)
    report = oc.evaluate_consensus_defaults(settings, None, None, complexes, ks=[8, 16], draws=[2, 3], repeats=2,
                                            resamples=500)
    assert report["recommendation"]["change"] is False
    assert report["recommendation"]["k"] == 8 and report["recommendation"]["draws"] == 2


def test_too_few_repeats_or_complexes_are_refused(monkeypatch, tmp_path):
    _knn_graphs(monkeypatch)
    settings, complexes = _planted(tmp_path, ops_consensus_k=4, ops_consensus_bootstraps=2)
    with pytest.raises(ValueError, match="two repeats"):
        oc.evaluate_consensus_defaults(settings, None, None, complexes, repeats=1)
    with pytest.raises(ValueError, match="two reference complexes"):
        oc.evaluate_consensus_defaults(settings, None, None, {"cx0": complexes["cx0"]}, repeats=2)


def _module_at(commit):
    """``spacr.ops_clusters`` as it was at ``commit``, imported beside the package."""
    try:
        source = subprocess.run(["git", "-C", REPO, "show", f"{commit}:spacr/ops_clusters.py"], check=True,
                                capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git history with {commit} is not available")
    import spacr

    name = f"_ops_clusters_at_{commit}_1178_{os.getpid()}"
    path = os.path.join(os.path.dirname(spacr.__file__), name + ".py")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(source)
    try:
        spec = importlib.util.spec_from_file_location(f"spacr.{name}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        os.remove(path)
    return module


def test_the_default_consensus_phase_output_is_byte_identical_to_before_1178(monkeypatch, tmp_path):
    old = _module_at(BEFORE_1178)
    for module in (oc, old):
        real = module.gene_graph
        monkeypatch.setattr(module, "gene_graph", lambda rows, kind="phate", k=12, seed=42, _r=real, **kw:
                            _r(rows, "knn", k=5))
    settings, _complexes = _planted(tmp_path, ops_consensus_bootstraps=3)
    new = oc.cluster_consensus_phase(dict(settings), None, None, str(tmp_path / "new"))
    before = old.cluster_consensus_phase(dict(settings), None, None, str(tmp_path / "old"))
    for name in ("consensus_partition.csv", "consensus_summary.json"):
        a = open(os.path.join(new["folder"], name), "rb").read()
        b = open(os.path.join(before["folder"], name), "rb").read()
        assert a == b


def test_the_command_line_tool_writes_the_report(monkeypatch, tmp_path):
    _knn_graphs(monkeypatch)
    settings, complexes = _planted(tmp_path, ops_consensus_k=4, ops_consensus_bootstraps=2)
    (tmp_path / "complexes.json").write_text(json.dumps(complexes), encoding="utf-8")
    (tmp_path / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("evaluate_consensus_defaults_tool",
                                                  os.path.join(REPO, "tools", "evaluate_consensus_defaults.py"))
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    code = tool.main(["--settings", str(tmp_path / "settings.json"), "--complexes", str(tmp_path / "complexes.json"),
                      "--ks", "4,16", "--draws", "2", "--repeats", "2", "--resamples", "300",
                      "--out", str(tmp_path / "report")])
    assert code == 0
    saved = json.loads((tmp_path / "report" / "consensus_evaluation.json").read_text(encoding="utf-8"))
    assert saved["recommendation"]["change"] is True and saved["applied"] is False
    with pytest.raises(SystemExit):
        tool.main(["--settings", str(tmp_path / "settings.json"), "--complexes", "x", "--out", "y", "--apply"])


def test_every_grid_cell_reports_its_held_out_interval(monkeypatch, tmp_path):
    """Item 1178b: each grid cell has its held-out score's interval; best, default and the rule unchanged."""
    _knn_graphs(monkeypatch)
    settings, complexes = _planted(tmp_path, ops_consensus_k=4, ops_consensus_bootstraps=2)
    report = oc.evaluate_consensus_defaults(settings, None, None, complexes, ks=[4, 8, 16], draws=[2, 3],
                                            repeats=2, resamples=500)
    assert len(report["grid"]) == 6
    for row in report["grid"]:
        assert row["held_out_ci_low"] <= row["held_out_score"] <= row["held_out_ci_high"]
    for name in ("default", "best"):
        cell = [r for r in report["grid"] if r["k"] == report[name]["k"] and r["draws"] == report[name]["draws"]]
        assert len(cell) == 1
        assert cell[0]["held_out_ci_low"] == report[name]["ci_low"]
        assert cell[0]["held_out_ci_high"] == report[name]["ci_high"]
    assert report["best"]["k"] == 16 and report["recommendation"]["change"] is True
    paths = oc.write_consensus_evaluation(report, str(tmp_path / "out"))
    grid = pd.read_csv(paths["grid"])
    assert {"held_out_ci_low", "held_out_ci_high"} <= set(grid) and len(grid) == 6
    assert grid[["held_out_ci_low", "held_out_ci_high"]].notna().all().all()
    saved = json.loads(open(paths["json"], encoding="utf-8").read())
    assert all({"held_out_ci_low", "held_out_ci_high"} <= set(row) for row in saved["grid"])
    (tmp_path / "flat").mkdir()
    flat, flat_complexes = _planted(tmp_path / "flat", structured=False, ops_consensus_k=8,
                                    ops_consensus_bootstraps=2)
    noisy = oc.evaluate_consensus_defaults(flat, None, None, flat_complexes, ks=[8, 16], draws=[2],
                                           repeats=2, resamples=500)
    assert any(row["held_out_ci_low"] < row["held_out_ci_high"] for row in noisy["grid"])
