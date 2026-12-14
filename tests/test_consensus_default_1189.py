"""Item 1189: a cluster_sweep runs the consensus + k-tuned Leiden clustering by default.

* ``ops_consensus_enabled`` defaults to True, so a cluster_sweep of the OPS
  profile path also runs the guide-bootstrap consensus;
* the default consensus is k-tuned: every draw bisects its own Leiden
  resolution to the target count, and the count is matched at the end;
* settings schema 1160: files stamped before keep False (the single-run sweep);
* a sweep on ready rows with no guide rows skips that implicit consensus with a
  logged warning and a ``consensus_skipped`` record in ``runtime.json``; a
  named cluster_consensus without guide rows still raises;
* the tooltip calls it the stronger default, cites the benchmark and states
  the measured cost.
"""
from spacr import settings as S
from spacr.ops_settings import OPS_DEFAULTS, OPS_TOOLTIPS, ops_defaults


def test_default_is_on_for_a_new_stamp():
    assert OPS_DEFAULTS["ops_consensus_enabled"] is True
    current = {"plate": "P1"}
    S._fold_older_defaults(current, S.SETTINGS_SCHEMA_VERSION)
    assert "ops_consensus_enabled" not in current
    assert ops_defaults(current)["ops_consensus_enabled"] is True


def test_files_stamped_before_1160_keep_the_single_run_sweep():
    assert S.SETTINGS_SCHEMA_VERSION >= 1160
    assert S.DEFAULT_CHANGES[1160] == {"ops_consensus_enabled": False}
    assert max(k for k in S.DEFAULT_CHANGES if k not in (1160, 1161, 1162, 1163, 1164, 1165, 1166, 1168, 1169, 1170, 1171, 1172, 1173, 1174, 1175, 1176, 1177, 1179, 1181, 1182, 1183)) < 1160
    for version in (1159, 0):
        old = {"plate": "P1"}
        S._fold_older_defaults(old, version)
        assert old["ops_consensus_enabled"] is False
        assert ops_defaults(old)["ops_consensus_enabled"] is False
    explicit = {"plate": "P1", "ops_consensus_enabled": True}
    S._fold_older_defaults(explicit, 1159)
    assert explicit["ops_consensus_enabled"] is True


def test_the_default_consensus_is_k_tuned():
    from spacr import ops_clusters as oc

    options = oc._consensus_options(ops_defaults({}), 2647)
    assert options.k == oc.target_cluster_count(2647) == 209
    assert options.resolution is None and options.match is True
    assert options.n_boot == 20 and options.mode == "profile"


def test_a_sweep_runs_the_consensus_unless_turned_off(monkeypatch, tmp_path):
    from spacr import ops_clusters, ops_tvn

    ran = []
    monkeypatch.setattr(ops_tvn, "_profile_state", lambda *args: {})
    monkeypatch.setattr(ops_clusters, "cluster_sweep_phase",
                        lambda *a, **k: ran.append("sweep") or {"outputs": {}})
    monkeypatch.setattr(ops_clusters, "cluster_consensus_phase",
                        lambda *a, **k: ran.append("consensus") or {"outputs": {}})
    guides = {"ops_consensus_guides": str(tmp_path / "guides.parquet")}
    ops_tvn.run_profile_phases({"dst_root": str(tmp_path / "a"), **guides}, phases=("cluster_sweep",))
    assert ran == ["sweep", "consensus"]
    ran.clear()
    ops_tvn.run_profile_phases({"dst_root": str(tmp_path / "b"), "ops_consensus_enabled": False, **guides},
                               phases=("cluster_sweep",))
    assert ran == ["sweep"]


def test_the_default_ops_run_does_no_clustering():
    from spacr.ops_engine import _PHASES

    assert not any(phase.startswith("cluster") for phase in _PHASES)


def test_tooltip_names_the_stronger_default_and_its_cost():
    tip = OPS_TOOLTIPS["ops_consensus_enabled"]
    assert tip.startswith("(bool) - ") and len(tip) <= 600
    assert "Default True" in tip and "stronger default" in tip
    assert "5 to 10 points" in tip and "co-clustering excess" in tip
    assert "times" in tip and "1160" in tip and "keep False" in tip and "Alpha" not in tip


def test_a_sweep_on_ready_rows_without_guides_skips_the_consensus_and_says_so(monkeypatch, tmp_path, caplog):
    import json
    import logging

    from spacr.ops_engine import run_ops
    from spacr.ops_tvn import CONSENSUS_SKIPPED_NO_GUIDES
    from tests.test_ops_leiden_sweep_916 import _blocks, _install, _sweep_settings

    _install(monkeypatch)
    names, rows, block = _blocks(n_blocks=4, size=8)
    settings = _sweep_settings(tmp_path, names, rows, block, ops_consensus_enabled=True)
    with caplog.at_level(logging.WARNING, logger="spacr.ops_tvn"):
        run_ops(settings, phases=["cluster_sweep"])
    folder = tmp_path / "run" / "results" / "ops_clusters"
    assert (folder / "sweep_rows.csv").exists()
    assert not any(p.name.startswith("consensus") for p in folder.iterdir())
    warned = [r for r in caplog.records if r.levelno == logging.WARNING and "cluster_consensus skipped" in r.message]
    assert len(warned) == 1 and "ops_consensus_guides" in warned[0].message
    record = json.loads((tmp_path / "run" / "ops_profile" / "A" / "runtime.json").read_text())
    assert record["consensus_skipped"] == CONSENSUS_SKIPPED_NO_GUIDES
    assert "ops_consensus_guides" in record["consensus_skipped"]["reason"]
    assert "ops_consensus_guides" in record["consensus_skipped"]["fix"]


def test_a_named_consensus_without_guides_still_raises(monkeypatch, tmp_path):
    import pytest

    from spacr.ops_engine import run_ops
    from tests.test_ops_leiden_sweep_916 import _blocks, _install, _sweep_settings

    _install(monkeypatch)
    names, rows, block = _blocks(n_blocks=4, size=8)
    settings = _sweep_settings(tmp_path, names, rows, block, ops_consensus_enabled=True)
    with pytest.raises(ValueError, match="guide rows"):
        run_ops(settings, phases=["cluster_sweep", "cluster_consensus"])
    with pytest.raises(ValueError, match="guide rows"):
        run_ops(settings, phases=["cluster_consensus"])
