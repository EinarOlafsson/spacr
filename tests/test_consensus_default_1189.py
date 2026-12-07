"""Item 1189: a cluster_sweep runs the consensus + k-tuned Leiden clustering by default.

* ``ops_consensus_enabled`` defaults to True, so a cluster_sweep of the OPS
  profile path also runs the guide-bootstrap consensus;
* the default consensus is k-tuned: every draw bisects its own Leiden
  resolution to the target count, and the count is matched at the end;
* settings schema 1160: files stamped before keep False (the single-run sweep);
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
    assert max(k for k in S.DEFAULT_CHANGES if k != 1160) < 1160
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
    ops_tvn.run_profile_phases({"dst_root": str(tmp_path / "a")}, phases=("cluster_sweep",))
    assert ran == ["sweep", "consensus"]
    ran.clear()
    ops_tvn.run_profile_phases({"dst_root": str(tmp_path / "b"), "ops_consensus_enabled": False},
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
    assert "times" in tip and "1160" in tip and "keep False" in tip and "Alpha" in tip
