"""Item 1182b: a saved calibration gate is matched on the consensus draws too.

``ops_bench_gate_record`` was matched on R, the jitter size and the gated arm
but not on ``ops_consensus_bootstraps``, so a gate calibrated at 10 draws was
silently reused at 20 (the default since item 1182). Now the consensus arm
must match the draws: from the table's ``draws`` column, else the
``bench_test_summary.json`` of the run that computed the gate, else 10 (the
default before 1182). A mismatch is refused with a named message. The
PHATE + Leiden arm draws once and is not matched on draws. The bench outputs
are unchanged (no new column).
"""
import json

import pandas as pd
import pytest

from spacr import ops_clusters as oc
from spacr.ops_settings import OPS_TOOLTIPS


def _options():
    """The R and jitter a gate row is matched on."""
    from types import SimpleNamespace

    return SimpleNamespace(replicates=20, gate_noise=1.7e-3)


def _table(path, arm="consensus", **extra):
    """A minimal post-1151 gate table at R 20 and jitter 1.7e-3."""
    pd.DataFrame({"unit": ["complexes", "STRING pairs"], "replicates": [20, 20], "arm": [arm, arm],
                  "jitter": [1.7e-3, 1.7e-3], "p": [0.2, 0.3], "p_signflip_genes_fixed": [0.2, 0.3],
                  "diff_pts": [0.1, -0.1], "copy": [0, 0], **extra}).to_csv(path, index=False)
    return str(path)


def test_a_record_without_draws_counts_as_ten(tmp_path):
    path = _table(tmp_path / "calibration_gate.csv")
    assert len(oc._gate_record(path, _options(), "consensus", 10)) == 2
    with pytest.raises(ValueError, match=r"calibrated at \[10\] consensus draws, not ops_consensus_bootstraps = 20"):
        oc._gate_record(path, _options(), "consensus", 20)


def test_a_draws_column_is_matched(tmp_path):
    path = _table(tmp_path / "calibration_gate.csv", draws=[20, 20])
    assert len(oc._gate_record(path, _options(), "consensus", 20)) == 2
    with pytest.raises(ValueError, match="ops_consensus_bootstraps = 10"):
        oc._gate_record(path, _options(), "consensus", 10)


def test_the_summary_of_the_gating_run_names_the_draws(tmp_path):
    path = _table(tmp_path / "calibration_gate.csv")
    summary = tmp_path / "bench_test_summary.json"
    summary.write_text(json.dumps({"options": {"gate_copies": 40}, "consensus": {"n_boot": 20}}))
    assert len(oc._gate_record(path, _options(), "consensus", 20)) == 2
    with pytest.raises(ValueError, match="consensus draws"):
        oc._gate_record(path, _options(), "consensus", 10)
    summary.write_text(json.dumps({"options": {"gate_copies": 0}, "consensus": {"n_boot": 20}}))
    assert len(oc._gate_record(path, _options(), "consensus", 10)) == 2


def test_the_phate_leiden_arm_ignores_draws_and_none_skips_the_match(tmp_path):
    path = _table(tmp_path / "calibration_gate.csv", arm="phate_leiden")
    assert len(oc._gate_record(path, _options(), "phate_leiden", 20)) == 2
    consensus = _table(tmp_path / "c.csv")
    assert len(oc._gate_record(consensus, _options(), "consensus")) == 2


def test_the_bench_phase_reuses_a_gate_only_at_its_draws(monkeypatch, tmp_path):
    from tests.test_ops_consensus_bench_928_929 import _install, _phase_settings

    _install(monkeypatch)
    settings = _phase_settings(tmp_path, ops_bench_replicates=3, ops_bench_gate_copies=2,
                               ops_bench_null_permutations=5, ops_bench_half=None)
    oc.cluster_bench_test_phase(settings, None, None, str(tmp_path / "gated"))
    folder = tmp_path / "gated" / "results" / "ops_clusters"
    gate = pd.read_csv(folder / "calibration_gate.csv")
    assert "draws" not in gate.columns
    reuse = {**settings, "ops_bench_gate_copies": 0, "ops_bench_gate_record": str(folder / "calibration_gate.csv")}
    out = oc.cluster_bench_test_phase(reuse, None, None, str(tmp_path / "reuse"))
    assert out["gate_passed"] is not None
    with pytest.raises(ValueError, match=r"calibrated at \[3\] consensus draws, not ops_consensus_bootstraps = 4"):
        oc.cluster_bench_test_phase({**reuse, "ops_consensus_bootstraps": 4}, None, None, str(tmp_path / "other"))


def test_the_tooltip_names_the_draws():
    assert "ops_consensus_bootstraps" in OPS_TOOLTIPS["ops_bench_gate_record"]
