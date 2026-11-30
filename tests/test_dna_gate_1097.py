"""Item 1097: the S/G2 gate of the DNA fit (``cell_cycle_s_g2_gate``) and the S6b sanity check.

The production fit put the S/G2 gate where the fitted G2 density reaches the S density. A small or
broad G2 peak never does, and the fallback then called the whole late-S plateau G2 (plate A, A1:
S 22 % to 14 %, G2 3 % to 14 %). ``'local_g2'`` counts G2 with a local fit; S6b fails a fit whose
gate or S share cannot be trusted.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spacr import measure as M
from spacr import settings as S
from spacr.ops_cell_cycle import _s6b_rows, failed_stages

DATA = Path(__file__).parent / "data" / "a1_interphase_histograms_1097.csv"


def _population(n=200_000, frac=(0.68, 0.245, 0.035, 0.04), ratio=2.05, cv=0.059, seed=2,
                g1=1.0e6):
    """Synthetic G1/S/G2/debris content with one multiplicative CV; returns (content, truth)."""
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, frac)
    g2 = ratio * g1
    a = g1 * (1 + cv * rng.standard_normal(counts[0]))
    s_true = g1 + rng.uniform(size=counts[1]) * (g2 - g1)
    s = s_true * (1 + cv * rng.standard_normal(counts[1]))
    b = g2 * (1 + cv * rng.standard_normal(counts[2]))
    d = g1 * rng.uniform(0.4, 3.0, counts[3])
    kept = counts[:3] / counts[:3].sum()
    return np.r_[a, s, b, d], {"S": 100 * kept[1], "G2": 100 * kept[2]}


def _fit(x, method):
    fit = M._fit_dna_content(x, gate_method=method)
    return fit, M._dna_fit_sanity(fit)


def test_flip_crossing_degenerates_local_g2_holds():
    """Design test 1: broad CV, G2 shifted to 2.05 x G1, G2 3.6 %."""
    x, truth = _population()
    old, old_check = _fit(x, "crossing")
    assert old_check["S"] < 10.0, old_check
    assert old.crossing_missing and old_check["passed"] is False
    assert any("crossing missing" in r for r in old_check["reasons"])
    new, new_check = _fit(x, "local_g2")
    assert abs(new_check["S"] - truth["S"]) <= 2.0
    assert abs(new_check["G2"] - truth["G2"]) <= 1.5
    assert new_check["passed"] is True and new_check["g2_resolved"]
    assert new_check["s_range"] <= 2.0
    # The per-cell calls add up to the reported share.
    phases, _, _ = M._gate_dna_content(x, new)
    inside = (x >= new.g1 - 4 * new.sd1) & (x <= new.g2 + 4 * new.sd2)
    assert abs(100 * np.mean(phases[inside] == "G2") - new_check["G2"]) < 0.5


def test_no_g2_control_warns_without_a_floor():
    """Design test 2: no G2 cells; at most 1.5 % G2, unresolved, WARN not FAIL."""
    x, _ = _population(frac=(0.70, 0.26, 0.0, 0.04), cv=0.05, ratio=2.0, seed=3)
    fit, check = _fit(x, "local_g2")
    assert check["G2"] <= 1.5
    assert not check["g2_resolved"]
    assert check["status"] == "WARN" and check["passed"] is True
    assert fit.gates[1] > fit.gates[0]
    # No G2 row is written for an unresolved G2: cells are G1 or S.
    phases = np.asarray(M._gate_dna_content(x, fit)[0])
    assert not (phases == "G2").any()
    rows = _s6b_rows({"A1": {"fit": fit}}, {}, 0)
    assert rows[0]["status"] == "WARN" and failed_stages(pd.DataFrame(rows)) == []


def test_arrest_control_is_within_two_points():
    """Design test 3: a G2-arrested population (20 % G2)."""
    x, truth = _population(frac=(0.50, 0.26, 0.20, 0.04), cv=0.06, ratio=2.0, seed=4)
    _, check = _fit(x, "local_g2")
    assert abs(check["S"] - truth["S"]) <= 2.0 and abs(check["G2"] - truth["G2"]) <= 2.0
    assert check["g2_resolved"]


def test_s_share_is_stable_across_the_g2_g1_ratio():
    """Design test 4: G2/G1 1.90 to 2.10, SD of the S share under 0.5 points."""
    shares = []
    for ratio in (1.90, 1.95, 2.00, 2.05, 2.10):
        x, _ = _population(ratio=ratio, seed=5)
        shares.append(_fit(x, "local_g2")[1]["S"])
    assert np.std(shares) < 0.5, shares


def test_older_file_replays_crossing_byte_identically():
    """Design test 5: a file stamped 996 gets 'crossing'; its gates and phases are the old ones."""
    assert S.SETTINGS_SCHEMA_VERSION >= 997
    assert S.DEFAULT_CHANGES[997] == {"cell_cycle_s_g2_gate": "crossing"}
    assert S.get_measure_crop_settings({})["cell_cycle_s_g2_gate"] == "local_g2"
    old_file = {S.SETTINGS_VERSION_KEY: 996}
    applied = S._fold_older_defaults(old_file, 996)
    assert old_file["cell_cycle_s_g2_gate"] == "crossing"
    assert applied["cell_cycle_s_g2_gate"] == ("crossing", 997)
    current = {S.SETTINGS_VERSION_KEY: S.SETTINGS_SCHEMA_VERSION}
    S._fold_older_defaults(current, S.SETTINGS_SCHEMA_VERSION)
    assert "cell_cycle_s_g2_gate" not in current
    x, _ = _population()
    replay = M._fit_dna_content(x, gate_method=old_file["cell_cycle_s_g2_gate"])
    # _dna_gates is the unchanged earlier rule: the replayed gates are exactly its crossings.
    assert replay.gates == M._dna_gates(replay)
    assert replay.gate_method == "crossing"
    phases = M._gate_dna_content(x, replay)[0]
    first, second = M._dna_gates(replay)
    expected = np.where(x < first, "G1", np.where(x < second, "S", "G2"))
    inside = (x >= replay.g1 - 4 * replay.sd1) & (x <= replay.g2 + 4 * replay.sd2)
    assert np.array_equal(np.asarray(phases)[inside], expected[inside])
    with pytest.raises(ValueError, match="cell_cycle_s_g2_gate"):
        M._fit_dna_content(x, gate_method="midpoint")


def test_s6b_fires_on_a_hand_built_zero_g2_weight():
    """Design test 6: a fit with w_G2 = 0 over a population that has a G2 peak."""
    x, _ = _population(cv=0.05, ratio=2.0, seed=6)
    fit = M._fit_dna_content(x, gate_method="crossing")
    weights = (fit.weights[0], fit.weights[1] + fit.weights[2], 0.0, fit.weights[3])
    built = M._DnaFit(fit.g1, fit.g2, fit.sd1, fit.sd2, weights, fit.gates, fit.n,
                      fit.iterations, gate_method="crossing", local=fit.local, fine=fit.fine)
    check = M._dna_fit_sanity(built, draws=0)
    assert check["passed"] is False and check["g2_resolved"]
    assert any("below 0.5 %" in r for r in check["reasons"])
    frame = pd.DataFrame([{"check": "S6b", "passed": False, "value": 0.0}])
    assert failed_stages(frame) == ["G1", "G2", "S"]


def test_the_fit_table_carries_the_new_columns():
    x, _ = _population()
    rows = M._cell_cycle_fit_rows({"A1": {"fit": M._fit_dna_content(x), "fields_shifted": 0,
                                         "pooled": False}}, "well")
    for column in ("n_g2", "n_g2_ci", "g2_resolved", "c2", "s2", "gate_method",
                   "crossing_missing", "cell_cycle_fit_flag"):
        assert column in rows.columns
    assert rows["gate_method"].iloc[0] == "local_g2" and rows["cell_cycle_fit_flag"].iloc[0] == "ok"


def _a1_cells(arm, n=300_000, seed=1):
    """Cells from the real binned A1 histogram: a fixed-seed draw, uniform inside each bin."""
    table = pd.read_csv(DATA, comment="#")
    width = table["bin_left"].iloc[1] - table["bin_left"].iloc[0]
    g1 = {"pilot": 7.42666e6, "final": 7.68959e6}[arm]
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, table[arm].to_numpy() / table[arm].sum())
    log2 = np.repeat(table["bin_left"].to_numpy(), counts) + rng.uniform(0, width, n)
    return g1 * 2.0 ** log2


def test_real_a1_final_degenerates_under_crossing_and_passes_under_local_g2():
    x = _a1_cells("final")
    old, old_check = _fit(x, "crossing")
    assert 2.5 <= old.c_value(old.gates[1]) <= 3.1          # the degenerate ~2.9 C gate
    assert old.crossing_missing and old_check["passed"] is False
    rows = _s6b_rows({"A1": {"fit": old}}, {}, 0)
    assert rows[0]["status"] == "FAIL" and "crossing missing" in rows[0]["note"]
    assert failed_stages(pd.DataFrame(rows)) == ["G1", "G2", "S"]   # labels collapse, reason kept
    assert old_check["G2"] > 14.0                           # the late-S plateau called G2
    new, new_check = _fit(x, "local_g2")
    assert new_check["passed"] is True, new_check
    assert failed_stages(pd.DataFrame(_s6b_rows({"A1": {"fit": new}}, {}, 0))) == []
    assert new_check["s_range"] <= 2.0
    assert 3.4 <= new.c_value(new.gates[1]) <= 3.9
    assert 20.0 <= new_check["S"] <= 26.0 and 4.0 <= new_check["G2"] <= 9.0


def test_real_a1_pilot_passes_under_both_and_local_g2_counts_the_whole_peak():
    x = _a1_cells("pilot")
    crossing, crossing_check = _fit(x, "crossing")
    local, local_check = _fit(x, "local_g2")
    assert crossing_check["passed"] is True and local_check["passed"] is True
    assert local_check["s_range"] <= 2.0
    # the crossing gate sits on the G2 peak centre (half the peak), the local gate below it
    assert local.gates[1] < crossing.gates[1]
    assert local_check["G2"] > crossing_check["G2"]


def test_pilot_and_final_agree_under_local_g2():
    s = [_fit(_a1_cells(arm), "local_g2")[1]["S"] for arm in ("pilot", "final")]
    assert abs(s[0] - s[1]) <= 3.0
