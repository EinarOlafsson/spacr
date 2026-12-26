"""Item 1268: a sequencing cycle without information is named in the decode report, and wells decoded at
another barcode length than the rest of the plate keep their guides."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from spacr import ops_decode as D
from spacr import ops_engine

BASES = "GTAC"
CYCLES = 12


@pytest.fixture(scope="module")
def guides():
    rng = np.random.default_rng(0)
    return sorted({"".join(rng.choice(list("ACGT"), CYCLES)) for _ in range(3000)})


def _reads(guides, seed, *, repeat=None, error=0.02, n=4000):
    """Called reads and spot intensities; cycle ``repeat`` (from 0) shows the image of the one before."""
    rng = np.random.default_rng(seed)
    codes = np.array([[BASES.index(base) for base in guides[i]]
                      for i in rng.integers(0, len(guides), n)])
    wrong = rng.random(codes.shape) < error
    codes[wrong] = rng.integers(0, 4, int(wrong.sum()))
    values = rng.normal(50, 10, (n, CYCLES, 4))
    values[np.arange(n)[:, None], np.arange(CYCLES)[None], codes] += 300
    if repeat is not None:
        values[:, repeat] = 0.6 * values[:, repeat - 1] + rng.normal(0, 5, (n, 4))
        codes[:, repeat] = values[:, repeat].argmax(1)
    return ["".join(BASES[c] for c in row) for row in codes], values


def test_a_cycle_that_repeats_the_one_before_is_named_and_does_not_lower_the_others(guides):
    good = D._cycle_information(*_reads(guides, 1), guides)
    share = good["right"] / good["judged"]
    assert (share > 0.95).all() and (good["same"][1:] / good["paired"][1:] < 0.35).all()
    assert np.nanmax(good["similarity"]) < 0.3 and np.isnan(good["similarity"][0]).all()
    bad = D._cycle_information(*_reads(guides, 1, repeat=11), guides)
    share = bad["right"] / bad["judged"]
    assert share[11] < 0.35 and (share[:11] > 0.95).all()
    assert bad["same"][11] / bad["paired"][11] > 0.9 and (bad["similarity"][11] > 0.9).all()


def test_the_well_report_warns_and_proposes_the_setting(tmp_path, guides):
    def well(name, **how):
        said = []
        fields = {site: D._cycle_information(*_reads(guides, 10 * site + 1, **how), guides)
                  for site in (3, 4)}
        out = D._write_cycle_report(str(tmp_path), "P1", name, fields, stem=f"P1_{name}",
                                   channels=BASES, masks=True, log=said.append)
        assert said == out["warnings"]
        return out

    assert well("W1")["warnings"] == well("W2")["warnings"] == []
    out = well("W3", repeat=11)
    assert out["cycles"][11]["problems"] == ["near_chance", "repeats_previous"]
    assert all(not entry["problems"] for entry in out["cycles"][:11])
    assert "ops_cycle_mask [12]" in out["warnings"][-1]
    weak = well("W4", error=0.25)
    assert all(entry["problems"] == ["below_other_wells"] for entry in weak["cycles"])
    held = json.loads((tmp_path / "cycle_information_P1_W3.json").read_text())
    assert held["cycles"] == out["cycles"]
    table = pd.read_csv(tmp_path / "cycle_information_P1_W3.csv")
    assert len(table) == 2 * CYCLES and (table.loc[table["cycle"] == 12, "right_pct"] < 40).all()


def test_a_cycle_that_was_not_measured_is_not_judged(guides):
    reads, _ = _reads(guides, 2)
    found = D._cycle_information([read[:4] + "N" + read[5:] for read in reads], None, guides)
    assert found["judged"][4] == 0 and (np.delete(found["right"] / np.maximum(found["judged"], 1), 4) > 0.95).all()


def test_guides_are_looked_up_at_the_length_of_each_well(tmp_path):
    design = tmp_path / "design.csv"
    pd.DataFrame({"sgRNA": ["ACGTACGTACGTAAAA", "TTGACCATGCAAGGGG"], "gene_symbol": ["G1", "G2"]}).to_csv(
        design, index=False)
    called = pd.Series(["ACGTACGTACGT", "TTGACCATGCAA", "TTGACCATGCAA", "ACGTACGTAC", "TTGACCATGC"])
    found, ambiguous = ops_engine._ph_design_of_calls(str(design), called, {})
    genes = found.set_index("prefix")["gene"]
    assert list(called.map(genes)) == ["G1", "G2", "G2", "G1", "G2"] and ambiguous == 0
    assert found["prefix"].is_unique
    masked = {"ops_library_mode": "spacer_prefix", "ops_prefix_length": 12, "ops_cycle_mask": [2]}
    found, _ = ops_engine._ph_design_of_calls(str(design), pd.Series(["AGTACGTACGT"]), masked)
    assert found.set_index("prefix")["gene"].to_dict() == {"AGTACGTACGT": "G1", "TGACCATGCAA": "G2"}
