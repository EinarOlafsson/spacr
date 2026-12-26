"""Item 1267: no decoy or never-barcode control resembles the guide scaffold, and k counts the decoys used."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from spacr import ops_decode as D
from spacr import ops_prefix as P
from spacr import ops_sbs as S
from spacr.settings import SETTINGS_VERSION_KEY
from tests.test_ops_spacer_prefix_decode_920 import library_table

NEAR = "GTTTCAGAGCTA"
OLD = {SETTINGS_VERSION_KEY: 1184}
OFF = {"ops_guide_scaffolds": [], "ops_guide_upstream": "", "ops_decoy_max_run": 0,
       "ops_decoy_multiplicity": "asked"}


def _guides(n, length, seed=0):
    rng = np.random.default_rng(seed)
    return sorted({"".join(rng.choice(list("ACGT"), length)) for _ in range(n)})



def test_the_rule_reads_the_sequence_only():
    rule = S._DecoyRule()
    assert S._barcodes_left_out(
        [NEAR, "GTTTTAGAGCTA", "ACCGGTTTTAGA", "GTCTCAGCGCTA", "ACAAAAAGTGCA", "ACAAAACGTGCA"], rule) == [
        NEAR, "GTTTTAGAGCTA", "ACCGGTTTTAGA", "ACAAAAAGTGCA"]
    assert S._barcodes_left_out([NEAR], S.NO_DECOY_RULE) == []
    custom = S._DecoyRule(("GGCATTACGCATTACG",), "", 0)
    assert S._barcodes_left_out([NEAR, "GGCATTACGCAT"], custom) == ["GGCATTACGCAT"]


def test_a_masked_cycle_is_left_out_of_the_scaffold_too():
    positions = (1, 2, 3, 5, 6, 7, 8, 9, 10, 11)
    masked = "GTTTAGAGCT"
    assert S._barcodes_left_out([masked], S._DecoyRule(max_run=0), positions) == [masked]
    assert S._barcodes_left_out(["GTTAGCGCTT"], S._DecoyRule(max_run=0), positions) == []


@pytest.mark.parametrize("asked,built,used,guides,mode,k", [
    (4, 400, 400, 100, "built", 4), (4, 400, 300, 100, "built", 3.0),
    (4, 400, 300, 100, "asked", 3.0), (4, 60, 60, 100, "built", 0.6),
    (4, 60, 60, 100, "asked", 4), (4, 60, 45, 100, "asked", 3.0)])
def test_k_counts_the_decoys_used(asked, built, used, guides, mode, k):
    assert S._decoys_per_guide(asked, built, used, guides, mode) == k


def test_both_decodes_leave_the_same_decoys_out_and_an_old_file_keeps_them(tmp_path):
    guides = _guides(400, 10)
    old = S.decoy_library(guides, 4, 1)
    left_out = S._barcodes_left_out(old, S._DecoyRule())
    assert left_out
    kept = [entry for entry in old if entry not in set(left_out)]

    def barcode(settings):
        rule, _, decoys, _ = D._cached_rule(D._replay_settings(settings), guides, read_threshold=50.0,
                                            single_read_quality=0.0, pixel_quality=0.1)
        return decoys, D._decoy_multiplicity(rule)

    library = tmp_path / "library.csv"
    library_table([(guide + "ACGTACGTAC", f"G{i}") for i, guide in enumerate(guides)]).to_csv(
        library, index=False)

    def prefix(settings):
        chosen = P.prefix_settings(D._replay_settings(
            {**settings, "ops_library": str(library), "ops_prefix_length": 10}))
        matching = P._prefix_library_of(chosen)[1]
        return ([key for key in matching.keys if matching.genes[key] == [P.DECOY_GENE]],
                P._counted_k(matching, chosen))

    for decode in (barcode, prefix):
        found, k = decode({})
        assert sorted(found) == sorted(kept)
        assert k == pytest.approx(len(kept) / len(guides)) and k < 4
        for replay in (OLD, OFF):
            found, k = decode(replay)
            assert sorted(found) == sorted(old) and k == 4


def test_the_never_controls_follow_the_rule():
    guides = tuple(_guides(300, 10, 1))
    plain = S.never_barcodes(guides, distance=2)["barcodes"]
    ruled = S._ruled_never_barcodes(guides, 2, 4, 1, S._DecoyRule())
    dropped = S._barcodes_left_out(plain, S._DecoyRule())
    assert dropped and ruled["left_out"] == len(dropped)
    assert set(ruled["barcodes"]) == set(plain) - set(dropped)
    assert ruled["m_d"].sum() == S._barcode_distance_profiles(
        guides, tuple(sorted(ruled["barcodes"]))).sum()


def test_the_report_gives_the_rate_with_and_without_the_decoy_near_the_scaffold():
    decoys = [NEAR] + [f"{a}{b}CTGACTGAC" + "G" for a in "ACGT" for b in "ACGT"][:15]
    calls = {NEAR: 30, decoys[1]: 40, decoys[2]: 30}
    found = D._decoy_call_report(calls, real=10_000, k=4, scale=1.0, decoys=decoys, rule=S.NO_DECOY_RULE)
    assert found["most_frequent"] == decoys[1] and found["one_decoy_dominates"]
    assert found["left_out_decoys"] == 1 and found["left_out_share_pct"] == 30.0
    assert found["fdr_per_100"] == 0.25
    assert found["fdr_per_100_without"] == round(100 * 70 / (4 * 15 / 16) / 10_000, 3)
    raised = D._decoy_call_report(calls, real=10_000, k=4, scale=2.0, decoys=decoys,
                                 rule=S.NO_DECOY_RULE, calibrated=True)
    assert raised["fdr_per_100_without"] == raised["fdr_per_100"] == 0.5
    spread = D._decoy_call_report({name: 1 for name in decoys[1:]}, real=100, k=4, scale=1.0,
                                 decoys=decoys, rule=S.NO_DECOY_RULE)
    assert not spread["one_decoy_dominates"]


def test_a_finished_prefix_run_gives_both_rates_without_a_decode(tmp_path, monkeypatch):
    guides = _guides(400, 12, 3)
    library = tmp_path / "library.csv"
    library_table([(guide + "ACGTACGT", f"G{i}") for i, guide in enumerate(guides)]).to_csv(
        library, index=False)
    settings = {**OLD, "ops_library_mode": "spacer_prefix", "ops_library": str(library),
                "ops_prefix_length": 12, "ops_sbs_cycles": 12}
    old = S.decoy_library(guides, 4, 1)
    near = S._barcodes_left_out(old, S._DecoyRule())[0]
    other = next(entry for entry in old if entry not in S._barcodes_left_out(old, S._DecoyRule()))
    folder = tmp_path / "run" / "ops_prefix"
    folder.mkdir(parents=True)
    pd.DataFrame({"prefix": [near] * 6 + [other] * 4 + [guides[0]] * 90,
                  "gene": [None] * 10 + ["G0"] * 90, "decoy": [True] * 10 + [False] * 90,
                  "quality": "perfect"}).to_csv(folder / "cells_P1_W1.csv", index=False)
    (folder / "fdr_P1_W1.json").write_text(json.dumps(
        {"plate": "P1", "well": "W1", "assigned": 90, "fdr_scale": 1.0, "fdr_calibration": "never"}))
    monkeypatch.setattr(D, "_reports_dir", lambda destination: str(tmp_path / "run"))
    row = D.decoy_rates_of_run(str(tmp_path / "run"), settings).iloc[0]
    assert row["most_frequent"] == near and row["left_out_calls"] == 6
    assert row["fdr_per_100"] == round(100 * 10 / 4 / 90, 3)
    assert row["fdr_per_100_without"] < 0.5 * row["fdr_per_100"]
