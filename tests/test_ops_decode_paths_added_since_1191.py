"""Paths of ops_decode added since item 1191: refusals, settings checks and the gene comparison."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from spacr import ops_decode as D
from tests.test_ops_autotune_942 import AXES, _well

# ---------------------------------------------------------------- settings checks


def test_a_decoy_rule_reads_scaffolds_given_as_text():
    rule = D._decoy_rule({"ops_guide_scaffolds": " acgt; [tt] ", "ops_guide_upstream": "ggc"})
    assert rule.scaffolds == ("ACGT", "TT") and rule.upstream == "GGC"


@pytest.mark.parametrize("settings, message", [
    ({"ops_guide_scaffolds": "ACXT"}, "ops_guide_scaffolds must hold DNA sequences of A, C, G and T; got 'ACXT'"),
    ({"ops_guide_upstream": "GN"}, "ops_guide_upstream must hold DNA sequences of A, C, G and T; got 'GN'"),
    ({"ops_decoy_max_run": -1}, r"ops_decoy_max_run must be 0 or more \(0 = off\)"),
    ({"ops_decoy_multiplicity": "weird"},
     r"ops_decoy_multiplicity must be one of \['built', 'asked'\]; got 'weird'"),
])
def test_a_decoy_rule_refuses_what_it_cannot_use(settings, message):
    with pytest.raises(ValueError, match=message):
        D._decoy_rule(settings)


def test_the_never_error_model_defaults_and_refuses_unknown_names():
    assert D._never_error_model({}) == "distance_2"
    assert D._never_error_model({"ops_never_error_model": " Shells_Background "}) == "shells_background"
    with pytest.raises(ValueError, match=r"ops_never_error_model must be one of \['distance_2', "
                                         r"'shells_background'\]; got 'other'"):
        D._never_error_model({"ops_never_error_model": "other"})


def test_the_never_settings_refuse_counts_that_are_not_whole_and_unknown_sets():
    assert D._never_settings({}) == {"ops_never_barcode_k": 4, "ops_never_barcode_seed": 1,
                                     "ops_never_barcode_sets": "n1_n2"}
    for bad in (-1, 1.5, True, "x", [1]):
        with pytest.raises(ValueError, match="ops_never_barcode_k must be a nonnegative integer."):
            D._never_settings({"ops_never_barcode_k": bad})
    with pytest.raises(ValueError, match="ops_never_barcode_sets must be n1_n2 or n2."):
        D._never_settings({"ops_never_barcode_sets": "n3"})
    assert D._never_settings({"ops_never_barcode_sets": " N2 "})["ops_never_barcode_sets"] == "n2"


def test_a_panel_switch_written_as_a_word_is_read_as_a_switch():
    assert D._qc_panel_flag({"k": "Off"}, "k") is False
    assert D._qc_panel_flag({"k": " yes "}, "k") is True
    assert D._qc_panel_flag({"k": ""}, "k") is False
    assert D._qc_panel_flag({"k": 0}, "k") is False


def test_the_nucleus_first_and_ring_settings_must_be_numbers():
    with pytest.raises(ValueError, match="ops_nucleus_first_max_bleed and ops_nucleus_first_min_reads "
                                         "must be numbers"):
        D._nucleus_first_rule({"ops_nucleus_first_max_bleed": "lots"}, True)
    with pytest.raises(ValueError, match="ops_ring_min_px, ops_ring_max_px, ops_ring_margin_px and "
                                         "ops_ring_max_reads must be numbers"):
        D.ring_owner_rule({"ops_ring_owner": True, "ops_ring_min_px": "wide"})


def test_the_read_weighting_refuses_a_discount_outside_zero_to_one_and_bad_decay_values():
    with pytest.raises(ValueError, match=r"ops_read_neighbour_discount must lie in \[0, 1\] \(1 = off\)"):
        D._read_weighting({"ops_read_neighbour_discount": 2})
    with pytest.raises(ValueError, match="ops_read_distance_decay_px must be above 0"):
        D._read_weighting({"ops_read_distance_weight": "decay", "ops_read_distance_decay_px": 0})
    with pytest.raises(ValueError, match="ops_read_distance_weight must be 'off', 'decay' or "
                                         "'distance_only'; got 'bad'"):
        D._read_weighting({"ops_read_distance_weight": "bad"})


# ----------------------------------------------------------------------- decoys


def test_a_decoy_that_dominates_a_well_is_named_in_the_log(caplog):
    found = {"one_decoy_dominates": True, "most_frequent": "d7", "most_frequent_share_pct": 71.234,
             "called": 40}
    with caplog.at_level(logging.WARNING, logger="spacr.ops_decode"):
        D._warn_one_decoy("A1", found)
        D._warn_one_decoy("B1", {**found, "one_decoy_dominates": False})
    assert [r.getMessage() for r in caplog.records] == [
        "A1: the decoy d7 holds 71.2 % of the 40 decoy calls (above 5 %). It may resemble a "
        "constant sequence of the construct, and the reported false-call rate is then too high; "
        "check ops_guide_scaffolds and ops_guide_upstream"]


def test_the_fdr_by_source_skips_the_sources_a_report_does_not_split():
    pooled = {"assigned": 1000, "assigned_decoy": 5, "fdr_per_100": 0.2, "decoy_library_k": 4}
    only = D.decoy_fdr_by_source(pooled, fdr_max=0.1)
    assert list(only) == ["pooled"]
    split = D.decoy_fdr_by_source({**pooled, "assigned_pixel_fallback": 50,
                                   "assigned_pixel_fallback_decoy": 1,
                                   "fdr_per_100_pixel_fallback": 0.5}, fdr_max=0.1)
    assert list(split) == ["pooled", "pixel_fallback"]
    assert split["pixel_fallback"]["real"] == 50 and split["pixel_fallback"]["decoy"] == 1


# --------------------------------------------------------------------- the tuner


def test_the_tuner_refuses_pixel_counts_of_another_shape():
    counts, nuclei, sites = _well()
    with pytest.raises(ValueError, match="pixel_counts must have the shape of counts"):
        D.tune_thresholds(counts, nuclei, sites, AXES, k=4, scale=1.0, pixel_counts=counts[:, :2])


def test_never_scale_refuses_shells_that_do_not_line_up_with_the_fields():
    args = ([1000, 1000], [10, 10], [5, 5], [500, 500], [100, 100])
    keys = D._SHELL_KEYS
    shells = {key: [1.0, 1.0] for key in keys}
    shells["opp3_L"] = [1.0]
    with pytest.raises(ValueError, match="Never-barcode calibration needs aligned, finite, "
                                         "nonnegative field counts."):
        D.never_scale(*args, k=4, ci=False, shells={**shells, "sizes": {}})
    shells["opp3_L"] = [1.0, float("nan")]
    with pytest.raises(ValueError, match="needs aligned, finite, nonnegative field counts"):
        D.never_scale(*args, k=4, ci=False, shells=shells)
    with pytest.raises(ValueError, match="needs a positive decoy multiplicity"):
        D.never_scale(*args, k=0, ci=False)
    with pytest.raises(ValueError, match="needs aligned, finite, nonnegative field counts"):
        D.never_scale([1000, -1], *args[1:], k=4, ci=False)


def test_the_calibration_refuses_an_unknown_method_no_rounds_and_missing_control_arrays():
    counts, nuclei, sites = _well()
    shuffled = np.zeros(counts.shape[:-1])
    call = dict(k=4, scale=1.0)
    with pytest.raises(ValueError, match="Unknown FDR calibration method: guess."):
        D.calibrate_fdr_scale(counts, shuffled, nuclei, sites, AXES, method="guess", **call)
    with pytest.raises(ValueError, match="FDR calibration needs at least one tuning round."):
        D.calibrate_fdr_scale(counts, shuffled, nuclei, sites, AXES, max_rounds=0, **call)
    with pytest.raises(ValueError, match=r"ops_never_error_model must be one of .*; got 'x'"):
        D.calibrate_fdr_scale(counts, shuffled, nuclei, sites, AXES, error_model="x", **call)
    with pytest.raises(ValueError, match="needs complete control arrays matching the field grid"):
        D.calibrate_fdr_scale(counts, shuffled, nuclei, sites, AXES, method="never", never={},
                              **call)
    wrong = {"never2_calls": np.zeros(3), "opp2_N2": np.zeros(3), "opp2_L": np.zeros(3)}
    with pytest.raises(ValueError, match="needs complete control arrays matching the field grid"):
        D.calibrate_fdr_scale(counts, shuffled, nuclei, sites, AXES, method="never", never=wrong,
                              **call)
    with pytest.raises(ValueError, match="shuffled must be"):
        D.calibrate_fdr_scale(counts, None, nuclei, sites, AXES, method="shuffle", **call)


# --------------------------------------------------- the gene-level comparison


def _reads(cell, n, guide="g1", gene="A", status="exact", level="guide", key="AAAA", distance=0):
    return pd.DataFrame({"cell": [cell] * n, "key": [key] * n, "prefix": [key] * n,
                         "distance": [distance] * n, "status": [status] * n,
                         "guide": [guide] * n, "gene": [gene] * n, "level": [level] * n})


def test_a_cell_is_called_from_its_reads_and_no_reads_give_no_calls():
    reads = pd.concat([_reads(1, 6), _reads(2, 6, "g2", "B", key="CCCC")], ignore_index=True)
    calls = D.prefix_cell_recall(reads, min_reads=3).set_index("cell")
    assert calls.loc[1, ["guide", "gene", "called"]].tolist() == ["g1", "A", True]
    assert calls.loc[2, ["guide", "gene"]].tolist() == ["g2", "B"]
    assert not calls["decoy"].any()
    assert len(D.prefix_cell_recall(reads.iloc[:0], min_reads=3)) == 0


def test_silver_candidates_of_reads_without_a_library_guide_are_empty():
    reads = _reads(1, 6, None, None, level="decoy")
    out = D.gene_silver_candidates(reads)
    assert len(out) == 0 and out.columns.tolist() == ["guide", "n", "share", "other"]


def test_a_silver_set_without_a_shared_guide_is_empty():
    mask = np.zeros((300, 300), np.int32)
    mask[120:140, 100:120] = 1
    a = pd.DataFrame({"guide": ["g1"]}, index=pd.Index([1], name="cell"))
    b = pd.DataFrame({"guide": ["g2"]}, index=pd.Index([1], name="cell"))
    out = D.gene_silver_set(mask, {"a": a, "b": b}, {"a": {}, "b": {}})
    assert len(out) == 0 and out.columns.tolist() == ["cell", "guide"]
    assert out["cell"].dtype == np.int64


def test_the_k0_call_drops_the_exact_reads_of_the_silver_guide():
    silver = pd.DataFrame({"cell": [1, 2, 9], "guide": ["g1", "g1", "g1"]})
    reads = pd.concat([_reads(1, 6), _reads(1, 4, "g2", "B", status="corrected", key="CCCC",
                                            distance=1),
                       _reads(2, 6)], ignore_index=True)
    out = D.silver_k0_calls(reads, silver, min_reads=3).set_index("cell")
    assert out.loc[1, ["k0_guide", "k0_gene", "k0_decoy"]].tolist() == ["g2", "B", False]
    assert out["k0_guide"].isna().tolist() == [False, True, True]
    assert pd.isna(out.loc[2, "k0_gene"]) and not out.loc[2, "k0_decoy"]
    assert out.index.tolist() == [1, 2, 9]
