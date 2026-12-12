"""Item 1214 lane 2a parts A and B: one default for the pixel fallback, the
per-source decoy FDR (tuner and gate G5 statistic), and decodes without
decoys refused unless declared.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spacr import settings as S
from spacr.ops_decode import (DECODE_PRESETS, _DEFAULTS, decoy_fdr_by_source,
                              fdr_report, resolve_settings, threshold_settings,
                              tune_thresholds)
from spacr.ops_settings import OPS_DEFAULTS, OPS_TOOLTIPS

ROOT = Path(__file__).resolve().parents[1]


def _grid(fields=10):
    """Per field: reads 1000 real / 1 decoy; the fallback 10/1 at pixel
    quality 0.1 and 5/1 at 0.4, so its FDR is 2.5 and 5 per 100."""
    pixel = np.zeros((fields, 1, 2, 2), np.int64)
    pixel[:, 0, 0] = (10, 1)
    pixel[:, 0, 1] = (5, 1)
    reads = np.zeros_like(pixel)
    reads[..., 0], reads[..., 1] = 1000, 1
    return reads + pixel, pixel


def _tune(counts, pixel=None):
    fields = len(counts)
    return tune_thresholds(
        counts, np.full(fields, 2000), np.arange(fields),
        [("single_read_quality", [0.06]), ("pixel_quality", [0.1, 0.4])],
        k=4, scale=1.0, fdr_max=0.1, ci=False, pixel_counts=pixel)


def test_pooled_alone_keeps_a_fallback_ten_times_the_cap():
    counts, _pixel = _grid()
    pooled = _tune(counts)
    assert pooled["auto_met"] and pooled["chosen"]["pixel_quality"] == 0.1
    assert pooled["all_fields"]["real"] == 10 * 1010
    assert "pixel_fallback" not in pooled


def test_the_tuner_leaves_out_a_fallback_above_the_cap():
    counts, pixel = _grid()
    tuned = _tune(counts, pixel)
    record = tuned["pixel_fallback"]
    assert record["excluded"] is True
    assert record["fdr_bound_tune"] > 0.1 and record["cap"] == 0.1
    assert record["calls_excluded"] == record["real"] + record["decoy"] > 0
    assert tuned["all_fields"]["real"] == 10 * 1000
    assert all(row["pixel_fallback_excluded"] for row in tuned["grid"])
    assert tuned["auto_met"]


def test_a_fallback_under_the_cap_is_kept():
    counts, pixel = _grid()
    pixel[:, 0, 0] = (2000, 0)
    pixel[:, 0, 1] = (1000, 0)
    counts = pixel.copy()
    counts[..., 0] += 1000
    counts[..., 1] += 1
    tuned = _tune(counts, pixel)
    assert tuned["pixel_fallback"]["excluded"] is False
    assert tuned["pixel_fallback"]["calls_excluded"] == 0
    assert tuned["chosen"]["pixel_quality"] == 0.1


def test_the_g5_statistic_splits_the_sources():
    stats = pd.DataFrame([{"nuclei": 20000, "assigned_real": 10100,
                           "assigned_decoy": 9, "assigned_pixel_real": 100,
                           "assigned_pixel_decoy": 5}])
    report = fdr_report(stats, plate="P", well="A1", k=4, scale=1.0)
    sources = decoy_fdr_by_source(report, fdr_max=0.1)
    assert sources["pooled"]["passes"] is True
    assert sources["primary"]["fdr_per_100"] == pytest.approx(0.01)
    assert sources["pixel_fallback"]["fdr_per_100"] == pytest.approx(1.25)
    assert sources["pixel_fallback"]["passes"] is False
    none = fdr_report(stats, plate="P", well="A1", k=0, scale=1.0)
    assert not any(row["passes"] for row in decoy_fdr_by_source(none, fdr_max=0.1).values())


def test_the_documented_default_is_the_effective_default():
    resolved = resolve_settings({"ops_decode_preset": "rule_a_s2"}, OPS_DEFAULTS)
    for key in ("ops_decode_pixel_fallback", "ops_pixel_quality"):
        assert resolved[key] == OPS_DEFAULTS[key] == _DEFAULTS[key]
        assert DECODE_PRESETS["rule_a_s2"][key] == OPS_DEFAULTS[key]
    assert OPS_DEFAULTS["ops_decode_pixel_fallback"] is True
    assert "Default True" in OPS_TOOLTIPS["ops_decode_pixel_fallback"]
    assert "Default 0.1" in OPS_TOOLTIPS["ops_pixel_quality"]
    differing = sorted(key for key, value in DECODE_PRESETS["rule_a_s2"].items()
                       if OPS_DEFAULTS.get(key) != value)
    assert differing == []
    assert DECODE_PRESETS["rule_a_s2"] == {key: OPS_DEFAULTS[key]
                                          for key in DECODE_PRESETS["rule_a_s2"]}


def test_old_stamps_keep_the_pixel_fallback_they_ran_with():
    assert S.DEFAULT_CHANGES[1169] == {"ops_decode_pixel_fallback": False,
                                       "ops_pixel_quality": 0.2,
                                       "ops_decode_fdr_per_source": False}
    none = {"plate": "P", "ops_decode_preset": "none"}
    S._fold_older_defaults(none, 1168)
    assert none["ops_decode_pixel_fallback"] is False and none["ops_pixel_quality"] == 0.2
    assert "per_source" not in threshold_settings(
        {**none, "ops_decoy_library_k": 4}, {"decoy_k": 4, "pixel_quality": 0.2,
                                            "pixels": False})
    legacy = {"plate": "P", "ops_decode_preset": "rule_a_s2",
              "ops_decode_pixel_fallback": False, "ops_pixel_quality": 0.2}
    S._fold_older_defaults(legacy, 983)
    resolved = resolve_settings(legacy, OPS_DEFAULTS)
    assert resolved["ops_decode_pixel_fallback"] is True
    assert resolved["ops_pixel_quality"] == 0.1
    chosen = {"plate": "P", "ops_decode_preset": "rule_a_s2",
              "ops_decode_pixel_fallback": False}
    S.record_explicit_keys(chosen)
    assert resolve_settings(chosen, OPS_DEFAULTS)["ops_decode_pixel_fallback"] is False


def test_new_runs_judge_the_sources_apart():
    settings = {"ops_decode_threshold_mode": "auto"}
    out = threshold_settings(settings, {"decoy_k": 4, "pixel_quality": 0.1,
                                        "pixels": True})
    assert out["per_source"] is True
    manual = threshold_settings({"ops_decode_threshold_mode": "manual"},
                                {"decoy_k": 4, "pixel_quality": 0.1, "pixels": True})
    assert "per_source" not in manual


def test_a_decode_without_decoys_is_refused_unless_declared(tmp_path):
    from spacr.ops_engine import DecoysOffError, _require_decoys, run_ops

    _require_decoys({})
    _require_decoys({"ops_decoy_library_k": 4})
    with pytest.raises(DecoysOffError, match="ops_decoys_declared_off"):
        _require_decoys({"ops_decoy_library_k": 0})
    _require_decoys({"ops_decoy_library_k": 0, "ops_decoys_declared_off": True})
    source = tmp_path / "raw"
    source.mkdir()
    with pytest.raises(DecoysOffError):
        run_ops({"genotype_source": str(source), "dst_root": str(tmp_path / "out"),
                 "plate": "P", "ops_decoy_library_k": 0}, phases=("decode",))


def test_old_stamps_without_decoys_still_replay():
    from spacr.ops_engine import _require_decoys

    assert S.DEFAULT_CHANGES[1170] == {"ops_decoys_declared_off": True}
    old = {"plate": "P"}
    S._fold_older_defaults(old, 990)
    assert old["ops_decoy_library_k"] == 0 and old["ops_decoys_declared_off"] is True
    _require_decoys(old)
    new = {"plate": "P"}
    S._fold_older_defaults(new, 1169)
    assert new["ops_decoys_declared_off"] is True
    assert OPS_DEFAULTS["ops_decoys_declared_off"] is False


def test_the_ring_owner_help_and_ledger_agree_with_the_docstring():
    text = OPS_TOOLTIPS["ops_ring_owner"]
    assert "won on every error measure" not in text
    assert "8.5 points" in text and "decoy FDR was unchanged" in text
    assignment = OPS_TOOLTIPS["ops_read_assignment"]
    assert "3.53 %" in assignment and "5.72 %" in assignment and len(assignment) < 600
    assert len(text) < 600
    ledger = (ROOT / "features" / "feature_list"
              / "1152_ring_owner_default_off.txt").read_text(encoding="utf-8")
    assert "figure_D25" in ledger and "89/352" in ledger and "48,634" in ledger
    assert "measurement-only" in ledger


def test_the_six_preset_keys_are_defaults_and_old_stamps_keep_theirs():
    from spacr.ops_decode import NO_RULES
    from spacr.ops_engine import _CHANNEL_REGISTRATION, _SINGLE_READ_QUALITY

    old = {"ops_assign_by_cell_territory": False, "ops_channel_registration": "spots",
           "ops_decode_library_calibration": False, "ops_decode_quality_weighted": False,
           "ops_decode_runner_up": False, "ops_single_read_quality": 0.03}
    assert S.DEFAULT_CHANGES[1171] == old
    assert {key: OPS_DEFAULTS[key] for key in old} == {
        "ops_assign_by_cell_territory": True, "ops_channel_registration": "spots_refine",
        "ops_decode_library_calibration": True, "ops_decode_quality_weighted": True,
        "ops_decode_runner_up": True, "ops_single_read_quality": 0.06}
    assert (_CHANNEL_REGISTRATION, _SINGLE_READ_QUALITY) == ("spots_refine", 0.06)
    assert {key: NO_RULES[key] for key in old} == old
    stamped = {"plate": "P", "ops_decode_preset": "none"}
    S._fold_older_defaults(stamped, 1170)
    assert {key: stamped[key] for key in old} == old
    legacy = {"plate": "P", "ops_decode_preset": "rule_a_s2", **old}
    S._fold_older_defaults(legacy, 980)
    resolved = resolve_settings(legacy, OPS_DEFAULTS)
    assert {key: resolved[key] for key in old} == {key: OPS_DEFAULTS[key] for key in old}
    none = resolve_settings({"ops_decode_preset": "none", "ops_footprint": 3.0}, OPS_DEFAULTS)
    assert {key: none[key] for key in old} == old
    for key in old:
        assert "schema 1171" in OPS_TOOLTIPS[key], key
