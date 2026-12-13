"""Item 1098: decoys are on by default, so a decode reports a false-call rate.

Before, ``ops_decoy_library_k`` was 0 and a production decode wrote
``fdr_per_100`` null. A file stamped before the change replays k 0, and a
decode with k 0 warns loudly and records ``fdr_measurable`` false.
"""
from __future__ import annotations

import json
import logging

import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_decode, ops_settings, settings as S
from spacr.ops_sbs import decoy_library
from tests.test_ops_decode_rule_a_s2_873 import _field

#: The schema row of this item (provisional; renumbered at landing). The only
#: place the number is written; the tests read it.
ROW = 996


def _well(tmp_path, given):
    """Decode the synthetic field under settings and write its reports."""
    guides, evidence = _field()
    # the synthetic field has no SBS cell labels, so the ring rule (1061f default) stays off
    resolved = ops_decode._replay_settings({"ops_pixel_ownership": "nearest_nucleus",
                                            "ops_ring_owner": False, **given})
    rule, library, decoys, crosstalk = ops_decode._cached_rule(
        resolved, guides, read_threshold=315.0, single_read_quality=0.0,
        pixel_quality=0.1)
    matcher, decoy_set = ops_decode.matcher_for(library, decoys)
    calls = ops_decode.field_calls(
        evidence, rule, library, matcher, decoy_set, threshold=315.0,
        footprint=10.0, max_distance=0, min_fraction=0.6,
        single_read_quality=0.0, crosstalk=crosstalk)
    db = str(tmp_path / "ops.db")
    report = ops_decode.write_well_reports(
        db, "P", "A1", [{"site": 0, "rule_a": calls}], rule, [])
    return rule, decoys, report


def test_the_default_is_four_decoys_in_one_place():
    assert ops_settings.OPS_DEFAULTS["ops_decoy_library_k"] == 4
    assert ops_decode._DEFAULTS["ops_decoy_library_k"] == 4
    assert ops_decode.DECOY_SEED == 1
    assert decoy_library(["GTACGT", "CATGCA"], k=2) == \
        decoy_library(["GTACGT", "CATGCA"], k=2, seed=ops_decode.DECOY_SEED)


def test_the_row_holds_the_old_default():
    assert S.DEFAULT_CHANGES[ROW] == {"ops_decoy_library_k": 0}
    assert S.SETTINGS_SCHEMA_VERSION >= ROW


def test_fresh_settings_decode_with_decoys_and_report_a_number(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger=ops_decode.__name__):
        rule, decoys, report = _well(tmp_path, {})
    assert rule["decoy_k"] == 4 and len(decoys) > 0
    assert isinstance(report["fdr_per_100"], float)
    assert report["fdr_measurable"] is True
    assert "fdr_unmeasurable_reason" not in report
    assert not [r for r in caplog.records if "ops_decoy_library_k" in r.getMessage()]


def test_a_file_stamped_before_the_row_replays_k_zero_warns_and_records(tmp_path, caplog):
    # the preset rule_a_s2 set k 4 in that version too; without a preset it was 0
    stamped = {S.SETTINGS_VERSION_KEY: ROW - 1, "ops_decode_preset": "none"}
    with caplog.at_level(logging.WARNING, logger=ops_decode.__name__):
        rule, decoys, report = _well(tmp_path, stamped)
    assert rule["decoy_k"] == 0 and decoys == []
    assert report["fdr_per_100"] is None
    assert report["fdr_measurable"] is False
    assert "ops_decoy_library_k" in report["fdr_unmeasurable_reason"]
    assert any(r.levelno == logging.WARNING and "ops_decoy_library_k" in r.getMessage()
               for r in caplog.records)
    with open(report["paths"]["fdr"], encoding="utf-8") as handle:
        assert json.load(handle)["fdr_measurable"] is False


def test_an_explicit_k_zero_warns(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger=ops_decode.__name__):
        _rule, _decoys, report = _well(tmp_path, {"ops_decoy_library_k": 0, "ops_decoys_declared_off": True})
    assert report["fdr_measurable"] is False
    assert any("ops_decoy_library_k" in r.getMessage() for r in caplog.records)


def test_a_stamp_at_the_row_gets_four():
    resolved = ops_decode._replay_settings({S.SETTINGS_VERSION_KEY: ROW})
    assert resolved["ops_decoy_library_k"] == 4


@pytest.mark.parametrize("mode", ["auto", "dataset"])
def test_an_fdr_dependent_choice_without_decoys_is_refused(mode):
    resolved = ops_decode._replay_settings(
        {"ops_decoy_library_k": 0, "ops_decoys_declared_off": True, "ops_decode_threshold_mode": mode})
    with pytest.raises(ValueError, match="ops_decoy_library_k"):
        ops_decode.threshold_settings(resolved, ops_decode.decode_rule(resolved))


def test_a_manual_replay_with_k_zero_is_not_refused():
    resolved = ops_decode._replay_settings(
        {S.SETTINGS_VERSION_KEY: ROW - 1, "ops_decode_preset": "none",
         "ops_decode_threshold_mode": "manual"})
    assert resolved["ops_decoy_library_k"] == 0
    chosen = ops_decode.threshold_settings(resolved, ops_decode.decode_rule(resolved))
    assert chosen["mode"] == "manual"
    assert chosen["no_decoys"] is True


@pytest.mark.usefixtures("replay_old_settings")
def test_a_revote_with_k_four_matches_against_decoys(ops_e2e_full, tmp_path):
    """The stored-cache revote under the new default reports a number (opt-in e2e)."""
    from pathlib import Path

    import pandas as pd

    from tests.test_ops_e2e_testdata import PLATE, WELL, _run, _settings
    from spacr.ops_engine import _replace_well_rows

    root = ops_e2e_full
    settings = _settings(root, tmp_path)
    settings.update({"n_workers": 1, "ops_store_field_cache": True, "ops_footprint": 3.0,
                     "ops_decoy_library_k": 4})
    db = Path(_run(settings, ["stitch"])["db"])
    objects = pd.read_parquet(root / "reference" / "objects" / "ops_objects.parquet")
    _replace_well_rows(str(db), "ops_objects", objects, PLATE, WELL)
    _run(settings, ["decode"])
    settings["ops_decode_revote"] = True
    revoted = _run(settings, ["decode"])["wells"][WELL]["decode"]
    assert revoted["revote"]["revote"] is True
    assert revoted["fdr"]["fdr_measurable"] is True
    assert revoted["fdr"]["decoy_library_k"] == 4
    assert isinstance(revoted["fdr"]["fdr_per_100"], float)


@pytest.mark.usefixtures("replay_old_settings")
def test_a_k_zero_decode_revoted_with_decoys_and_ring_owner_measures_the_fdr(
        ops_e2e_full, tmp_path):
    """Plate A case: production decoded with k 0; the revote adds decoys (k 4) and
    ring_owner from settings and reports a measured FDR (opt-in e2e)."""
    from pathlib import Path

    import pandas as pd

    from tests.test_ops_e2e_testdata import PLATE, WELL, _run, _settings
    from spacr.ops_engine import _replace_well_rows

    root = ops_e2e_full
    settings = _settings(root, tmp_path)
    settings.update({"n_workers": 1, "ops_store_field_cache": True, "ops_footprint": 3.0,
                     "ops_decoy_library_k": 0, "ops_decoys_declared_off": True, "ops_ring_owner": False,
                     "ops_sbs_cell_method": "watershed"})
    db = Path(_run(settings, ["stitch"])["db"])
    objects = pd.read_parquet(root / "reference" / "objects" / "ops_objects.parquet")
    _replace_well_rows(str(db), "ops_objects", objects, PLATE, WELL)
    first = _run(settings, ["decode"])["wells"][WELL]["decode"]
    assert first["fdr"]["fdr_measurable"] is False
    settings.update({"ops_decode_revote": True, "ops_decoy_library_k": 4,
                     "ops_ring_owner": True})
    revoted = _run(settings, ["decode"])["wells"][WELL]["decode"]
    assert revoted["revote"]["revote"] is True
    assert revoted["fdr"]["fdr_measurable"] is True
    assert revoted["fdr"]["decoy_library_k"] == 4
    assert isinstance(revoted["fdr"]["fdr_per_100"], float)
    assert revoted["decode_rules"]["ring"]["margin"] == 2.0
    stats = pd.read_csv(db.parent / "results" / "ops_decode" / f"field_stats_{WELL}.csv")
    assert stats["ring_admitted"].sum() > 0
