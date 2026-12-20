"""``ops_max_failed_field_share`` is a share of the well, not of one call (item 1214).

A resume attempts the fields that are left, so a few damaged tiles were a
large share of it. The total is now the fields of the well in the tile index,
and the count holds the fields earlier runs left out that are still
unprocessed. A run limited by ``ops_ph_sites`` or ``ops_sites`` is judged on
the selected fields alone.
"""
from __future__ import annotations

import os

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("tifffile")

from spacr import ops_engine                                         # noqa: E402
from tests import test_ops_phenotype_run_v2 as run_v2                # noqa: E402
from tests.test_ops_phenotype_run_v2 import models                   # noqa: E402,F401
from tests.test_ops_raw_exclusion_1214 import (                      # noqa: E402
    _declare, _exclusions, _prepared, _row, _run, _tile, _truncate)

TILES = {1: {site: {"GFP": f"/t/{site}.tif"} for site in range(1281)}}


def _bad(sites, phase="ph_segment", reason="raw_read_error: cut"):
    """One failed-field record per site."""
    return [{"phase": phase, "site": s, "path": f"/t/{s}.tif", "reason": reason} for s in sites]


def _judge(db, sites, attempted, *, phase="ph_segment", reason="raw_read_error: cut",
           settings=None, skipped=()):
    """Record and judge one run of well A1 as ``run_ops`` does; return its counts."""
    settings = settings or {}
    report = {"ph_fields": {"ph_segment": {"missing_skipped": list(skipped)}}}
    kept = ops_engine._stored_exclusions_kept(
        db, "P", "A1", (phase,), ("phenotype",), report, settings)
    failed, rows, _preflight = ops_engine._field_exclusions(
        "P", "A1", _bad(sites, phase, reason), {})
    ops_engine._store_field_exclusions(db, "P", "A1", rows, kept)
    fields = ops_engine._well_fields(settings, (phase,), None, TILES)
    counts, _coverage = ops_engine._exclusion_counts(
        failed, {phase: {"attempted": attempted}}, kept=kept, fields=fields)
    ops_engine._check_failed_field_share(
        settings, "A1", ops_engine._well_failures(failed, kept, fields), counts)
    return counts[phase]


def test_a_resume_with_three_bad_of_twenty_passes_in_a_large_well(tmp_path):
    counts = _judge(str(tmp_path / "measurements.db"), (4, 5, 6), 20)
    assert counts == {"attempted": 20, "failed": 3, "declared": 0, "total": 1281,
                      "total_from": "the fields of the well in the tile index",
                      "share": round(3 / 1281, 6)}


@pytest.mark.parametrize("phase, reason", [
    ("ph_segment", "raw_read_error: cut"),
    ("ph_measure", "no GFP plane")])
def test_three_resumes_that_add_up_to_more_than_the_limit_fail(tmp_path, phase, reason):
    db = str(tmp_path / "measurements.db")
    assert _judge(db, range(5), 100, phase=phase, reason=reason)["failed"] == 5
    assert _judge(db, range(5, 10), 100, phase=phase, reason=reason,
                  skipped=range(5))["failed"] == 10
    with pytest.raises(ValueError) as caught:
        _judge(db, range(10, 15), 100, phase=phase, reason=reason, skipped=range(10))
    message = str(caught.value)
    assert "15 of 1281 fields" in message and "(1.17%)" in message
    assert "the total is the fields of the well in the tile index" in message


def _registration(rejected, total, settings, registered=None):
    """The registration's own check of a well of ``total`` fields; its report."""
    import pandas as pd

    sites = range(total) if registered is None else registered
    table = pd.DataFrame([{
        "site": s, "token": "A594", "target": "DAPI", "route": "direct", "rule": "ncc",
        "method": "excluded" if s in rejected else "bandpass", "ncc_after": 0.1,
        "neighbours": 2} for s in sites])
    report = {"qc": {"status": "pass", "reasons": []}}
    tiles = {1: {site: {} for site in range(total)}}
    ops_engine._ph_exclusion_check(report, table, "A1", settings, tiles)
    return report


def _three_losses(total, settings):
    """Judge one well that lost a field to each of three causes; its counts."""
    tiles = {1: {site: {} for site in range(total)}}
    report = _registration({7}, total, settings)
    records = [*report["failed_fields"], *_bad((3,)),
               *_bad((5,), reason="segmentation failed: no seeds")]
    preflight = {"/t/3.tif": {"well": "A1", "site": 3, "path": "/t/3.tif",
                              "kind": "size_outlier", "source": "preflight",
                              "reason": "cut", "acquisition": "phenotype",
                              "cycle": 1, "channel": "GFP"}}
    failed, _rows_, _hits = ops_engine._field_exclusions("P", "A1", records, preflight)
    phases = ("phenotype", "ph_segment", "ph_measure")
    fields = ops_engine._well_fields(settings, phases, None, tiles)
    counts, _coverage = ops_engine._exclusion_counts(
        failed, {p: {"attempted": total} for p in phases}, fields=fields)
    ops_engine._check_failed_field_share(
        settings, "A1", ops_engine._well_failures(failed, (), fields), counts)
    return report, counts


def test_raw_registration_and_segmentation_losses_add_up_below_the_limit():
    report, counts = _three_losses(400, {})
    assert report["qc"]["status"] == "pass"
    assert (counts["ph_segment"]["failed"], counts["ph_segment"]["total"]) == (3, 400)
    assert (counts["phenotype"]["failed"], counts["phenotype"]["total"]) == (1, 400)


def test_raw_registration_and_segmentation_losses_add_up_above_the_limit():
    """Three of 200 fields are 1.5 %; the registration (0.5 %) and the other two (1 %) pass alone."""
    assert _registration({7}, 200, {})["qc"]["status"] == "pass"
    with pytest.raises(ValueError, match=r"ph_segment: 3 of 200 fields.*\(1\.50%\)") as caught:
        _three_losses(200, {})
    assert "registration rejected" in str(caught.value)


def test_a_registration_is_judged_on_the_well_in_a_resume_and_on_the_selection_in_a_pilot():
    resumed = _registration({7}, 200, {}, registered=range(5, 25))
    assert resumed["qc"]["status"] == "pass" and resumed["fields_attempted"] == 20
    pilot = {"ops_ph_sites": "5-9"}
    failed = _registration({7, 100}, 200, pilot)
    assert failed["qc"]["status"] == "fail"
    [reason] = failed["qc"]["reasons"]
    assert "1 of 5 fields" in reason and "selected by ops_ph_sites" in reason
    assert _registration({100}, 200, pilot)["qc"]["status"] == "pass"


def test_a_run_counts_a_raw_a_registration_and_a_segmentation_loss_together(
        tmp_path, models, monkeypatch):
    """Six fields: 2 is cut, 4 fails while it is segmented, 9 has no accepted neighbour."""
    import numpy as np

    def pairs(paths, inventory, spec, unreadable, only=None):
        ok = "Site-9" not in paths["GFP"]
        if only is not None:
            return {token: 0.1 for token in only}
        ncc = 0.9 if ok else 0.1
        return {"shape": (run_v2.SIZE, run_v2.SIZE), "pairs": {"GFP": {
            "raw_dy": 0.0, "raw_dx": 0.0, "ncc_before": ncc, "ncc_after": ncc,
            "spread": np.nan, "route": "direct", "method": "bandpass",
            "rule": "bandpass_ncc>=0.5", "accepted": ok, "direct": (0.0, 0.0, ncc),
            "tried": [("bandpass", ncc, ok)], "offcentre_residual": np.nan}}}

    load = ops_engine._load_tiff

    def broken(path, *args, **kwargs):
        if "Site-4" in str(path):
            raise RuntimeError("no image")
        return load(path, *args, **kwargs)

    monkeypatch.setattr(ops_engine, "_ph_site_pairs", pairs)
    monkeypatch.setattr(ops_engine, "_load_tiff", broken)
    settings = {"ops_ph_register_files": "ncc", "ops_ph_register_riders": {"AF750": "GFP"},
                "ops_ph_register_min_accepted": 0.5}
    for name, limit in (("below", 0.5), ("above", 0.4)):
        root = _prepared(tmp_path / name, sites=(0, 1, 2, 3, 4, 9))
        _truncate(_tile(root, 2))
        if name == "below":
            report = _run(root, ops_max_failed_field_share=limit, **settings)["wells"]["A1"]
            counts = report["failed_field_counts"]
            assert (counts["ph_segment"]["failed"], counts["ph_segment"]["total"]) == (3, 6)
            assert (counts["phenotype"]["failed"], counts["phenotype"]["total"]) == (1, 6)
            assert {r["site"]: r["kind"] for r in report["failed_fields"]
                    if r["phase"] != "ph_measure"} == {
                        2: "size_outlier", 4: "unreadable", 9: "registration_rejected"}
        else:
            with pytest.raises(ValueError, match=r"ph_segment: 3 of 6 fields"):
                _run(root, ops_max_failed_field_share=limit, **settings)


def test_a_selected_subset_is_judged_on_its_own_fields(tmp_path):
    db = str(tmp_path / "measurements.db")
    _judge(db, (100, 101, 102), 1281)
    pilot = {"ops_ph_sites": "0-4"}
    with pytest.raises(ValueError, match="5 of 5 fields.*selected by ops_ph_sites"):
        _judge(db, range(5), 5, settings=pilot)
    counts = _judge(db, (), 5, settings=pilot)
    assert (counts["failed"], counts["total"], counts["share"]) == (0, 5, 0.0)
    assert len(_rows(db)) == 3


def _rows(db):
    """The stored exclusion rows of the test well."""
    return ops_engine._well_rows(db, "ops_field_exclusions", "P", "A1")


def test_sequencing_phases_use_the_sequencing_tiles_and_ops_sites():
    sbs = {1: {0: {}, 1: {}, 2: {}}, 2: {1: {}, 2: {}, 3: {}}}
    whole = ops_engine._well_fields({}, ("decode", "ph_segment"), sbs, TILES)
    assert whole["decode"]["sites"] == {0, 1, 2, 3} and len(whole["ph_segment"]["sites"]) == 1281
    some = ops_engine._well_fields({"ops_sites": "1,2"}, ("decode",), sbs, None)
    assert some["decode"]["sites"] == {1, 2}
    assert some["decode"]["from"] == "the fields selected by ops_sites"
    assert ops_engine._well_fields({}, ("decode",), None, TILES) == {}


def test_a_refill_is_judged_on_the_whole_well():
    """A refill sets ``ops_ph_sites`` to the fields it repairs; that is no chosen subset."""
    token = ops_engine._REFILL_SITES.set({"phenotype": {1, 2}})
    try:
        fields = ops_engine._well_fields({"ops_ph_sites": "1,2"}, ("ph_segment",), None, TILES)
    finally:
        ops_engine._REFILL_SITES.reset(token)
    assert len(fields["ph_segment"]["sites"]) == 1281 and not fields["ph_segment"]["selected"]


def _forget(root, site):
    """Remove the mask and the cell table of one field, as if it was never run."""
    os.remove(root / "run" / "A1" / "phenotype_masks" / f"site-{site}.npz")
    os.remove(root / "run" / "A1" / "phenotype_cells" / f"site-{site}.parquet")


def test_a_run_counts_the_fields_of_earlier_runs_until_they_are_repaired(tmp_path, models):
    """Six fields: one lost, a resume loses a second, a repair brings the count back to one."""
    root = _prepared(tmp_path / "well")
    whole = {}
    for site in (2, 4):
        with open(_tile(root, site), "rb") as handle:
            whole[site] = handle.read()
    _truncate(_tile(root, 2))
    _run(root, ops_max_failed_field_share=0.2)
    _forget(root, 4)
    _truncate(_tile(root, 4))
    with pytest.raises(ValueError) as caught:
        _run(root, ops_max_failed_field_share=0.2)
    message = str(caught.value)
    assert "ph_segment: 2 of 6 fields" in message and "(33.33%)" in message
    assert _tile(root, 2) in message and _tile(root, 4) in message
    with open(_tile(root, 2), "wb") as handle:
        handle.write(whole[2])
    report = _run(root, ops_max_failed_field_share=0.2)["wells"]["A1"]
    assert report["failed_field_counts"]["ph_segment"]["failed"] == 1
    assert [r["site"] for r in _exclusions(root)] == [4]


def test_a_resume_whose_only_field_is_bad_passes_within_the_share_of_the_well(tmp_path, models):
    root = _prepared(tmp_path / "resume")
    _run(root)
    _forget(root, 4)
    _truncate(_tile(root, 4))
    report = _run(root, ops_max_failed_field_share=0.2)["wells"]["A1"]
    assert report["failed_field_counts"]["ph_segment"] == {
        "attempted": 1, "failed": 1, "declared": 0, "total": 6,
        "total_from": "the fields of the well in the tile index", "share": round(1 / 6, 6)}


def test_a_failing_pilot_of_two_fields_fails_in_a_run(tmp_path, models):
    root = _prepared(tmp_path / "pilot")
    for site in (0, 1):
        _truncate(_tile(root, site))
    with pytest.raises(ValueError, match="2 of 2 fields.*selected by ops_ph_sites"):
        _run(root, ops_ph_sites="0,1", ops_max_failed_field_share=0.5)


def test_declared_files_of_an_earlier_run_stay_out_of_the_share(tmp_path, models):
    root = _prepared(tmp_path / "declared")
    for site in (1, 3):
        _truncate(_tile(root, site))
    listed = _declare(root, [_row(1), _row(3)])
    _run(root, ops_raw_exclusions_file=listed)
    counts = _run(root, ops_raw_exclusions_file=listed)["wells"]["A1"]["failed_field_counts"]
    assert (counts["ph_segment"]["failed"], counts["ph_segment"]["declared"]) == (0, 2)


def test_a_field_without_its_measured_reimage_counts_in_the_share_of_the_well(tmp_path, models):  # noqa: F811
    """Kind ``absent`` (item 1212c): counted once, of the fields of the well, and again on a resume."""
    import json

    from tests import test_ops_reimaged_channel_layouts as layouts

    missing = ["GFP/20X_P_A1_GFP_Site-1.tif"]
    layouts._run(tmp_path, layouts.RE_IMAGED[1], missing, ops_max_failed_field_share=0.5)
    run = tmp_path / "run"
    report = json.loads((run / "A1" / "ops_report.json").read_text())
    count = report["failed_field_counts"]["ph_segment"]
    assert (count["failed"], count["total"], count["declared"], count["share"]) == (1, 2, 0, 0.5)
    assert count["total_from"] == "the fields of the well in the tile index"
    record = _exclusions(tmp_path)[0]
    assert record["kind"] == "absent" and record["site"] == 1
    fields = ops_engine._well_fields({}, ("ph_segment",), None, TILES)
    lost = [{"phase": "ph_register", "site": 2, "path": None, "kind": "registration_rejected"}]
    counts, _coverage = ops_engine._exclusion_counts(
        [], {"ph_segment": {"attempted": 3}}, kept=[dict(record, phase="ph_segment"), *lost], fields=fields)
    assert counts["ph_segment"]["failed"] == 2 and counts["ph_segment"]["total"] == 1281


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
