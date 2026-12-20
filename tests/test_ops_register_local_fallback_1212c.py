"""Item 1212c: the shift of a rejected phenotype field, and what fails a well.

The fields of the synthetic well have a shift that drifts with the site
number, as a wave that no plane over their position fits, with 2 % of the fields
rejected. An accepted field keeps its own shift; a rejected one takes the
median of the accepted fields beside it in site order, corrected with the
gradient of the position model; a field without such a neighbour is left out
of every phenotype output. The rule of schema 1175
(a model of shift against position) refuses the same well.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("skimage")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from spacr.ops_store import read_table, write_table
from spacr.settings import DEFAULT_CHANGES, _fold_older_defaults
from tests import test_ops_phenotype_run_v2 as run_v2
from tests.test_ops_phenotype_run_v2 import models  # noqa: F401

PLATE = "P_1212C"
TABLE = "ops_phenotype_registration"
COUNT = 400
REJECTED = (17, 60, 111, 112, 190, 255, 301, 388)
OLD = {"ops_ph_register_fallback": "model"}


def _truth(count=COUNT):
    """A wave of 9 and 6 px over the site number, five raster rows long: no plane over position fits it."""
    t = 2 * np.pi * np.arange(count) / 100
    return np.column_stack([-30 + 9 * np.sin(t), 12 + 6 * np.cos(t)])


def _raster(rows=20, side=20):
    """Centres of a serpentine raster in site order, 1300 sequencing px (2600 phenotype px) apart."""
    row = np.repeat(np.arange(rows), side)
    column = np.tile(np.arange(side), rows)
    column = np.where(row % 2, side - 1 - column, column)
    return np.column_stack([row, column]) * 1300.0


def _well(tmp_path, monkeypatch, rejected=REJECTED, count=COUNT, wrong=None, residual=0.3,
          truth=None, centres=None, weak=None):
    """A DAPI and an A594 file per field; the estimates are given, no image is read.

    ``weak`` is ``site -> (ncc, offset from the truth)``.
    """
    rng = np.random.default_rng(1212)
    truth = _truth(count) if truth is None else truth
    raw = truth + rng.normal(0, 0.2, truth.shape)
    raw[list(rejected)] = rng.uniform(-200, 200, (len(rejected), 2))
    for site, shift in (wrong or {}).items():
        raw[site] = shift
    weak = weak or {}
    for site, (_ncc, offset) in weak.items():
        raw[site] = truth[site] + offset
    files = {s: {"DAPI": f"/x/d{s}.tif", "A594": f"/x/a{s}.tif", "AF750": f"/x/f{s}.tif"}
             for s in range(count)}
    site_of = {f["A594"]: s for s, f in files.items()}

    def pairs(paths, inventory, spec, unreadable, only=None):
        site = site_of[paths["A594"]]
        if only is not None:
            return {token: 0.3 for token in only}
        ok = site not in rejected and site not in weak
        ncc = weak[site][0] if site in weak else 0.65 if ok else 0.1
        record = {"raw_dy": raw[site, 0], "raw_dx": raw[site, 1], "ncc_before": 0.0,
                  "ncc_after": ncc, "spread": np.nan, "route": "direct",
                  "method": "bandpass", "rule": "bandpass_ncc>=0.5", "accepted": ok,
                  "direct": (0.0, 0.0, ncc), "tried": [("bandpass", ncc, ok)],
                  "offcentre_residual": residual if ok else np.nan}
        return {"shape": (2960, 2960), "pairs": {"A594": record}}

    monkeypatch.setattr(ops_engine, "_ph_site_pairs", pairs)
    if centres is None:
        centres = _raster()[:count]
    frame = pd.DataFrame({"plate": PLATE, "well": "A1", "site": range(count),
                          "centre_y": centres[:, 0], "centre_x": centres[:, 1], "sbs_site": 0,
                          "is_anchor": [int(s == 0) for s in range(count)]})
    db = str(tmp_path / "measurements.db")
    write_table(db, "ops_phenotype",
                ops_engine._ph_transform_columns(frame, 0.5, 0.0, (2960, 2960)))
    return db, {1: files}, truth, raw


def _register(db, index, **extra):
    return ops_engine._ph_register_well_files(db, PLATE, "A1", index, extra)


def _a594(db):
    table = read_table(db, TABLE)
    return table[table["token"] == "A594"].sort_values("site").set_index("site")


def test_a_drift_by_site_number_passes_and_rejected_fields_recover_the_truth(
        tmp_path, monkeypatch):
    db, index, truth, raw = _well(tmp_path, monkeypatch)
    report = _register(db, index)
    table = _a594(db)
    kept = [s for s in range(COUNT) if s not in REJECTED]
    assert report["qc"]["status"] == "pass", report["qc"]["reasons"]
    np.testing.assert_array_equal(table.loc[kept, ["dy", "dx"]].to_numpy(float), raw[kept])
    gone = list(REJECTED)
    assert (table.loc[gone, "method"] == "local_corrected").all()
    local = np.hypot(*(table.loc[gone, ["dy", "dx"]].to_numpy(float) - truth[gone]).T)
    model = np.hypot(*(table.loc[gone, ["fit_dy", "fit_dx"]].to_numpy(float) - truth[gone]).T)
    assert local.max() <= 0.6
    assert np.median(model) > 5 * np.median(local)
    assert not table["linear_applied"].any()
    qc = report["qc"]["tokens"]["A594"]
    assert qc["accepted"] == COUNT - len(gone) and qc["local_corrected_fields"] == len(gone)
    assert qc["excluded_fields"] == 0 and qc["far_from_neighbours"] == 0
    assert any("do not follow the position model" in w for w in qc["warnings"])
    assert report["field_order"] == "site number"
    assert _register(db, index)["resumed"] == COUNT


ROW_ENDS = (39, 80, 159, 200, 279, 320)
LIMIT_PX = 3.0


@pytest.mark.parametrize("mrad", [0.0, 1.75])
def test_row_ends_of_a_rotated_raster_need_the_gradient_of_the_model(tmp_path, monkeypatch, mrad):
    """The neighbours of a row end lie on one side of it: the plain median is off by 1.5 steps of rotation."""
    centres = _raster()
    place = 2.0 * (centres - centres.mean(axis=0))
    truth = np.array([-12.0, 7.0]) + 1e-3 * mrad * np.column_stack([-place[:, 1], place[:, 0]])
    db, index, truth, raw = _well(tmp_path, monkeypatch, rejected=ROW_ENDS,
                                  truth=truth, centres=centres)
    report = _register(db, index)
    table, gone = _a594(db), list(ROW_ENDS)
    assert report["qc"]["status"] == "pass", report["qc"]["reasons"]
    assert (table.loc[gone, "method"] == "local_corrected").all()
    keep = ~np.isin(np.arange(COUNT), gone)
    plain = ops_engine._ph_local_shifts(range(COUNT), raw, keep, 2)[gone]
    applied = table.loc[gone, ["dy", "dx"]].to_numpy(float)
    off = np.hypot(*(applied - truth[gone]).T)
    plain_off = np.hypot(*(plain - truth[gone]).T)
    assert off.max() <= 0.6
    if mrad:
        assert plain_off.min() > LIMIT_PX
        assert table["linear_applied"].all()
    else:
        assert np.abs(applied - plain).max() <= 0.1
        assert not table["linear_applied"].any()


@pytest.mark.parametrize("count, line", [(40, True), (5, False)])
def test_without_a_fitted_model_the_plain_median_is_used_and_named(
        tmp_path, monkeypatch, count, line):
    """Fields on one line, or fewer than six accepted, allow no fit."""
    centres = np.column_stack([np.zeros(count), np.arange(count) * 1300.0]) if line else None
    db, index, _truth_, raw = _well(tmp_path, monkeypatch, rejected=(2,), count=count,
                                    centres=centres)
    report = _register(db, index, ops_ph_register_min_accepted=0.5)
    row = _a594(db).loc[2]
    assert row["method"] == "local_median" and not np.isfinite(row["fit_dy"])
    np.testing.assert_allclose([row["dy"], row["dx"]], np.median(raw[[0, 1, 3, 4]], axis=0))
    qc = report["qc"]["tokens"]["A594"]
    assert (qc["local_median_fields"], qc["local_corrected_fields"]) == (1, 0)


def test_weak_estimates_are_kept_only_above_the_floor_and_beside_their_neighbours(
        tmp_path, monkeypatch):
    """Weak and right: own shift. Weak and wrong, or below the floor: the shift of the neighbours."""
    floor = ops_engine._PH_REGISTER_WEAK_NCC
    above, below = (floor + 0.5) / 2, floor - 0.02
    weak = {50: (above, (1.0, -1.0)), 51: (floor, (-0.5, 0.5)), 150: (above, (2.6, 0.0)),
            250: (below, (1.0, -1.0))}
    db, index, truth, raw = _well(tmp_path, monkeypatch, rejected=(), weak=weak)
    report = _register(db, index)
    table, qc = _a594(db), report["qc"]["tokens"]["A594"]
    assert table.loc[[50, 51], "method"].tolist() == ["own_weak"] * 2
    np.testing.assert_allclose(table.loc[[50, 51], ["dy", "dx"]].to_numpy(float), raw[[50, 51]])
    assert (table.loc[[50, 51], "fallback"] == 0).all()
    assert table.loc[[150, 250], "method"].tolist() == ["local_corrected"] * 2
    assert (table.loc[[150, 250], "fallback"] == 1).all()
    off = table.loc[[150, 250], ["dy", "dx"]].to_numpy(float) - truth[[150, 250]]
    assert np.hypot(*off.T).max() <= 0.6
    assert qc["accepted"] == COUNT - 2 and qc["own_weak_fields"] == 2
    assert qc["weak_disagreeing_sites"] == [150]
    assert any("ops_ph_register_weak_ncc" in w for w in qc["warnings"])
    assert report["files"]["A594"]["methods"] == {"bandpass": COUNT - 4, "own_weak": 2}
    assert "resumed" in _register(db, index)
    raised = _register(db, index, ops_ph_register_weak_ncc=0.49)
    assert "resumed" not in raised
    assert raised["qc"]["tokens"]["A594"]["own_weak_fields"] == 0


def test_weak_fields_do_not_confirm_one_another(tmp_path, monkeypatch):
    """Five weak fields that agree: the middle one has no field above 0.5 within 2 and is left out."""
    weak = {s: (0.45, (0.0, 0.0)) for s in range(98, 103)}
    db, index, _truth_, _raw = _well(tmp_path, monkeypatch, rejected=(), weak=weak)
    _register(db, index)
    methods = _a594(db)["method"]
    assert methods[100] == "excluded"
    assert (methods[[98, 99, 101, 102]] == "own_weak").all()


def test_the_old_rule_keeps_no_weak_estimate(tmp_path, monkeypatch):
    centres = _raster()
    db, index, _truth_, _raw = _well(
        tmp_path, monkeypatch, rejected=(), weak={50: (0.45, (0.0, 0.0))},
        truth=np.tile([-12.0, 7.0], (COUNT, 1)), centres=centres)
    _register(db, index, **OLD)
    assert _a594(db).loc[50, "method"] == "model"


def test_the_constant_part_of_the_model_cancels():
    sites, keep = np.arange(6), np.array([1, 1, 0, 1, 1, 1], bool)
    raw = np.arange(12, dtype=float).reshape(6, 2) ** 1.5
    model = np.column_stack([np.arange(6) * 2.0, np.arange(6) * -1.0])
    moved = ops_engine._ph_local_shifts(sites, raw, keep, 2, model + [1000.0, -500.0])
    np.testing.assert_allclose(moved, ops_engine._ph_local_shifts(sites, raw, keep, 2, model))
    far = ops_engine._ph_local_shifts([0, 10], raw[:2], np.array([True, False]), 2, model[:2])
    assert np.isnan(far[1]).all()


def test_the_rule_of_schema_1175_refuses_the_same_well(tmp_path, monkeypatch):
    db, index, _truth_, _raw = _well(tmp_path, monkeypatch)
    with pytest.raises(ops_engine.PhenotypeRegistrationError, match="from the shift model"):
        _register(db, index, **OLD)
    assert DEFAULT_CHANGES[1176] == {"ops_ph_register_fallback": "model"}
    old = {"plate": "P"}
    _fold_older_defaults(old, 1175)
    assert old["ops_ph_register_fallback"] == "model"
    report = _register(db, index)
    assert "resumed" not in report and report["qc"]["status"] == "pass"


def test_the_rider_takes_the_shift_of_its_file_and_is_in_the_report(tmp_path, monkeypatch):
    db, index, _truth_, _raw = _well(tmp_path, monkeypatch)
    report = _register(db, index)
    table = read_table(db, TABLE)
    rider = table[table["token"] == "AF750"].sort_values("site").set_index("site")
    assert len(rider) == COUNT and (rider["route"] == "rides:A594").all()
    np.testing.assert_array_equal(rider[["dy", "dx"]].to_numpy(),
                                  _a594(db)[["dy", "dx"]].to_numpy())
    assert report["tokens"]["AF750"] == {"rides": "A594", "fields": COUNT, "status": "pass"}


def test_an_accepted_wrong_peak_is_reported_and_keeps_its_shift(tmp_path, monkeypatch):
    db, index, _truth_, _raw = _well(tmp_path, monkeypatch, wrong={200: (80.0, -70.0)})
    qc = _register(db, index)["qc"]
    assert qc["status"] == "pass"
    assert qc["tokens"]["A594"]["far_sites"] == [200]
    assert any("keeps its own shift" in w for w in qc["tokens"]["A594"]["warnings"])
    row = _a594(db).loc[200]
    assert (row["dy"], row["dx"]) == (80.0, -70.0) and row["local_distance"] > 100


def test_under_nine_tenths_accepted_fails_the_well(tmp_path, monkeypatch):
    db, index, _truth_, _raw = _well(tmp_path, monkeypatch, rejected=tuple(range(0, COUNT, 9)))
    with pytest.raises(ops_engine.PhenotypeRegistrationError,
                       match=r"accepted fraction 0\.88\d < 0\.9 \(ops_ph_register_min_accepted\)"):
        _register(db, index)


def test_a_large_off_centre_residual_fails_the_well(tmp_path, monkeypatch):
    db, index, _truth_, _raw = _well(tmp_path, monkeypatch, residual=4.0)
    with pytest.raises(ops_engine.PhenotypeRegistrationError,
                       match="median off-centre residual 4.00 px > 2 px"):
        _register(db, index)


def test_one_isolated_field_is_left_out_and_the_well_passes(tmp_path, monkeypatch):
    """Sites 98 to 102 rejected: 98, 99, 101 and 102 have a neighbour within 2, 100 has none."""
    gone = (98, 99, 100, 101, 102)
    db, index, _truth_, _raw = _well(tmp_path, monkeypatch, rejected=gone)
    (tmp_path / "A1").mkdir()
    report = ops_engine._ph_registered_or_reported(db, PLATE, "A1", index, {}, str(tmp_path))
    table = _a594(db)
    assert report["qc"]["status"] == "pass" and report["fields_attempted"] == COUNT
    assert table.loc[100, "method"] == "excluded" and not np.isfinite(table.loc[100, "dy"])
    assert (table.loc[[98, 99, 101, 102], "method"] == "local_corrected").all()
    [record] = read_table(db, "ops_field_exclusions").to_dict("records")
    assert (record["phase"], record["site"], record["kind"],
            record["source"]) == ("phenotype", 100, "registration_rejected", "runtime")
    assert pd.isna(record["path"]) and record["reason"].startswith("registration rejected")
    assert "no accepted field within 2 site numbers" in record["reason"]
    assert list(ops_engine._ph_missing_fields(str(tmp_path), "A1")) == [100]
    assert 100 not in ops_engine._ph_field_transforms(db, PLATE, "A1", {})
    ops_engine._ph_registered_or_reported(
        db, PLATE, "A1", index, {"ops_ph_register_neighbours": 3}, str(tmp_path))
    assert read_table(db, "ops_field_exclusions").empty
    assert ops_engine._ph_missing_fields(str(tmp_path), "A1") == {}


def test_more_excluded_fields_than_the_share_fail_the_well(tmp_path, monkeypatch):
    gone = tuple(s for start in (20, 80, 140, 200, 260) for s in range(start, start + 5))
    db, index, _truth_, _raw = _well(tmp_path, monkeypatch, rejected=gone)
    with pytest.raises(ops_engine.PhenotypeRegistrationError,
                       match=r"5 of 400 fields were left out.*\(1\.25%\).*"
                             r"ops_max_failed_field_share 0\.01"):
        ops_engine._ph_registered_or_reported(db, PLATE, "A1", index, {}, str(tmp_path))
    with open(tmp_path / "A1" / "ops_report.json", encoding="utf-8") as handle:
        assert json.load(handle)["ph_secondary"]["status"] == "fail"
    assert sorted(read_table(db, "ops_field_exclusions")["site"]) == [22, 82, 142, 202, 262]


def test_the_off_centre_residual_reads_other_pixels_and_cancels_a_rotation():
    from scipy.ndimage import affine_transform, gaussian_filter

    rng = np.random.default_rng(3)
    size, window = 900, 400
    scene = gaussian_filter(rng.normal(size=(size, size)), 2.0).astype(np.float32)
    turn = np.array([[np.cos(0.002), -np.sin(0.002)], [np.sin(0.002), np.cos(0.002)]])
    middle = np.array([size / 2, size / 2])
    moving = affine_transform(scene, turn, offset=middle - turn @ middle + turn @ [4.0, -3.0],
                              order=1, mode="reflect")
    found = ops_engine._ph_pair_estimate(scene, moving, window)
    own = (found["raw_dy"], found["raw_dx"])
    assert np.abs(np.array(own) - [4.0, -3.0]).max() <= 0.3
    assert ops_engine._ph_offcentre_residual(scene, moving, window, own, 0.5) <= 0.3
    wrong = (own[0] + 9.0, own[1])
    assert ops_engine._ph_offcentre_residual(scene, moving, window, wrong, 0.5) > 8.0
    blind = scene.copy()
    blind[:250], blind[-250:] = rng.normal(size=(2, 250, size))
    assert np.isnan(ops_engine._ph_offcentre_residual(scene, blind, window, own, 0.5))
    assert np.isnan(ops_engine._ph_offcentre_residual(scene, moving, 800, own, 0.5))


@pytest.mark.parametrize("key, value", [
    ("ops_ph_register_fallback", "nearest"), ("ops_ph_register_neighbours", 0),
    ("ops_ph_register_weak_ncc", 1.2), ("ops_ph_register_min_accepted", 1.5),
    ("ops_ph_register_max_residual", 0)])
def test_bad_values_are_refused_by_name(key, value):
    with pytest.raises(ValueError, match=key):
        ops_engine._ph_register_spec({key: value})


SITES = (0, 1, 9)


def test_an_excluded_field_is_in_no_phenotype_output_and_is_not_joined_to_a_genotype(
        tmp_path, models, monkeypatch):
    """Site 9 has sequencing nuclei with guides under it, and no registration."""
    run_v2._write_tiles(tmp_path / "tiles", sites=SITES)
    for name in ("all", "run"):
        (tmp_path / name).mkdir()
        run_v2._placed(str(tmp_path / name / "measurements.db"), sites=SITES)
    run_v2._run(tmp_path, ("ph_segment", "ph_measure"), dst_root=str(tmp_path / "all"))
    every = pd.read_parquet(ops_engine._ph_cells_path(str(tmp_path / "all"), "A1"))
    assert set(every["site"]) == set(SITES)

    accept = []

    def pairs(paths, inventory, spec, unreadable, only=None):
        ok = "Site-9" not in paths["GFP"] or "Site-9" in accept
        if only is not None:
            return {token: 0.1 for token in only}
        ncc = 0.9 if ok else 0.1
        return {"shape": (run_v2.SIZE, run_v2.SIZE), "pairs": {"GFP": {
            "raw_dy": 0.0, "raw_dx": 0.0, "ncc_before": ncc, "ncc_after": ncc,
            "spread": np.nan, "route": "direct", "method": "bandpass",
            "rule": "bandpass_ncc>=0.5", "accepted": ok, "direct": (0.0, 0.0, ncc),
            "tried": [("bandpass", ncc, ok)], "offcentre_residual": np.nan}}}

    monkeypatch.setattr(ops_engine, "_ph_site_pairs", pairs)
    run, nas = tmp_path / "run", tmp_path / "nas"
    db = str(run / "measurements.db")
    settings = {"ops_ph_register_files": "ncc", "ops_ph_register_riders": {"AF750": "GFP"},
                "ops_ph_register_min_accepted": 0.5, "ops_max_failed_field_share": 0.5}
    out = run_v2._run(tmp_path, ("ph_segment", "ph_measure"), **settings)
    report = out["wells"]["A1"]
    assert report["ph_fields"]["ph_segment"]["segmented"] == 2
    assert [(r["phase"], r["site"], r["kind"]) for r in report["failed_fields"]] == [
        ("phenotype", 9, "registration_rejected")]
    [stored] = read_table(db, "ops_field_exclusions").to_dict("records")
    assert (stored["phase"], stored["site"], stored["kind"], stored["source"]) == (
        "phenotype", 9, "registration_rejected", "runtime")
    assert stored["reason"].startswith("registration rejected: ")
    assert report["failed_field_counts"]["phenotype"] == {
        "attempted": 3, "failed": 1, "declared": 0, "share": round(1 / 3, 6), "total": 3,
        "total_from": "the fields of the well in the tile index"}
    assert report["failed_field_counts"]["ph_segment"]["failed"] == 1
    assert report["field_coverage"]["phenotype"]["analysed"] == 2
    assert "failed_fields" not in report.get("phenotype", {})
    assert not (run / "A1" / "phenotype_masks" / "site-9.npz").exists()
    assert not (run / "A1" / "phenotype_cells" / "site-9.parquet").exists()
    cells = pd.read_parquet(ops_engine._ph_cells_path(str(run), "A1"))
    assert set(cells["site"]) == {0, 1}

    run_v2._sequencing(db, tmp_path, every)
    assert len(read_table(db, "ops_objects")) == len(every) == 12
    out = run_v2._run(tmp_path, run_v2.FULL, ops_merged_root=str(nas),
                      ops_crop_control_fraction=0.0, ops_crop_masks=True,
                      ops_ph_measure_gpu=False, ops_crop_size=96, crop_margin_px=None,
                      **settings)
    links = read_table(db, "ops_merge")
    assert len(links) and set(links["site"]) == {0, 1}
    assert out["wells"]["A1"]["ph_merged"]["written"] == 2
    assert not os.path.exists(ops_engine._ph_merged_path(str(nas), run_v2.PLATE, "A1", 9))
    assert out["ph_tables"]["rows"]["cell"] == 8 and out["ph_tables"]["rows"]["image"] == 2
    outputs = ops_engine.read_ops_output(out["aggregate"]["outputs"], "cells")
    assert set(outputs["site"]) == {0, 1}
    assert out["ph_crops"]["wells"]["A1"]["crops"] == 8
    assert set(read_table(db, "ops_field_exclusions")["site"]) == {9}
    assert list(ops_engine._ph_missing_fields(str(run), "A1")) == [9]

    accept.append("Site-9")
    ops_engine._replace_well_rows(
        db, TABLE, read_table(db, TABLE).query("site != 9"), run_v2.PLATE, "A1",
        allow_nulled=("dy", "dx", "ncc_applied", "fit_dy", "fit_dx", "fit_residual",
                      "gradient_px", "local_dy", "local_dx", "local_distance",
                      "offcentre_residual"))
    back = run_v2._run(tmp_path, ("ph_segment", "ph_measure"), **settings)["wells"]["A1"]
    assert back["failed_fields"] == [] and back["ph_fields"]["ph_segment"]["segmented"] == 1
    assert set(pd.read_parquet(ops_engine._ph_cells_path(str(run), "A1"))["site"]) == set(SITES)
    assert read_table(db, "ops_field_exclusions").empty
    assert ops_engine._ph_missing_fields(str(run), "A1") == {}
    coverage = read_table(db, "ops_field_coverage").set_index("phase")
    assert coverage.loc["phenotype", "fields_analysed"] == 3
    assert coverage.loc["ph_segment", "fields_analysed"] == 3


PLATE_B = {"phenotype": "DAPI,GFP,A594", "phenotype_af750": "AF750", "register_on": "A594"}
PLATE_B_SHIFTS = {0: (62.3, 11.6), 640: (-27.8, 35.2), 1280: (-126.9, 44.4)}


def _plate_b(tmp_path, monkeypatch, **extra):
    """Synthetic Funk plate B layout of item 1212, its folders renamed to ``PLATE_B``; no second channel is named."""
    from tests import test_ops_file_registration_1212 as funk

    db, index = funk._two_acquisitions(tmp_path, second_folder="phenotype_af750", via=True)
    (tmp_path / "primary").rename(tmp_path / "phenotype")
    for paths in index[1].values():
        for token, path in paths.items():
            paths[token] = path.replace(f"{os.sep}primary{os.sep}", f"{os.sep}phenotype{os.sep}")
    return funk, db, index, dict(funk.SETTINGS, ops_ph_acquisitions=PLATE_B, **extra)


@pytest.mark.parametrize("extra", [{}, {"ops_ph_secondary_channels": "AF750"}])
def test_a_rider_takes_the_transform_of_its_own_acquisition(tmp_path, monkeypatch, extra):
    funk, db, index, settings = _plate_b(tmp_path, monkeypatch, **extra)
    ops_engine._ph_register_well_files(db, funk.PLATE, "A1", index, settings)
    table = funk._table(db)
    part = {t: table[table["token"] == t].set_index("site") for t in ("A594", "A594@1", "AF750")}
    assert (part["AF750"]["route"] == "rides:A594@1").all()
    values = ["dy", "dx", "m11", "m12", "m21", "m22"]
    np.testing.assert_array_equal(part["AF750"][values], part["A594@1"][values])
    apart = np.hypot(*(part["AF750"][["dy", "dx"]] - part["A594"][["dy", "dx"]]).to_numpy().T)
    assert apart.min() > 5.0
    read = ops_engine._ph_field_transforms(db, funk.PLATE, "A1", settings)
    moves = ops_engine._ph_channel_transforms(read[0], extra and ["AF750"], index[1][0])
    assert (moves["AF750"]["dy"], moves["AF750"]["dx"]) == tuple(
        part["A594@1"].loc[0, ["dy", "dx"]])
    assert (moves["A594"]["dy"], moves["A594"]["dx"]) == tuple(part["A594"].loc[0, ["dy", "dx"]])


@pytest.mark.parametrize("settings", [
    {"ops_ph_acquisitions": PLATE_B},
    {"ops_ph_acquisitions": PLATE_B, "ops_ph_secondary_channels": "AF750"}])
def test_a_rider_never_takes_the_a594_of_another_acquisition(settings):
    files = {"DAPI-GFP": "/r/phenotype/d.tif", "A594": "/r/phenotype/a.tif",
             "AF750": "/r/phenotype_af750/f.tif"}
    spec = ops_engine._ph_register_spec(settings)
    with pytest.raises(ValueError, match=r"of its acquisition phenotype_af750 \(\['AF750'\]\)"
                                         r".*register_on"):
        ops_engine._ph_file_inventory(files, spec)


def test_three_acquisitions_and_untagged_settings_keep_their_files_apart():
    acquisitions = {"p1": "DAPI,GFP,A594", "p2": "AF750", "p3": "CY7", "register_on": "A594"}
    files = {"DAPI-GFP": "/r/p1/a", "A594": "/r/p1/b", "A594@1": "/r/p2/c",
             "AF750": "/r/p2/d", "A594@2": "/r/p3/well/e", "CY7": "/r/p3/other/f"}
    spec = ops_engine._ph_register_spec({
        "ops_ph_acquisitions": acquisitions, "ops_ph_secondary_channels": "AF750,CY7",
        "ops_ph_register_never": "AF750,CY7",
        "ops_ph_register_riders": {"AF750": "A594", "CY7": "A594"}})
    entries = ops_engine._ph_file_inventory(files, spec)["files"]
    assert (entries["AF750"]["rides"], entries["CY7"]["rides"]) == ("A594@1", "A594@2")
    two = {t: files[t] for t in ("DAPI-GFP", "A594", "A594@1", "AF750")}
    bare = ops_engine._ph_file_inventory(two, ops_engine._ph_register_spec({}))["files"]
    assert bare["AF750"]["rides"] == "A594@1"


def test_a_reimage_folder_does_not_move_the_stack_to_the_second_acquisition():
    settings = {"ops_ph_acquisitions": {"main": "DAPI,GFP,A594,AF750", "again": "GFP",
                                        "reimage": "again"}}
    acquisitions = ops_engine._ph_acquisitions(settings)
    assert ops_engine._ph_later_channels(acquisitions) == []
    assert ops_engine._ph_later_channels(
        ops_engine._ph_acquisitions({"ops_ph_acquisitions": PLATE_B})) == ["AF750"]
    files = {"DAPI-GFP": "/r/main/a", "A594": "/r/main/b", "AF750": "/r/main/c",
             "GFP@1": "/r/again/d"}
    entries = ops_engine._ph_file_inventory(files, ops_engine._ph_register_spec(
        dict(settings, ops_ph_secondary_channels="GFP")))["files"]
    assert {t: e["set"] for t, e in entries.items()} == {
        "A594": "within", "AF750": "within", "GFP@1": "cross"}


def test_plate_b_shifts_are_in_range_and_its_gradient_keeps_the_neighbour_rules(
        tmp_path, monkeypatch):
    """Site shifts from 62 to -127 px over a 36 x 36 raster: rejected and weak fields recover."""
    centres = _raster(36, 36)
    known = np.column_stack([centres[list(PLATE_B_SHIFTS)], np.ones(3)])
    plane = np.linalg.solve(known, np.array(list(PLATE_B_SHIFTS.values())))
    count = len(centres)
    truth = np.column_stack([centres, np.ones(count)]) @ plane
    gone = (35, 36, 71, 640, 1259)
    weak = {72: (0.3, (0.6, -0.6)), 900: (0.3, (12.0, 0.0))}
    db, index, truth, raw = _well(tmp_path, monkeypatch, rejected=gone, weak=weak,
                                  count=count, truth=truth, centres=centres)
    assert _register(db, index)["qc"]["status"] == "pass"
    table = _a594(db)
    assert table.loc[72, "method"] == "own_weak" and table.loc[900, "method"] == "local_corrected"
    off = np.hypot(*(table[["dy", "dx"]].to_numpy(float) - truth).T)
    assert off.max() <= 1.0
    keep = (table["fallback"] == 0).to_numpy()
    plain = ops_engine._ph_local_shifts(range(count), raw, keep, 2)
    assert np.hypot(*(plain - truth)[list(gone)].T).max() > 3.0


@pytest.mark.parametrize("shift", [*PLATE_B_SHIFTS.values(), (150.0, -150.0)])
def test_the_default_window_finds_shifts_of_150_px(shift):
    from scipy.ndimage import fourier_shift, gaussian_filter

    rng = np.random.default_rng(1)
    scene = gaussian_filter(rng.normal(size=(1400, 1400)), 3.0)
    moved = np.fft.ifft2(fourier_shift(np.fft.fft2(scene), [-shift[0], -shift[1]])).real
    spec = ops_engine._ph_register_spec({})
    found = ops_engine._ph_pair_estimate(scene.astype(np.float32), moved.astype(np.float32),
                                         spec["window"])
    assert np.abs(np.array([found["raw_dy"], found["raw_dx"]]) - shift).max() <= 0.2
    assert found["ncc_after"] > 0.9


def test_a_second_acquisition_of_one_stain_uses_the_one_stain_rule():
    spec = ops_engine._ph_register_spec({"ops_ph_acquisitions": {
        "p1": "DAPI,A594", "p2": "AF750", "register_on": "A594"}})
    files = {"DAPI-A594": "/r/p1/a", "A594@1": "/r/p2/b", "AF750": "/r/p2/c"}
    entry = ops_engine._ph_file_inventory(files, spec)["files"]["A594@1"]
    assert (entry["set"], entry["stains"], entry["pair_target"]) == ("cross", "same", "A594")
    assert ops_engine._ph_register_rule("pc", spec) == ("ncc>=0.8", 0.8)


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
