"""Item 1212: every phenotype file of a field registered to the target file.

Synthetic wells of 5 x 5 fields. One acquisition holds three files (a
DAPI-GFP stack, an A594 file of a different stain offset by a known amount,
and an AF750 file that takes the A594 file's transform); two acquisitions
differ by 10 mrad and a translation. The tests check the per-file recovery,
rule (c) of the per-token model, the band-pass estimate of two stains, the
two-step route, the old stamp, the QC per token, the NCC distribution of the
report, the re-image layouts of Funk plates D, F and 025A, the per-plate
settings examples, and the CI crops of the Funk plates when present.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("skimage")
pytest.importorskip("pyarrow")
tifffile = pytest.importorskip("tifffile")

from spacr import ops_engine
from spacr.ops_store import write_table
from spacr.settings import DEFAULT_CHANGES, _fold_older_defaults

PLATE = "P_1212F"
FIELD = 320
WINDOW = 256
SPACING = 400.0
OFFSET_A594 = np.array([-7.3, 4.6])
THETA = 0.010
TRANSLATION = np.array([-15.0, 18.5])
ROTATION = np.array([[np.cos(THETA), -np.sin(THETA)],
                     [np.sin(THETA), np.cos(THETA)]])
SETTINGS = {"ops_ph_secondary_window": WINDOW}
DATA = os.path.join(os.path.dirname(__file__), "data", "ops_registration_1212")
TABLE = "ops_phenotype_registration"


def _centres():
    offsets = (np.arange(5) - 2) * SPACING
    return [np.array([y, x]) for y in offsets for x in offsets]


def _nuclei(seed=1212):
    rng = np.random.default_rng(seed)
    extent = 2 * SPACING + FIELD
    count = int(70 * (2 * extent / FIELD) ** 2)
    return rng.uniform(-extent, extent, size=(count, 2)), rng.uniform(300, 1500, count)


def _spots(points, sigma, amplitude):
    grid = np.arange(FIELD, dtype=float)
    keep = ((points[:, 0] > -30) & (points[:, 0] < FIELD + 30)
            & (points[:, 1] > -30) & (points[:, 1] < FIELD + 30))
    points, amplitude = points[keep], np.broadcast_to(amplitude, keep.shape)[keep]
    gy = np.exp(-(grid[None, :] - points[:, 0:1]) ** 2 / (2 * sigma ** 2))
    gx = np.exp(-(grid[None, :] - points[:, 1:2]) ** 2 / (2 * sigma ** 2))
    return (gy * amplitude[:, None]).T @ gx


def _u16(image, rng):
    return (image + rng.normal(0, 20, image.shape)).clip(0, 65535).astype(np.uint16)


def _dapi(points, rng):
    return _u16(_spots(points, 3.0, 3000.0) + 200.0, rng)


def _a594(points, amplitude, rng, uneven=True):
    """A second stain: larger spots of varying brightness, under a strong uneven illumination when ``uneven``."""
    yy, xx = np.mgrid[0:FIELD, 0:FIELD]
    light = 8000 * (xx / FIELD) + 40000 * np.exp(-((yy - 60) ** 2 + (xx - 260) ** 2)
                                               / (2 * 90.0 ** 2))
    light = light if uneven else 0.0
    return _u16(_spots(points, 6.0, amplitude) + light + 400.0, rng)


def _rows(db, centres):
    frame = pd.DataFrame([{
        "plate": PLATE, "well": "A1", "site": site, "centre_y": float(c[0]),
        "centre_x": float(c[1]), "sbs_site": 0, "is_anchor": int(site == 0)}
        for site, c in enumerate(centres)])
    write_table(db, "ops_phenotype", ops_engine._ph_transform_columns(
        frame, 1.0, 0.0, (FIELD, FIELD)))


def _one_acquisition(tmp_path, noise_sites=(), count=25):
    """DAPI-GFP stack, A594 file (offset ``OFFSET_A594``) and AF750 file in one folder."""
    rng = np.random.default_rng(5)
    nuclei, amplitude = _nuclei()
    folder = tmp_path / "DAPI-GFP-A594-AF750"
    folder.mkdir()
    files = {}
    middle = FIELD / 2.0
    for site, centre in enumerate(_centres()[:count]):
        here = nuclei - centre + middle
        moved = here - OFFSET_A594
        stack = np.stack([_dapi(here, rng), _u16(_spots(here, 4.0, 1200.0) + 300, rng)])
        a594 = _a594(moved, amplitude, rng)
        if site in noise_sites:
            a594 = rng.integers(0, 4000, a594.shape).astype(np.uint16)
        af750 = rng.integers(100, 400, a594.shape).astype(np.uint16)
        paths = {}
        for token, image in (("DAPI-GFP", stack), ("A594", a594), ("AF750", af750)):
            paths[token] = str(folder / f"20X_x_A1_{token}_Site-{site}.tif")
            tifffile.imwrite(paths[token], image)
        files[site] = paths
    db = str(tmp_path / "measurements.db")
    _rows(db, _centres()[:count])
    return db, {1: files}


def _two_acquisitions(tmp_path, second_folder="A594-AF750", via=False, count=25):
    """Second acquisition rotated by ``THETA`` and translated.

    ``via`` False: primary ``DAPI-A594`` stack, second ``A594-AF750`` stack
    (one stain in both acquisitions, pure spots). ``via`` True: Funk plate B,
    primary ``DAPI-GFP`` stack and ``A594`` file (offset ``OFFSET_A594``),
    second ``A594@1`` and ``AF750`` files.
    """
    rng = np.random.default_rng(9)
    nuclei, amplitude = _nuclei()
    moved_all = nuclei @ ROTATION.T + TRANSLATION
    first_dir, second_dir = tmp_path / "primary", tmp_path / second_folder
    first_dir.mkdir()
    second_dir.mkdir()
    files = {}
    middle = FIELD / 2.0
    for site, centre in enumerate(_centres()[:count]):
        here = nuclei - centre + middle
        there = moved_all - centre + middle
        paths = {}
        if via:
            images = {(first_dir, "DAPI-GFP"): np.stack([_dapi(here, rng), _dapi(here, rng)]),
                      (first_dir, "A594"): _a594(here - OFFSET_A594, amplitude, rng, False),
                      (second_dir, "A594@1"): _a594(there, amplitude, rng, False),
                      (second_dir, "AF750"): rng.integers(100, 400, (FIELD, FIELD)
                                                          ).astype(np.uint16)}
        else:
            spots_here = _u16(_spots(here, 3.0, 3000.0) + 200.0, rng)
            spots_there = _u16(_spots(there, 3.0, 3000.0) + 200.0, rng)
            images = {(first_dir, "DAPI-A594"): np.stack([spots_here, spots_here]),
                      (second_dir, "A594-AF750"): np.stack([spots_there, spots_there])}
        for (folder, token), image in images.items():
            paths[token] = str(folder / f"20X_x_A1_{token.replace('@', '_')}_Site-{site}.tif")
            tifffile.imwrite(paths[token], image)
        files[site] = paths
    db = str(tmp_path / "measurements.db")
    _rows(db, _centres()[:count])
    return db, {1: files}


def _table(db):
    rows = ops_engine._well_rows(db, TABLE, PLATE, "A1")
    return None if rows is None else rows.sort_values(["token", "site"]).reset_index(drop=True)


def _true_shift(centre):
    return -((ROTATION - np.eye(2)) @ centre + TRANSLATION)


def test_three_files_of_one_acquisition_are_recovered_and_the_rider_follows(tmp_path):
    db, index = _one_acquisition(tmp_path)
    report = ops_engine._ph_register_well_files(db, PLATE, "A1", index, SETTINGS)
    table = _table(db)
    assert report["qc"]["status"] == "pass" and report["registered"] == 25
    assert set(table["token"]) == {"A594", "AF750"}
    assert "DAPI-GFP" not in set(table["token"])
    assert set(table["source"]) == {"A594"}
    own = table[table["token"] == "A594"].set_index("site")
    assert (own["method"] == "bandpass").all() and (own["route"] == "direct").all()
    assert (own["target"] == "DAPI").all() and (own["target_token"] == "DAPI-GFP").all()
    for column, truth in (("raw_dy", OFFSET_A594[0]), ("raw_dx", OFFSET_A594[1]),
                          ("dy", OFFSET_A594[0]), ("dx", OFFSET_A594[1])):
        assert np.abs(own[column] - truth).max() <= 0.5, column
    assert (own["ncc_after"] > own["ncc_before"]).all()
    assert (own["linear_applied"] == 0).all()
    assert (own["gradient_px"] <= ops_engine._PH_REGISTER_LINEAR_PX).all()
    assert np.allclose(own[["m11", "m12", "m21", "m22"]].to_numpy(), [1, 0, 0, 1])
    rider = table[table["token"] == "AF750"].set_index("site")
    assert (rider["route"] == "rides:A594").all()
    for column in ("dy", "dx", "m11", "m12", "m21", "m22", "fallback"):
        assert (rider[column] == own[column]).all(), column
    assert report["files"]["A594"]["kind"] == "within/different"
    assert table["rule"].eq(f"bandpass_ncc>={ops_engine._PH_REGISTER_MIN_NCC_BANDPASS:g}").all()


def test_the_registration_table_has_the_contract_columns_and_types(tmp_path):
    db, index = _one_acquisition(tmp_path)
    ops_engine._ph_register_well_files(db, PLATE, "A1", index, SETTINGS)
    table = ops_engine._well_rows(db, TABLE, PLATE, "A1")
    expected = [c for c, _t in ops_engine._PH_REGISTER_COLUMNS]
    assert list(table.columns) == expected
    assert table["ncc_after"].dtype == np.float32
    assert table["linear_applied"].dtype == np.int8 and table["fallback"].dtype == np.int8
    resumed = ops_engine._ph_register_well_files(db, PLATE, "A1", index, SETTINGS)
    assert resumed["resumed"] == 25 and resumed["qc"]["status"] == "pass"


def test_af750_is_never_a_source():
    spec = ops_engine._ph_register_spec(SETTINGS)
    files = {"DAPI-GFP": "/p/a.tif", "A594-AF750": "/p/b.tif", "AF750-A594": "/p/c.tif"}
    inventory = ops_engine._ph_file_inventory(files, spec)
    assert inventory["files"]["AF750-A594"]["channel"] == "A594"
    assert inventory["files"]["AF750-A594"]["riders"] == ["AF750"]
    with pytest.raises(ValueError, match="ops_ph_register_never"):
        ops_engine._ph_file_inventory(files, ops_engine._ph_register_spec(
            dict(SETTINGS, ops_ph_register_sources={"A594-AF750": "AF750"})))


def test_an_af750_only_file_without_a_rider_target_is_refused_by_name():
    spec = ops_engine._ph_register_spec(SETTINGS)
    files = {"DAPI-GFP": "/p/a.tif", "AF750": "/p/b.tif"}
    with pytest.raises(ValueError, match="file AF750 holds only"):
        ops_engine._ph_file_inventory(files, spec)
    other = {"DAPI-GFP": "/p/a.tif", "A594": "/q/b.tif", "AF750": "/p/c.tif"}
    two = ops_engine._ph_register_spec(dict(SETTINGS, ops_ph_acquisitions={
        "p": "DAPI,GFP,AF750", "q": "A594"}))
    with pytest.raises(ValueError, match="ops_ph_register_riders"):
        ops_engine._ph_file_inventory(other, two)
    assert ops_engine._ph_file_inventory(other, spec)["files"]["AF750"]["rides"] == "A594"
    with pytest.raises(ValueError, match="names nothing"):
        ops_engine._ph_file_inventory(
            {"DAPI-GFP": "/p/a.tif", "A594": "/p/b.tif", "AF750": "/p/c.tif"},
            ops_engine._ph_register_spec(dict(SETTINGS, ops_ph_register_riders={})))


def test_two_acquisitions_apply_the_linear_part_of_the_model(tmp_path):
    db, index = _two_acquisitions(tmp_path)
    settings = dict(SETTINGS, ops_ph_secondary_channels="AF750")
    report = ops_engine._ph_register_well_files(db, PLATE, "A1", index, settings)
    table = _table(db).set_index("site")
    assert report["qc"]["status"] == "pass"
    assert (table["method"] == "pc").all() and (table["source"] == "A594").all()
    for site, centre in enumerate(_centres()):
        raw = table.loc[site, ["raw_dy", "raw_dx"]].to_numpy(float)
        assert np.abs(raw - _true_shift(centre)).max() <= 0.5, site
    half = 0.5 * np.hypot(FIELD, FIELD)
    assert table["gradient_px"].iloc[0] == pytest.approx(THETA * half, rel=0.1)
    assert (table["linear_applied"] == 1).all()
    matrix = table[["m11", "m12", "m21", "m22"]].iloc[0].to_numpy(float).reshape(2, 2)
    assert np.abs(matrix - ROTATION).max() <= 5e-4
    assert report["models"]["A594-AF750"]["rotation_mrad"] == pytest.approx(10.0, abs=0.3)
    phenotype = ops_engine._well_rows(db, "ops_phenotype", PLATE, "A1").set_index("site")
    phenotype, table = phenotype.sort_index(), table.sort_index()
    assert (phenotype["secondary_method"] == "ncc").all()
    assert np.array_equal(phenotype["secondary_dy"].to_numpy(float),
                          np.round(table["dy"].to_numpy(float)))
    assert report["secondary"] == {"token": "A594-AF750", "fields": 25}


def test_rule_c_gives_translation_only_for_a_near_zero_gradient():
    rows = pd.DataFrame({"site": range(25), "centre_y": [c[0] for c in _centres()],
                         "centre_x": [c[1] for c in _centres()]})
    rng = np.random.default_rng(0)
    found = {s: {"raw_dy": -7.3 + rng.normal(0, 0.05), "raw_dx": 4.6 + 1e-4 * c[1],
                 "accepted": True} for s, c in enumerate(_centres())}
    model = ops_engine._ph_register_model(rows, found, (FIELD, FIELD))
    assert 0 < model["gradient_px"] <= 0.5 and not model["linear_applied"]
    assert np.array_equal(model["matrix"], np.eye(2))
    tilted = {s: dict(v, raw_dx=4.6 + 0.004 * c[1]) for (s, v), c in zip(found.items(), _centres())}
    model = ops_engine._ph_register_model(rows, tilted, (FIELD, FIELD))
    assert model["gradient_px"] > 0.5 and model["linear_applied"]


def test_band_pass_recovers_two_stains_where_raw_phase_correlation_fails():
    rng = np.random.default_rng(3)
    nuclei, amplitude = _nuclei()
    here = nuclei + FIELD / 2.0
    dapi = _dapi(here, rng).astype(np.float32)
    a594 = _a594(here - OFFSET_A594, amplitude, rng).astype(np.float32)
    raw = ops_engine._ph_pair_estimate(dapi, a594, WINDOW)
    assert np.hypot(raw["raw_dy"] - OFFSET_A594[0], raw["raw_dx"] - OFFSET_A594[1]) > 3
    sigmas = ops_engine._ph_register_spec(SETTINGS)["sigmas"]
    band = ops_engine._ph_pair_estimate(ops_engine._ph_bandpass(dapi, sigmas),
                                        ops_engine._ph_bandpass(a594, sigmas), WINDOW)
    assert abs(band["raw_dy"] - OFFSET_A594[0]) <= 0.5
    assert abs(band["raw_dx"] - OFFSET_A594[1]) <= 0.5
    assert band["ncc_after"] >= ops_engine._PH_REGISTER_MIN_NCC_BANDPASS > band["ncc_before"]


def test_the_two_step_route_is_chosen_only_when_its_ncc_is_higher(tmp_path, monkeypatch):
    db, index = _two_acquisitions(tmp_path, via=True)
    settings = dict(SETTINGS, ops_ph_secondary_channels="AF750")
    spec = ops_engine._ph_register_spec(settings)
    files = index[1][12]
    inventory = ops_engine._ph_file_inventory(files, spec)
    assert inventory["files"]["A594@1"]["via"] == ["A594"]
    assert inventory["files"]["AF750"]["rides"] == "A594@1"
    for site in (0, 12, 24):
        pairs = ops_engine._ph_site_pairs(index[1][site], inventory, spec, [])["pairs"]
        record = pairs["A594@1"]
        if record["route"] != "direct":
            assert record["ncc_after"] > record["direct"][2]
    real = ops_engine._ph_pair_estimate

    def blind(first, other, window):
        found = real(first, other, window)
        if np.hypot(found["raw_dy"], found["raw_dx"]) > 12:
            found.update(raw_dy=0.0, raw_dx=0.0, ncc_after=found["ncc_before"])
        return found

    monkeypatch.setattr(ops_engine, "_ph_pair_estimate", blind)
    pairs = ops_engine._ph_site_pairs(files, inventory, spec, [])["pairs"]
    assert pairs["A594"]["route"] == "direct"
    record = pairs["A594@1"]
    assert record["route"] == "via:A594" and record["ncc_after"] > record["direct"][2]
    assert np.abs(np.array([record["raw_dy"], record["raw_dx"]])
                  - _true_shift(_centres()[12])).max() <= 1.0


def test_an_old_stamp_writes_no_rows_and_registers_no_file_of_one_acquisition(tmp_path):
    assert DEFAULT_CHANGES[1165] == {"ops_ph_register_files": "none"}
    old = dict(SETTINGS)
    _fold_older_defaults(old, 1164)
    assert old["ops_ph_register_files"] == "none"
    db, index = _one_acquisition(tmp_path)
    assert not ops_engine._ph_registration_wanted(old)
    report = ops_engine._ph_register_well_files(db, PLATE, "A1", index, old)
    assert "skipped" in report and _table(db) is None
    phenotype = ops_engine._well_rows(db, "ops_phenotype", PLATE, "A1")
    assert not any(c.startswith("secondary_") for c in phenotype.columns)
    assert ops_engine._ph_registration_wanted(SETTINGS)


def test_an_old_stamp_with_a_second_acquisition_keeps_the_1164_rule(tmp_path):
    db, index = _two_acquisitions(tmp_path)
    old = dict(SETTINGS, ops_ph_secondary_channels="AF750",
               ops_ph_secondary_registration="phase_correlation")
    _fold_older_defaults(old, 1164)
    report = ops_engine._ph_register_well_files(db, PLATE, "A1", index, old)
    assert report["method"] == "ncc" and _table(db) is None


def test_qc_fails_per_token_and_the_rows_stay_for_inspection(tmp_path):
    db, index = _one_acquisition(tmp_path, noise_sites=range(20))
    with pytest.raises(ValueError, match=r"failed its QC \(A594: "):
        ops_engine._ph_register_well_files(db, PLATE, "A1", index, SETTINGS)
    table = _table(db)
    qc = ops_engine._ph_register_qc(table)
    assert qc["status"] == "fail" and qc["tokens"]["A594"]["status"] == "fail"
    assert set(qc["tokens"]) == {"A594"}
    own = table[table["token"] == "A594"]
    assert own["fallback"].sum() == 20
    assert not ((own["dy"] == 0) & (own["dx"] == 0)).any()
    with pytest.raises(ValueError, match="failed its QC"):
        ops_engine._ph_register_well_files(db, PLATE, "A1", index, SETTINGS)


def test_five_fields_all_accepted_pass_without_a_model(tmp_path):
    db, index = _one_acquisition(tmp_path, count=5)
    report = ops_engine._ph_register_well_files(db, PLATE, "A1", index, SETTINGS)
    assert report["qc"]["status"] == "pass"
    assert report["qc"]["tokens"]["A594"]["model"] == "none (all fields accepted, n < 6)"
    assert report["models"]["A594"]["model"] == "none (all fields accepted, n < 6)"
    own = _table(db).query("token == 'A594'")
    assert len(own) == 5 and (own["fallback"] == 0).all() and (own["linear_applied"] == 0).all()
    assert np.allclose(own[["m11", "m12", "m21", "m22"]].to_numpy(), [1, 0, 0, 1])
    assert np.abs(own[["dy", "dx"]].to_numpy(float) - OFFSET_A594).max() <= 0.5


def test_five_cross_set_fields_all_accepted_say_rotation_is_not_estimated(tmp_path):
    db, index = _two_acquisitions(tmp_path, count=5)
    settings = dict(SETTINGS, ops_ph_secondary_channels="AF750")
    report = ops_engine._ph_register_well_files(db, PLATE, "A1", index, settings)
    model = report["models"]["A594-AF750"]["model"]
    assert model.startswith("none (all fields accepted, n < 6)")
    assert "rotation not estimated (n < 6); corner error up to |θ|·half-diagonal is not corrected" in model
    rows = _table(db)
    assert (rows["linear_applied"] == 0).all()
    assert np.allclose(rows[["m11", "m12", "m21", "m22"]].to_numpy(), [1, 0, 0, 1])


@pytest.mark.parametrize("fallback", ["model", "local_median"])
def test_five_fields_with_one_rejected_fail_naming_the_field(tmp_path, fallback):
    db, index = _one_acquisition(tmp_path, noise_sites=(3,), count=5)
    rule = f"bandpass_ncc>={ops_engine._PH_REGISTER_MIN_NCC_BANDPASS:g}"
    with pytest.raises(ValueError, match=r"rejected site 3 \(ncc_after -?0\.\d+, rule "
                       + rule.replace(".", r"\.") + r"\)"):
        ops_engine._ph_register_well_files(
            db, PLATE, "A1", index, dict(SETTINGS, ops_ph_register_fallback=fallback))
    own = _table(db).query("token == 'A594'").set_index("site")
    assert own.loc[3, "fallback"] == 1
    assert np.isfinite(own.loc[3, "dy"]) == (fallback == "local_median")


@pytest.mark.parametrize("fallback", ["model", "local_median"])
def test_a_rejected_field_takes_the_shift_of_the_fallback_rule(tmp_path, fallback):
    db, index = _one_acquisition(tmp_path, noise_sites=(3,))
    report = ops_engine._ph_register_well_files(
        db, PLATE, "A1", index, dict(SETTINGS, ops_ph_register_fallback=fallback))
    own = _table(db).query("token == 'A594'").set_index("site")
    assert report["qc"]["status"] == "pass"
    assert own.loc[3, "fallback"] == 1 and own.loc[3, "method"] == (
        "local_corrected" if fallback == "local_median" else "model")
    assert np.abs(own.loc[3, ["dy", "dx"]].to_numpy(float) - OFFSET_A594).max() <= 0.5
    assert own.loc[3, "ncc_applied"] < 0.3


def test_the_report_gives_the_ncc_distribution_per_pair_kind(tmp_path):
    db, index = _one_acquisition(tmp_path, noise_sites=(3,))
    report = ops_engine._ph_register_well_files(db, PLATE, "A1", index, SETTINGS)
    spread = report["ncc_distribution"]
    assert set(spread) == {"within/different", "within/different/edge"}
    edge = spread["within/different/edge"]
    assert edge["accepted"]["n"] == 0 and edge["rejected"]["n"] == 1
    accepted, rejected = spread["within/different"]["accepted"], spread["within/different"]["rejected"]
    assert accepted["n"] == 24 and rejected["n"] == 1
    assert accepted["min"] <= accepted["q1"] <= accepted["median"] <= accepted["q3"] <= accepted["max"]
    assert accepted["min"] >= ops_engine._PH_REGISTER_MIN_NCC_BANDPASS > rejected["max"]
    empty = ops_engine._ph_ncc_distribution(
        [{"kind": "cross/same", "ncc_after": 0.9, "accepted": True}])
    assert empty["cross/same"]["rejected"] == {"n": 0, "min": None, "q1": None,
                                               "median": None, "q3": None, "max": None}


def test_plate_c_two_stains_register_by_band_pass_and_refuse_when_it_fails(tmp_path):
    """The 10 mrad rotation moves the window edge by 1.3 px, so each field is checked within 1 px."""
    db, index = _two_acquisitions(tmp_path, via=True)
    for site, paths in index[1].items():
        paths.pop("A594")
        paths["A594"] = paths.pop("A594@1")
    settings = dict(SETTINGS, ops_ph_secondary_channels="A594,AF750")
    report = ops_engine._ph_register_well_files(db, PLATE, "A1", index, settings)
    table = _table(db)
    own = table[table["token"] == "A594"].set_index("site")
    assert report["files"]["A594"]["kind"] == "cross/different"
    assert (own["method"] == "bandpass").all()
    for site, centre in enumerate(_centres()):
        assert np.abs(own.loc[site, ["raw_dy", "raw_dx"]].to_numpy(float)
                      - _true_shift(centre)).max() <= 1.0, site
    assert (table.query("token == 'AF750'")["route"] == "rides:A594").all()
    noisy = tmp_path / "noisy"
    noisy.mkdir()
    db2 = str(noisy / "measurements.db")
    _rows(db2, _centres())
    rng = np.random.default_rng(1)
    for site, paths in index[1].items():
        tifffile.imwrite(paths["A594"], rng.integers(0, 4000, (FIELD, FIELD)).astype(np.uint16))
    with pytest.raises(ValueError, match="No file is registered to \\(0, 0\\)"):
        ops_engine._ph_register_well_files(db2, PLATE, "A1", index, settings)


def _reimage_plate(tmp_path):
    rng = np.random.default_rng(11)
    nuclei, amplitude = _nuclei()
    main, again = tmp_path / "DAPI-GFP-A594-AF750", tmp_path / "GFP"
    main.mkdir()
    again.mkdir()
    reimage_offset = np.array([21.0, -6.0])
    for site, centre in enumerate(_centres()):
        here = nuclei - centre + FIELD / 2.0
        gfp = _u16(_spots(here, 4.0, 1200.0) + 300, rng)
        tifffile.imwrite(main / f"20X_DAPI-GFP-A594-AF750_A1_DAPI-GFP_Site-{site}.tif",
                         np.stack([_dapi(here, rng), gfp]))
        tifffile.imwrite(main / f"20X_DAPI-GFP-A594-AF750_A1_A594_Site-{site}.tif",
                         _a594(here - OFFSET_A594, amplitude, rng))
        tifffile.imwrite(main / f"20X_DAPI-GFP-A594-AF750_A1_AF750_Site-{site}.tif",
                         rng.integers(100, 400, (FIELD, FIELD)).astype(np.uint16))
        tifffile.imwrite(again / f"20X_GFP_A1_GFP_Site-{site}.tif",
                         _u16(_spots(here - reimage_offset, 4.0, 1200.0) + 300, rng))
    db = str(tmp_path / "measurements.db")
    _rows(db, _centres())
    return db, reimage_offset


REIMAGE = {"DAPI-GFP-A594-AF750": "DAPI,GFP,A594,AF750", "GFP": "GFP", "reimage": "GFP"}


@pytest.mark.parametrize("measured", [[], ["GFP"]])
def test_the_gfp_reimage_is_registered_and_measured_only_when_set(tmp_path, measured):
    db, offset = _reimage_plate(tmp_path)
    settings = dict(SETTINGS, ops_ph_acquisitions=REIMAGE, ops_ph_reimage_measure=measured)
    acquisitions = ops_engine._ph_acquisitions(settings)
    assert acquisitions["reimage"] == ["GFP"] and acquisitions["measure_reimage"] == measured
    index, _ignored = ops_engine._ph_acquisition_index(str(tmp_path), acquisitions)
    files = index["A1"][next(iter(index["A1"]))][0]
    token = "GFP" if measured else "GFP@1"
    assert sorted(files) == sorted(["DAPI-GFP", "A594", "AF750", token])
    source = ops_engine._plane_sources(files)["GFP"]
    assert (os.sep + "GFP" + os.sep in source[0]) == bool(measured)
    assert source[1] == (None if measured else 1)
    report = ops_engine._ph_register_well_files(db, PLATE, "A1", index["A1"], settings)
    assert report["qc"]["status"] == "pass"
    table = _table(db)
    again = table[table["token"] == token].set_index("site")
    assert (again["method"] == "pc").all() and (again["target"] == "GFP").all()
    assert report["files"][token]["kind"] == "cross/same"
    assert np.abs(again[["dy", "dx"]].to_numpy(float) - offset).max() <= 0.5
    assert (table.query("token == 'AF750'")["route"] == "rides:A594").all()


def test_a_channel_in_two_acquisitions_is_refused_unless_the_later_is_a_reimage():
    with pytest.raises(ValueError, match="takes channel GFP from both"):
        ops_engine._ph_acquisitions({"ops_ph_acquisitions": {
            "DAPI-GFP-A594-AF750": "DAPI,GFP,A594,AF750", "GFP": "GFP"}})
    with pytest.raises(ValueError, match="not an acquisition listed after the first"):
        ops_engine._ph_acquisitions({"ops_ph_acquisitions": {
            "DAPI-GFP-A594-AF750": "DAPI,GFP,A594,AF750", "reimage": "GFP"}})


def test_the_plate_settings_examples_resolve_as_documented():
    with open(os.path.join(DATA, "ops_layout_examples.json"), encoding="utf-8") as handle:
        layouts = json.load(handle)["layouts"]
    assert {p for layout in layouts for p in layout["plates"]} >= {
        "A", "B", "C", "D", "E", "F", "025A"}
    for layout in layouts:
        settings = dict(layout["settings"])
        if settings.get("ops_ph_acquisitions"):
            assert ops_engine._ph_acquisitions(settings)
        spec = ops_engine._ph_register_spec(settings)
        files = {token: f"/plate/{folder}/{token}.tif"
                 for folder, tokens in layout["folders"].items() for token in tokens}
        inventory = ops_engine._ph_file_inventory(files, spec)
        assert inventory["target"] == layout["expect"]["target"], layout["name"]
        for token, wanted in layout["expect"]["files"].items():
            entry = inventory["files"][token]
            for key, value in wanted.items():
                assert entry.get(key) == value, (layout["name"], token, key)


REFERENCE = os.path.join(DATA, "reference.json")


@pytest.mark.skipif(not os.path.isfile(REFERENCE),
                    reason=f"the item 1212 CI crops are not at {DATA}")
def test_the_funk_ci_crops_are_recovered_with_sign_and_an_ncc_gain():
    """Each crop pair is estimated as the run estimates it: raw planes for one stain, band-passed for two.

    ``reference.json`` spec_version 2: ``reference_dy``/``reference_dx`` are
    crop-local references (an independent full-resolution phase correlation
    of the crop pair, upsample 10, band-passed for two stains); the
    whole-field values are ``field_reference_dy``/``field_reference_dx``. Every
    pair lies within 2 px of the crop-local reference on both axes, with its
    sign on each axis over 2 px, gains NCC and reaches the threshold of its
    stains. The difference from the whole-field reference is printed, not
    asserted: a crop away from the field centre has its own local shift.
    """
    with open(REFERENCE, encoding="utf-8") as handle:
        reference = json.load(handle)
    assert reference["spec_version"] == 2
    spec = ops_engine._ph_register_spec({})
    for pair in reference["pairs"]:
        target = tifffile.imread(os.path.join(DATA, pair["target"]["tif"])).astype(np.float32)
        moving = tifffile.imread(os.path.join(DATA, pair["moving"]["tif"])).astype(np.float32)
        assert target.shape == moving.shape == (reference["crop_size"],) * 2
        same = pair["stains"] == "same"
        if not same:
            target = ops_engine._ph_bandpass(target, spec["sigmas"])
            moving = ops_engine._ph_bandpass(moving, spec["sigmas"])
        found = ops_engine._ph_pair_estimate(target, moving, reference["crop_size"])
        truth = np.array([pair["reference_dy"], pair["reference_dx"]])
        field = np.array([pair["field_reference_dy"], pair["field_reference_dx"]])
        estimate = np.array([found["raw_dy"], found["raw_dx"]])
        print(f"{pair['id']}: estimate {estimate.round(1).tolist()}, crop reference "
              f"{truth.tolist()}, field reference {field.tolist()}, from the field "
              f"reference {(estimate - field).round(1).tolist()} px, NCC "
              f"{found['ncc_before']:.3f} -> {found['ncc_after']:.3f}")
        for axis in range(2):
            if abs(truth[axis]) > 2:
                assert np.sign(estimate[axis]) == np.sign(truth[axis]), pair["id"]
        assert np.abs(estimate - truth).max() <= 2.0, (pair["id"], estimate, truth)
        assert found["ncc_after"] > found["ncc_before"], pair["id"]
        threshold = spec["min_ncc"] if same else spec["min_ncc_bandpass"]
        assert found["ncc_after"] >= threshold, pair["id"]
