"""Item 1212b: phenotype file registration where the DAPI pair is weak.

The PERISCOPE layout (cpg0021) has one acquisition of five single-stain
files: DAPI and four cytoplasmic stains. A DAPI/cytoplasm pair shares no
band-passed structure, so band-pass fails its NCC. The edge estimator
compares the DAPI nuclear rim with the rim of the nuclear hole in the sum of
the cytoplasmic stains. The tests check the estimator choice per pair
(raw phase correlation for one stain, band-pass for two, edge when band-pass
fails, a refusal when every estimator fails), the recovery of a 1-3 px DAPI
offset within 0.3 px, a non-DAPI target, schema row 1175, the end-to-end run
through ph_segment and ph_measure, and a real separate-acquisition pair
(PERISCOPE CorrDNA against Cycle01_DAPI) from committed crops.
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
tifffile = pytest.importorskip("tifffile")

from spacr import ops_engine
from spacr.ops_store import read_table, write_table
from spacr.settings import DEFAULT_CHANGES, _fold_older_defaults
from tests import test_ops_file_registration_1212 as funk
from tests.periscope_synthetic_1212b import STAINS, field

PLATE = "P_1212B"
SIZE = 512
SPACING = 400.0
TABLE = "ops_phenotype_registration"
FOLDERS = {"DAPI": "CorrDNA", "PHALLOIDIN": "CorrPhalloidin", "MITO": "CorrMito",
           "ER": "CorrER", "WGA": "CorrWGA"}
DATA = os.path.join(os.path.dirname(__file__), "data", "ops_registration_1212b")
LAYOUTS = os.path.join(os.path.dirname(__file__), "data", "ops_registration_1212",
                       "ops_layout_examples.json")


def _centres(count):
    side = int(np.ceil(np.sqrt(count)))
    return [np.array([(i // side) * SPACING, (i % side) * SPACING]) for i in range(count)]


def _rows(db, count):
    frame = pd.DataFrame([{
        "plate": PLATE, "well": "A1", "site": site, "centre_y": float(c[0]),
        "centre_x": float(c[1]), "sbs_site": 0, "is_anchor": int(site == 0)}
        for site, c in enumerate(_centres(count))])
    write_table(db, "ops_phenotype", ops_engine._ph_transform_columns(
        frame, 1.0, 0.0, (SIZE, SIZE)))


def _periscope_well(tmp_path, offset, count=4, noise_stains=(), size=SIZE):
    """One acquisition, five single-stain files per field in one folder per stain (the cpg layout)."""
    files = {}
    for site in range(count):
        planes = field(size, 1212 + site, offset)
        rng = np.random.default_rng(site)
        paths = {}
        for stain in STAINS:
            folder = tmp_path / "A1" / FOLDERS[stain]
            folder.mkdir(parents=True, exist_ok=True)
            image = planes[stain]
            if stain in noise_stains:
                image = rng.integers(200, 4000, image.shape).astype(np.uint16)
            paths[stain] = str(folder / f"{FOLDERS[stain]}_Site_{site}.tiff")
            tifffile.imwrite(paths[stain], image)
        files[site] = paths
    db = str(tmp_path / "measurements.db")
    _rows(db, count)
    return db, {1: files}


def _settings(**extra):
    return {"ops_ph_secondary_window": SIZE, **extra}


def _pairs(files, settings):
    spec = ops_engine._ph_register_spec(settings)
    inventory = ops_engine._ph_file_inventory(files, spec)
    return inventory, ops_engine._ph_site_pairs(files, inventory, spec, [])["pairs"]


@pytest.mark.parametrize("offset", [(1.0, 0.0), (2.3, -1.4), (-2.7, 2.9)])
def test_a_1_to_3_px_dapi_offset_is_recovered_within_0_3_px_by_the_edge_path(tmp_path, offset):
    db, index = _periscope_well(tmp_path, offset)
    report = ops_engine._ph_register_well_files(db, PLATE, "A1", index, _settings())
    assert report["qc"]["status"] == "pass" and report["registered"] == 4
    table = read_table(db, TABLE)
    assert set(table["token"]) == {"PHALLOIDIN", "MITO", "ER", "WGA"}
    assert (table["target_token"] == "DAPI").all() and (table["method"] == "edge").all()
    assert (table["route"] == "direct").all() and (table["fallback"] == 0).all()
    error = np.hypot(table["dy"] - offset[0], table["dx"] - offset[1])
    assert error.max() <= 0.3, table[["site", "token", "dy", "dx"]]
    assert table["rule"].str.startswith("edge_ncc>=").all()
    for token in ("PHALLOIDIN", "MITO", "ER", "WGA"):
        files = report["files"][token]
        assert files["kind"] == "within/different" and files["methods"] == {"edge": 4, "own_weak": 0}
    spread = report["ncc_distribution"]
    assert spread["within/different"]["accepted"]["n"] == 0
    assert spread["within/different"]["rejected"]["n"] == 16
    assert spread["within/different/edge"]["accepted"]["n"] == 16


def test_the_periscope_files_are_one_acquisition_without_ops_ph_acquisitions(tmp_path):
    _db, index = _periscope_well(tmp_path, (1.5, -1.0), count=1)
    inventory, pairs = _pairs(index[1][0], _settings())
    assert inventory["target"] == "DAPI"
    assert {e["set"] for e in inventory["files"].values()} == {"within"}
    sides = ops_engine._ph_edge_sides(inventory, "ER", index[1][0],
                                      ops_engine._ph_register_spec(_settings()))
    assert sides["target"] == [("DAPI", "DAPI")]
    assert [t for t, _n in sides["source"]] == ["ER", "MITO", "PHALLOIDIN", "WGA"]
    for token, record in pairs.items():
        assert [m for m, _n, _a in record["tried"]] == ["bandpass", "edge"], token
        assert not record["tried"][0][2] and record["tried"][1][2], token
        assert record["tried"][0][1] < ops_engine._PH_REGISTER_MIN_NCC_BANDPASS


def test_band_pass_is_kept_when_it_passes_and_edge_is_not_tried(tmp_path):
    """A second nuclear stain (the DAPI picture under another name) passes band-pass at once."""
    _db, index = _periscope_well(tmp_path, (2.0, -1.0), count=1)
    files = dict(index[1][0])
    planes = field(SIZE, 1212, (2.0, -1.0))
    moved = np.roll(planes["DAPI"], (-3, 2), axis=(0, 1))
    files["HOECHST"] = str(tmp_path / "A1" / "CorrDNA" / "hoechst.tiff")
    tifffile.imwrite(files["HOECHST"], moved)
    _inventory, pairs = _pairs(files, _settings())
    record = pairs["HOECHST"]
    assert record["method"] == "bandpass" and record["accepted"]
    assert [m for m, _n, _a in record["tried"]] == ["bandpass"]
    assert (round(record["raw_dy"]), round(record["raw_dx"])) == (3, -2)


def test_a_pair_where_every_estimator_fails_is_rejected_and_the_well_refused(tmp_path):
    db, index = _periscope_well(tmp_path, (1.5, 1.5), noise_stains=("PHALLOIDIN", "MITO", "ER", "WGA"))
    _inventory, pairs = _pairs(index[1][0], _settings())
    for token, record in pairs.items():
        assert [m for m, _n, ok in record["tried"]] == ["bandpass", "edge"], token
        assert not any(ok for _m, _n, ok in record["tried"]) and not record["accepted"]
    with pytest.raises(ops_engine.PhenotypeRegistrationError, match="No file is registered"):
        ops_engine._ph_register_well_files(db, PLATE, "A1", index, _settings())
    table = read_table(db, TABLE)
    assert (table["fallback"] == 1).all() and (table["method"] == "excluded").all()
    assert (table["rule"] == "bandpass_ncc>=0.5").all()


def test_an_older_stamp_keeps_band_pass_only_and_refuses_the_periscope_well(tmp_path):
    assert DEFAULT_CHANGES[1175] == {"ops_ph_register_estimators": ["bandpass"]}
    old = {"plate": "P"}
    _fold_older_defaults(old, 1174)
    assert old["ops_ph_register_estimators"] == ["bandpass"]
    current = {"plate": "P"}
    _fold_older_defaults(current, 1175)
    assert "ops_ph_register_estimators" not in current
    db, index = _periscope_well(tmp_path, (2.0, 1.0))
    with pytest.raises(ops_engine.PhenotypeRegistrationError, match="bandpass_ncc"):
        ops_engine._ph_register_well_files(
            db, PLATE, "A1", index, _settings(ops_ph_register_estimators=["bandpass"]))


@pytest.mark.parametrize("value", [["edge"], ["bandpass", "bandpass"], ["bandpass", "x"], []])
def test_the_estimator_list_starts_with_band_pass(value):
    with pytest.raises(ValueError, match="ops_ph_register_estimators"):
        ops_engine._ph_register_spec({"ops_ph_register_estimators": value})


def test_an_er_target_registers_dapi_by_edge_against_the_cytoplasmic_sum(tmp_path):
    offset = (2.2, -1.6)
    _db, index = _periscope_well(tmp_path, offset, count=1)
    settings = _settings(ops_ph_register_target="ER")
    inventory, pairs = _pairs(index[1][0], settings)
    assert inventory["target"] == "ER"
    sides = ops_engine._ph_edge_sides(inventory, "DAPI", index[1][0],
                                      ops_engine._ph_register_spec(settings))
    assert sides["source"] == [("DAPI", "DAPI")]
    assert [t for t, _n in sides["target"]] == ["ER", "MITO", "PHALLOIDIN", "WGA"]
    record = pairs["DAPI"]
    assert record["method"] == "edge" and record["accepted"]
    assert np.hypot(record["raw_dy"] + offset[0], record["raw_dx"] + offset[1]) <= 0.3
    for token in ("PHALLOIDIN", "MITO", "WGA"):
        assert ops_engine._ph_edge_sides(inventory, token, index[1][0],
                                         ops_engine._ph_register_spec(settings)) is None


def test_a_non_dapi_target_registers_a_well_end_to_end(tmp_path):
    """Funk-like spots: target A594; the DAPI-GFP stack is registered to it by band-pass with the opposite sign."""
    from tests import test_ops_file_registration_1212 as funk

    db, index = funk._one_acquisition(tmp_path)
    settings = dict(funk.SETTINGS, ops_ph_register_target="A594")
    report = ops_engine._ph_register_well_files(db, funk.PLATE, "A1", index, settings)
    assert report["qc"]["status"] == "pass"
    table = ops_engine._well_rows(db, TABLE, funk.PLATE, "A1")
    stack = table[table["token"] == "DAPI-GFP"]
    assert len(stack) == 25 and (stack["target_token"] == "A594").all()
    assert (stack["method"] == "bandpass").all()
    assert np.abs(stack["dy"] + funk.OFFSET_A594[0]).max() <= 0.5
    assert np.abs(stack["dx"] + funk.OFFSET_A594[1]).max() <= 0.5
    rider = table[table["token"] == "AF750"]
    assert rider.empty
    transforms = ops_engine._ph_field_transforms(db, funk.PLATE, "A1", settings)
    moved = transforms[0]["DAPI-GFP"]
    assert (moved["dy"], moved["dx"]) == pytest.approx(
        (-funk.OFFSET_A594[0], -funk.OFFSET_A594[1]), abs=0.5)
    assert "A594" not in transforms[0]


def test_the_layout_examples_include_periscope():
    with open(LAYOUTS, encoding="utf-8") as handle:
        layouts = {layout["name"]: layout for layout in json.load(handle)["layouts"]}
    periscope = layouts["PERISCOPE (cpg0021)"]
    assert periscope["settings"]["ops_ph_register_estimators"] == ["bandpass", "edge"]
    assert sorted(t for tokens in periscope["folders"].values() for t in tokens) == sorted(STAINS)


C3 = os.path.join(DATA, "reference.json")


@pytest.mark.skipif(not os.path.isfile(C3), reason=f"the item 1212b crops are not at {DATA}")
def test_periscope_painting_dapi_against_sequencing_dapi_recovers_the_logged_shift():
    """CorrDNA against Cycle01_DAPI of the same site: a separate acquisition of one stain.

    The pair is estimated as the run estimates a one-stain pair (raw phase
    correlation, upsample 10). The shifts are 13 to 65 px. The estimate on
    the 512 px centre square has the sign of the shift PERISCOPE's
    CellProfiler alignment logged for the whole site
    (``Align_[YX]shift_DAPI_Painting``, whole pixels) on each axis and lies
    within 3 px of it (the centre square has its own local shift; on 20
    whole fields the 1212 offset check found a median distance of 1.34 px,
    at most 4.11); it equals the crop estimate recorded with the crops within
    0.15 px, and the NCC rises to the one-stain threshold.
    """
    with open(C3, encoding="utf-8") as handle:
        reference = json.load(handle)
    spec = ops_engine._ph_register_spec({})
    assert reference["pairs"]
    for pair in reference["pairs"]:
        target = tifffile.imread(os.path.join(DATA, pair["target"]["tif"])).astype(np.float32)
        moving = tifffile.imread(os.path.join(DATA, pair["moving"]["tif"])).astype(np.float32)
        found = ops_engine._ph_pair_estimate(target, moving, reference["crop_size"])
        logged = np.array([pair["logged_dy"], pair["logged_dx"]], float)
        estimate = np.array([found["raw_dy"], found["raw_dx"]])
        assert np.abs(estimate - logged).max() <= 3.0, (pair["id"], estimate, logged)
        assert np.array_equal(np.sign(estimate), np.sign(logged)), pair["id"]
        assert np.abs(estimate - np.array(pair["crop_estimate"])).max() <= 0.15, pair["id"]
        assert found["ncc_after"] >= spec["min_ncc"] > found["ncc_before"], pair["id"]


E2E = 512
E2E_OFFSET = (1.6, -2.2)


@pytest.fixture
def threshold_models(monkeypatch):
    """Threshold models in place of Cellpose: nuclei on DAPI, cells on PHALLOIDIN."""
    from tests.test_ops_phenotype_run_v2 import _ThresholdModel

    monkeypatch.setattr(ops_engine, "_cellpose_model",
                        lambda settings, gpu, key="cellpose_model": _ThresholdModel(grow=0))


def _run_periscope(root, offset, extra, every=(0.0, 0.0)):
    from tests.test_ops_phenotype_run_v2 import SETTINGS as RUN_V2

    tiles = root / "tiles"
    tiles.mkdir(parents=True)
    for site in (0, 1):
        for stain, image in field(E2E, 2000 + site, offset, every=every).items():
            tifffile.imwrite(tiles / f"20X_P_A1_{stain}_Site-{site}.tif", image)
    run = root / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    frame = pd.DataFrame([{
        "plate": RUN_V2["plate"], "well": "A1", "site": site,
        "centre_y": 1000.0 + 200 * site, "centre_x": 1000.0, "sbs_site": 0,
        "is_anchor": int(site == 0)} for site in (0, 1)])
    write_table(db, "ops_phenotype", ops_engine._ph_transform_columns(
        frame, 0.25, 0.0, (E2E, E2E)))
    settings = {**RUN_V2, "dst_root": str(run), "phenotype_source": str(tiles),
                "ops_ph_channels": ",".join(STAINS), "ops_ph_cell_channel": "PHALLOIDIN",
                "ops_ph_secondary_window": E2E, **extra}
    if "ops_ph_register_files" not in extra:
        settings.pop("ops_ph_register_files", None)
    ops_engine.run_ops(settings, phases=("ph_segment", "ph_measure"))
    cells = pd.read_parquet(ops_engine._ph_cells_path(str(run), "A1"))
    return db, cells.sort_values(["site", "label"]).reset_index(drop=True)


def test_the_periscope_layout_runs_end_to_end_with_the_edge_transform(tmp_path, threshold_models):
    """ph_segment and ph_measure with the default registration on a DAPI offset of (1.6, -2.2) px.

    The reference run draws every stain where the shifted run draws DAPI,
    so the nuclei, drawn on DAPI (the target), are the same in all three
    runs. The cytoplasmic files are moved by the edge
    estimate before measurement: the nucleus ER intensity lies closer to the
    run of the same well drawn without the offset than the run with the
    registration off does.
    """
    db, cells = _run_periscope(tmp_path / "shifted", E2E_OFFSET, {})
    table = read_table(db, TABLE)
    assert len(table) == 8 and (table["method"] == "edge").all()
    assert np.hypot(table["dy"] - E2E_OFFSET[0], table["dx"] - E2E_OFFSET[1]).max() <= 0.3
    off = {"ops_ph_register_files": "none", "ops_ph_secondary_registration": "none"}
    _db, aligned = _run_periscope(tmp_path / "aligned", (0.0, 0.0), off, every=E2E_OFFSET)
    _db, unregistered = _run_periscope(tmp_path / "unregistered", E2E_OFFSET, off)
    keys = ["site", "label"]
    assert len(cells) == len(aligned) == len(unregistered) >= 40
    np.testing.assert_array_equal(cells[keys].to_numpy(), aligned[keys].to_numpy())
    columns = [c for c in aligned.columns if c.startswith("nucleus_") and "_er_" in f"_{c}_"
               and "mean" in c and pd.api.types.is_numeric_dtype(aligned[c])]
    assert columns, sorted(aligned.columns)[:40]
    for column in columns:
        truth = aligned[column].to_numpy(float)
        registered = np.nanmean(np.abs(cells[column].to_numpy(float) - truth))
        control = np.nanmean(np.abs(unregistered[column].to_numpy(float) - truth))
        assert registered < 0.5 * control, (column, registered, control)


#: ``(method, raw_dy, raw_dx, ncc_before, ncc_after)`` of every Funk crop pair as
#: ``_ph_site_pairs`` of nightly ff37b8a04b (before item 1212b) gives them.
NIGHTLY_FUNK_CROPS = {
    "B_A2_x1": ("pc", 51.29999923706055, 21.100000381469727, 0.15814252906603446, 0.9814958427419868),
    "B_A2_x2": ("pc", -111.4000015258789, -32.099998474121094, 0.05482066276836436, 0.9874544059743299),
    "B_A1_w823": ("bandpass", -18.299999237060547, 2.5999999046325684, 0.05005577391856793, 0.6637833135621867),
    "A_A1_w99": ("bandpass", -29.299999237060547, 13.5, -0.1354658262978961, 0.7962596185975706),
}


def _funk_crop(pair, crop_size, **extra):
    """The ``_ph_site_pairs`` record of one committed Funk crop pair."""
    paths = [os.path.join(funk.DATA, pair[side]["tif"]) for side in ("target", "moving")]
    same = pair["stains"] == "same"
    tokens = ("A594", "A594@1") if same else ("DAPI", "A594")
    files = dict(zip(tokens, paths))
    spec = ops_engine._ph_register_spec({
        "ops_ph_register_target": tokens[0], "ops_ph_secondary_window": crop_size, **extra})
    inventory = ops_engine._ph_file_inventory(files, spec)
    return ops_engine._ph_site_pairs(files, inventory, spec, [])["pairs"][tokens[1]]


def test_the_funk_crops_keep_the_estimate_ncc_and_method_of_nightly(monkeypatch):
    """Where raw phase correlation or band-pass passes, edge is not computed and nothing changes."""
    def refuse(*_args, **_kwargs):
        raise AssertionError("the edge estimator ran on a pair that passes without it")

    monkeypatch.setattr(ops_engine, "_ph_edge_plane", refuse)
    with open(funk.REFERENCE, encoding="utf-8") as handle:
        reference = json.load(handle)
    assert {p["id"] for p in reference["pairs"]} == set(NIGHTLY_FUNK_CROPS)
    keys = ("method", "raw_dy", "raw_dx", "ncc_before", "ncc_after", "route", "rule")
    for pair in reference["pairs"]:
        default = _funk_crop(pair, reference["crop_size"])
        alone = _funk_crop(pair, reference["crop_size"], ops_ph_register_estimators=["bandpass"])
        assert default["accepted"] and len(default["tried"]) == 1, pair["id"]
        assert [default[k] for k in keys] == [alone[k] for k in keys], pair["id"]
        method, *numbers = NIGHTLY_FUNK_CROPS[pair["id"]]
        assert default["method"] == method, pair["id"]
        assert [default[k] for k in keys[1:5]] == pytest.approx(numbers, abs=1e-5), pair["id"]


def test_one_stain_never_uses_edge_even_when_phase_correlation_fails():
    with open(funk.REFERENCE, encoding="utf-8") as handle:
        reference = json.load(handle)
    pair = next(p for p in reference["pairs"] if p["stains"] == "same")
    record = _funk_crop(pair, reference["crop_size"], ops_ph_secondary_min_ncc=0.999)
    assert record["method"] == "pc" and not record["accepted"] and len(record["tried"]) == 1


@pytest.mark.parametrize("fallback", ["model", "local_median"])
@pytest.mark.parametrize("plate", ["A", "B", "C"])
def test_the_funk_layouts_give_the_table_of_band_pass_alone(tmp_path, plate, fallback):
    """Two fields of A594 noise fail every estimator, keep the band-pass record and take the fallback shift."""
    if plate == "A":
        db, index = funk._one_acquisition(tmp_path, noise_sites=(3, 11))
        extra, token = {}, "A594"
    else:
        db, index = funk._two_acquisitions(tmp_path, via=True)
        token = "A594@1" if plate == "B" else "A594"
        extra = {"ops_ph_secondary_channels": "AF750" if plate == "B" else "A594,AF750"}
        for site, paths in index[1].items():
            if plate == "C":
                paths.pop("A594")
                paths["A594"] = paths.pop("A594@1")
            if site in (3, 11):
                rng = np.random.default_rng(site)
                tifffile.imwrite(paths[token], rng.integers(
                    0, 4000, (funk.FIELD, funk.FIELD)).astype(np.uint16))
    tables = []
    for estimators in (["bandpass"], ["bandpass", "edge"]):
        target = tmp_path / estimators[-1]
        target.mkdir()
        own = str(target / "measurements.db")
        funk._rows(own, funk._centres())
        ops_engine._ph_register_well_files(own, funk.PLATE, "A1", index, dict(
            funk.SETTINGS, ops_ph_register_estimators=estimators,
            ops_ph_register_fallback=fallback, **extra))
        tables.append(funk._table(own))
    pd.testing.assert_frame_equal(*tables, check_exact=True)
    assert (tables[1].query("token == @token and site in (3, 11)")["method"] == (
        "local_corrected" if fallback == "local_median" else "model")).all()


def test_a_well_that_failed_before_edge_existed_is_registered_again(tmp_path):
    db, index = _periscope_well(tmp_path, (2.0, 1.0))
    with pytest.raises(ops_engine.PhenotypeRegistrationError):
        ops_engine._ph_register_well_files(
            db, PLATE, "A1", index, _settings(ops_ph_register_estimators=["bandpass"]))
    report = ops_engine._ph_register_well_files(db, PLATE, "A1", index, _settings())
    assert "resumed" not in report
    assert (read_table(db, TABLE)["method"] == "edge").all()
    assert "resumed" in ops_engine._ph_register_well_files(db, PLATE, "A1", index, _settings())
