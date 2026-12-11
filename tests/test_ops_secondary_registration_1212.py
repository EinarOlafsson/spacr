"""Item 1212: per-field acceptance by NCC and the per-well shift model of a second phenotype acquisition.

A synthetic well of 5 x 5 fields is imaged twice; the second acquisition is
rotated by 10 mrad and translated by (-15, 18.5) px against the first, so
each field's true shift is linear in its stage position, as on Funk plate B
(1.75 mrad there). The tests check per-field recovery, the model, the
fallback of rejected fields, the refusal of a pair of two stains and of a
well that fails QC, and the schema row that keeps the old rule for old
settings files. The within-field rotation (a warp of the second
acquisition) is not implemented yet; its corner test is a strict xfail.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("skimage")
pytest.importorskip("pyarrow")
tifffile = pytest.importorskip("tifffile")

from spacr import ops_engine
from spacr.ops_store import read_table, write_table
from spacr.settings import DEFAULT_CHANGES, _fold_older_defaults

PLATE = "P_1212"
FIELD = 320
WINDOW = 256
SPACING = 400.0
THETA = 0.010
TRANSLATION = np.array([-15.0, 18.5])
ROTATION = np.array([[np.cos(THETA), -np.sin(THETA)],
                     [np.sin(THETA), np.cos(THETA)]])
SETTINGS = {"ops_ph_secondary_channels": "AF750",
            "ops_ph_secondary_registration": "phase_correlation",
            "ops_ph_secondary_window": WINDOW}


def _centres():
    """Field centres of a 5 x 5 raster in the well frame, site order."""
    offsets = (np.arange(5) - 2) * SPACING
    return [np.array([y, x]) for y in offsets for x in offsets]


def _blobs(seed=1212):
    """Gaussian nuclei over the well, ``(n, 2)`` global positions."""
    rng = np.random.default_rng(seed)
    extent = 2 * SPACING + FIELD
    count = int(70 * (2 * extent / FIELD) ** 2)
    return rng.uniform(-extent, extent, size=(count, 2))


def _render(points, rng, sigma=3.0):
    """A ``FIELD`` square image of Gaussian spots at field pixel ``points``."""
    grid = np.arange(FIELD, dtype=float)
    near = points[(points[:, 0] > -12) & (points[:, 0] < FIELD + 12)
                  & (points[:, 1] > -12) & (points[:, 1] < FIELD + 12)]
    gy = np.exp(-(grid[None, :] - near[:, 0:1]) ** 2 / (2 * sigma ** 2))
    gx = np.exp(-(grid[None, :] - near[:, 1:2]) ** 2 / (2 * sigma ** 2))
    image = gy.T @ gx * 3000.0 + 200.0
    return (image + rng.normal(0, 20, image.shape)).clip(0, 65535).astype(np.uint16)


def _true_shift(centre):
    """The shift that puts the second acquisition on the first at a field centre."""
    return -((ROTATION - np.eye(2)) @ centre + TRANSLATION)


def _true_sample(centre, u):
    """Where the first acquisition's field pixel ``centre + u`` lies in the second's field, relative to its centre."""
    return ROTATION @ u + (ROTATION - np.eye(2)) @ centre + TRANSLATION


def _well(tmp_path, noise_sites=(), second_tokens=("A594-AF750",),
          primary_token="DAPI-A594"):
    """Write the tiles and the ``ops_phenotype`` rows; return ``(db, index)``."""
    rng = np.random.default_rng(7)
    blobs = _blobs()
    moved = blobs @ ROTATION.T + TRANSLATION
    files = {}
    for site, centre in enumerate(_centres()):
        middle = np.array([FIELD / 2.0, FIELD / 2.0])
        first = _render(blobs - centre + middle, rng)
        second = _render(moved - centre + middle, rng)
        if site in noise_sites:
            second = rng.integers(0, 4000, second.shape).astype(np.uint16)
        a = tmp_path / f"20X_x_A1_{primary_token}_Site-{site}.tif"
        b = tmp_path / f"20X_x_A1_{second_tokens[0]}_Site-{site}.tif"
        tifffile.imwrite(a, np.stack([first, first]))
        tifffile.imwrite(b, np.stack([second, second]))
        files[site] = {primary_token: str(a), second_tokens[0]: str(b)}
    db = str(tmp_path / "measurements.db")
    frame = pd.DataFrame([{
        "plate": PLATE, "well": "A1", "site": site,
        "centre_y": float(c[0]), "centre_x": float(c[1]), "sbs_site": 0,
        "is_anchor": int(site == 0)} for site, c in enumerate(_centres())])
    frame = ops_engine._ph_transform_columns(frame, 1.0, 0.0, (FIELD, FIELD))
    write_table(db, "ops_phenotype", frame)
    return db, {1: files}


def _rows(db):
    return read_table(db, "ops_phenotype").set_index("site").sort_index()


def test_every_field_is_recovered_and_accepted(tmp_path):
    db, index = _well(tmp_path)
    report = ops_engine._ph_secondary_shifts(db, PLATE, "A1", index, SETTINGS)
    rows = _rows(db)
    assert report["method"] == "ncc" and report["qc"]["status"] == "pass"
    assert report["fallbacks"] == 0
    assert (rows["secondary_method"] == "ncc").all()
    assert (rows["secondary_ncc"] >= 0.9).all()
    for site, centre in enumerate(_centres()):
        raw = rows.loc[site, ["secondary_raw_dy", "secondary_raw_dx"]].to_numpy(float)
        assert np.abs(raw - _true_shift(centre)).max() <= 0.5, site
        applied = rows.loc[site, ["secondary_dy", "secondary_dx"]].to_numpy(float)
        assert np.abs(applied - _true_shift(centre)).max() <= 1.0, site


def test_the_shift_model_recovers_rotation_and_translation(tmp_path):
    db, index = _well(tmp_path)
    report = ops_engine._ph_secondary_shifts(db, PLATE, "A1", index, SETTINGS)
    model = report["model"]
    assert model["rotation_mrad"] == pytest.approx(1000 * THETA, abs=0.3)
    assert model["scale"] == pytest.approx(1.0, abs=1e-3)
    rows = _rows(db)
    for site, centre in enumerate(_centres()):
        fit = rows.loc[site, ["secondary_fit_dy", "secondary_fit_dx"]].to_numpy(float)
        assert np.abs(fit - _true_shift(centre)).max() <= 0.5, site
    assert rows["secondary_fit_residual"].max() <= 0.5
    assert report["qc"]["fit_rms_px"] <= 0.5


def test_a_rejected_field_takes_the_model_shift_not_the_well_median(tmp_path):
    corner = 0
    db, index = _well(tmp_path, noise_sites=(corner,))
    report = ops_engine._ph_secondary_shifts(db, PLATE, "A1", index, SETTINGS)
    rows = _rows(db)
    assert report["fallbacks"] == 1 and rows.loc[corner, "secondary_fallback"] == 1
    assert rows.loc[corner, "secondary_ncc"] < 0.3
    applied = rows.loc[corner, ["secondary_dy", "secondary_dx"]].to_numpy(float)
    truth = _true_shift(_centres()[corner])
    assert np.abs(applied - truth).max() <= 1.0
    median = np.median([_true_shift(c) for c in _centres()], axis=0)
    assert np.abs(median - truth).max() > 5.0


def test_the_old_rule_replays_for_a_file_stamped_before_1164(tmp_path):
    assert DEFAULT_CHANGES[1164] == {"ops_ph_secondary_accept": "running_median"}
    old = dict(SETTINGS)
    _fold_older_defaults(old, 1163)
    assert old["ops_ph_secondary_accept"] == "running_median"
    db, index = _well(tmp_path)
    report = ops_engine._ph_secondary_shifts(db, PLATE, "A1", index, old)
    rows = _rows(db)
    assert report["method"] == "running_median" and "qc" not in report
    assert (rows["secondary_method"] == "running_median").all()
    assert "secondary_fit_residual" not in rows.columns
    assert ops_engine._ph_secondary_shifts(db, PLATE, "A1", index, old) == {"resumed": 25}
    again = ops_engine._ph_secondary_shifts(db, PLATE, "A1", index, SETTINGS)
    assert again["replaced_rule"] == ["running_median"]
    assert _rows(db)["secondary_method"].eq("ncc").all()
    resumed = ops_engine._ph_secondary_shifts(db, PLATE, "A1", index, SETTINGS)
    assert resumed["resumed"] == 25 and resumed["qc"]["status"] == "pass"


def test_a_well_that_fails_qc_is_refused(tmp_path):
    db, index = _well(tmp_path, noise_sites=range(20))
    with pytest.raises(ValueError, match="failed its QC"):
        ops_engine._ph_secondary_shifts(db, PLATE, "A1", index, SETTINGS)
    with pytest.raises(ValueError, match="failed its QC"):
        ops_engine._ph_secondary_shifts(db, PLATE, "A1", index, SETTINGS)


def test_a_pair_of_two_stains_is_refused_not_registered_to_zero(tmp_path):
    db, index = _well(tmp_path, second_tokens=("A594-AF750",), primary_token="DAPI-GFP")
    plate_c = dict(SETTINGS, ops_ph_secondary_channels="A594,AF750")
    assert ops_engine._ph_secondary_pair(index[1][0], ["A594", "AF750"]) == ("DAPI", "A594")
    with pytest.raises(ValueError, match="no channel in common"):
        ops_engine._ph_secondary_shifts(db, PLATE, "A1", index, plate_c)
    old = dict(plate_c, ops_ph_secondary_accept="running_median")
    assert ops_engine._ph_secondary_shifts(db, PLATE, "A1", index, old)["registered"] == 25


def test_the_acceptance_settings_are_checked():
    with pytest.raises(ValueError, match="ops_ph_secondary_accept"):
        ops_engine._ph_secondary_acceptance(dict(SETTINGS, ops_ph_secondary_accept="x"))
    with pytest.raises(ValueError, match="ops_ph_secondary_min_ncc"):
        ops_engine._ph_secondary_acceptance(dict(SETTINGS, ops_ph_secondary_min_ncc=1.5))
    assert ops_engine._ph_secondary_acceptance(SETTINGS) == {"accept": "ncc", "min_ncc": 0.8}
    assert set(ops_engine._ph_secondary(SETTINGS)) == {
        "channels", "registration", "window", "fallback"}


@pytest.mark.xfail(strict=True, reason="item 1212 (2): the within-field rotation "
                   "warp of the second acquisition is not implemented; readers "
                   "apply a whole-pixel translation")
def test_the_applied_registration_is_within_half_a_pixel_at_the_field_corners(tmp_path):
    db, index = _well(tmp_path)
    ops_engine._ph_secondary_shifts(db, PLATE, "A1", index, SETTINGS)
    by_site = ops_engine._ph_secondary_by_site(db, PLATE, "A1", SETTINGS)
    half = FIELD / 2.0
    corners = [np.array([dy, dx]) for dy in (-half, half) for dx in (-half, half)]
    for site, centre in enumerate(_centres()):
        entry = by_site[site]
        matrix = np.asarray(entry.get("matrix", np.eye(2)), float)
        shift = np.array([entry["dy"], entry["dx"]], float)
        for u in corners:
            applied = matrix @ u - shift
            assert np.abs(applied - _true_sample(centre, u)).max() <= 0.5, (site, u)


FIXTURE = "/nas_mnt/data/sync/spacr_fixtures/1212"


@pytest.mark.skipif(not __import__("os").path.isdir(FIXTURE),
                    reason=f"the plate B A2 fixture of item 1212 is not at {FIXTURE}")
def test_plate_b_a2_fields_are_recovered_from_the_real_fixture():
    pytest.skip(f"{FIXTURE} exists; the real-data assertions are written once its "
                "layout (design note section 7) is known")
