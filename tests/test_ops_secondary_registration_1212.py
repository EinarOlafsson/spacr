"""Item 1212: per-field acceptance by NCC and the per-well shift model of a second phenotype acquisition.

A synthetic well of 5 x 5 fields is imaged twice; the second acquisition is
rotated by 10 mrad and translated by (-15, 18.5) px against the first, so
each field's true shift is linear in its stage position, as on Funk plate B
(1.75 mrad there). The tests check per-field recovery, the model, the
fallback of rejected fields, the refusal of a pair of two stains and of a
well that fails QC, and the schema row that keeps the old rule for old
settings files. The within-field rotation (a warp of the second
acquisition) is item 1212 lane 1; its corner test reads the warp.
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
            "ops_ph_register_files": "shift_ncc",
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
    old = {**SETTINGS, "ops_ph_register_files": "none",
           "ops_ph_secondary_registration": "phase_correlation"}
    _fold_older_defaults(old, 1163)
    assert old["ops_ph_register_files"] == "shift_running_median"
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
    old = dict(plate_c, ops_ph_register_files="shift_running_median")
    assert ops_engine._ph_secondary_shifts(db, PLATE, "A1", index, old)["registered"] == 25


def test_the_acceptance_settings_are_checked():
    with pytest.raises(ValueError, match="ops_ph_register_files"):
        ops_engine._ph_secondary_acceptance(dict(SETTINGS, ops_ph_register_files="x"))
    with pytest.raises(ValueError, match="ops_ph_secondary_min_ncc"):
        ops_engine._ph_secondary_acceptance(dict(SETTINGS, ops_ph_secondary_min_ncc=1.5))
    assert ops_engine._ph_secondary_acceptance(SETTINGS) == {"accept": "ncc", "min_ncc": 0.8}
    assert set(ops_engine._ph_secondary(SETTINGS)) == {
        "channels", "registration", "window", "fallback"}


def test_the_applied_registration_is_within_half_a_pixel_at_the_field_corners(
        tmp_path, monkeypatch):
    """The warp (item 1212 lane 1) puts every field corner within 0.5 px.

    The ``ops_phenotype_registration`` rows are written here from the phase 1
    model (linear part ``I - G``, each field's own estimate), as lane 2
    writes them; the reader and the warp are lane 1's.
    """
    from spacr import ops_store

    table = "ops_phenotype_registration"
    if table not in ops_store.OPS_TABLES:
        monkeypatch.setattr(ops_store, "OPS_TABLES", ops_store.OPS_TABLES + (table,))
    db, index = _well(tmp_path)
    report = ops_engine._ph_secondary_shifts(db, PLATE, "A1", index, SETTINGS)
    linear = np.eye(2) - np.asarray(report["model"]["gradient"], float)
    rows = _rows(db)
    write_table(db, table, pd.DataFrame([{
        "plate": PLATE, "well": "A1", "site": int(site), "token": "A594-AF750",
        "route": "direct", "method": "pc",
        "dy": float(rows.loc[site, "secondary_raw_dy"]),
        "dx": float(rows.loc[site, "secondary_raw_dx"]),
        "m11": linear[0, 0], "m12": linear[0, 1], "m21": linear[1, 0], "m22": linear[1, 1]}
        for site in rows.index]))
    settings = dict(SETTINGS, ops_ph_register_files="ncc")
    reads = ops_engine._ph_field_reads(db, PLATE, "A1", settings, index[1])
    half = (FIELD - 1) / 2.0
    corners = np.array([0, FIELD - 1])
    for site, centre in enumerate(_centres()):
        transform = reads[site]["by_channel"]["AF750"]
        sample_y, sample_x = ops_engine._ph_samples(transform, (FIELD, FIELD), corners, corners)
        for i, y in enumerate(corners):
            for j, x in enumerate(corners):
                u = np.array([y - half, x - half])
                applied = np.array([sample_y[i, j], sample_x[i, j]]) - half
                assert np.abs(applied - _true_sample(centre, u)).max() <= 0.5, (site, y, x)
    stack = ops_engine._ph_read_field(index[1][0], ("DAPI", "AF750"), [], reads[0])
    covered = ops_engine._ph_field_coverage(reads[0], ("DAPI", "AF750"), (FIELD, FIELD))
    first, second = stack[..., 0][covered], stack[..., 1][covered]
    assert np.corrcoef(first, second)[0, 1] >= 0.95


FIXTURE = "/nas_mnt/data/sync/spacr_fixtures/1212"


FIXTURE_REFERENCE = "reference.json"


def _fixture_plane(entry):
    """The max-projected plane of one fixture file, float32 (``source_file``, ``channel``)."""
    import os

    path = entry["source_file"]
    matched = ops_engine._match_tile(os.path.basename(path))
    tokens = {matched[3] if matched else entry["channel"]: path}
    found = ops_engine._ph_read_field(tokens, (entry["channel"],), [])
    assert found is not None, path
    return found[..., 0].astype(np.float32)


@pytest.mark.skipif(not __import__("os").path.isfile(
    __import__("os").path.join(FIXTURE, FIXTURE_REFERENCE)),
    reason=f"the item 1212 fixture is not at {FIXTURE} (needs {FIXTURE_REFERENCE})")
def test_every_fixture_field_is_recovered_with_sign_and_an_ncc_gain():
    """Home acceptance of item 1212 on the full fixture.

    ``<FIXTURE>/reference.json`` has the schema of
    ``tests/data/ops_registration_1212/reference.json``, one pair per field and
    file: ``target``/``moving`` (``source_file``, ``channel``), ``stains``,
    ``kind`` and the full-field ``reference_dy``/``reference_dx`` in the sign
    of ``_ph_shift_plane``. Each pair is estimated on whole fields as the run
    estimates it (raw planes for one stain, band-passed for two, the centre
    ``ops_ph_secondary_window``). Every pair must lie within 2 px of the
    reference with the reference sign on each axis over 2 px, gain NCC
    (after > before) and reach its threshold. The NCC distribution of the
    accepted and rejected pairs per pair kind is printed (``pytest -s``).
    """
    import json
    import os

    with open(os.path.join(FIXTURE, FIXTURE_REFERENCE), encoding="utf-8") as handle:
        reference = json.load(handle)
    spec = ops_engine._ph_register_spec({})
    records, failures = [], []
    for pair in reference["pairs"]:
        target, moving = _fixture_plane(pair["target"]), _fixture_plane(pair["moving"])
        same = pair["stains"] == "same"
        if not same:
            target = ops_engine._ph_bandpass(target, spec["sigmas"])
            moving = ops_engine._ph_bandpass(moving, spec["sigmas"])
        found = ops_engine._ph_pair_estimate(target, moving, spec["window"])
        truth = np.array([pair["reference_dy"], pair["reference_dx"]], float)
        estimate = np.array([found["raw_dy"], found["raw_dx"]], float)
        threshold = spec["min_ncc"] if same else spec["min_ncc_bandpass"]
        error = float(np.abs(estimate - truth).max())
        sign = all(np.sign(estimate[a]) == np.sign(truth[a]) for a in range(2) if abs(truth[a]) > 2)
        gain = found["ncc_after"] > found["ncc_before"]
        accepted = found["ncc_after"] >= threshold
        kind = f"{pair.get('kind', 'pair')}/{pair['stains']}"
        records.append({"kind": kind, "ncc_after": found["ncc_after"], "accepted": accepted})
        print(f"{pair['id']} {kind} reference {truth.round(1).tolist()} estimate "
              f"{estimate.round(1).tolist()} error {error:.2f} px ncc "
              f"{found['ncc_before']:.3f} -> {found['ncc_after']:.3f} accepted {accepted}")
        if error > 2.0 or not sign or not gain or not accepted:
            failures.append((pair["id"], round(error, 2), sign, gain, accepted))
    print(json.dumps(ops_engine._ph_ncc_distribution(records), indent=1))
    assert records, "the fixture reference lists no pair"
    assert not failures, failures
