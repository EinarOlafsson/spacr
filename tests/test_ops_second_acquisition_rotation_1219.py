"""Item 1219: the rotation and scale of a second phenotype acquisition are measured inside its fields.

The synthetic wells have the file layout of Funk plates B and C. Every file
other than the DAPI stack drifts with the site number, so the fields do not
follow the model of shift against position, as on the real plate B, where
that model dropped the rotation on every field. The rotation has to come back
within 0.5 px at the field corners, and none may be applied where there is none.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tifffile

pytest.importorskip("scipy")
pytest.importorskip("skimage")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from spacr.settings import DEFAULT_CHANGES, _fold_older_defaults

PLATE = "P_1219"
TABLE = "ops_phenotype_registration"
SIDE, WINDOW, GRID, PITCH = 960, 512, 5, 900.0
FULL = (2960, 2960)
LAYOUTS = {
    "B": {"ops_ph_acquisitions": {"phenotype": "DAPI,GFP,A594", "phenotype_af750": "AF750",
                                  "register_on": "A594"}},
    "C": {"ops_ph_acquisitions": {"phenotype": "DAPI,GFP", "phenotype_a594": "A594,AF750"}}}
SOURCE = {"B": "A594@1", "C": "A594"}
LINEAR = [f"infield_{name}" for name in ("px", "se_px", "spread_px", "residual_px")]


def _warp(mrad=0.0, scale=1.0):
    """The map from a point of the first acquisition to the second, about the well centre."""
    angle = mrad / 1000.0
    return scale * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def _centres(grid=GRID, pitch=PITCH):
    """Serpentine raster in site order, centred on the well."""
    row = np.repeat(np.arange(grid), grid)
    column = np.tile(np.arange(grid), grid)
    column = np.where(row % 2, grid - 1 - column, column)
    return (np.column_stack([row, column]) - (grid - 1) / 2.0) * pitch


def _drift(count):
    """The shift between two files of a field: a wave over the site number, up to 9 px."""
    turn = 2 * np.pi * np.arange(count) / 10.0
    return np.column_stack([9.0 * np.sin(turn), 6.0 * np.cos(turn)])


def _spots(points, amplitude, sigma):
    grid = np.arange(SIDE, dtype=float)
    keep = ((points > -30) & (points < SIDE + 30)).all(axis=1)
    points, amplitude = points[keep], np.broadcast_to(amplitude, keep.shape)[keep]
    gy = np.exp(-(grid[None, :] - points[:, 0:1]) ** 2 / (2 * sigma ** 2))
    gx = np.exp(-(grid[None, :] - points[:, 1:2]) ** 2 / (2 * sigma ** 2))
    return (gy * amplitude[:, None]).T @ gx


def _well(tmp_path, layout, warp, seed=1219):
    """One well of real images; returns ``(db, index, settings, sample)``.

    ``sample(site, u)`` is where the second acquisition holds the point at
    ``u`` from the centre of field ``site``, also from the field centre.
    """
    rng = np.random.default_rng(seed)
    centres = _centres()
    reach = np.abs(centres).max() + SIDE
    nuclei = rng.uniform(-reach, reach, size=(int(500 * (2 * reach / SIDE) ** 2), 2))
    amplitude = rng.uniform(300, 1500, len(nuclei))
    drift, move = _drift(len(centres)), np.array([-15.0, 18.5])

    def image(points, size, level):
        bright = amplitude if size > 3 else 3000.0
        return (_spots(points, bright, size) + level
                + rng.normal(0, 20, (SIDE, SIDE))).clip(0, 65535).astype(np.uint16)

    first, second = list(LAYOUTS[layout]["ops_ph_acquisitions"])[:2]
    files = {}
    for site, centre in enumerate(centres):
        here = nuclei - centre + SIDE / 2.0
        there = nuclei @ warp.T + move + drift[site] - centre + SIDE / 2.0
        stack = np.stack([image(here, 3.0, 200.0), image(here, 3.0, 300.0)])
        planes = {(first, "DAPI-GFP"): stack,
                  (second, SOURCE[layout]): image(there, 6.0, 400.0),
                  (second, "AF750"): rng.integers(100, 400, (SIDE, SIDE)).astype(np.uint16)}
        if layout == "B":
            planes[(first, "A594")] = image(here + drift[site] + [7.0, -4.0], 6.0, 400.0)
        files[site] = {}
        for (folder, token), plane in planes.items():
            (tmp_path / folder).mkdir(exist_ok=True)
            path = tmp_path / folder / f"20X_x_A1_{token.split('@')[0]}_Site-{site}.tif"
            tifffile.imwrite(path, plane)
            files[site][token] = str(path)
    db = str(tmp_path / "measurements.db")
    _rows(db, centres, (SIDE, SIDE))

    def sample(site, u):
        return warp @ (centres[site] + u) + move + drift[site] - centres[site]

    return db, {1: files}, dict(LAYOUTS[layout], ops_ph_secondary_window=WINDOW), sample


def _rows(db, centres, shape, well="A1"):
    frame = pd.DataFrame({"plate": PLATE, "well": well, "site": range(len(centres)),
                          "centre_y": centres[:, 0], "centre_x": centres[:, 1], "sbs_site": 0,
                          "is_anchor": [int(s == 0) for s in range(len(centres))]})
    ops_engine._replace_well_rows(db, "ops_phenotype", ops_engine._ph_transform_columns(
        frame, 1.0, 0.0, shape), PLATE, well)


def _table(db, well="A1"):
    rows = ops_engine._well_rows(db, TABLE, PLATE, well)
    return {token: part.sort_values("site").reset_index(drop=True)
            for token, part in rows.groupby("token")}


def _corner_errors(db, index, settings, sample, channel):
    """The distance, per field and corner, between where ``channel`` is read and where it is."""
    reads = ops_engine._ph_field_reads(db, PLATE, "A1", settings, index[1])
    half, ends = (SIDE - 1) / 2.0, np.array([0, SIDE - 1])
    out = []
    for site in index[1]:
        y, x = ops_engine._ph_samples(reads[site]["by_channel"][channel], (SIDE, SIDE), ends, ends)
        for i, row in enumerate(ends):
            for j, column in enumerate(ends):
                truth = sample(site, np.array([row, column]) - half)
                out.append(np.hypot(*(np.array([y[i, j], x[i, j]]) - half - truth)))
    return np.array(out)


@pytest.mark.parametrize("layout", ["B", "C"])
def test_a_rotation_hidden_by_drift_is_recovered_at_the_field_corners(tmp_path, layout):
    warp = _warp(1.75)
    db, index, settings, sample = _well(tmp_path, layout, warp)
    old = ops_engine._ph_register_well_files(db, PLATE, "A1", index,
                                             dict(settings, ops_ph_register_linear="stage"))
    before = _table(db)[SOURCE[layout]]
    assert (before["linear_applied"] == 0).all() and before["gradient_px"].iloc[0] > 0.5
    assert "linear_source" not in before.columns
    assert (before["fit_residual"] > 3.0).mean() > 0.05 and old["qc"]["status"] == "pass"
    missed = _corner_errors(db, index, settings, sample, "AF750")

    report = ops_engine._ph_register_well_files(db, PLATE, "A1", index, settings)
    table = _table(db)
    own, rider = table[SOURCE[layout]], table["AF750"]
    matrix = own[["m11", "m12", "m21", "m22"]].iloc[0].to_numpy().reshape(2, 2)
    error = np.linalg.norm(matrix - warp, 2) * np.hypot(*FULL) / 2.0
    print(f"plate {layout}: {report['models'][SOURCE[layout]]['infield']}; "
          f"linear part off by {error:.3f} px at the corner of a 2960 px field")
    assert (own["linear_applied"] == 1).all() and set(own["linear_note"]) == {"applied"}
    assert error <= 0.5
    np.testing.assert_array_equal(own[["dy", "dx"]], before[["dy", "dx"]])
    values = ["dy", "dx", "m11", "m12", "m21", "m22", "linear_applied"]
    np.testing.assert_array_equal(rider[values], own[values])
    assert set(rider["route"]) == {f"rides:{SOURCE[layout]}"}
    errors = _corner_errors(db, index, settings, sample, "AF750")
    print(f"plate {layout}: AF750 corner error median {np.median(missed):.2f} max "
          f"{missed.max():.2f} px before, {np.median(errors):.2f} and {errors.max():.2f} after")
    assert errors.max() <= 0.5 < np.median(missed)
    assert not [w for w in report["qc"]["tokens"][SOURCE[layout]]["warnings"] if "rotation" in w]
    if layout == "B":
        first = table["A594"]
        assert (first["linear_applied"] == 0).all()
        assert set(first["linear_note"]) == {"one acquisition"}
    again = ops_engine._ph_register_well_files(db, PLATE, "A1", index, settings)
    assert again["resumed"] == len(index[1])


@pytest.mark.parametrize("warp, applied", [(_warp(), False), (_warp(scale=1.002), True)])
def test_a_pure_shift_gets_no_linear_part_and_a_scale_is_recovered(tmp_path, warp, applied):
    db, index, settings, sample = _well(tmp_path, "B", warp)
    ops_engine._ph_register_well_files(db, PLATE, "A1", index, settings)
    own = _table(db)["A594@1"]
    assert (own["linear_applied"] == int(applied)).all()
    assert set(own["linear_note"]) == {"applied" if applied else "not needed"}
    matrix = own[["m11", "m12", "m21", "m22"]].iloc[0].to_numpy().reshape(2, 2)
    if not applied:
        np.testing.assert_array_equal(matrix, np.eye(2))
    assert np.linalg.norm(matrix - warp, 2) * np.hypot(*FULL) / 2.0 <= 0.5
    assert _corner_errors(db, index, settings, sample, "AF750").max() <= 0.5


def test_a_change_of_magnification_toward_the_edge_is_not_read_as_rotation_or_scale():
    """Opposite corners that move alike cancel, here 0.8 % of the field shift of plate B."""
    corners = {name: (np.array(at, float) * 996, np.array([-111.4, -32.1]) * 1.008)
               for name, at in {"a": (-1, -1), "b": (-1, 1), "c": (1, -1), "d": (1, 1)}.items()}
    np.testing.assert_allclose(ops_engine._ph_field_gradient(corners), 0.0, atol=1e-12)
    del corners["b"]
    assert ops_engine._ph_field_gradient(corners) is None


def _given(tmp_path, monkeypatch, gradient, noise=0.3, grid=20, measured=None, accepted=None,
           wells=("A1",)):
    """Wells of plate B with given estimates, no image: ``gradient(position, well)`` per field.

    ``noise`` is the standard deviation, in pixels, of each corner estimate.
    """
    rng = np.random.default_rng(7)
    centres = _centres(grid, 2600.0)
    drift = _drift(len(centres))
    index, where = {}, {}
    db = str(tmp_path / "measurements.db")
    for well in wells:
        files = {}
        for site in range(len(centres)):
            files[site] = {token: f"/x/{well}/{folder}/{token}_{site}.tif" for folder, token in
                           (("phenotype", "DAPI-GFP"), ("phenotype", "A594"),
                            ("phenotype_af750", "A594@1"), ("phenotype_af750", "AF750"))}
            where[files[site]["A594@1"]] = (well, site)
        index[well] = {1: files}
        _rows(db, centres, FULL, well)
    measured = len(centres) if measured is None else measured

    def pairs(paths, inventory, spec, unreadable, only=None):
        if only is not None:
            return {token: 0.3 for token in only}
        well, site = where[paths["A594@1"]]
        ok = accepted is None or site in accepted
        inside = gradient(centres[site], well)
        corners = {name: (np.array(at, float) * 996,
                          inside @ (np.array(at, float) * 996) + rng.normal(0, noise, 2))
                   for name, at in {"a": (-1, -1), "b": (-1, 1), "c": (1, -1), "d": (1, 1)}.items()}
        out = {}
        for token, shift in (("A594", drift[site]),
                             ("A594@1", drift[site] + inside @ centres[site])):
            out[token] = {
                "raw_dy": shift[0], "raw_dx": shift[1], "ncc_before": 0.0,
                "ncc_after": 0.65 if ok else 0.1, "spread": np.nan, "route": "direct",
                "method": "bandpass", "rule": "bandpass_ncc>=0.5", "accepted": ok,
                "direct": (0.0, 0.0, 0.65), "tried": [("bandpass", 0.65, ok)],
                "offcentre_residual": 0.3 if ok else np.nan,
                "infield": (ops_engine._ph_field_gradient(corners) if ok and token == "A594@1"
                            and site < measured and spec["linear"] == "field" else None)}
        return {"shape": FULL, "pairs": out}

    monkeypatch.setattr(ops_engine, "_ph_site_pairs", pairs)
    #: One field at a time: the noise of ``pairs`` is drawn in field order.
    return db, index, {**LAYOUTS["B"], "ops_ph_stage_threads": 1}


def _turn(mrad):
    return np.eye(2) - _warp(mrad)


@pytest.mark.parametrize("noise", [0.3, 1.0, 3.0])
def test_noise_and_drift_make_no_rotation(tmp_path, monkeypatch, noise):
    db, index, settings = _given(tmp_path, monkeypatch, lambda at, well: np.zeros((2, 2)), noise)
    ops_engine._ph_register_well_files(db, PLATE, "A1", index["A1"], settings)
    own = _table(db)["A594@1"]
    print(noise, own[["infield_fields", *LINEAR, "linear_note"]].iloc[0].to_dict())
    assert (own["linear_applied"] == 0).all() and own["gradient_px"].iloc[0] < 0.5
    np.testing.assert_array_equal(own[["m11", "m12", "m21", "m22"]].iloc[0], [1, 0, 0, 1])


def test_each_well_gets_its_own_rotation(tmp_path, monkeypatch):
    turns = {"A1": 1.75, "A2": -0.9, "B1": 0.0}
    db, index, settings = _given(tmp_path, monkeypatch, lambda at, well: _turn(turns[well]),
                                 wells=tuple(turns))
    for well, mrad in turns.items():
        report = ops_engine._ph_register_well_files(db, PLATE, well, index[well], settings)
        own = _table(db, well)["A594@1"]
        assert (own["linear_applied"] == int(mrad != 0)).all()
        assert report["models"]["A594@1"]["infield"]["rotation_mrad"] == pytest.approx(
            mrad, abs=0.05)
        matrix = own[["m11", "m12", "m21", "m22"]].iloc[0].to_numpy().reshape(2, 2)
        assert np.linalg.norm(matrix - _warp(mrad), 2) * np.hypot(*FULL) / 2.0 <= 0.5


@pytest.mark.parametrize("change, applied", [(0.2, True), (2.0, False)])
def test_a_rotation_that_changes_across_the_well_is_refused_and_said(
        tmp_path, monkeypatch, change, applied):
    reach = np.abs(_centres(20, 2600.0)).max()
    db, index, settings = _given(
        tmp_path, monkeypatch,
        lambda at, well: _turn(1.75 + change * at[1] / reach))
    report = ops_engine._ph_register_well_files(db, PLATE, "A1", index["A1"], settings)
    own = _table(db)["A594@1"]
    warnings = [w for w in report["qc"]["tokens"]["A594@1"]["warnings"] if "rotation" in w]
    assert (own["linear_applied"] == int(applied)).all()
    if applied:
        assert warnings == []
        return
    assert own["infield_spread_px"].iloc[0] > 1.0
    assert (own["m11"] == 1).all() and (own["m12"] == 0).all()
    assert len(warnings) == 1 and "halves of the well differ" in warnings[0]
    left = own["infield_px"].iloc[0]
    assert 3.0 < left < 4.5
    assert f"about {left:.2f} px (measured in the fields)" in warnings[0]
    again = ops_engine._ph_register_well_files(db, PLATE, "A1", index["A1"], settings)
    assert warnings[0] in again["qc"]["tokens"]["A594@1"]["warnings"]


@pytest.mark.parametrize("measured, said", [
    (0, "0 fields have an estimate in all four corners, 40 needed"),
    (30, "30 fields have an estimate in all four corners, 40 needed")])
def test_too_few_fields_with_corners_keep_the_shift_only_and_say_so(
        tmp_path, monkeypatch, measured, said):
    db, index, settings = _given(tmp_path, monkeypatch, lambda at, well: _turn(1.75),
                                 measured=measured)
    report = ops_engine._ph_register_well_files(db, PLATE, "A1", index["A1"], settings)
    own = _table(db)["A594@1"]
    assert (own["linear_applied"] == 0).all() and (own["infield_fields"] == measured).all()
    [warning] = [w for w in report["qc"]["tokens"]["A594@1"]["warnings"] if "rotation" in w]
    assert said in warning and "px (" in warning


def test_the_pooled_fields_are_not_chosen_by_the_position_model(tmp_path, monkeypatch):
    """Fields over 3 px from the position model are pooled; rejected ones are not."""
    kept = {s for s in range(400) if s % 20}
    db, index, settings = _given(tmp_path, monkeypatch, lambda at, well: _turn(1.75),
                                 accepted=kept)
    ops_engine._ph_register_well_files(db, PLATE, "A1", index["A1"], settings)
    own = _table(db)["A594@1"]
    far = own[(own["fallback"] == 0) & (own["fit_residual"] > 3.0)]
    assert len(far) > 100 and np.isfinite(far["infield_g12"]).all()
    assert (own["infield_fields"] == len(kept)).all() and (own["linear_applied"] == 1).all()
    assert own.loc[own["fallback"] == 1, "infield_g12"].isna().all()


def test_rows_of_the_earlier_rule_are_measured_again_and_its_stamp_keeps_it(
        tmp_path, monkeypatch):
    db, index, settings = _given(tmp_path, monkeypatch, lambda at, well: _turn(1.75))
    older = {"settings_version": 1179, **settings}
    _fold_older_defaults(older, 1179)
    assert older["ops_ph_register_linear"] == DEFAULT_CHANGES[1181]["ops_ph_register_linear"] == "stage"
    ops_engine._ph_register_well_files(db, PLATE, "A1", index["A1"], older)
    before = _table(db)["A594@1"]
    assert (before["linear_applied"] == 0).all() and "linear_source" not in before.columns
    assert "resumed" in ops_engine._ph_register_well_files(db, PLATE, "A1", index["A1"], older)
    report = ops_engine._ph_register_well_files(db, PLATE, "A1", index["A1"], settings)
    assert "resumed" not in report and (_table(db)["A594@1"]["linear_applied"] == 1).all()


def test_a_plate_with_one_acquisition_does_not_read_the_setting(tmp_path):
    """Plate A: the rows and the report are the same under both values, without the new columns."""
    from tests import test_ops_file_registration_1212 as funk

    tables, reports = [], []
    for rule in ("stage", "field"):
        folder = tmp_path / rule
        folder.mkdir()
        db, index = funk._one_acquisition(folder)
        report = ops_engine._ph_register_well_files(
            db, funk.PLATE, "A1", index, dict(funk.SETTINGS, ops_ph_register_linear=rule))
        report.pop("seconds")
        tables.append(funk._table(db))
        reports.append(repr(report))
    pd.testing.assert_frame_equal(*tables, check_exact=True)
    assert reports[0] == reports[1] and "linear_source" not in tables[1].columns


def test_an_unknown_rule_is_refused_by_name():
    with pytest.raises(ValueError, match="ops_ph_register_linear must be one of"):
        ops_engine._ph_register_spec({"ops_ph_register_linear": "guess"})
