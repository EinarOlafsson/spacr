"""Item 1139, stage B: a nearest-missed seam cell is rescued into its nearest field.

RATCHET: a two-field seam whose nearest field lost the seam cell (its cell
was not segmented there) must end owned by the nearest field after the
rescue, (a) when that field's raw masks hold the cell's nucleus
(``'cellless_nucleus'``: the cell mask is moved in and paired with that
raw nucleus) and (b) when they do not (``'no_copy'``: cell and nucleus are
both moved in). The rescued cell is measured from the nearest field's own
pixels only (field 0 is all 1.0, field 1 all 2.0), gets a deterministic
new label, and names the copy it came from. A ``'cut'`` cell is rescued
only when the moved mask lies wholly inside the nearest field. Every cell
left missed carries a reason (THE GUARD), and ``reown-fields`` does the
same from the stored folder.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from spacr.ops_merge import field_transform
from spacr.ops_store import write_table

SIDE = 200
PLATE = "P1"
CHANNELS = "DAPI,GFP"


def _cell(y, x, *, missing_in=(), cut_in=(), nucleus=5, radius=12):
    """One planted cell: well centre, the fields that lost it, the fields
    whose mask-pass row says it touches the edge."""
    return {"y": y, "x": x, "missing_in": set(missing_in),
            "cut_in": set(cut_in), "nucleus": nucleus, "radius": radius}


def _run(tmp_path, cells, *, raw: bool, origins=None, images=True,
         monkeypatch=None):
    """A stored two-field run, then the ph_ownership phase on it."""
    origins = origins or {0: (0.0, 0.0), 1: (0.0, 120.0)}
    db = str(tmp_path / "measurements.db")
    rows = []
    for site, (oy, ox) in origins.items():
        transform = field_transform(1.0, 0.0, (oy + 100.0, ox + 100.0),
                                    (SIDE, SIDE))
        rows.append({"plate": PLATE, "well": "A1", "site": site,
                     "centre_y": oy + 100.0, "centre_x": ox + 100.0,
                     "is_anchor": 1, "scale": 1.0, "rotation_deg": 0.0,
                     "offset_y": float(transform[2][0]),
                     "offset_x": float(transform[2][1]),
                     "field_height": SIDE, "field_width": SIDE,
                     "transform_source": "anchor", "refined": 0})
    write_table(db, "ops_phenotype", pd.DataFrame(rows))
    yy, xx = np.mgrid[:SIDE, :SIDE]
    table = []
    folder = tmp_path / "A1" / "phenotype_masks"
    folder.mkdir(parents=True)
    for site, (oy, ox) in origins.items():
        nuclei = np.zeros((SIDE, SIDE), np.uint32)
        masks = np.zeros((SIDE, SIDE), np.uint32)
        raw_nuclei = np.zeros((SIDE, SIDE), np.uint32)
        label = 0
        for k, cell in enumerate(cells):
            row, col = cell["y"] - oy, cell["x"] - ox
            disk = np.hypot(yy - row, xx - col)
            if not (disk <= cell["radius"]).any():
                continue
            raw_nuclei[disk <= cell["nucleus"]] = k + 1
            if site in cell["missing_in"]:
                continue
            label += 1
            nuclei[disk <= cell["nucleus"]] = label
            masks[disk <= cell["radius"]] = label
            table.append({"plate": PLATE, "well": "A1", "site": site,
                          "label": label, "centroid_row": row,
                          "centroid_col": col,
                          "touches_field_edge": site in cell["cut_in"],
                          "nucleus_touches_field_edge": False})
        arrays = {"nuclei": nuclei, "cells": masks}
        if raw:
            arrays["nuclei_raw"] = raw_nuclei
        np.savez_compressed(folder / f"site-{site}.npz", **arrays)
    frame = pd.DataFrame(table)
    means = {f"{part}_{ch.lower()}_mean_intensity": np.nan
             for part in ("cell", "nucleus") for ch in CHANNELS.split(",")}
    frame.drop(columns=["touches_field_edge",
                        "nucleus_touches_field_edge"]).assign(
        **means).to_parquet(
        ops_engine._ph_cells_path(str(tmp_path), "A1"))
    frame[["plate", "well", "site", "label", "touches_field_edge",
           "nucleus_touches_field_edge"]].assign(cell_px=450).to_parquet(
        ops_engine._ph_maskpass_path(str(tmp_path), "A1"))
    if images and monkeypatch is not None:
        _images(monkeypatch, origins)
    return db, ops_engine._ph_cross_field_ownership(
        db, PLATE, "A1", _settings(), str(tmp_path))


def _settings(**extra):
    """The run settings the tests share."""
    return ops_engine.ops_defaults({
        "ops_align_model": "similarity", "ops_ph_image_format": "npz",
        "ops_ph_channels": CHANNELS, "ops_ph_texture": False,
        "ops_flatfield": "none", **extra})


def _images(monkeypatch, origins):
    """Field ``s`` reads as a constant ``s + 1`` image in every channel."""
    monkeypatch.setattr(ops_engine, "_ph_rescue_files",
                        lambda settings, destination, well: {
                            s: {"site": str(s)} for s in origins})

    def read(files, channels, unreadable, secondary=None):
        """A constant field: its site number plus one."""
        value = float(int(files["site"]) + 1)
        return np.full((SIDE, SIDE, len(channels)), value, np.float32)

    monkeypatch.setattr(ops_engine, "_ph_read_field", read)


NORMAL = [_cell(40.0, 135.0), _cell(100.0, 150.0), _cell(160.0, 185.0)]
SEAM = _cell(100.0, 175.0, missing_in={1})


@pytest.mark.parametrize("raw, reason", [(True, "cellless_nucleus"),
                                         (False, "no_copy")])
def test_the_seam_cell_ends_owned_by_its_nearest_field(tmp_path, monkeypatch,
                                                      raw, reason):
    _db, report = _run(tmp_path, NORMAL + [SEAM], raw=raw,
                       monkeypatch=monkeypatch)
    assert (report["nearest_missed_before"], report["rescued"],
            report["still_missed"]) == (1, 1, 0)
    assert report[f"nearest_missed_{reason}"] == 1
    assert report["cells_rescued"] == 1 and report["cells_owned"] == 3
    table = pd.read_parquet(ops_engine._ph_cross_field_path(str(tmp_path),
                                                            "A1"))
    seam = table[table.owner_status == "rescued"]
    assert set(seam["owner_field"].astype(int)) == {1}  # the nearest field
    owner = seam[seam.is_owner]
    assert len(owner) == 1
    # Field 1's highest label is 4 with raw masks (the dropped nucleus), 3
    # without; the rescued cell takes the next.
    new = 5 if raw else 4
    assert owner[["site", "label", "rescue_source_field",
                  "rescue_source_label"]].astype(int).values.tolist() == [
        [1, new, 0, 4]]
    assert set(seam["nearest_missed_reason"]) == {reason}
    # Measured from field 1's own pixels: every intensity is 2.0. Since
    # item 1139h the rescued cells are written beside the per-copy table,
    # which stays as ph_measure wrote it.
    cells = pd.read_parquet(ops_engine._ph_cells_path(str(tmp_path), "A1"))
    assert "rescue_source_field" not in cells
    rescued = pd.read_parquet(ops_engine._ph_rescued_path(str(tmp_path), "A1"))
    assert rescued["owner_status"].tolist() == ["rescued"]
    assert rescued[["site", "label"]].astype(int).values.tolist() == [[1, new]]
    means = [c for c in rescued.columns if c.endswith("_mean_intensity")]
    assert len(means) == 4
    assert np.allclose(rescued[means].to_numpy(float), 2.0)
    assert abs(float(rescued["centroid_col"].iloc[0]) - 55.0) < 1.0
    saved = ops_engine._ph_read_masks(ops_engine._ph_rescue_path(str(tmp_path), "A1", 1))
    nucleus = saved["nuclei"] == new
    assert nucleus.any() and (saved["cells"][nucleus] == new).all()
    if raw:  # paired with field 1's own raw nucleus, not a moved one
        with np.load(tmp_path / "A1" / "phenotype_masks" / "site-1.npz") as m:
            assert (m["nuclei_raw"][nucleus] == 4).all()
    passed = pd.read_parquet(ops_engine._ph_maskpass_path(str(tmp_path), "A1"))
    assert int(passed["rescue_source_field"].notna().sum()) == 1

    # The re-own command rebuilds the same tables, without doubling rows.
    for dry in (True, False):
        again = ops_engine.reown_cross_field(str(tmp_path), dry_run=dry,
                                             settings=_settings())
        assert again["owners_changed"] == 0
        assert again["wells"][0]["rescued"] == 1
    assert len(pd.read_parquet(ops_engine._ph_cells_path(
        str(tmp_path), "A1"))) == len(cells)
    rebuilt = pd.read_parquet(ops_engine._ph_cross_field_path(str(tmp_path),
                                                              "A1"))
    pd.testing.assert_frame_equal(rebuilt, table, check_exact=True)


def test_a_cut_cell_is_rescued_only_wholly_inside(tmp_path, monkeypatch):
    """Field 1 sits 10 px lower; its copies are flagged cut by its edge."""
    origins = {0: (0.0, 0.0), 1: (10.0, 120.0)}
    inside = _cell(40.0, 178.0, cut_in={1}, nucleus=4, radius=8)
    outside = _cell(12.0, 175.0, cut_in={1}, nucleus=4, radius=8)
    _db, report = _run(tmp_path, NORMAL + [inside, outside], raw=True,
                       origins=origins, monkeypatch=monkeypatch)
    assert report["nearest_missed_cut"] == 2
    assert (report["nearest_missed_before"], report["rescued"],
            report["still_missed"]) == (2, 1, 1)
    assert report["still_missed_reasons"] == {"outside_nearest_field": 1}
    table = pd.read_parquet(ops_engine._ph_cross_field_path(str(tmp_path),
                                                            "A1"))
    owner = table[(table.owner_status == "rescued") & table.is_owner]
    assert owner["site"].astype(int).tolist() == [1]
    assert abs(float(owner["well_y"].iloc[0]) - 40.0) < 1.0
    still = table[table.owner_status == "nearest_missed"]
    assert set(still["rescue_failed"]) == {"outside_nearest_field"}
    assert set(still.loc[still.is_owner, "site"].astype(int)) == {0}


def test_the_guard_refuses_an_unexplained_miss(tmp_path, monkeypatch):
    """A cell left missed with no recorded reason fails the well."""
    def rescue(cells, *args, **kwargs):
        """Leave one cell missed and say nothing about why."""
        return cells, {"nearest_missed_before": 1, "rescued": 0,
                       "still_missed": 1,
                       "still_missed_reasons": {"unrecorded": 1}}

    monkeypatch.setattr(ops_engine, "_ph_rescue_nearest", rescue)
    with pytest.raises(RuntimeError, match="item 1139 guard"):
        _run(tmp_path, NORMAL + [SEAM], raw=True, monkeypatch=monkeypatch)


def test_the_dry_run_rescues_from_masks_and_writes_nothing(tmp_path,
                                                          monkeypatch):
    _run(tmp_path, NORMAL + [SEAM], raw=True, images=False)
    path = ops_engine._ph_cross_field_path(str(tmp_path), "A1")
    before = open(path, "rb").read()
    cells = open(ops_engine._ph_cells_path(str(tmp_path), "A1"), "rb").read()
    dry = ops_engine.reown_cross_field(str(tmp_path), dry_run=True,
                                       settings=_settings())
    well = dry["wells"][0]
    assert (well["nearest_missed_before"], well["rescued"],
            well["still_missed"]) == (1, 1, 0)
    assert open(path, "rb").read() == before
    assert open(ops_engine._ph_cells_path(str(tmp_path), "A1"),
                "rb").read() == cells
    assert not (tmp_path / "A1" / "phenotype_rescue").exists()


def test_raw_masks_are_kept_by_default_for_new_runs():
    from spacr import settings as S
    from spacr.ops_settings import OPS_DEFAULTS
    from spacr.cli import _in_its_own_era

    assert OPS_DEFAULTS["ops_store_raw_masks"] is True
    row = 1005
    assert S.SETTINGS_SCHEMA_VERSION >= row
    assert S.DEFAULT_CHANGES[row] == {"ops_store_raw_masks": False}
    old = _in_its_own_era({S.SETTINGS_VERSION_KEY: row - 1},
                          set(OPS_DEFAULTS))
    assert old["ops_store_raw_masks"] is False
    now = _in_its_own_era({S.SETTINGS_VERSION_KEY: row}, set(OPS_DEFAULTS))
    assert "ops_store_raw_masks" not in now
