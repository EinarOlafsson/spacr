"""A synthetic well of overlapping phenotype fields for items 1168 and 1172.

Fields of 400 px on a 320 px grid; each field's TRUE origin is its grid
origin plus up to 3 px, the stored seed is the grid origin (the raster), and
the merge's re-solve is the truth plus 0.25 px noise. Cells sit at known well
positions and every field that holds a cell holds a copy of it.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from spacr import ops_engine
from spacr.ops_merge import field_footprint, overlapping_fields
from spacr.ops_store import write_table

PLATE = "P1"
SIDE = 400
STEP = 320
SPACING = 26.0
EDGE = 10


def well(root, *, rows, cols, dropped=(), seed=0, jitter=3.0, noise=0.25):
    """The truth of a well under ``root``; nothing is written yet."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    grid = {r * cols + c: np.array([r * STEP, c * STEP], float)
            for r in range(rows) for c in range(cols)}
    truth = {s: g + rng.uniform(-jitter, jitter, 2) for s, g in grid.items()}
    refined = {s: o + rng.normal(0, noise, 2) for s, o in truth.items()}
    height = (rows - 1) * STEP + SIDE
    width = (cols - 1) * STEP + SIDE
    ys = np.arange(EDGE + 6, height - EDGE - 6, SPACING)
    xs = np.arange(EDGE + 6, width - EDGE - 6, SPACING)
    centres = np.array([(y, x) for y in ys for x in xs], float)
    centres += rng.uniform(-3, 3, centres.shape)
    return {"root": root, "db": str(root / "measurements.db"), "grid": grid,
            "truth": truth, "refined": refined, "centres": centres,
            "dropped": set(dropped),
            "settings": ops_engine.ops_defaults({"ops_align_model": "similarity"})}


def placements(w, *, merged):
    """Write ``ops_phenotype``: the seed, and the merge's ``refined_*`` once merged."""
    rows = []
    for site, origin in w["grid"].items():
        row = {"plate": PLATE, "well": "A1", "site": site,
               "centre_y": origin[0] + SIDE / 2, "centre_x": origin[1] + SIDE / 2,
               "is_anchor": 0, "scale": 1.0, "rotation_deg": 0.0,
               "offset_y": float(origin[0]), "offset_x": float(origin[1]),
               "field_height": SIDE, "field_width": SIDE,
               "transform_source": "raster", "refined": 0,
               "refined_scale": np.nan, "refined_rotation_deg": np.nan,
               "refined_offset_y": np.nan, "refined_offset_x": np.nan}
        if merged:
            fit = w["refined"][site]
            row.update({"refined": 1, "refined_scale": 1.0,
                        "refined_rotation_deg": 0.0,
                        "refined_offset_y": float(fit[0]),
                        "refined_offset_x": float(fit[1])})
        rows.append(row)
    write_table(w["db"], "ops_phenotype", pd.DataFrame(rows))


def cells(w, sites):
    """Write the cell and mask-pass tables of ``sites`` (every field's parts gathered)."""
    table = []
    for site in sorted(sites):
        rng = np.random.default_rng(1000 + site)
        origin = w["truth"][site]
        label = 0
        for y, x in w["centres"]:
            r, c = y - origin[0], x - origin[1]
            if not (0 <= r < SIDE and 0 <= c < SIDE):
                continue
            label += 1
            dy, dx = rng.normal(0, 0.3, 2)
            cut = bool(min(r, c, SIDE - r, SIDE - c) < EDGE)
            table.append({"plate": PLATE, "well": "A1", "site": site,
                          "label": label, "centroid_row": r + dy,
                          "centroid_col": c + dx, "touches_field_edge": cut,
                          "nucleus_touches_field_edge": cut})
    frame = pd.DataFrame(table)
    root = str(w["root"])
    frame.drop(columns=["touches_field_edge", "nucleus_touches_field_edge"]
               ).to_parquet(ops_engine._ph_cells_path(root, "A1"))
    frame[["plate", "well", "site", "label", "touches_field_edge",
           "nucleus_touches_field_edge"]].assign(cell_px=300).to_parquet(
        ops_engine._ph_maskpass_path(root, "A1"))


def own(w, **extra):
    settings = ops_engine.ops_defaults({**w["settings"], **extra})
    return ops_engine._ph_cross_field_ownership(
        w["db"], PLATE, "A1", settings, str(w["root"]))


def table(w):
    return pd.read_parquet(ops_engine._ph_cross_field_path(str(w["root"]), "A1"))


def first_run(w):
    """The run with the dropped fields missing (seed placements), then its merge."""
    placements(w, merged=False)
    cells(w, set(w["grid"]) - w["dropped"])
    own(w)
    placements(w, merged=True)
    return table(w)


def drop_record(w):
    """Make the table one from before the placements record existed."""
    os.remove(ops_engine._ph_owner_placements_path(str(w["root"]), "A1"))


def refill(w):
    """The refill: the dropped fields' parts are back and ph_ownership runs again."""
    cells(w, set(w["grid"]))
    token = ops_engine._REFILL_SITES.set({"phenotype": set(w["dropped"]), "sbs": set()})
    try:
        report = own(w)
    finally:
        ops_engine._REFILL_SITES.reset(token)
    return report, table(w)


def restamp(w, sites, *, how="refined"):
    """Rewrite the stored rows of ``sites`` as a pre-1172 pass would have made them.

    ``how='refined'``: on the merge's re-solved transform (what A1/A2 of
    plate A hold after their refill). The placements record is removed, as a
    table from before it.
    """
    path = ops_engine._ph_cross_field_path(str(w["root"]), "A1")
    stored = pd.read_parquet(path)
    held = pd.read_parquet(ops_engine._ph_cells_path(str(w["root"]), "A1"))
    centroid = held.set_index(["site", "label"])[["centroid_row", "centroid_col"]]
    for site in sites:
        rows = stored["site"] == site
        keys = list(zip(stored.loc[rows, "site"], stored.loc[rows, "label"]))
        points = centroid.loc[keys].to_numpy(float)
        offset = w["refined"][site] if how == "refined" else w["grid"][site]
        moved = points + offset
        stored.loc[rows, "well_y"] = moved[:, 0]
        stored.loc[rows, "well_x"] = moved[:, 1]
    stored.to_parquet(path)
    record = ops_engine._ph_owner_placements_path(str(w["root"]), "A1")
    if os.path.isfile(record):
        os.remove(record)
    return stored


def keyed(frame):
    return frame.set_index(["site", "label"]).sort_index()


def neighbours(w):
    prints = {s: field_footprint((1.0, np.eye(2), o), (SIDE, SIDE))
              for s, o in w["truth"].items()}
    near = overlapping_fields(prints)
    return {n for s in w["dropped"] for n in near[s]} - w["dropped"]


def same_ownership(a, b):
    """Two ownership tables are the same cells, owners and positions (component ids may differ)."""
    a, b = keyed(a), keyed(b)
    assert list(a.index) == list(b.index)
    for column in a.columns:
        if column in ("component",):
            continue
        left, right = a[column], b[column]
        if left.dtype.kind in "biuf" and right.dtype.kind in "biuf":
            # a refill keeps the stored table's dtype (float when it held a NaN)
            assert np.array_equal(left.to_numpy(float), right.to_numpy(float),
                                  equal_nan=True), column
        else:
            assert left.astype(object).equals(right.astype(object)), column
    pa = a.groupby("component").groups
    pb = b.groupby("component").groups
    assert sorted(map(lambda v: tuple(v), pa.values())) == \
        sorted(map(lambda v: tuple(v), pb.values()))
