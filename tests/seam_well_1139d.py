"""A synthetic many-field OPS well for the item 1139d memory tests.

``build(root, ...)`` writes a stored run of ``rows x cols`` overlapping
fields (NPZ masks with ``nuclei_raw``, the cell and mask-pass tables, the
placements) where the nearest field lost the cell of every ``drop_every``-th
seam cell, and runs the ``ph_ownership`` phase on it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from spacr import ops_engine
from spacr.ops_merge import field_transform
from spacr.ops_store import write_table

PLATE = "P1"


def build(root, *, rows=5, cols=8, side=800, step=640, spacing=36.0,
          drop_every=3, seed=0, bare_every=0, shift_every=0):
    """Write the run and own it; returns ``(settings, report, lost)``.

    ``bare_every`` (item 1139e): every such lost cell loses its raw nucleus
    too in the nearest field (a ``'no_copy'`` cell). ``shift_every``: every
    such seam cell that is not lost keeps its nearest-field copy, stored
    40 px off, so the copies are not linked (a relink case).
    """
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    db = str(root / "measurements.db")
    origins = {r * cols + c: (r * step * 1.0, c * step * 1.0)
               for r in range(rows) for c in range(cols)}
    placed = []
    for site, (oy, ox) in origins.items():
        transform = field_transform(1.0, 0.0, (oy + side / 2, ox + side / 2),
                                    (side, side))
        placed.append({"plate": PLATE, "well": "A1", "site": site,
                       "centre_y": oy + side / 2, "centre_x": ox + side / 2,
                       "is_anchor": 1, "scale": 1.0, "rotation_deg": 0.0,
                       "offset_y": float(transform[2][0]),
                       "offset_x": float(transform[2][1]),
                       "field_height": side, "field_width": side,
                       "transform_source": "anchor", "refined": 0})
    write_table(db, "ops_phenotype", pd.DataFrame(placed))
    height = (rows - 1) * step + side
    width = (cols - 1) * step + side
    ys = np.arange(20.0, height - 20, spacing)
    xs = np.arange(20.0, width - 20, spacing)
    centres = np.array([(y, x) for y in ys for x in xs])
    centres += rng.uniform(-3, 3, centres.shape)
    field_centre = np.array([(oy + side / 2, ox + side / 2)
                             for oy, ox in origins.values()])
    sites = np.array(list(origins))
    nearest = sites[np.argmin(((centres[:, None, :] - field_centre[None])
                               ** 2).sum(-1), axis=1)]
    covering = [[s for s, (oy, ox) in origins.items()
                 if oy + 14 <= y < oy + side - 14 and ox + 14 <= x < ox + side - 14]
                for y, x in centres]
    seam = [i for i, fields in enumerate(covering) if len(fields) > 1]
    bare = set(seam[::drop_every][::bare_every]) if bare_every else set()
    shifted = ({i: int(nearest[i]) for i in seam[1::drop_every][::shift_every]
                if int(nearest[i]) in covering[i]} if shift_every else {})
    lost = {i: int(nearest[i]) for i in seam[::drop_every]
            if int(nearest[i]) in covering[i]}
    folder = root / "A1" / "phenotype_masks"
    folder.mkdir(parents=True)
    table = []
    for site, (oy, ox) in origins.items():
        cells = np.zeros((side, side), np.uint32)
        nuclei = np.zeros((side, side), np.uint32)
        raw = np.zeros((side, side), np.uint32)
        label = 0
        for i, (y, x) in enumerate(centres):
            if site not in covering[i]:
                continue
            r, c = y - oy, x - ox
            top, left = int(r) - 13, int(c) - 13
            yy, xx = np.mgrid[top:top + 27, left:left + 27]
            disk = np.hypot(yy - r, xx - c)
            label += 1
            raw_box = raw[top:top + 27, left:left + 27]
            if not (i in bare and lost.get(i) == site):
                raw_box[disk <= 5] = label
            if lost.get(i) == site:
                continue
            cells[top:top + 27, left:left + 27][disk <= 12] = label
            nuclei[top:top + 27, left:left + 27][disk <= 5] = label
            table.append({"plate": PLATE, "well": "A1", "site": site,
                          "label": label, "centroid_row": r + (
                              40.0 if shifted.get(i) == site else 0.0),
                          "centroid_col": c, "touches_field_edge": False,
                          "nucleus_touches_field_edge": False})
        np.savez_compressed(folder / f"site-{site}.npz", cells=cells,
                            nuclei=nuclei, nuclei_raw=raw)
    frame = pd.DataFrame(table)
    frame.drop(columns=["touches_field_edge",
                        "nucleus_touches_field_edge"]).to_parquet(
        ops_engine._ph_cells_path(str(root), "A1"))
    frame[["plate", "well", "site", "label", "touches_field_edge",
           "nucleus_touches_field_edge"]].assign(cell_px=450).to_parquet(
        ops_engine._ph_maskpass_path(str(root), "A1"))
    settings = ops_engine.ops_defaults({"ops_align_model": "similarity",
                                        "ops_ph_image_format": "npz"})
    report = ops_engine._ph_cross_field_ownership(db, PLATE, "A1", settings,
                                                  str(root))
    return settings, report, len(lost)
