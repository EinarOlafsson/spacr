"""Golden of ``embedding_profiles.write_crop_shard`` (item 1076 step 3f), written from nightly code before the change.

Regenerate (only on a checkout whose write_crop_shard is known good)::

    python tests/data/crops_1076/shard_cases.py
"""
from __future__ import annotations

import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def make_plate(root: Path) -> Path:
    """Two wells, one field each: edge-touching, interior and dilute cells, 3 intensity planes + cell + nucleus."""
    merged = Path(root) / "merged"
    merged.mkdir(parents=True)
    for n, well in enumerate(("B02", "C03")):
        rng = np.random.default_rng(7 + n)
        a = np.zeros((72, 80, 6), np.float32)
        a[..., :4] = rng.integers(50, 4000, size=(72, 80, 4))
        yy, xx = np.mgrid[:72, :80]
        a[0:9, 0:11, 4] = 1                                        # corner
        a[30:44, 66:80, 4] = 2                                     # right edge
        a[((yy - 40) ** 2 + (xx - 30) ** 2) < 70, 4] = 3           # interior disc
        a[60:72, 10:30, 4] = 4                                     # bottom edge
        a[34:46, 24:36, 4] = np.where(a[34:46, 24:36, 4] == 3, 3, 5)  # a touching neighbour
        a[((yy - 40) ** 2 + (xx - 30) ** 2) < 20, 5] = 1           # nucleus
        a[2:6, 2:6, 5] = 1
        np.save(merged / f"Wk%5F1_{well}_1_1.npy", a)
    return merged


def cells() -> pd.DataFrame:
    rows = [{"plate": "Wk_1", "well": w, "site": 1, "Metadata_cell_id": c, "moa": f"m{c}"}
            for w in ("B02", "C03") for c in (1, 2, 3, 4, 5)]
    return pd.DataFrame(rows)


def compute(tmp: Path) -> dict:
    """``{case/crop_row/what: array}`` for the plain, flat-field and no-mask-flag shards."""
    import spacr.illumination as illumination
    from spacr import crop_store
    from spacr import embedding_profiles as ep

    merged = make_plate(tmp / "src")
    stub = types.SimpleNamespace(
        gain_stack=lambda channels: np.full((72, 80, len(channels)), 1.25, np.float32),
        _offset_stack=lambda channels: np.full((72, 80, len(channels)), 80.0, np.float32),
        _restore_stack=lambda channels: np.full(len(channels), 3.0, np.float32))
    original = illumination.load_illumination_model
    illumination.load_illumination_model = lambda path: types.SimpleNamespace(field_for=lambda key: stub)
    out = {}
    try:
        for case, kw in {"plain": dict(), "flat": dict(illumination="model.npz"),
                         "nomask": dict(mask_flags=False), "ch12": dict(channels=(1, 2))}.items():
            info = ep.write_crop_shard(merged, ep.select_crop_cells(cells(), cap_per_well=0), tmp / case,
                                       plate="Wk_1", size=24, **kw)
            rows = ep.shard_rows(info["shard"], "Wk_1")
            for (pixels, mask), row in zip(crop_store.read_crops(info["shard"], rows), rows):
                key = f"{case}/{int(row['crop_row'])}"
                out[f"{key}/pixels"] = np.asarray(pixels)
                out[f"{key}/mask"] = np.asarray(mask)
                out[f"{key}/box"] = np.array([row[k] for k in (
                    "bbox_y0", "bbox_y1", "bbox_x0", "bbox_x1", "clipped_px", "truncated",
                    "centroid_y", "centroid_x", "mask_area", "bbox_h", "bbox_w")], np.float64)
    finally:
        illumination.load_illumination_model = original
    return out


def load() -> dict:
    with np.load(HERE / "crops_1076_shard.npz") as stored:
        return {k: stored[k] for k in stored.files}


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[2]))
    with tempfile.TemporaryDirectory() as tmp:
        got = compute(Path(tmp))
    np.savez_compressed(HERE / "crops_1076_shard.npz", **got)
    print(len(got), "arrays")
