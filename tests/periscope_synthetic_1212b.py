"""Synthetic PERISCOPE-like phenotype fields for item 1212b.

One acquisition, five single-stain planes: DAPI (nuclei), PHALLOIDIN (cell
cortex), MITO (cytoplasmic puncta), ER (perinuclear cytoplasm) and WGA
(membranes). The cytoplasmic stains share no structure with DAPI except the
nuclear hole. Objects are drawn with soft edges at continuous positions, so a
sub-pixel offset of the DAPI plane is exact.
"""
from __future__ import annotations

import numpy as np

STAINS = ("DAPI", "PHALLOIDIN", "MITO", "ER", "WGA")


def _soft(distance, width=1.0):
    """1 inside, 0 outside, a logistic edge of ``width`` px at distance 0 (negative is inside)."""
    return 1.0 / (1.0 + np.exp(np.clip(distance / width, -30, 30)))


def cells(size, seed, spacing=46.0):
    """Cell centres on a jittered grid with nucleus and cell radii and shapes."""
    rng = np.random.default_rng(seed)
    grid = np.arange(-spacing, size + spacing, spacing)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    centres = np.stack([yy.ravel(), xx.ravel()], 1) + rng.uniform(-12, 12, (yy.size, 2))
    count = len(centres)
    return {"centre": centres,
            "nucleus": rng.uniform(8.0, 12.0, count),
            "aspect": rng.uniform(0.75, 1.0, count),
            "angle": rng.uniform(0, np.pi, count),
            "cell": rng.uniform(19.0, 24.0, count),
            "puncta": [rng.uniform(-22, 22, (14, 2)) for _ in range(count)],
            "bright": rng.uniform(0.6, 1.4, (count, len(STAINS)))}


def field(size=512, seed=1212, dapi_offset=(0.0, 0.0), noise=25.0, layout=None, every=(0.0, 0.0)):
    """``{stain: uint16 plane}`` of one field; the DAPI plane is drawn ``dapi_offset`` (dy, dx) px from the others.

    ``every`` moves every plane, DAPI included, by that amount.

    A cytoplasmic file is registered to DAPI by ``+dapi_offset``
    (``out[y + dy, x + dx] = file[y, x]``).
    """
    rng = np.random.default_rng(seed + 1)
    layout = layout or cells(size, seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    planes = {s: np.zeros((size, size), np.float32) for s in STAINS}
    for index, (cy, cx) in enumerate(layout["centre"]):
        for stain in STAINS:
            dy, dx = (dapi_offset if stain == "DAPI" else (0.0, 0.0))
            dy, dx = dy + every[0], dx + every[1]
            y0, x0 = int(max(cy + dy - 30, 0)), int(max(cx + dx - 30, 0))
            y1, x1 = int(min(cy + dy + 31, size)), int(min(cx + dx + 31, size))
            if y1 <= y0 or x1 <= x0:
                continue
            ly, lx = yy[y0:y1, x0:x1] - (cy + dy), xx[y0:y1, x0:x1] - (cx + dx)
            angle, aspect = layout["angle"][index], layout["aspect"][index]
            u = ly * np.cos(angle) + lx * np.sin(angle)
            v = -ly * np.sin(angle) + lx * np.cos(angle)
            radius = layout["nucleus"][index]
            nucleus = _soft(np.hypot(u, v / aspect) - radius)
            body = _soft(np.hypot(ly, lx) - layout["cell"][index])
            cytoplasm = body * (1.0 - nucleus)
            bright = layout["bright"][index, STAINS.index(stain)]
            if stain == "DAPI":
                value = 1800.0 * nucleus * (0.85 + 0.15 * np.cos(u / 2.5) * np.cos(v / 3.0))
            elif stain == "PHALLOIDIN":
                cortex = np.exp(-(np.hypot(ly, lx) - layout["cell"][index] + 2.0) ** 2 / 8.0)
                value = 1400.0 * cytoplasm * (0.35 + cortex)
            elif stain == "MITO":
                spots = np.zeros_like(ly)
                for py, px in layout["puncta"][index]:
                    spots += np.exp(-((ly - py) ** 2 + (lx - px) ** 2) / 4.5)
                value = 1600.0 * cytoplasm * (0.2 + spots)
            elif stain == "ER":
                near = np.exp(-np.clip(np.hypot(u, v / aspect) - radius, 0, None) / 6.0)
                value = 1500.0 * cytoplasm * (0.25 + near)
            else:
                membrane = np.exp(-(np.hypot(ly, lx) - layout["cell"][index]) ** 2 / 3.0)
                value = 1200.0 * (0.3 * cytoplasm + membrane)
            planes[stain][y0:y1, x0:x1] += bright * value
    out = {}
    for stain, plane in planes.items():
        light = 300.0 + 80.0 * (xx / size)
        out[stain] = (plane + light + rng.normal(0, noise, plane.shape)).clip(0, 65535
                                                                            ).astype(np.uint16)
    return out
