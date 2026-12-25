"""Item 1253 (M3): a rescued seam cell is measured among the cells around it.

The masks of a rescue hold only the rescued cells of the field, so the
``neighbours`` family found the nearest RESCUED cell (or none) and the
``outside`` ring counted the neighbours' pixels as background. The truth here
is one planted well of disks: scikit-image centroids and scipy distances and
dilations on it, never spaCR's own spatial code.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from scipy import ndimage
from skimage.measure import regionprops_table

import tests.test_seam_rescue_1139b as seam
from spacr import ops_engine

SIDE = seam.SIDE
LEFT = 120
#: Two rescued cells (nearest field 1, lost there) and the cells around them:
#: ordinary cells of field 1, a cell the edge of field 1 cuts (whole in field
#: 0), one field 1 holds no copy of though it covers the place, and one that
#: lies wholly past the edge of field 1.
CELLS = [
    seam._cell(100.0, 165.0, missing_in={1}),
    seam._cell(30.0, 172.0, missing_in={1}),
    seam._cell(100.0, 190.0),
    seam._cell(160.0, 185.0),
    seam._cell(80.0, 122.0, cut_in={1}),
    seam._cell(125.0, 150.0, missing_in={1}),
    seam._cell(30.0, 100.0),
]
RESCUED = (0, 1)
FAMILIES = ["neighbours", "outside"]


def _well():
    """The planted well: cell and nucleus labels (``k + 1``) and the image."""
    yy, xx = np.mgrid[:SIDE, :LEFT + SIDE]
    cells = np.zeros(yy.shape, int)
    nuclei = np.zeros(yy.shape, int)
    for k, cell in enumerate(CELLS):
        away = np.hypot(yy - cell["y"], xx - cell["x"])
        cells[away <= cell["radius"]] = k + 1
        nuclei[away <= cell["nucleus"]] = k + 1
    return cells, nuclei, np.where(cells > 0, 1000.0 * cells, 10.0)


@pytest.fixture
def rescued(tmp_path, monkeypatch):
    """The rescued rows of field 1, in the order of :data:`RESCUED`."""
    settings = seam._settings
    monkeypatch.setattr(seam, "_settings", lambda **extra: settings(
        ops_ph_profile_features=list(FAMILIES), ops_ph_measure_workers=1, **extra))
    image = _well()[2]
    monkeypatch.setattr(seam, "_images", lambda patch, origins: None)
    monkeypatch.setattr(ops_engine, "_ph_rescue_files",
                        lambda settings, destination, well: {s: {"site": str(s)} for s in (0, 1)})

    def read(files, channels, unreadable, secondary=None):
        """The field's part of the planted image, in every channel."""
        x = LEFT * int(files["site"])
        return np.repeat(image[:, x:x + SIDE, None], len(channels), 2).astype(np.float32)

    monkeypatch.setattr(ops_engine, "_ph_read_field", read)
    _db, report = seam._run(tmp_path, CELLS, raw=False, monkeypatch=monkeypatch)
    assert report["cells_rescued"] == len(RESCUED)
    table = pd.read_parquet(tmp_path / "A1" / "phenotype_rescue" / "site-1.parquet")
    row = {round(float(y)): i for i, y in enumerate(table["centroid_row"])}
    return table.iloc[[row[int(CELLS[k]["y"])] for k in RESCUED]].reset_index(drop=True)


@pytest.mark.parametrize("compartment", ["cell", "nucleus", "cytoplasm"])
def test_the_neighbours_are_those_of_the_well(rescued, compartment):
    cells, nuclei, _image = _well()
    mask = {"cell": cells, "nucleus": nuclei,
            "cytoplasm": np.where(nuclei > 0, 0, cells)}[compartment]
    props = regionprops_table(mask, properties=("label", "centroid"))
    centres = np.column_stack([props["centroid-0"], props["centroid-1"]])
    for row, k in zip(rescued.itertuples(index=False), RESCUED):
        away = np.sort(np.linalg.norm(centres - centres[k], axis=1))[1:]
        got = [getattr(row, f"{compartment}_{name}") for name in (
            "nearest_neighbor_distance", "second_neighbor_distance", "neighbors_within_50")]
        assert got == pytest.approx([away[0], away[1], (away <= 50).sum()], abs=1e-6)
        grown = ndimage.binary_dilation(mask == k + 1, np.ones((3, 3)), iterations=2)
        assert getattr(row, f"{compartment}_touching_neighbors") == len(
            set(np.unique(mask[grown])) - {0, k + 1})


def test_the_background_ring_holds_no_cell(rescued):
    cells, _nuclei, image = _well()
    for row, k in zip(rescued.itertuples(index=False), RESCUED):
        ring = ndimage.binary_dilation(cells == k + 1, iterations=5) & (cells == 0)
        assert row.cell_channel_dapi_outside_mean == pytest.approx(image[ring].mean())
        assert row.cell_channel_dapi_outside_mean == pytest.approx(10.0)


def test_every_other_family_ignores_the_cells_around(monkeypatch):
    """Only the two families measured among the neighbours depend on them."""
    from spacr.measure import PROFILE_FEATURE_FAMILIES, _measure_profile_features

    cells, _nuclei, image = _well()
    rng = np.random.default_rng(0)
    image = (image + rng.normal(100, 9, image.shape)).astype(np.float32)[..., None].repeat(2, 2)
    alone = np.where(cells == 1, 1, 0)
    changed = []
    for family in PROFILE_FEATURE_FAMILIES:
        a = _measure_profile_features(cells, image, [family], role="cell")
        b = _measure_profile_features(alone, image, [family], role="cell")
        a = a[a["label"] == 1].reset_index(drop=True).astype(float)
        b = b[b["label"] == 1].reset_index(drop=True).astype(float)
        if not np.allclose(a, b, equal_nan=True, rtol=1e-6):
            changed.append(family)
    assert tuple(changed) == ops_engine._PH_CONTEXT_FAMILIES or sorted(changed) == sorted(
        ops_engine._PH_CONTEXT_FAMILIES)
