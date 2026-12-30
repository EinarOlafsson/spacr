"""Item 1294: a value that is kept was measured without a pixel that has no image.

Item 1289 asked for each object whether a shifted channel covers it. The radial
distribution around the nucleus reads the whole cell, and a local binary pattern
reads up to 2 pixels beside its object: both kept values made with the rim.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("skimage")

from spacr import measure, ops_engine, ops_sample

#: Every family a covered object can be measured for exactly. Gabor and
#: granularity filters and foci read further (open in item 1294).
FAMILIES = [f for f in measure.PROFILE_FEATURE_FAMILIES
            if f not in ("texture_gabor", "granularity", "colocalisation_costes")
            ] + ["coloc_block", "legacy_radial"]
#: Shares above a level of the whole field, which the rim moves for every cell.
OF_THE_FIELD = ("frac_high90", "frac_low10")
RIM = 20


def _field():
    """Cells from 0 to 34 pixels right of the field's edge, each with a nucleus deeper inside."""
    cells, nuclei = np.zeros((560, 80), np.int32), np.zeros((560, 80), np.int32)
    for k in range(1, 15):
        top, left = 40 * (k - 1) + 4, [0, 8, 14, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 34][k - 1]
        cells[top:top + 32, left:left + 36] = k
        nuclei[top + 10:top + 22, left + 12:left + 26] = k
    image = np.random.default_rng(5).integers(300, 900, (*cells.shape, 2)).astype(np.float32)
    return nuclei, cells, image


def _measured(nuclei, cells, image):
    """The table of the field, all of :data:`FAMILIES`."""
    return ops_sample._measure_phenotype_field(
        nuclei, cells, image, ["DAPI", "A594"], texture=True, funk_features=True, zernike=True,
        profile_features=FAMILIES, feature_definitions=2)


def _with_a_rim(limit=1.0):
    """``(the table with a whole image, the table with a rim measured by the rule)``."""
    nuclei, cells, image = _field()
    covered = ops_engine._ph_channel_coverage(
        {"channels": ["A594"], "dy": 0, "dx": RIM}, ["DAPI", "A594"], cells.shape)
    assert not covered["A594"][:, :RIM].any() and covered["A594"][:, RIM:].all()
    cut = image.copy()
    cut[..., 1][~covered["A594"]] = 0
    table = ops_engine._ph_empty_uncovered(_measured(nuclei, cells, cut), nuclei, cells, [], covered, limit)
    return _measured(nuclei, cells, image).set_index("label"), table.set_index("label")


def test_a_kept_value_is_the_value_of_the_whole_image():
    whole, table = _with_a_rim()
    wrong = {}
    for column in table.columns:
        if column.endswith(OF_THE_FIELD):
            continue
        kept = table[column].notna()
        off = ~np.isclose(table[column][kept].astype(float), whole[column][kept].astype(float),
                          rtol=1e-6, atol=1e-9)
        if off.any():
            wrong[column] = table.index[kept][off].tolist()
    assert wrong == {}


def test_no_more_is_emptied_than_reads_the_rim():
    whole, table = _with_a_rim()
    gone = {c: set(table.index[table[c].isna() & whole[c].notna()]) for c in table.columns}
    lefts = pd.Series([0, 8, 14, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 34], index=range(1, 15))
    cell = set(lefts.index[lefts < RIM])
    nucleus = set(lefts.index[lefts + 12 < RIM])
    assert nucleus < cell
    assert gone["cell_a594_mean_intensity"] == cell
    assert gone["nucleus_a594_mean_intensity"] == nucleus
    for b in range(6):
        assert gone[f"nucleus_rad_dist_a594_bin_{b}"] == cell
        assert gone[f"nucleus_rad_dist_dapi_bin_{b}"] == set()
    for radius in (1, 2):
        for k in range(8 * radius + 2):
            assert gone[f"cell_a594_lbp_r{radius}_{k}"] == set(lefts.index[lefts - radius < RIM])
            assert gone[f"nucleus_a594_lbp_r{radius}_{k}"] == set(lefts.index[lefts + 12 - radius < RIM])
    assert not any(rows for c, rows in gone.items() if "a594" not in c)


@pytest.mark.parametrize("radius", measure.PROFILE_LBP_RADII)
def test_every_radius_that_is_measured_has_its_reach(radius):
    assert ops_engine._PH_READS_BESIDE[f"lbp_r{radius}"] == radius


def test_a_lower_limit_accepts_pixels_without_an_image():
    _whole, table = _with_a_rim(0.5)
    assert table["cell_a594_mean_intensity"].notna().loc[4:].all()
    assert table["cell_a594_lbp_r2_0"].notna().loc[4:].all()
    short = table.index[table["cell_a594_mean_intensity"].isna()]
    assert set(table.index[table["nucleus_rad_dist_a594_bin_2"].isna()]) >= set(short)
