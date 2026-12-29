"""Item 1289: what each later step does with a value a shifted channel does not have.

Per-feature statistics leave the value out. A step that needs a full matrix
(the PCA of the profiles, the classifier) takes the median of the feature.
None reads 0, and none loses the feature or the cell.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spacr import gene_measurement_compare as gmc
from spacr import ops_tvn

FEATURES = ["nucleus_dapi_mean_intensity", "cell_af750_mean_intensity"]
MOVED = FEATURES[1]


@pytest.fixture
def cells():
    """400 cells of two wells, ten guides and five genes; nine have no AF750."""
    rng = np.random.default_rng(3)
    guide = np.tile(np.arange(10), 40)
    out = pd.DataFrame({
        "well": np.repeat(["A1", "A2"], 200), "sgRNA": [f"g{g}" for g in guide],
        "gene": ["nontargeting" if g < 4 else f"GENE{(g - 4) // 2}" for g in guide],
        FEATURES[0]: rng.normal(100, 10, 400), MOVED: rng.normal(500, 60, 400) + 20 * guide})
    out["empty"] = np.isin(np.arange(400), [0, 7, 14, 57, 111, 205, 206, 300, 399])
    out.loc[out["empty"], MOVED] = np.nan
    return out


def _z(cells):
    """The robust z against the control cells of each well."""
    return gmc.robust_z_to_controls(cells, FEATURES, control=cells["gene"].eq("nontargeting"))


def test_the_control_scale_leaves_the_value_out(cells):
    got, held = _z(cells), ~cells["empty"]
    assert got[MOVED].isna().equals(cells["empty"])
    without = _z(cells[held])
    pd.testing.assert_series_equal(got.loc[held, MOVED], without[MOVED], check_exact=True)
    full = cells.assign(**{MOVED: 1.0})
    pd.testing.assert_series_equal(got[FEATURES[0]], _z(full)[FEATURES[0]], check_exact=True)


@pytest.mark.parametrize("level", ["guides", "cells"])
def test_guide_and_gene_medians_leave_the_value_out_and_keep_the_cell(cells, level):
    guides = gmc.aggregate_guides(cells, FEATURES, guide="sgRNA")
    genes = gmc.aggregate_genes(guides, FEATURES, level=level, cells=cells)
    held = cells[~cells["empty"]]
    few = gmc.aggregate_guides(held, FEATURES, guide="sgRNA")
    pd.testing.assert_series_equal(guides[MOVED], few[MOVED], check_exact=True)
    pd.testing.assert_series_equal(
        genes[MOVED], gmc.aggregate_genes(few, FEATURES, level=level, cells=held)[MOVED], check_exact=True)
    assert guides["n_cells"].sum() == genes["n_cells"].sum() == len(cells)
    assert genes[FEATURES].notna().all().all()


def test_a_guide_without_any_value_keeps_its_gene(cells):
    cells.loc[cells["sgRNA"].eq("g5"), MOVED] = np.nan
    guides = gmc.aggregate_guides(cells, FEATURES, guide="sgRNA")
    genes = gmc.aggregate_genes(guides, FEATURES).set_index("gene")
    by_guide = guides.set_index("guide")
    assert np.isnan(by_guide.loc["g5", MOVED]) and by_guide.loc["g5", "n_cells"] == 40
    assert genes.loc["GENE0", MOVED] == by_guide.loc["g4", MOVED]


def test_the_gene_test_leaves_the_value_out(cells):
    z = pd.concat([cells[["sgRNA", "gene"]], _z(cells)], axis=1)
    control = z["gene"].eq("nontargeting")
    guides = gmc.aggregate_guides(z, FEATURES, guide="sgRNA")
    mine = guides["gene"].ne("nontargeting")
    pvalues = [gmc.bootstrap_gene_pvalues(values, guides[mine], [MOVED], n_boot=200, null="cell_bootstrap")
               for values in (z.loc[control, [MOVED]].reset_index(drop=True),
                              z.loc[control & ~cells["empty"], [MOVED]].reset_index(drop=True))]
    assert pvalues[0].select_dtypes("number").notna().all().all()
    pd.testing.assert_frame_equal(*pvalues)


def test_the_profile_pca_takes_the_median_of_the_feature(cells):
    rng = np.random.default_rng(5)
    values = np.column_stack([cells[FEATURES].to_numpy(), rng.normal(size=(400, 4))]).astype(np.float32)
    gap = np.isnan(values)
    filled = np.where(gap, np.nanmedian(values, axis=0).astype(np.float32), values)
    control = cells["gene"].eq("nontargeting").to_numpy()
    got, notes = ops_tvn.tvn_in_memory(values, cells["well"].to_numpy(), control)
    want, _notes = ops_tvn.tvn_in_memory(filled, cells["well"].to_numpy(), control)
    assert notes["columns_kept"] == list(range(6)) and len(got) == len(cells)
    np.testing.assert_array_equal(got, want)


def test_the_classifier_takes_the_median_of_the_feature(cells):
    from spacr.utils import _resolve_missing_model_features

    got = _resolve_missing_model_features(cells[FEATURES])
    assert list(got) == FEATURES and len(got) == len(cells)
    assert (got.loc[cells["empty"], MOVED] == cells[MOVED].median()).all()
    pd.testing.assert_frame_equal(got[~cells["empty"]], cells.loc[~cells["empty"], FEATURES])


def test_the_mitotic_call_does_not_read_a_shifted_channel(cells):
    cells["nucleus_area"] = np.random.default_rng(9).normal(300, 30, 400)
    call = dict(dna=FEATURES[0], area="nucleus_area")
    pd.testing.assert_series_equal(gmc.mitotic_calls(cells, **call),
                                   gmc.mitotic_calls(cells.assign(**{MOVED: 0.0}), **call))
    # only where the DNA channel itself is the shifted one: such a cell is not called mitotic
    cells.loc[5, [FEATURES[0], "nucleus_area"]] = [1e4, 100.0]
    assert gmc.mitotic_calls(cells, **call)[5]
    cells.loc[5, FEATURES[0]] = np.nan
    assert not gmc.mitotic_calls(cells, **call)[5]


def test_an_export_leaves_the_field_empty(cells, tmp_path):
    from spacr.tabular import read_table, write_table

    for name in ("out.csv", "out.parquet"):
        write_table(cells, str(tmp_path / name), canonicalise=False)
        back = read_table(str(tmp_path / name), canonicalise=False, report=None)
        assert back[MOVED].isna().tolist() == cells["empty"].tolist()
