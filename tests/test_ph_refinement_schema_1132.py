"""Item 1132: the phenotype refinement columns have one dtype whatever the data."""
import pandas as pd

from spacr import ops_engine


def _frames(refined_sites, all_sites=(1, 2, 3)):
    keep = pd.DataFrame({"site": list(all_sites), "cell": [1, 2, 3][:len(all_sites)]})
    refinements = pd.DataFrame([{"site": s, "refined": 1, "refined_inliers": 40 + s,
                                 "refined_residual_px": 0.5, "align_tile_groups": 4}
                                for s in refined_sites])
    return keep, refinements


def test_every_site_refined_and_some_unrefined_give_one_schema():
    full = ops_engine._ph_refinement_frame(*_frames((1, 2, 3)))
    gaps = ops_engine._ph_refinement_frame(*_frames((1, 3)))
    assert dict(full.dtypes) == dict(gaps.dtypes)
    for name in ops_engine._PH_REFINED_FLOAT_COLUMNS:
        assert full[name].dtype == "float64"
    assert gaps["refined"].isna().sum() == 1


def test_values_are_kept():
    full = ops_engine._ph_refinement_frame(*_frames((1, 2, 3)))
    assert full["refined_inliers"].tolist() == [41.0, 42.0, 43.0]
    assert full["cell"].tolist() == [1, 2, 3]
