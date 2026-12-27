"""Items 1252, 1253 and 1255 together.

A seam cell is rescued into a field, measured with one of the two feature
definitions, and the finished project is brought to the current definitions
with the real corrected families, not test-only ones.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
pytest.importorskip("scipy")
tifffile = pytest.importorskip("tifffile")

from spacr import ops_engine
from tests import test_seam_rescue_1139b as seam
from tests.test_recompute_families_1255 import _files, _run, _tables
from tests.test_rescued_neighbours_1253 import _task, run, stored  # noqa: F401  (fixtures)

SPACR_TEST_LAYOUT = "v1"  # the shared OPS fixtures read the v1 folders


def test_a_replayed_run_measures_the_cytoplasm_ring_among_the_neighbours(run, stored):  # noqa: F811
    """Definitions 1 write a cytoplasm ring, which has to see the cells around it like the cell ring."""
    table, paths, _transforms = stored
    context = ops_engine._ph_stored_context(str(run), "A1", 1, table, paths, rescued=False)
    before, after = (ops_engine._ph_measure_table(dict(
        _task(run, rescued=False, context=c), feature_definitions=1))[0] for c in (None, context))
    changed = {part: set(before.loc[before[f"{part}_dapi_outside_mean"]
                                    != after[f"{part}_dapi_outside_mean"], "label"])
               for part in ("cell", "cytoplasm")}
    assert changed["cell"] and changed["cell"] == changed["cytoplasm"]
    now = ops_engine._ph_measure_table(dict(
        _task(run, rescued=False, context=context), feature_definitions=2))[0]
    assert not [c for c in now.columns if c.startswith("cytoplasm_") and "_outside_" in c]
    assert set(now["feature_definitions"]) == {2}


def _project(folder, patch, definitions):
    """A finished two-field OPS well with one rescued cell, measured with ``definitions``."""
    tiles = folder / "tiles"
    tiles.mkdir(parents=True)
    rng = np.random.default_rng(1)
    for site in (0, 1):
        for name in ("DAPI", "GFP"):
            tifffile.imwrite(tiles / f"20X_DAPI-GFP_A1_{name}_Site-{site}.tif",
                             rng.integers(50, 900, (seam.SIDE, seam.SIDE)).astype(np.uint16))
    plain = seam._settings
    with patch.context() as inner:
        inner.setattr(seam, "_settings", lambda **extra: plain(
            phenotype_source=str(tiles), ops_ph_register_files="none", ops_ph_texture=True,
            ops_ph_profile_features=["neighbours", "outside"],
            ops_ph_feature_definitions=definitions, **extra))
        run_folder = folder / "run"
        run_folder.mkdir()
        db, report = seam._run(run_folder, seam.NORMAL + [seam.SEAM], raw=True)
        assert report["cells_rescued"] == 1
        settings = seam._settings()
        files = ops_engine._index_tiles(str(tiles), "uncycled")["A1"]
        ops_engine._ph_fields(db, seam.PLATE, "A1", files, settings, False, str(run_folder),
                              segment=False, measure=True)
        ops_engine._ph_cross_field_ownership(db, seam.PLATE, "A1", settings, str(run_folder))
        ops_engine._ph_tables(db, seam.PLATE, ["A1"], settings, str(run_folder))
    return str(run_folder)


def test_a_run_with_a_rescued_cell_is_brought_to_the_current_definitions(tmp_path, monkeypatch):
    """The recomputed columns equal those of a run measured with the current definitions."""
    old = _project(tmp_path / "old", monkeypatch, 1)
    new = _project(tmp_path / "new", monkeypatch, 2)
    before = _tables(old)
    assert "feature_definitions" not in before["cell"] or before["cell"][
        "feature_definitions"].isna().all()
    assert before["cytoplasm"]["cytoplasm_gfp_outside_mean"].notna().any()
    report = _run(old, ["changed"], removed_columns="null")
    assert report["state"] == "complete"
    after, fresh = _tables(old), _tables(new)
    differ = set()
    for name in ("cell", "nucleus", "cytoplasm"):
        got, want = (t[name].sort_values(["field", "object_label"]).reset_index(drop=True)
                     for t in (after, fresh))
        assert set(got["feature_definitions"]) == {2}
        assert len(got) == len(want) == len(before[name])
        for column in want.columns:
            if column.startswith(f"{name}_") and pd.api.types.is_numeric_dtype(want[column]):
                # the store keeps some features in half precision
                np.testing.assert_allclose(got[column].astype(float), want[column].astype(float),
                                           rtol=1e-3, equal_nan=True, err_msg=column)
        for column in set(got.columns) - set(want.columns):
            assert got[column].isna().all(), column
        differ |= {c for c in want.columns if c in before[name]
                   and not before[name][c].equals(after[name][c])}
    assert any(c.endswith("_entropy_intensity") for c in differ)
    assert any("_homogeneity_distance_" in c for c in differ)
    assert (after["cell"]["owner_status"] == "rescued").sum() == 1
    rescued = _files(old)[os.path.relpath(ops_engine._ph_rescued_path(old, "A1"), old)]
    assert set(rescued["feature_definitions"]) == {2}
