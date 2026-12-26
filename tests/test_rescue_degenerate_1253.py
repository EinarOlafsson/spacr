"""Item 1253 (M7): a rescued fragment is flagged; its row and its values stay.

A rescued cell loses the pixels cells of its new field hold, so its nucleus
can end in several pieces or a few pixels. Shape features of such an object,
Hu moments above all, are not those of a cell.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from skimage.measure import label as components, moments_central, moments_hu, moments_normalized

import tests.test_seam_rescue_1139b as seam
from spacr import ops_engine
from spacr.store_columns import declared_type, root_type

SMALL = 30.0


def _disk(radius=5, size=31):
    yy, xx = np.mgrid[:size, :size]
    return np.hypot(yy - size // 2, xx - size // 2) <= radius


def test_the_flag_follows_scikit_image():
    whole = _disk(12)
    core = _disk(5)
    split = core.copy()
    split[:, 14:17] = False
    dots = np.zeros_like(core)
    dots[2, 2] = dots[28, 3] = dots[15, 29] = True
    corner = np.zeros_like(core)
    corner[10:13, 10:13] = corner[13:16, 13:16] = True
    for nucleus, pieces, low, high in ((core, 1, False, True), (split, 2, True, True),
                                       (dots, 3, True, True), (corner, 1, True, True)):
        assert components(nucleus, connectivity=2).max() == pieces
        for limit, flag in ((SMALL, low), (200.0, high)):
            assert ops_engine._ph_rescue_shape(whole, nucleus, limit) == {
                "rescue_cell_pieces": 1, "rescue_nucleus_pieces": pieces,
                "rescue_degenerate": flag}
    assert ops_engine._ph_rescue_shape(split, core, SMALL)["rescue_cell_pieces"] == 2
    assert ops_engine._ph_rescue_shape(split, core, SMALL)["rescue_degenerate"]

    def hu(mask):
        """The largest scikit-image Hu invariant of a mask."""
        return np.abs(moments_hu(moments_normalized(moments_central(mask.astype(float))))).max()

    assert hu(dots) > 100 * hu(core)


def _rescue(tmp_path, monkeypatch, cut: bool, **extra):
    """The rescued table and the ownership table; ``cut`` lays a bar over the nucleus in field 1."""
    settings = seam._settings
    monkeypatch.setattr(seam, "_settings", lambda **more: settings(
        ops_ph_cellless_grow_min_nucleus_px=SMALL, **extra, **more))
    db, _report = seam._run(tmp_path, seam.NORMAL + [seam.SEAM], raw=False,
                            monkeypatch=monkeypatch)
    if cut:
        path = tmp_path / "A1" / "phenotype_masks" / "site-1.npz"
        with np.load(path) as saved:
            arrays = dict(saved)
        arrays["cells"][80:121, 54:57] = 9
        np.savez_compressed(path, **arrays)
    report = ops_engine._ph_cross_field_ownership(db, seam.PLATE, "A1", seam._settings(),
                                                  str(tmp_path))
    assert report["cells_rescued"] == 1
    return (pd.read_parquet(ops_engine._ph_rescued_path(str(tmp_path), "A1")),
            pd.read_parquet(ops_engine._ph_cross_field_path(str(tmp_path), "A1")))


@pytest.mark.parametrize("cut", [False, True])
def test_a_cut_rescue_is_flagged_and_kept(tmp_path, monkeypatch, cut):
    rescued, owners = _rescue(tmp_path, monkeypatch, cut)
    pieces = 2 if cut else 1
    assert len(rescued) == 1
    assert rescued["rescue_nucleus_pieces"].tolist() == [pieces]
    assert rescued["rescue_cell_pieces"].tolist() == [pieces]
    assert rescued["rescue_degenerate"].tolist() == [cut]
    assert rescued["cell_dapi_mean_intensity"].tolist() == [2.0]
    status = owners["owner_status"].eq("rescued")
    assert owners.loc[status, "rescue_degenerate"].astype("boolean").eq(cut).all()
    assert owners.loc[~status, list(ops_engine._PH_RESCUE_SHAPE)].isna().all().all()
    stamp = ops_engine._ph_read_cross_field_stamp(
        ops_engine._ph_cross_field_path(str(tmp_path), "A1"))
    assert stamp["schema_version"] == ops_engine._PH_CROSS_FIELD_SCHEMA > 1209


def test_the_columns_are_declared():
    for name, kind in (("rescue_cell_pieces", "int32"), ("rescue_nucleus_pieces", "int32"),
                       ("rescue_degenerate", "bool")):
        assert root_type("ops_phenotype_rescued", name) == kind
        assert root_type("ops_cross_field", name) == kind
    assert declared_type("cells_", "rescue_degenerate") == "bool"


def test_the_coverage_of_a_moved_channel_reaches_the_cell_table():
    for name, kind in (("secondary_coverage", "float"), ("secondary_partial", "int8")):
        assert ops_engine._ph_compartment_column(name, "cell")
        assert not ops_engine._ph_compartment_column(name, "nucleus")
        for table in ("cell", "cell_wide"):
            assert declared_type(table, name) == kind


def test_the_coverage_is_metadata_and_the_per_cell_export_takes_it():
    from spacr.schema import is_provenance_column
    from spacr.sp_stats import _per_cell_features

    frame = pd.DataFrame({"cell_area": [1.0], "secondary_coverage": [0.5],
                          "secondary_partial": pd.array([1], dtype="Int8")})
    assert is_provenance_column("secondary_coverage")
    assert _per_cell_features(frame, "cell") == ["cell_area"]
