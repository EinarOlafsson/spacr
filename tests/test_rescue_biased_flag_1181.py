"""Item 1181: biased seam rescues are flagged and left out of the profiles.

A seam rescue (item 1139) measures a cell from the pixels of its nearest
field that no other cell holds; ``rescue_clipped_fraction`` (item 1139g) is
the share of the moved mask it lost. A PROVISIONAL calibration on plate A
well A1 (``tools/clipped_rescue_bias_1139g.py``) found that past 0.041
clipped a rescue's core features differ from another copy of the cell by
more than two copies differ (median 0.0373). So:

* every rescue gets ``rescue_biased`` (clipped fraction above
  ``ops_rescue_bias_threshold``, default 0.041), in the ownership table and
  the aggregate's cell table (:func:`spacr.ops_tvn.rescue_biased`);
* guide and gene profiles leave such cells out unless
  ``ops_profile_include_biased_rescues`` is on, in the aggregate phase and
  the profile phase alike (:func:`spacr.ops_tvn.profile_rescue_keep`, the
  one filter); genotype calls and cell counts keep them;
* settings schema 1158: files stamped before include them, as they ran;
* ``ops_rescue_max_clipped`` (demotion) is unchanged and separate.
"""
from __future__ import annotations

import ast
import inspect

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from spacr import ops_engine
from spacr import ops_tvn as T


# --- the flag ----------------------------------------------------------------------------------

def _rows():
    return pd.DataFrame({
        "owner_status": ["owned", "rescued", "rescued", "rescued", "nearest_missed", "rescued", None],
        "rescue_clipped_fraction": [np.nan, 0.0, 0.041, 0.042, 0.5, 0.3, np.nan],
        "rescue_unclipped": [False, False, False, False, False, True, False]})


def test_the_flag_marks_rescues_clipped_past_the_threshold():
    rows = _rows()
    assert T.rescue_biased(rows, {}).tolist() == [False, False, False, True, False, False, False]
    assert T.rescue_biased(rows, {"ops_rescue_bias_threshold": 0.0}).tolist() == \
        [False, False, True, True, False, False, False]
    assert not T.rescue_biased(rows, {"ops_rescue_bias_threshold": 1.0}).any()
    # A table without owner_status counts a recorded clipped fraction as a rescue.
    bare = rows.drop(columns=["owner_status", "rescue_unclipped"])
    assert T.rescue_biased(bare, {}).tolist() == [False, False, False, True, True, True, False]
    # No rescue columns: nothing is flagged, nothing is dropped.
    plain = pd.DataFrame({"x": [1.0, 2.0]})
    assert not T.rescue_biased(plain, {}).any()
    assert T.profile_rescue_keep(plain, {}).all()


def test_the_threshold_setting():
    from spacr import settings as S
    from spacr.ops_settings import OPS_CATEGORIES, OPS_DEFAULTS, OPS_TOOLTIPS

    assert OPS_DEFAULTS["ops_rescue_bias_threshold"] == T.RESCUE_BIAS_THRESHOLD == 0.041
    assert OPS_DEFAULTS["ops_profile_include_biased_rescues"] is False
    assert OPS_DEFAULTS["ops_rescue_max_clipped"] is None  # demotion unchanged
    owned = OPS_CATEGORIES["Cell ownership"]
    assert {"ops_rescue_bias_threshold", "ops_profile_include_biased_rescues"} <= set(owned)
    tip = OPS_TOOLTIPS["ops_rescue_bias_threshold"]
    assert "PROVISIONAL" in tip and "clipped_rescue_bias_1139g" in tip and "Alpha" in tip
    assert set(S.ALPHA_FEATURES[1181]["settings"]) == {"ops_rescue_bias_threshold",
                                                       "ops_profile_include_biased_rescues"}
    assert T.rescue_bias_threshold({}) == 0.041
    assert T.rescue_bias_threshold({"ops_rescue_bias_threshold": "0.1"}) == 0.1
    for bad in (1.5, -0.1, "x"):
        with pytest.raises(ValueError, match="ops_rescue_bias_threshold"):
            T.rescue_bias_threshold({"ops_rescue_bias_threshold": bad})


# --- the ownership table carries the flag (reown on the 1139g seam) ----------------------------

def _owner_table(tmp_path, objects, **settings):
    from tests.test_seam_relink_1139c import NORMAL, _run

    root = tmp_path / "run"
    root.mkdir(parents=True)
    _run(root, NORMAL + objects)
    tables = []
    keep = ops_engine._ph_cross_field_table

    def capture(*args, **kwargs):
        tables.append(keep(*args, **kwargs))
        return tables[-1]

    ops_engine._ph_cross_field_table = capture
    try:
        result = ops_engine.reown_cross_field(str(root), dry_run=True, settings=settings)
    finally:
        ops_engine._ph_cross_field_table = keep
    return tables[-1], result["wells"][0]


def test_the_ownership_table_flags_a_clipped_rescue(tmp_path):
    from tests.test_clipped_rescue_1139g import M, _m, _obj

    owned = _obj((1,), [(100.0, 194.0, 18)], [(100.0, 207.0, 5)])
    table, well = _owner_table(tmp_path / "a", [M, owned])
    mine = _m(table)
    assert float(mine["rescue_clipped_fraction"].iloc[0]) > 0.041
    assert set(mine["owner_status"]) == {"rescued"}  # flagged, not demoted
    assert mine["rescue_biased"].all()
    assert not table.loc[table["component"] != mine["component"].iloc[0], "rescue_biased"].any()
    assert well["rescue_biased"] == 1 and well["clipped_rescue"] == 0
    table, well = _owner_table(tmp_path / "b", [M, owned], ops_rescue_bias_threshold=0.99)
    assert not table["rescue_biased"].any() and well["rescue_biased"] == 0


def test_an_unclipped_rescue_is_not_biased(tmp_path):
    from tests.test_clipped_rescue_1139g import CUT, M, _m, _obj

    neighbour = _obj((0, 1), {0: [(100.0, 146.0, 6)], 1: [(100.0, 146.0, 27)]},
                     [(100.0, 146.0, 5)])
    table, _well = _owner_table(tmp_path, [M, neighbour], ops_rescue_max_clipped=CUT)
    mine = _m(table)
    assert mine["rescue_unclipped"].all()
    assert not mine["rescue_biased"].any()


# --- the aggregate phase: profiles drop them, counts and calls keep them -----------------------

def _ownership(tmp_path, wells, fraction):
    """Every merged cell owns itself; a fixed set of GENE1 / control cells is rescued."""
    flagged = 0
    for w, well in enumerate(wells):
        cells = pd.read_parquet(tmp_path / f"ops_phenotype_cells_{well}.parquet", columns=["site", "label"])
        n = len(cells)
        rescued = (cells["label"].to_numpy() % 7 == 3)
        flagged += int(rescued.sum())
        pd.DataFrame({
            "plate": "P1", "well": well, "site": cells["site"], "label": cells["label"],
            "component": np.arange(n) + 10000 * w, "area": 100.0, "is_owner": True,
            "owner_field": cells["site"], "owner_label": cells["label"],
            "owner_status": np.where(rescued, "rescued", "owned"),
            "rescue_source_field": np.where(rescued, 0.0, np.nan),
            "rescue_source_label": np.where(rescued, 1.0, np.nan),
            "rescue_clipped_fraction": np.where(rescued, fraction, np.nan),
        }).to_parquet(ops_engine._ph_cross_field_path(str(tmp_path), well))
    return flagged


def _aggregate(tmp_path, wells, db, **extra):
    from tests.test_ops_aggregate_blockwise import PLATE, _settings

    report = ops_engine._ph_aggregate(db, PLATE, wells, _settings(tmp_path, **extra), str(tmp_path),
                                      keep_cells=True)
    read = ops_engine.read_ops_output
    return report, read(report["outputs"], "guides"), read(report["outputs"], "genes"), \
        read(report["outputs"], "cells"), read(report["outputs"], "funnel")


def test_the_aggregate_leaves_biased_rescues_out_of_profiles_only(tmp_path):
    from tests.test_ops_aggregate_blockwise import _plate

    db, wells, _ = _plate(tmp_path)
    _ownership(tmp_path, wells, 0.2)
    report, guides, genes, cells, funnel = _aggregate(tmp_path, wells, db)
    inc, inc_guides, inc_genes, inc_cells, inc_funnel = _aggregate(
        tmp_path, wells, db, ops_profile_include_biased_rescues=True)
    flagged = cells["rescue_biased"]
    assert flagged.any() and flagged.dtype == bool
    assert (cells.loc[flagged, "owner_status"] == "rescued").all()
    # Counts and genotype calls keep them.
    assert report["cells_in_design"] == inc["cells_in_design"] == len(cells) == len(inc_cells)
    pd.testing.assert_frame_equal(cells[["well", "site", "label", "sgRNA", "gene"]],
                                  inc_cells[["well", "site", "label", "sgRNA", "gene"]])
    pd.testing.assert_frame_equal(funnel, inc_funnel)
    # The profiles do not.
    assert report["rescue_biased_excluded"] == int(flagged.sum())
    assert inc["rescue_biased_excluded"] == 0
    assert report["cells_pooled"] == inc["cells_pooled"] == inc["cells_profiled"]
    assert report["cells_profiled"] == report["cells_pooled"] - int(flagged.sum())
    assert not np.allclose(genes["nucleus_area"], inc_genes["nucleus_area"])
    _counts_kept(guides, genes, inc_guides, inc_genes, int(flagged.sum()))
    # A threshold above every clip flags nothing: the tables equal the included run.
    _r, hi_guides, hi_genes, hi_cells, _f = _aggregate(tmp_path, wells, db, ops_rescue_bias_threshold=0.5)
    assert not hi_cells["rescue_biased"].any()
    assert (hi_guides["n_cells_profiled"] == hi_guides["n_cells"]).all()
    pd.testing.assert_frame_equal(_bare(hi_guides), inc_guides)
    pd.testing.assert_frame_equal(_bare(hi_genes), inc_genes)


def _bare(table):
    """A table without the item 1181 profiled-count columns."""
    return table.drop(columns=[c for c in ("n_cells_profiled", "mitotic_fraction_profiled",
                                           "mitotic_index_profiled") if c in table])


def _counts_kept(guides, genes, inc_guides, inc_genes, flagged):
    """n_cells and the mitotic counts are those of the run that includes every rescue;
    n_cells_profiled (and the profiled mitotic share) drop by the flagged cells."""
    for table, inc in ((guides, inc_guides), (genes, inc_genes)):
        pd.testing.assert_series_equal(table["n_cells"], inc["n_cells"])
        assert (table["n_cells_profiled"] <= table["n_cells"]).all()
        assert table["n_cells_profiled"].sum() < table["n_cells"].sum()
    assert guides["n_cells_profiled"].sum() == inc_guides["n_cells"].sum() - flagged
    for table, inc, share in ((guides, inc_guides, "mitotic_fraction"), (genes, inc_genes, "mitotic_index")):
        pd.testing.assert_series_equal(table["mitotic_cells"], inc["mitotic_cells"])
        pd.testing.assert_series_equal(table[share], inc[share])
        assert f"{share}_profiled" in table


def test_n_cells_counts_every_genotyped_cell_and_n_cells_profiled_the_profile(tmp_path):
    from tests.test_ops_aggregate_blockwise import _plate

    db, wells, _ = _plate(tmp_path)
    flagged = _ownership(tmp_path, wells, 0.2)
    for extra in ({}, {"ops_profile_normalisation": "tvn"}):
        _r, guides, genes, cells, _f = _aggregate(tmp_path, wells, db, **extra)
        _r, inc_guides, inc_genes, _c, _f = _aggregate(tmp_path, wells, db,
                                                     ops_profile_include_biased_rescues=True, **extra)
        assert "n_cells_profiled" not in inc_guides and "n_cells_profiled" not in inc_genes
        _counts_kept(guides, genes, inc_guides, inc_genes, int(cells["rescue_biased"].sum()))
    report = _r
    tvn = [pd.read_parquet(report["outputs"][f"{kind}_tvn_parquet"]) for kind in ("guides", "genes")]
    assert "n_cells" in tvn[0]
    default = ops_engine._ph_aggregate(db, "P1", wells, __import__("tests.test_ops_aggregate_blockwise",
                                       fromlist=["_settings"])._settings(tmp_path, ops_profile_normalisation="tvn"),
                                       str(tmp_path))
    tvn_default = [pd.read_parquet(default["outputs"][f"{kind}_tvn_parquet"]) for kind in ("guides", "genes")]
    for table, inc in zip(tvn_default, tvn):
        merged = table.merge(inc[["guide" if "guide" in inc else "gene", "n_cells"]],
                             on="guide" if "guide" in inc else "gene", suffixes=("", "_all"))
        assert (merged["n_cells"] == merged["n_cells_all"]).all()
        assert (table["n_cells_profiled"] <= table["n_cells"]).all()
        assert table["n_cells_profiled"].sum() < table["n_cells"].sum()
    assert flagged > 0


def test_the_aggregate_without_rescues_is_unchanged(tmp_path):
    from tests.test_ops_aggregate_blockwise import _plate

    db, wells, _ = _plate(tmp_path)
    _r, guides, genes, _c, _f = _aggregate(tmp_path, wells, db)
    _ownership(tmp_path, wells, 0.01)  # rescued, but below the threshold
    report, owned_guides, owned_genes, cells, _f = _aggregate(tmp_path, wells, db)
    assert report["rescue_biased_excluded"] == 0 and not cells["rescue_biased"].any()
    assert (owned_guides["n_cells_profiled"] == owned_guides["n_cells"]).all()
    pd.testing.assert_frame_equal(_bare(owned_guides), guides)
    pd.testing.assert_frame_equal(_bare(owned_genes), genes)


# --- the profile phase: the same filter, per well and plate-wide --------------------------------

def _raw_cells(tmp_path, fraction):
    from tests.test_default_profile_normalisation_1166 import WELLS, _write_cells

    folder = _write_cells(tmp_path / "cells")
    plain = tmp_path / "plain"
    plain.mkdir()
    dropped = tmp_path / "dropped"
    dropped.mkdir()
    for w in WELLS:
        frame = pd.read_parquet(folder / f"raw_{w}.parquet")
        frame.to_parquet(plain / f"raw_{w}.parquet", index=False)
        rescued = (np.arange(len(frame)) % 9 == 4)
        frame["owner_status"] = np.where(rescued, "rescued", "owned")
        frame["rescue_clipped_fraction"] = np.where(rescued, fraction, np.nan).astype(np.float32)
        frame.to_parquet(folder / f"raw_{w}.parquet", index=False)
        frame[~rescued].drop(columns=["owner_status", "rescue_clipped_fraction"]).to_parquet(
            dropped / f"raw_{w}.parquet", index=False)
    return folder, plain, dropped


@pytest.mark.parametrize("scope", ["well", "plate"])
def test_the_profile_phase_uses_the_same_filter(tmp_path, scope):
    folder, plain, dropped = _raw_cells(tmp_path, 0.2)
    base = {"plate": "P1", "ops_profile_min_cells": 10, "ops_profile_clean_scope": scope}
    default, default_guides, info = T.profile_cell_tables({**base, "ops_profile_cells": str(folder)})
    without, _, _ = T.profile_cell_tables({**base, "ops_profile_cells": str(dropped)})
    # The profiles are those of the tables without the flagged rows; n_cells_profiled is their count.
    profiled = _bare(default).drop(columns="n_cells")
    pd.testing.assert_frame_equal(profiled, without.drop(columns="n_cells"))
    pd.testing.assert_series_equal(default["n_cells_profiled"], without["n_cells"], check_names=False)
    included, inc_guides, _ = T.profile_cell_tables({**base, "ops_profile_cells": str(folder),
                                                     "ops_profile_include_biased_rescues": True})
    every, _, _ = T.profile_cell_tables({**base, "ops_profile_cells": str(plain)})
    pd.testing.assert_frame_equal(included, every)
    # n_cells counts every cell, flagged rescues included; n_cells_profiled is smaller. With the
    # per-well clean a flagged cell counts before the per-cell gap filter (it never reaches it), so
    # a flagged cell that filter would have dropped is still counted.
    if scope == "plate":
        pd.testing.assert_series_equal(default["n_cells"], included["n_cells"])
        pd.testing.assert_series_equal(default_guides["n_cells"], inc_guides["n_cells"])
    else:
        assert (default["n_cells"] >= included["n_cells"]).all()
        assert (default["n_cells"] - included["n_cells"]).sum() <= 0.01 * included["n_cells"].sum()
    assert default["n_cells_profiled"].sum() < default["n_cells"].sum()


# --- the schema row: files stamped before 1158 include every rescue -----------------------------

def test_the_schema_row_keeps_old_files_including_rescues(tmp_path):
    import json

    from spacr import settings as S

    assert S.SETTINGS_SCHEMA_VERSION >= 1158
    assert S.DEFAULT_CHANGES[1158] == {"ops_profile_include_biased_rescues": True}
    assert max(k for k in S.DEFAULT_CHANGES if k != 1158) < 1158
    old = {"plate": "P1"}
    S._fold_older_defaults(old, 1157)
    assert old["ops_profile_include_biased_rescues"] is True
    assert T.profile_rescue_keep(_rows(), old).all()
    current = {"plate": "P1"}
    S._fold_older_defaults(current, 1158)
    assert "ops_profile_include_biased_rescues" not in current
    assert not T.profile_rescue_keep(_rows(), current).all()

    folder, plain, _dropped = _raw_cells(tmp_path, 0.2)
    stamped = tmp_path / "old.json"
    stamped.write_text(json.dumps({"plate": "P1", "ops_profile_min_cells": 10,
                                   "ops_profile_cells": str(folder), S.SETTINGS_VERSION_KEY: 1157}))
    loaded = json.loads(stamped.read_text())
    S._fold_older_defaults(loaded, int(loaded.pop(S.SETTINGS_VERSION_KEY)))
    replayed, _, _ = T.profile_cell_tables(loaded)
    every, _, _ = T.profile_cell_tables({"plate": "P1", "ops_profile_min_cells": 10,
                                         "ops_profile_cells": str(plain)})
    pd.testing.assert_frame_equal(replayed, every)


# --- one implementation: every profile path calls the one filter --------------------------------

def _calls(function):
    names = set()
    for node in ast.walk(ast.parse(inspect.getsource(function).lstrip())):
        if isinstance(node, ast.Call):
            target = node.func
            names.add(target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", None))
    return names


def test_every_profile_path_calls_the_one_filter():
    assert "profile_rescue_keep" in _calls(ops_engine._ph_aggregate)
    assert "profile_rescue_keep" in _calls(T._profile_well)
    assert "profile_rescue_keep" in _calls(T._stream_keep)
    assert "rescue_biased" in _calls(ops_engine._ph_rescue_nearest)
    assert "rescue_biased" in _calls(ops_engine._ph_with_owner_provenance)
