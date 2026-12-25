"""Item 1240: a copy in a checked field is preferred over one placed without a checked shift.

The CPG cropped path places a site whose logged painting shift fails the
image check, and that no measured shift fits, at the median shift of the
well (``painting_shift_refused``). Its cells are segmented and measured
under that unverified placement. Before this item their copies still took
part in owner selection, so a cell could be owned, cropped and counted from
a field whose position nobody checked. Pinned here:

* such a site is stored with ``transform_source``
  ``'cpg_cropped_well_median'``;
* ownership prefers a copy in a checked field: such a copy owns the cell;
* a cell imaged only on such a site is kept, owned there and flagged
  ``placed_at_well_median``, never sent to the seam rescue;
* the report counts both, and a log line names the fields.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from spacr import ops_merge as FO
from spacr.ops_store import write_table
from tests.test_field_edge_distances_1209 import (NORMAL, PLATE, _cell, _run,
                                                  _settings, _table)

#: Owned by field 1 (nearest its centre, whole in field 0 as well).
NEAR_ONE = NORMAL[2]
#: Imaged by field 1 only.
ONLY_ONE = _cell(100.0, 280.0)


def _owners(tmp_path):
    table = _table(tmp_path)
    owners = table[table["is_owner"].astype(bool)]
    return {(round(float(y)), round(float(x))): int(site) for y, x, site in
            zip(owners["well_y"], owners["well_x"], owners["owner_field"])}


def _own_with_site_one_unchecked(tmp_path):
    db, _ = _run(tmp_path, NORMAL + [ONLY_ONE], own=False)
    rows = ops_engine._well_rows(db, "ops_phenotype", PLATE, "A1")
    rows["transform_source"] = np.where(
        rows["site"].astype(int).eq(1), ops_engine._PH_UNCHECKED_PLACEMENT,
        rows["transform_source"])
    write_table(db, "ops_phenotype", rows)
    return ops_engine._ph_cross_field_ownership(
        db, PLATE, "A1", _settings(), str(tmp_path))


def test_a_checked_copy_owns_and_a_cell_only_on_an_unchecked_field_is_kept(tmp_path, capsys):
    checked = tmp_path / "checked"
    checked.mkdir()
    _run(checked, NORMAL + [ONLY_ONE])
    before = _owners(checked)
    assert before[(160, 185)] == 1 and before[(100, 280)] == 1

    report = _own_with_site_one_unchecked(tmp_path)
    table = _table(tmp_path)
    after = _owners(tmp_path)
    assert after[(160, 185)] == 0
    assert after[(100, 280)] == 1
    alone = table[table["site"].eq(1) & table["n_copies"].eq(1)]
    assert len(alone) == 1 and alone["is_owner"].astype(bool).all()
    assert alone["placed_at_well_median"].all()
    assert set(alone["owner_status"]) == {"owned"}
    assert table.loc[table["n_copies"].gt(1), "placed_at_well_median"].eq(False).all()
    owners_on_one = table[table["site"].eq(1) & table["is_owner"].astype(bool)]
    assert len(owners_on_one) == 1
    assert not table["nearest_field"].eq(1).any()
    assert report["unchecked_placement_fields"] == [1]
    assert report["owners_moved_off_unchecked_placement"] == 1
    assert report["cells_owned_at_well_median"] == 1
    assert "fields [1] are placed at the well median" in capsys.readouterr().out


def test_a_well_without_unchecked_fields_reports_none(tmp_path):
    _db, report = _run(tmp_path, NORMAL + [ONLY_ONE])
    assert report["unchecked_placement_fields"] == []
    assert report["owners_moved_off_unchecked_placement"] == 0
    assert report["cells_owned_at_well_median"] == 0
    assert "placed_at_well_median" not in _table(tmp_path)


def test_the_owner_rule_skips_unplaced_copies_for_both_rules():
    centres = {1: (100.0, 100.0), 2: (100.0, 220.0)}
    cells = pd.DataFrame({"site": [1, 2, 2], "label": [1, 1, 2],
                          "area": [50.0, 90.0, 70.0], "whole": True,
                          "well_y": [100.0, 100.0, 100.0],
                          "well_x": [205.0, 206.0, 300.0]})
    edges = pd.DataFrame({"site_a": [1], "label_a": [1], "site_b": [2],
                          "label_b": [1], "distance": [1.0]})
    owned = FO._assign_field_owners(cells, edges, centres=centres,
                                    unplaced=[2])
    first = owned[owned["label"].eq(1)]
    assert set(first["owner_field"].astype(int)) == {1}
    assert not first["placed_at_well_median"].any()
    second = owned[owned["site"].eq(2) & owned["label"].eq(2)]
    assert second["owner_field"].astype(int).tolist() == [2]
    assert second["placed_at_well_median"].all()
    assert set(second["owner_status"]) == {"owned"}
    assert owned.attrs["unplaced_owners_moved"] == 1
    assert owned.attrs["unplaced_owners_kept"] == 1
    largest = FO._assign_field_owners(cells, edges, rule="largest",
                                      unplaced=[2])
    assert largest.loc[largest["label"].eq(1), "owner_field"].astype(int).eq(1).all()
    assert largest.loc[largest["label"].eq(2), "owner_field"].astype(int).eq(2).all()
    plain = FO._assign_field_owners(cells, edges, centres=centres)
    assert "unplaced_owners_moved" not in plain.attrs
    assert "placed_at_well_median" not in plain


def test_a_refused_cpg_site_is_stored_as_an_unchecked_placement(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    from spacr import cpg_full
    from tests.test_cpg_crop_pairing_1229 import BATCH, CROP, _tree

    _tree(tmp_path)
    well = tmp_path / "images" / BATCH / "images_corrected_cropped" / "CP9_Well1"
    noise = np.random.default_rng(5).integers(100, 3000, (CROP, CROP)).astype(np.uint16)
    tifffile.imwrite(well / "CorrDNA" / "CorrDNA_Site_4.tiff", noise)
    settings = {"ops_layout": "cpg_cropped", "plate": "CP9",
                "cpg_root": str(well.parent),
                "cpg_phenotype_channels": ["CorrDNA"], "cpg_sbs_dapi": "Cycle01_DAPI"}
    prepared = cpg_full.Prepared(settings)
    db = str(tmp_path / "out" / "measurements.db")
    os.makedirs(tmp_path / "out", exist_ok=True)
    prepared.place_stitch(db, "W1")
    report = prepared.place_phenotype(db, "W1")
    assert report["painting_shift_refused"] == [4]
    placed = ops_engine._well_rows(db, "ops_phenotype", "CP9", "W1").set_index("site")
    assert placed.loc[4, "transform_source"] == ops_engine._PH_UNCHECKED_PLACEMENT
    assert set(placed.loc[[1, 2, 3], "transform_source"]) == {"cpg_cropped"}
    assert ops_engine._ph_unchecked_sites(placed.reset_index(), [1, 2, 3, 4]) == (4,)
