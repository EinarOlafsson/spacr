"""Item 1292: a rescued cell is made from another copy of the same cell, moved into its nearest field.

The rescue gives a cell its nearest field did not segment to that field. Its
source is the copy that owned the cell before, in another field. Checked over
every shape of a rescue (own nucleus found, none found, cut copy, plans that a
merged copy withdraws): the source is a row of the same physical cell, the
field is the nearest one, the pixels are those of the source, and the values
are measured in the nearest field.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

import tests.test_seam_relink_1139c as relink
import tests.test_seam_rescue_1139b as seam
import tests.test_withdrawn_rescue_plan_1281 as withdrawn
from spacr import ops_engine

SEAM = {"cellless nucleus": ([seam.SEAM], True, None), "no copy": ([seam.SEAM], False, None),
        "cut": ([seam._cell(40.0, 178.0, cut_in={1}, nucleus=4, radius=8)], True,
                {0: (0.0, 0.0), 1: (10.0, 120.0)})}


def _in_well(mask, label, origin):
    """The well pixels of one label."""
    return {(int(y + origin[0]), int(x + origin[1])) for y, x in np.argwhere(mask == label)}


def _check(root, settings, origins, nucleus_moved):
    """Every rescued cell against its source; returns how many there are."""
    table = pd.read_parquet(ops_engine._ph_cross_field_path(str(root), "A1"))
    rows = pd.read_parquet(ops_engine._ph_rescued_path(str(root), "A1")).set_index(["site", "label"])
    masks = ops_engine._ph_mask_paths(str(root), seam.PLATE, "A1", settings)
    mine = table[table["owner_status"].eq("rescued") & table["is_owner"]]
    assert sorted(rows.index) == sorted(zip(mine["site"].astype(int), mine["label"].astype(int)))
    for cell in mine.itertuples():
        site, label = int(cell.site), int(cell.label)
        source = int(cell.rescue_source_field), int(cell.rescue_source_label)
        copy = table[table["site"].eq(source[0]) & table["label"].eq(source[1])]
        assert copy["component"].tolist() == [cell.component] and not copy["is_owner"].any()
        assert site == int(cell.nearest_field) != source[0]
        row = rows.loc[(site, label)]
        assert (int(row["rescue_source_field"]), int(row["rescue_source_label"])) == source
        here = ops_engine._ph_read_masks(ops_engine._ph_rescue_path(str(root), "A1", site))
        there = ops_engine._ph_read_masks(masks[source[0]])
        for name in ("cells", "nuclei") if nucleus_moved else ("cells",):
            made = _in_well(here[name], label, origins[site])
            origin = _in_well(there[name], source[1], origins[source[0]])
            assert made and len(made & origin) > 0.9 * max(len(made), len(origin)), (name, source)
        values = pd.read_parquet(root / "A1" / "phenotype_rescue" / f"site-{site}.parquet")
        assert values.loc[values["label"] == label, "cell_dapi_mean_intensity"].tolist() == [site + 1.0]
    return len(mine)


@pytest.mark.parametrize("case", list(SEAM))
def test_a_rescued_seam_cell_is_its_own_copy(tmp_path, monkeypatch, case):
    cells, raw, origins = SEAM[case]
    seam._run(tmp_path, seam.NORMAL + cells, raw=raw, origins=origins, monkeypatch=monkeypatch)
    assert _check(tmp_path, seam._settings(), origins or {0: (0.0, 0.0), 1: (0.0, 120.0)}, not raw) == 1


@pytest.mark.parametrize("case", list(withdrawn.CASES))
def test_a_cell_whose_first_plan_was_withdrawn_is_its_own_copy(tmp_path, monkeypatch, case):
    root = tmp_path / "run"
    withdrawn._well(root, monkeypatch, case)
    found = _check(root, seam._settings(), {**relink.ORIGINS, **withdrawn.CASES[case][0]}, True)
    assert found == {"owned_there_already": 1, "same_field_again": 2, "another_field": 3}[case]
