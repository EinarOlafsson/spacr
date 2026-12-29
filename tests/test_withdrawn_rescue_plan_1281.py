"""Item 1281: a cell has one rescue plan, the one for its final nearest field.

CP257K W5: cell 95/11034 was linked with 96/41, a copy cut at the edge of
field 96, so field 96 was nearest and a rescue into it was planned. Another
cell then showed that 96/41 is several cells segmented as one. The copy left
the component, field 95 was nearest and owned the cell already, but the plan
into field 96 stayed and was carried out, and the guard of item 1139f
stopped the run. The same rest of a plan gave two silent errors: a second
plan into the same field found its pixels taken by the first
(``rescue_failed`` ``'not_measured'``, ``rescue_clipped_fraction`` 1), and a
second plan into another field left two rescued copies of one cell.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

import tests.test_seam_relink_1139c as relink
import tests.test_seam_rescue_1139b as seam
from spacr import ops_engine
from tests.test_seam_relink_1139c import NORMAL, _obj

#: Per case: more fields, the cell whose copy is the merged one, the other
#: cell, the centroid of the merged copy (field 1), the shift of the stored
#: centroid of the other cell, and the field that must own the first cell.
CASES = {
    "owned_there_already": ({}, (100.0, 155.0), (100.0, 180.0), (100.0, 166.0), None, 0),
    "same_field_again": ({}, (100.0, 163.0), (100.0, 188.0), (100.0, 172.0), None, 1),
    "another_field": ({2: (60.0, 105.0)}, (125.0, 165.0), (100.0, 186.0), (110.0, 179.0),
                      {0: (-25.0, 5.0)}, 2),
}


def _well(root, monkeypatch, case):
    """The well of ``case`` after its ownership phase: the ownership table and the rescued rows."""
    extra, first, other, centre, shift, _owner = CASES[case]
    origins = {**relink.ORIGINS, **extra}
    middle = [(first[i] + other[i]) / 2 for i in (0, 1)]
    merged = _obj((1,), [(*first, 10), (*other, 10), (*middle, 8)], [(*centre, 4)])
    root.mkdir()
    real, stop = ops_engine._ph_cross_field_ownership, RuntimeError("stored")

    def stored(*_args):
        """The well is stored; its ownership runs below, once the copy is marked cut."""
        raise stop

    with monkeypatch.context() as patch:
        patch.setattr(relink, "ORIGINS", origins)
        patch.setattr(ops_engine, "_ph_cross_field_ownership", stored)
        with pytest.raises(RuntimeError, match="stored"):
            relink._run(root, NORMAL + [
                _obj((0,), [(*first, 10)], [(*first, 4)]),
                _obj((0,), [(*other, 10)], [(*other, 4)], shift=shift), merged,
                *[_obj((site,), [(235.0, 250.0, 12)], [(235.0, 250.0, 5)]) for site in extra]])
    path = ops_engine._ph_maskpass_path(str(root), "A1")
    passed = pd.read_parquet(path)
    passed.loc[(passed["site"] == 1) & (passed["label"] == 3), "touches_field_edge"] = True
    passed.to_parquet(path)
    seam._images(monkeypatch, origins)
    real(str(root / "measurements.db"), relink.PLATE, "A1",
         seam._settings(ops_ph_measure_workers=1), str(root))
    return (pd.read_parquet(ops_engine._ph_cross_field_path(str(root), "A1")),
            pd.read_parquet(ops_engine._ph_rescued_path(str(root), "A1")))


@pytest.mark.parametrize("case", list(CASES))
def test_the_cell_has_one_owner_and_at_most_one_rescue(tmp_path, monkeypatch, case):
    owner = CASES[case][-1]
    root = tmp_path / "run"
    table, rescued = _well(root, monkeypatch, case)
    merged = table[(table["site"] == 1) & (table["label"] == 3)]
    assert merged["owner_status"].tolist() == ["merged"], "the case needs the merged copy"
    mine = table[table["component"].eq(
        table.loc[(table["site"] == 0) & (table["label"] == 3), "component"].iloc[0])]
    assert mine["owner_field"].astype(int).unique().tolist() == [owner]
    assert mine["nearest_field"].astype(int).unique().tolist() == [owner]
    assert int(mine["is_owner"].sum()) == 1
    copies = rescued[(rescued["rescue_source_field"] == 0) & (rescued["rescue_source_label"] == 3)]
    assert copies["site"].astype(int).tolist() == ([] if owner == 0 else [owner])
    assert len(mine) == 1 + len(copies)
    assert mine["rescue_failed"].isna().all()
    clipped = mine["rescue_clipped_fraction"].dropna()
    assert (clipped < 0.05).all() and len(clipped) == (0 if owner == 0 else 2)
    passed = pd.read_parquet(ops_engine._ph_maskpass_path(str(root), "A1"))
    assert int(passed["rescue_source_field"].notna().sum()) == len(rescued)
    for site in sorted(set(rescued["site"].astype(int))):
        held = np.unique(ops_engine._ph_read_masks(
            ops_engine._ph_rescue_path(str(root), "A1", site))["cells"])
        assert set(held.tolist()) - {0} == set(
            rescued.loc[rescued["site"] == site, "label"].astype(int))


def test_a_cell_rescued_and_refused_at_once_is_not_written(tmp_path, monkeypatch):
    """Item 1292: 7 owned cells of 14 Funk wells were ``rescued`` with ``rescue_failed`` filled in."""
    rows = [{"component": 4, "site": 1, "label": 9}, {"component": 5, "site": 1, "label": 10}]
    ops_engine._ph_refuse_contradicting_rescues(rows, {7: "overlaps_cell"}, "A1")
    with pytest.raises(RuntimeError, match=r"1 rescued cells.*1/10 \(not_measured\)"):
        ops_engine._ph_refuse_contradicting_rescues(rows, {5: "not_measured"}, "A1")
    with pytest.raises(RuntimeError, match=r"2/3 \(rescued twice\)"):
        ops_engine._ph_refuse_contradicting_rescues(
            rows + [{"component": 4, "site": 2, "label": 3}], {}, "A1")
    # the phase asks it before it writes: the plan that is refused is added to a rescued cell
    asked = []

    def refuse(new_rows, failed, well):
        """The rescue of the well with one more reason."""
        asked.append(len(new_rows))
        return check(new_rows, {**failed, **({new_rows[0]["component"]: "not_measured"} if new_rows else {})}, well)

    check = ops_engine._ph_refuse_contradicting_rescues
    monkeypatch.setattr(ops_engine, "_ph_refuse_contradicting_rescues", refuse)
    with pytest.raises(RuntimeError, match="item 1292"):
        _well(tmp_path / "run", monkeypatch, "same_field_again")
    assert asked and asked[-1]
    assert not (tmp_path / "run" / "ops_cross_field_A1.parquet").exists()
    assert not (tmp_path / "run" / "ops_phenotype_rescued_A1.parquet").exists()
