"""Item 1139f: a piece of a merged cell is owned by the field nearest it.

In Home's 1139 B/C dry run on plate A A1 two ``'split_in_source'`` pieces,
229/1109 and 229/1123, had ``nearest_field`` 228 but owner 229 (on WS f243
A1: all ten pieces). A split piece is a cell like any other: when its
nearest field holds a whole copy, that copy owns it; when not, it is
rescued into that field from its owner copy's mask, as the stage B rescues
(``'rescued'``, with ``rescue_source_field``/``rescue_source_label``). THE
GUARD: no owner row may be in a field other than its nearest unless
``rescue_failed`` says why.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from tests.reown_1139e_cases import owner_table
from tests.test_seam_relink_1139c import NORMAL, _obj, _run


def _owners_nearest(table):
    """The owner rows not in their nearest field and without a reason."""
    return ops_engine._ph_owned_farther(table)


def test_pieces_nearer_the_merged_field_are_rescued_there(tmp_path):
    table, result = owner_table("merged_linked", tmp_path / "run")
    well = result["wells"][0]
    fixed = {e["component"]: e for e in well["split_pieces_fixed"]}
    assert len(fixed) == 2
    assert {e["outcome"] for e in fixed.values()} == {"rescued"}
    assert {tuple(e["old_owner"]) for e in fixed.values()} == {(0, 3), (0, 4)}
    assert all(e["new_owner"][0] == 1 for e in fixed.values())
    pieces = table[table["component"].isin(list(fixed))]
    assert set(pieces["owner_status"]) == {"rescued"}
    owners = pieces[pieces["is_owner"]]
    assert sorted(owners["site"].astype(int)) == [1, 1]
    assert owners["rescue_source_field"].astype(int).tolist() == [0, 0]
    assert sorted(owners["rescue_source_label"].astype(int)) == [3, 4]
    blob = table[(table["site"] == 1) & (table["label"] == 3)]
    assert blob["owner_status"].tolist() == ["merged"]
    assert not blob["is_owner"].any()
    assert _owners_nearest(table).empty


def test_a_piece_the_kept_merged_cell_covers_says_why_it_stays(tmp_path):
    table, result = owner_table("merged_unlinked", tmp_path / "run")
    fixed = result["wells"][0]["split_pieces_fixed"]
    assert {e["outcome"] for e in fixed} == {"overlaps_cell"}
    pieces = table[table["component"].isin([e["component"] for e in fixed])]
    assert set(pieces["owner_status"]) == {"split_in_source"}
    assert set(pieces["rescue_failed"]) == {"overlaps_cell"}
    assert _owners_nearest(table).empty


def test_pieces_nearer_their_own_field_keep_their_owner(tmp_path):
    first = _obj((0,), [(100.0, 125.0, 10)], [(100.0, 125.0, 4)])
    second = _obj((0,), [(100.0, 149.0, 10)], [(100.0, 149.0, 4)])
    merged = _obj((1,), [(100.0, 125.0, 10), (100.0, 149.0, 10),
                         (100.0, 137.0, 6)], [(100.0, 127.0, 4)])
    root = tmp_path / "run"
    root.mkdir()
    _run(root, NORMAL + [first, second, merged])
    tables = []
    keep = ops_engine._ph_cross_field_table

    def capture(*args, **kwargs):
        """Keep the dry run's table."""
        tables.append(keep(*args, **kwargs))
        return tables[-1]

    ops_engine._ph_cross_field_table = capture
    try:
        result = ops_engine.reown_cross_field(str(root), dry_run=True)
    finally:
        ops_engine._ph_cross_field_table = keep
    well = result["wells"][0]
    assert not well.get("split_pieces_fixed") and well["rescued"] == 0
    table = tables[-1]
    pieces = table[(table["site"] == 0) & table["label"].isin([3, 4])]
    assert pieces["owner_field"].tolist() == [0, 0]
    assert pieces["nearest_field"].tolist() == [0, 0]
    assert _owners_nearest(table).empty


def test_a_whole_copy_in_the_nearest_field_owns_the_piece():
    cells = pd.DataFrame({
        "component": [5, 5], "site": [0, 1], "label": [7, 9],
        "owner_field": [0.0, 0.0], "owner_label": [7.0, 7.0],
        "is_owner": [True, False], "nearest_field": [1, 1],
        "owner_status": ["split_in_source"] * 2, "whole": [True, True],
        "area": [100.0, 90.0], "owned_area_share": [1.0, 0.9]})
    cells, pieces, fixed = ops_engine._ph_split_pieces(cells)
    assert pieces.empty
    assert fixed == [{"component": 5, "old_owner": (0, 7), "nearest_field": 1,
                      "outcome": "nearest_copy"}]
    assert cells["owner_field"].tolist() == [1, 1]
    assert cells["is_owner"].tolist() == [False, True]
    assert cells["owned_area_share"].tolist() == pytest.approx([100 / 90, 1.0])


def test_a_piece_with_only_a_cut_copy_in_the_nearest_field_is_rescued():
    cells = pd.DataFrame({
        "component": [5, 5], "site": [0, 1], "label": [7, 9],
        "owner_field": [0.0, 0.0], "owner_label": [7.0, 7.0],
        "is_owner": [True, False], "nearest_field": [1, 1],
        "owner_status": ["split_in_source"] * 2, "whole": [True, False]})
    cells, pieces, fixed = ops_engine._ph_split_pieces(cells)
    assert fixed[0]["outcome"] == "rescue"
    assert pieces[["site", "label"]].values.tolist() == [[0, 7]]


def test_the_guard_names_an_owner_in_a_farther_field_without_a_reason():
    cells = pd.DataFrame({
        "site": [0, 0, 1], "label": [1, 2, 3], "is_owner": [True] * 3,
        "owner_field": [0.0, 0.0, 1.0], "nearest_field": [0, 1, 0],
        "rescue_failed": [None, None, "overlaps_cell"],
        "owner_status": ["owned", "split_in_source", "nearest_missed"]})
    farther = ops_engine._ph_owned_farther(cells)
    assert farther[["site", "label"]].values.tolist() == [[0, 2]]
    with pytest.raises(RuntimeError, match="1139f guard"):
        original = ops_engine._ph_rescue_nearest
        try:
            ops_engine._ph_rescue_nearest = lambda c, *a, **k: (c, {
                "still_missed_reasons": {}})
            ops_engine._ph_rescue_and_check(cells, "", "P1", "A1", {}, {},
                                            24.0, labels=object())
        finally:
            ops_engine._ph_rescue_nearest = original
