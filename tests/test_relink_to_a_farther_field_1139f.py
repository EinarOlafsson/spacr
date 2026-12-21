"""Item 1139f: a relink that does not reach the nearest field is not a relink.

Funk plate A, well A2 (2026-12-21): a seam copy in field 1144 was linked to
its copy there, the owners were named again, and the joined cell had its
centre in field 1143. It was marked ``'relinked'`` although its owner, 1144,
was not its nearest field; the rescue skips relinked cells, so the 1139f
guard stopped the well. Such a cell now keeps ``'nearest_missed'`` and its
reason, and goes to the rescue like any other missed cell.
"""
from __future__ import annotations

import pandas as pd
import pytest

from spacr import ops_engine


def _table(owner, nearest, status, reason):
    """Two copies of one cell (fields 1143 and 1144) and one cell elsewhere."""
    return pd.DataFrame({
        "site": [1144, 1143, 1150], "label": [149, 7, 3],
        "component": [0, 0, 1],
        "owner_field": [owner, owner, 1150], "nearest_field": [nearest, nearest, 1150],
        "is_owner": [owner == 1144, owner == 1143, True],
        "owner_status": [status, status, "owned"],
        "nearest_missed_reason": pd.Series([reason, reason, None], dtype=object),
        "rescue_failed": pd.Series([None, None, None], dtype=object)})


def _before():
    """The table before the relink: the copies are two components."""
    cells = _table(1144, 1143, "nearest_missed", "no_copy")
    cells["component"] = [0, 2, 1]
    return cells


LINK = [(1143, 7, 1144, 149)]


def test_a_link_whose_owner_is_not_the_nearest_field_keeps_nearest_missed():
    cells, relinked = ops_engine._ph_apply_relinks(
        _before(), LINK, lambda extra: _table(1144, 1143, "nearest_missed", "cut"))
    assert relinked == 0
    assert cells["owner_status"].tolist()[:2] == ["nearest_missed"] * 2
    assert cells["nearest_missed_reason"].tolist()[:2] == ["cut"] * 2
    assert cells["owner_status"].iloc[2] == "owned"


def test_a_link_that_reaches_the_nearest_field_is_still_relinked():
    cells, relinked = ops_engine._ph_apply_relinks(
        _before(), [(1143, 7, 1144, 149)],
        lambda extra: _table(1144, 1144, "owned", None))
    assert relinked == 1
    assert cells["owner_status"].tolist() == ["relinked", "relinked", "owned"]
    assert cells["nearest_missed_reason"].tolist()[:2] == ["no_copy"] * 2


@pytest.mark.parametrize("placed", [True, False])
def test_the_guard_passes_once_the_rescue_has_the_cell(monkeypatch, placed):
    """The cell reaches the rescue, which places it or records why not."""
    seen = []

    def rescue(cells, *args, dry_run=False, relink=False, **kwargs):
        cells = cells.copy()
        if relink:
            return cells, {"nearest_missed_before": 1, "relink_edges": LINK}
        missed = cells["owner_status"].eq("nearest_missed")
        seen.append(int(missed.sum()))
        if placed:
            cells.loc[missed, ["owner_field", "owner_status"]] = [1143, "rescued"]
        else:
            cells.loc[missed, "rescue_failed"] = "overlaps_cell"
        return cells, {"still_missed_reasons": {}}

    monkeypatch.setattr(ops_engine, "_ph_rescue_nearest", rescue)
    cells = ops_engine._ph_rescue_and_check(
        _before(), "dest", "P1", "A2", {}, {}, 24,
        reassign=lambda extra: _table(1144, 1143, "nearest_missed", "cut"),
        labels=object())
    assert seen == [2]
    assert cells.attrs["nearest_missed_rescue"]["relinked"] == 0
    assert len(ops_engine._ph_owned_farther(cells)) == 0
