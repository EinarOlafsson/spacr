"""Item 1290: a repeated rescue leaves no table of a field it moves no cell into any more.

PERISCOPE CP186C W3 was repaired: 188 cells are rescued instead of 2,096, into
seven fields instead of fourteen. The tables of the other seven fields stayed
behind, and the recompute of the corrected features refused the well.
"""
from __future__ import annotations

import os

import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
pytest.importorskip("scipy")
pytest.importorskip("tifffile")

from spacr import ops_engine
from tests.test_recompute_families_1255 import _run
from tests.test_rescue_definitions_recompute_1670 import _project
from tests.test_rescue_needs_an_image_1286 import _own, well  # noqa: F401  (fixture)

SPACR_TEST_LAYOUT = "v1"  # the shared OPS fixtures read the v1 folders


def _folder(root):
    """The per-field rescue tables of well A1."""
    return os.path.join(ops_engine._well_dir(str(root), "A1"), "phenotype_rescue")


def _names(root):
    """The names of the per-field rescue tables of well A1."""
    return sorted(n for n in os.listdir(_folder(root)) if n.endswith(".parquet"))


def _leftover(root, change):
    """Add the table of field 7, made from that of field 1 by ``change``."""
    table = pd.read_parquet(os.path.join(_folder(root), "site-1.parquet"))
    change(table)
    path = os.path.join(_folder(root), "site-7.parquet")
    table.to_parquet(path)
    return path


def test_a_repeated_rescue_removes_the_tables_of_fields_without_a_rescue(well, monkeypatch):  # noqa: F811
    _leftover(well, lambda t: t.__setitem__("site", 7))
    _own(well, monkeypatch, 40)
    assert _names(well) == ["site-1.parquet"], "the rescue into field 1 stays"
    _own(well, monkeypatch, 80)
    assert _names(well) == []


def test_a_well_without_a_missed_cell_keeps_nothing_of_the_earlier_rescue(well):  # noqa: F811
    cells = pd.read_parquet(ops_engine._ph_cross_field_path(str(well), "A1"))
    cells = cells[~cells["owner_status"].eq("rescued") | cells["site"].eq(0)].copy()
    cells["owner_status"] = "owned"
    call = dict(cells=cells, destination=str(well), plate="P1", well="A1", settings={},
                transforms={}, radius=10)
    ops_engine._ph_rescue_nearest(**call, dry_run=True)
    assert _names(well) and os.path.isfile(ops_engine._ph_rescued_path(str(well), "A1"))
    ops_engine._ph_rescue_nearest(**call)
    assert _names(well) == []
    assert not os.path.isfile(ops_engine._ph_rescued_path(str(well), "A1"))


def test_the_recompute_passes_over_a_leftover_table_and_refuses_a_wrong_one(tmp_path, monkeypatch):
    project = _project(tmp_path / "old", monkeypatch, 1)

    def half(table):
        """A table with one known and one unknown cell."""
        table.loc[len(table)] = table.iloc[0]
        table.loc[len(table) - 1, "label"] += 1000

    wrong = _leftover(project, half)
    os.replace(wrong, os.path.join(_folder(project), "site-1.parquet"))
    report = _run(project, ["changed"], removed_columns="null")
    assert report["state"] != "complete"
    good = pd.read_parquet(os.path.join(_folder(project), "site-1.parquet")).iloc[:1]
    good.to_parquet(os.path.join(_folder(project), "site-1.parquet"))
    path = _leftover(project, lambda t: t.__setitem__("site", 7))
    with open(path, "rb") as handle:
        before = handle.read()
    report = _run(project, ["changed"], removed_columns="null")
    assert report["state"] == "complete"
    with open(path, "rb") as handle:
        assert handle.read() == before, "a leftover table is not rewritten"
    now = pd.read_parquet(os.path.join(_folder(project), "site-1.parquet"))
    assert set(now["feature_definitions"]) == {2}
