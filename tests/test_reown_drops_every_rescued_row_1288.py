"""Item 1288: naming the owners again starts from the segmented copies only.

A run before item 1277 could rescue a cell twice. The row of the first rescue
is not the owner, so ``spacr store reown-fields`` kept it, made it a cell of
its own and gave the new rescue the same label (Funk plate A B1, fields 338
and 569).
"""
from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

import tests.test_seam_rescue_1139b as seam
from spacr import ops_engine
from tests.test_seam_rescue_1139b import NORMAL, SEAM

WELL = "A1"
KEYS = ["site", "label", "owner_field", "owner_label", "owner_status", "is_owner"]


def _paths(root):
    """The ownership table and the mask pass of the well."""
    return (ops_engine._ph_cross_field_path(str(root), WELL),
            ops_engine._ph_maskpass_path(str(root), WELL))


@pytest.fixture
def twice(tmp_path, monkeypatch):
    """A stored well whose seam cell was rescued twice: field 1 label 4 is the
    leftover of the first rescue, label 5 the owner. ``(root, clean table)``."""
    _db, report = seam._run(tmp_path, NORMAL + [SEAM], raw=False, monkeypatch=monkeypatch)
    assert report["rescued"] == 1
    table_path, mask_path = _paths(tmp_path)
    clean = pd.read_parquet(table_path)
    for path, owner in ((table_path, True), (mask_path, False)):
        table = pd.read_parquet(path)
        new = (table["site"] == 1) & (table["label"] == 4)
        assert new.sum() == 1
        left = table[new].copy()
        table.loc[new, "label"] = 5
        if owner:
            mine = table["component"].eq(left["component"].iloc[0])
            table.loc[mine, "owner_label"] = 5
            left["owner_label"], left["is_owner"], left["area"] = 5, False, 40.0
        pd.concat([table, left], ignore_index=True).astype(
            table.dtypes.to_dict()).to_parquet(path, index=False)
    return tmp_path, clean


def _reown(root, dry):
    """The command on the stored well."""
    return ops_engine.reown_cross_field(
        str(root), dry_run=dry, settings=seam._settings(ops_ph_measure_workers=1))


def test_the_leftover_of_a_first_rescue_does_not_come_back(twice, monkeypatch):
    root, clean = twice
    made = []
    table = ops_engine._ph_cross_field_table

    def keep(*args, **kwargs):
        """The real table, kept for the test."""
        made.append(table(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(ops_engine, "_ph_cross_field_table", keep)
    before = [open(p, "rb").read() for p in _paths(root)]
    report = _reown(root, dry=True)["wells"][0]
    assert [open(p, "rb").read() for p in _paths(root)] == before
    assert report["physical_cells"] == clean["component"].nunique()
    got = made[-1][KEYS].sort_values(["site", "label"]).reset_index(drop=True)
    want = clean[KEYS].sort_values(["site", "label"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(got, want, check_dtype=False)


def test_the_segmented_copies_of_a_rescued_cell_stay(tmp_path, monkeypatch):
    """They name the rescue too, so that column alone must not remove them."""
    seam._run(tmp_path, NORMAL + [SEAM], raw=False, monkeypatch=monkeypatch)
    table_path, mask_path = _paths(tmp_path)
    stored = pd.read_parquet(table_path)
    named = stored[stored["rescue_source_field"].notna()]
    assert named[["site", "label"]].astype(int).values.tolist() == [[0, 4], [1, 4]]
    for path in (mask_path, str(tmp_path / "no_mask_pass.parquet")):
        kept = ops_engine._ph_without_rescues(stored, path)
        gone = stored.merge(kept[["site", "label"]], how="left", indicator=True)
        assert gone.loc[gone["_merge"].eq("left_only"), ["site", "label"]].astype(
            int).values.tolist() == [[1, 4]]


@pytest.mark.parametrize("dry", [True, False], ids=["dry run", "real run"])
def test_a_leftover_the_mask_pass_does_not_mark_is_refused(twice, dry):
    root, _clean = twice
    table_path, mask_path = _paths(root)
    passed = pd.read_parquet(mask_path)
    passed.loc[passed["label"].eq(4) & passed["site"].eq(1),
               ["rescue_source_field", "rescue_source_label"]] = float("nan")
    passed.to_parquet(mask_path, index=False)
    before = [open(p, "rb").read() for p in (table_path, mask_path)]
    with pytest.raises(RuntimeError, match=r"in no mask of their field.*1/4"):
        _reown(root, dry)
    assert [open(p, "rb").read() for p in (table_path, mask_path)] == before


@pytest.mark.parametrize("dry", [True, False], ids=["dry run", "real run"])
def test_an_object_that_occurs_twice_is_refused_by_name(tmp_path, monkeypatch, dry):
    seam._run(tmp_path, NORMAL, raw=False, monkeypatch=monkeypatch)
    table_path, _mask = _paths(tmp_path)
    table = pd.read_parquet(table_path)
    row = table[(table["site"] == 0) & (table["label"] == 2)]
    pd.concat([table, row], ignore_index=True).to_parquet(table_path, index=False)
    before = open(table_path, "rb").read()
    with pytest.raises(RuntimeError, match=r"more than once.*0/2"):
        _reown(tmp_path, dry)
    assert open(table_path, "rb").read() == before
