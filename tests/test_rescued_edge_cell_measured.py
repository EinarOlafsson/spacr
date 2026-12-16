"""A rescued seam cell whose mask reaches its new field's edge is measured.

Home FINAL_A1 (Funk OPS plate A1, site 203, labels 1896 and 1897): two
seam cells rescued into field 203 were owned in ``ops_cross_field`` and
linked in ``ops_merge``, but missing from the store ``cell``,
``nucleus`` and ``cell__keys`` tables. The rescue gives a cell the labels
above the field's own (so above every measured label) and places it only
when its whole moved mask lies inside the field; such a mask may still
reach the field's last pixel row (``cell_edge_distance_px`` 0), and the
mask pass then says ``touches_field_edge``. :func:`_ph_owned_cells` cut it
as an edge cell, so the owner was never measured and a merge row stood
without a measurement row.

RATCHET: the rescued owner that touches its field edge gets its store
row, every other row is the same bytes, and the store invariant (every
linked owner copy is measured) refuses a write that would break it.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine, store
from spacr.ops_store import write_table
from tests.test_seam_rescue_1139b import NORMAL, PLATE, _cell, _run, _settings

ORIGINS = {0: (-10.0, 0.0), 1: (0.0, 120.0)}
EDGE_SEAM = _cell(12.0, 175.0, missing_in={1})


def _store_cells(root):
    """The store ``cell`` table, every column."""
    with store.open(os.path.join(str(root), "measurements")) as opened:
        return opened.query(table="cell")


def _rescued_owner(root):
    """The rescued owner copy of the ownership table."""
    table = pd.read_parquet(ops_engine._ph_cross_field_path(str(root), "A1"))
    return table[(table["owner_status"] == "rescued")
                 & table["is_owner"].astype(bool)]


def _links(root, db):
    """Link every owner copy to a nucleus, as ``inherit_nn`` merge does."""
    table = pd.read_parquet(ops_engine._ph_cross_field_path(str(root), "A1"))
    owners = table[table["is_owner"].astype(bool)].reset_index(drop=True)
    write_table(db, "ops_merge", pd.DataFrame({
        "plate": PLATE, "well": "A1", "site": owners["site"].astype(int),
        "label": owners["label"].astype(int),
        "object_id": 1200000 + np.arange(len(owners)),
        "distance": 0.5, "refined": 0}))


@pytest.fixture
def edge_rescue(tmp_path, monkeypatch):
    """A seam cell rescued into field 1 whose mask reaches field 1's top row."""
    db, report = _run(tmp_path, NORMAL + [EDGE_SEAM], raw=True,
                      origins=ORIGINS, monkeypatch=monkeypatch)
    assert report["cells_rescued"] == 1
    return tmp_path, db


def test_the_rescued_owner_touches_its_field_edge_above_every_measured_label(
        edge_rescue):
    root, _db = edge_rescue
    owner = _rescued_owner(root)
    assert len(owner) == 1
    site, label = int(owner["site"].iloc[0]), int(owner["label"].iloc[0])
    assert site == 1
    passed = pd.read_parquet(ops_engine._ph_maskpass_path(str(root), "A1"))
    row = passed[(passed["site"] == site) & (passed["label"] == label)]
    assert bool(row["touches_field_edge"].iloc[0])
    main = pd.read_parquet(ops_engine._ph_cells_path(str(root), "A1"))
    assert label > int(main.loc[main["site"] == site, "label"].max())


def test_a_rescued_owner_at_its_field_edge_is_measured(edge_rescue):
    root, db = edge_rescue
    _links(root, db)
    ops_engine._ph_tables(db, PLATE, ["A1"], _settings(), str(root))
    owner = _rescued_owner(root)
    site, label = int(owner["site"].iloc[0]), int(owner["label"].iloc[0])
    cells = _store_cells(root)
    found = cells[(cells["field"].astype(int) == site)
                  & (cells["object_label"].astype(int) == label)]
    assert len(found) == 1, "the rescued owner has no store row"
    assert found["owner_status"].tolist() == ["rescued"]
    assert pd.notna(found["object_id"].iloc[0])
    means = [c for c in cells.columns if c.startswith("cell_")
             and c.endswith("_mean_intensity")]
    assert means and np.allclose(found[means].to_numpy(float), 2.0)
    table = pd.read_parquet(ops_engine._ph_cross_field_path(str(root), "A1"))
    owners = table[table["is_owner"].astype(bool)]
    assert len(cells) == len(owners)


def test_only_the_rescued_edge_cell_is_added(edge_rescue, monkeypatch):
    """With the old edge rule the store lacks the cell; every other row is equal."""
    root, db = edge_rescue
    ops_engine._ph_tables(db, PLATE, ["A1"], _settings(), str(root))
    fixed = _store_cells(root)
    owner = _rescued_owner(root)
    key = (int(owner["site"].iloc[0]), int(owner["label"].iloc[0]))
    real = ops_engine._ph_owned_cells

    def old_rule(destination, well, cells, settings, counts=None, sites=None):
        """The edge rule before the fix: a rescued copy at the edge is cut."""
        owned = real(destination, well, cells, settings, counts=counts,
                     sites=sites)
        hit = ((cells["site"].astype(int) == key[0])
               & (cells["label"].astype(int) == key[1])).to_numpy()
        return owned & ~hit

    monkeypatch.setattr(ops_engine, "_ph_owned_cells", old_rule)
    ops_engine._ph_tables(db, PLATE, ["A1"], _settings(), str(root))
    before = _store_cells(root)
    assert len(fixed) == len(before) + 1
    mine = ((fixed["field"].astype(int) == key[0])
            & (fixed["object_label"].astype(int) == key[1]))
    others = fixed[~mine].reset_index(drop=True)
    drop = [c for c in ("_part", "_row_group", "_group_row")
            if c in others.columns]
    pd.testing.assert_frame_equal(others.drop(columns=drop),
                                  before.drop(columns=drop),
                                  check_exact=True)


def test_the_store_refuses_a_linked_owner_without_a_measured_row(
        edge_rescue, monkeypatch):
    root, db = edge_rescue
    _links(root, db)
    ops_engine._ph_tables(db, PLATE, ["A1"], _settings(), str(root))
    owner = _rescued_owner(root)
    key = (int(owner["site"].iloc[0]), int(owner["label"].iloc[0]))
    real = ops_engine._ph_owned_cells

    def old_rule(destination, well, cells, settings, counts=None, sites=None):
        """Leave the rescued owner out, as the edge rule did."""
        owned = real(destination, well, cells, settings, counts=counts,
                     sites=sites)
        hit = ((cells["site"].astype(int) == key[0])
               & (cells["label"].astype(int) == key[1])).to_numpy()
        return owned & ~hit

    monkeypatch.setattr(ops_engine, "_ph_owned_cells", old_rule)
    with pytest.raises(ValueError, match="linked in ops_merge but would get no "
                       "measured row"):
        ops_engine._ph_tables(db, PLATE, ["A1"], _settings(), str(root))


def test_linked_unmeasured_counts_owner_links_only():
    owners = pd.DataFrame({"well": "A1", "site": [0, 1, 1, 2],
                           "label": [1, 1, 7, 3], "component": [0, 0, 1, 2],
                           "area": 1.0, "is_owner": [False, True, True, True],
                           "owner_field": 0, "owner_label": 0})
    links = pd.DataFrame({"well": "A1", "site": [0, 1, 1, 2],
                          "label": [1, 1, 7, 3],
                          "object_id": [10.0, 11.0, 12.0, np.nan]})
    sites = np.array([0, 1, 2, 1])
    labels = np.array([1, 1, 3, 7])
    owned = np.array([False, True, True, False])
    missing = ops_engine._ph_linked_unmeasured("A1", links, owners, sites,
                                               labels, owned)
    assert missing[["site", "label"]].values.tolist() == [[1, 7]]
    with pytest.raises(ValueError, match="1 cells own their physical cell"):
        ops_engine._ph_require_linked_measured(PLATE, "A1", missing)
    owned[3] = True
    assert ops_engine._ph_linked_unmeasured(
        "A1", links, owners, sites, labels, owned).empty
    assert ops_engine._ph_linked_unmeasured(
        "A1", links, None, sites, labels, owned).empty
    ops_engine._ph_require_linked_measured(PLATE, "A1", missing.iloc[:0])
    owned[3] = False
    cut = ops_engine._ph_linked_unmeasured("A1", links, owners, sites, labels,
                                           owned, edge_cut={(1, 7)})
    assert cut.empty and cut.attrs["edge_cut"] == 1


def test_an_owner_cut_at_its_field_edge_is_not_counted(edge_rescue):
    root, _db = edge_rescue
    path = ops_engine._ph_maskpass_path(str(root), "A1")
    passed = pd.read_parquet(path)
    rescued = passed["rescue_source_field"].notna()
    assert ops_engine._ph_edge_cut_keys(str(root), "A1") == set()
    first = passed[~rescued].index[0]
    passed.loc[first, "touches_field_edge"] = True
    passed.to_parquet(path)
    assert ops_engine._ph_edge_cut_keys(str(root), "A1") == {
        (int(passed.loc[first, "site"]), int(passed.loc[first, "label"]))}
