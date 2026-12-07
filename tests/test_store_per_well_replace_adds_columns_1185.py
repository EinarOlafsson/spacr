"""Item 1185: a per-well replace may add NULLABLE columns to an OPS table.

Production failure: a B1 refill on a plate store whose other wells' merge
parts predated the 1139h owner provenance stopped at the merge phase with
``column(s) owner_status, rescue_source_field, ... are not in the other
parts of merge``. The per-well writer (:func:`spacr.ops_store._write_well`,
which every ``_replace_well_rows`` reaches through ``_write_part``) did not
declare the columns it brought, so the additive schema evolution of item
1170 never applied.

RATCHET: a store of at least three wells written with the OLD schema takes a
per-well replace of one well with the NEW columns, for every OPS table a
per-well phase writes; the register succeeds, every well reads back, the old
wells hold nulls in the new columns, the replaced well holds its values and
the row counts are unchanged. A real type conflict on an existing column is
still refused and leaves the store as it was.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from spacr import ops_engine, store
from spacr.ops_store import _read_rows, _store_project, _write_well, row_count
from spacr.store import StoreError

PLATE = "20200202_6W-LaC024A"
WELLS = ("A1", "A2", "B1")
REFILLED = "B1"
PROVENANCE = list(ops_engine._PH_OWNER_PROVENANCE)


def _merge_rows(well, n=4):
    """Old-schema ``ops_merge`` rows of one well (no 1139h provenance)."""
    return pd.DataFrame({
        "plate": PLATE, "well": well, "site": np.arange(n) % 2,
        "label": np.arange(1, n + 1), "object_id": np.arange(10, 10 + n),
        "distance": np.linspace(0.5, 2.0, n), "match_rule": "nearest"})


def _with_provenance(frame):
    """``frame`` with the 1139h columns in the dtypes the merge phase writes."""
    out = frame.copy()
    n = len(out)
    out["owner_status"] = np.array(["owned", "rescued"] * n, object)[:n]
    out["rescue_source_field"] = pd.array([None, 1] * n, dtype="Int32")[:n]
    out["rescue_source_label"] = pd.array([None, 7] * n, dtype="UInt32")[:n]
    out["rescue_clipped_fraction"] = np.array([np.nan, 0.25] * n,
                                              np.float32)[:n]
    return out


def _objects_rows(well, n=3):
    """Old-schema ``ops_objects`` rows of one well."""
    return pd.DataFrame({"plate": PLATE, "well": well,
                         "object_id": np.arange(1, n + 1),
                         "centroid_y": np.arange(n, dtype=float),
                         "centroid_x": np.arange(n, dtype=float)})


def _cell_cycle_rows(well, n=3):
    """Old-schema ``ops_cell_cycle`` rows of one well."""
    return pd.DataFrame({"plate": PLATE, "well": well,
                         "object_key": np.arange(1, n + 1, dtype=np.int64),
                         "site": np.zeros(n, np.int64),
                         "label": np.arange(1, n + 1),
                         "phase": "G1"})


# table -> (old rows of a well, the replaced well's rows with new columns,
#           the new columns)
CASES = {
    "ops_merge": (_merge_rows, lambda w: _with_provenance(_merge_rows(w)),
                  PROVENANCE),
    "ops_objects": (_objects_rows, lambda w: _objects_rows(w).assign(
        rescue_biased=[True, False, True], rescue_unclipped=False),
        ["rescue_biased", "rescue_unclipped"]),
    "ops_cell_cycle": (_cell_cycle_rows, lambda w: _cell_cycle_rows(w).assign(
        owner_status="owned", rescue_clipped_fraction=np.float32(0.1)),
        ["owner_status", "rescue_clipped_fraction"]),
}


def _old_store(tmp_path, table):
    """A run store whose ``table`` holds every well in the OLD schema."""
    db = str(tmp_path / "measurements.db")
    old, _new, _added = CASES[table]
    for well in WELLS:
        _write_well(db, table, old(well), PLATE, well)
    return db


@pytest.mark.parametrize("table", sorted(CASES))
def test_a_per_well_replace_adds_nullable_columns(tmp_path, table):
    db = _old_store(tmp_path, table)
    old, new, added = CASES[table]
    before = row_count(db, table)
    old_columns = list(_read_rows(db, table).columns)
    replaced = new(REFILLED)
    # The production call path: the phase's _replace_well_rows.
    ops_engine._replace_well_rows(db, table, replaced, PLATE, REFILLED)
    assert row_count(db, table) == before
    stored = _read_rows(db, table)
    assert set(added) <= set(stored.columns)
    # Column order is stable: the old columns keep their order.
    assert [c for c in stored.columns if c in old_columns] == old_columns
    for well in WELLS:
        rows = _read_rows(db, table, PLATE, [well])
        assert len(rows) == len(old(well)), well
        if well == REFILLED:
            for name in added:
                want = pd.Series(replaced[name]).reset_index(drop=True)
                got = rows[name].reset_index(drop=True)
                assert want.isna().tolist() == got.isna().tolist(), name
                values = [(a, b) for a, b in zip(want, got) if not pd.isna(a)]
                for a, b in values:
                    if isinstance(a, (float, np.floating)):
                        assert float(b) == pytest.approx(float(a)), name
                    else:
                        assert a == b, name
        else:
            assert rows[added].isna().all().all(), well
    # The catalog holds one schema: the old wells' parts were given them.
    with store.open(_store_project(db)) as opened:
        assert set(added) <= set(opened.columns(table[4:])["name"])


def test_the_new_columns_keep_their_dtypes_in_the_old_wells(tmp_path):
    db = _old_store(tmp_path, "ops_merge")
    ops_engine._replace_well_rows(db, "ops_merge",
                                  _with_provenance(_merge_rows(REFILLED)),
                                  PLATE, REFILLED)
    with store.open(_store_project(db)) as opened:
        columns = opened.columns("merge")
    types = dict(zip(columns["name"], columns["stored_type"].astype(str)))
    assert types["owner_status"] == "string"
    assert types["rescue_source_field"] == "int32"
    assert types["rescue_source_label"] == "uint32"
    assert types["rescue_clipped_fraction"] == "float"
    # A second refill of an OLD well, now without the columns, still works
    # and reads the replaced well's values back unchanged.
    ops_engine._replace_well_rows(db, "ops_merge", _merge_rows("A1"),
                                  PLATE, "A1")
    again = _read_rows(db, "ops_merge", PLATE, [REFILLED])
    assert again["owner_status"].tolist() == ["owned", "rescued"] * 2


def test_a_dtype_conflict_on_an_existing_column_is_still_refused(tmp_path):
    db = _old_store(tmp_path, "ops_merge")
    before = _read_rows(db, "ops_merge")
    bad = _with_provenance(_merge_rows(REFILLED))
    bad["distance"] = ["far", "near", "far", "near"]
    with pytest.raises(StoreError):
        ops_engine._replace_well_rows(db, "ops_merge", bad, PLATE, REFILLED)
    after = _read_rows(db, "ops_merge")
    pd.testing.assert_frame_equal(before, after)
    assert not set(PROVENANCE) & set(after.columns)


def test_the_merge_phase_frame_replaces_a_well_of_an_old_store(tmp_path):
    """End to end on the merge phase's own last steps (item 1139h join).

    ``_ph_merge`` joins the ownership provenance from the run's cross-field
    table (:func:`spacr.ops_engine._ph_with_owner_provenance`) and hands the
    frame to ``_replace_well_rows``; this is that frame, on a store whose
    other wells predate the provenance.
    """
    db = _old_store(tmp_path, "ops_merge")
    destination = str(tmp_path)
    settings = ops_engine.ops_defaults({})
    if not ops_engine._ph_uses_cross_field_table(settings):
        pytest.skip("the default settings do not read the ownership table")
    pd.DataFrame({
        "plate": PLATE, "well": REFILLED, "site": [0, 1, 0, 1],
        "label": [1, 2, 3, 4], "owner_status": ["owned", "rescued",
                                                "owned", "owned"],
        "rescue_source_field": [np.nan, 0.0, np.nan, np.nan],
        "rescue_source_label": [np.nan, 9.0, np.nan, np.nan],
        "rescue_clipped_fraction": [np.nan, 0.3, np.nan, np.nan],
    }).to_parquet(ops_engine._ph_cross_field_path(destination, REFILLED))
    frame = ops_engine._ph_with_owner_provenance(
        _merge_rows(REFILLED), destination, [REFILLED], settings)
    assert set(PROVENANCE) <= set(frame.columns)
    ops_engine._replace_well_rows(db, "ops_merge", frame, PLATE, REFILLED)
    stored = _read_rows(db, "ops_merge")
    assert len(stored) == 4 * len(WELLS)
    refilled = stored[stored["well"] == REFILLED].sort_values("label")
    assert refilled["owner_status"].tolist() == ["owned", "rescued",
                                                 "owned", "owned"]
    assert int(refilled["rescue_source_label"].dropna().iloc[0]) == 9
    others = stored[stored["well"] != REFILLED]
    assert others[PROVENANCE].isna().all().all()
