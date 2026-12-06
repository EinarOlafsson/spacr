"""Ownership places every field on one deterministic transform, never on history (item 1172).

Before 1172 ``ph_ownership`` took a field's re-solved transform whenever an
EARLIER merge had left ``refined_*`` in ``ops_phenotype``, else its seed, so
the same well owned twice gave two tables (plate A: A3 and B1 all seed, A1
and A2 refined except their refilled fields). Now every pass uses the seed;
the merge's re-solve serves the merge's own matching.
"""
from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("scipy")

from spacr import ops_engine                                    # noqa: E402
from tests import refill_well_1168 as W                         # noqa: E402


def _bytes(path):
    return open(path, "rb").read()


def test_a_fresh_run_and_a_rerun_after_a_merge_are_byte_identical(tmp_path):
    w = W.well(tmp_path / "w", rows=3, cols=4, seed=11)
    W.placements(w, merged=False)
    W.cells(w, set(w["grid"]))
    W.own(w)
    path = ops_engine._ph_cross_field_path(str(w["root"]), "A1")
    record = ops_engine._ph_owner_placements_path(str(w["root"]), "A1")
    fresh, fresh_record = _bytes(path), _bytes(record)
    W.placements(w, merged=True)             # a merge left refined_* behind
    W.own(w)
    assert _bytes(path) == fresh
    assert _bytes(record) == fresh_record
    W.own(w)                                 # and again
    assert _bytes(path) == fresh


def test_a_run_that_starts_with_refined_rows_equals_one_that_does_not(tmp_path):
    clean = W.well(tmp_path / "clean", rows=3, cols=4, seed=12)
    W.placements(clean, merged=False)
    W.cells(clean, set(clean["grid"]))
    W.own(clean)
    stale = W.well(tmp_path / "stale", rows=3, cols=4, seed=12)
    W.placements(stale, merged=True)         # an earlier merge's re-solve
    W.cells(stale, set(stale["grid"]))
    W.own(stale)
    assert _bytes(ops_engine._ph_cross_field_path(str(clean["root"]), "A1")) == \
        _bytes(ops_engine._ph_cross_field_path(str(stale["root"]), "A1"))


def test_the_placements_file_records_the_rule(tmp_path):
    w = W.well(tmp_path / "w", rows=2, cols=3, seed=13)
    W.placements(w, merged=True)
    W.cells(w, set(w["grid"]))
    W.own(w)
    placed = pd.read_parquet(ops_engine._ph_owner_placements_path(str(w["root"]), "A1"))
    assert set(placed["rule"]) == {"seed_1172"} and set(placed["source"]) == {"seed"}
    for row in placed.itertuples():
        assert (row.offset_y, row.offset_x) == tuple(w["grid"][row.site])


@pytest.mark.parametrize("restamped", [[0, 1, 2, 3, 4, 6, 8, 9, 10, 11], [0, 1]],
                         ids=["a1_a2_refined_but_refilled", "partly_refined"])
def test_a_refill_refuses_a_mixed_or_pre_1172_well(tmp_path, restamped):
    """Plate A A1/A2: refined rows from a pre-1172 refill, seed rows for its recovered fields."""
    w = W.well(tmp_path / "w", rows=3, cols=4, dropped={7}, seed=14)
    W.first_run(w)
    before = W.restamp(w, restamped)
    with pytest.raises(ValueError) as caught:
        W.refill(w)
    message = str(caught.value)
    assert "well A1" in message and "item 1172" in message and "ph_rebuild" in message
    assert f"re-solved: {len(restamped)}" in message
    assert f"seed: {11 - len(restamped)}" in message
    pd.testing.assert_frame_equal(
        pd.read_parquet(ops_engine._ph_cross_field_path(str(w["root"]), "A1")), before)
    with pytest.raises(ValueError, match="item 1172"):
        ops_engine.reown_cross_field(str(w["root"]), wells=["A1"], db=w["db"],
                                     settings=w["settings"], dry_run=True)


def test_a_recorded_refined_placement_is_refused_too(tmp_path):
    """A placements record written before 1172 that names a re-solved transform."""
    w = W.well(tmp_path / "w", rows=3, cols=4, dropped={7}, seed=15)
    W.first_run(w)
    W.restamp(w, [0])
    path = ops_engine._ph_owner_placements_path(str(w["root"]), "A1")
    record = {s: (ops_engine._ph_field_record_transform(r), "refined")
              for s, r in ((int(r["site"]), r) for r in ops_engine._well_rows(
                  w["db"], "ops_phenotype", W.PLATE, "A1").to_dict("records"))}
    ops_engine._ph_write_owner_placements(str(w["root"]), "A1",
                                          {s: t for s, (t, _) in record.items()},
                                          {s: v for s, (_, v) in record.items()})
    assert path
    with pytest.raises(ValueError, match="recorded refined"):
        W.refill(w)
