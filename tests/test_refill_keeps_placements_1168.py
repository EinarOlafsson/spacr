"""A field refill keeps the untouched fields fixed (items 1168, 1168b, 1168c).

On a synthetic well (:mod:`tests.refill_well_1168`) owned with some fields
missing, then merged (``refined_*`` left in ``ops_phenotype``, as on plate A
well B1), the missing fields are refilled. Every field the refill did not run
keeps its ``well_y``/``well_x`` byte for byte, every row outside the refilled
fields and their seam neighbours is byte-identical, the refilled fields are
placed on their seed (item 1172) so the refilled well equals a fresh run of
the whole well, and reown-fields and a manual ``ops_retry_missing`` re-own
follow the same rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("scipy")

from spacr import ops_engine                                    # noqa: E402
from tests import refill_well_1168 as W                         # noqa: E402


def _check(w, before, report, after):
    """The promises of item 1168."""
    old, new = W.keyed(before), W.keyed(after)
    kept = old.index.intersection(new.index)
    untouched = [k for k in old.index if k[0] not in w["dropped"]]
    assert set(untouched) <= set(new.index)
    for column in ("well_y", "well_x"):
        assert old.loc[untouched, column].to_numpy().tobytes() == \
            new.loc[untouched, column].to_numpy().tobytes(), column
    allowed = w["dropped"] | W.neighbours(w)
    assert set(report["refill"]["seam_neighbours"]) <= W.neighbours(w)
    far = [k for k in kept if k[0] not in allowed]
    assert far, "the well must have fields away from the refill"
    pd.testing.assert_frame_equal(old.loc[far], new.loc[far], check_exact=True)
    changed = {k[0] for k in kept if not old.loc[[k]].equals(new.loc[[k]])}
    assert changed <= allowed
    assert set(new.index.get_level_values(0)) >= w["dropped"]
    placed = pd.read_parquet(ops_engine._ph_owner_placements_path(
        str(w["root"]), "A1")).set_index("site")
    assert set(placed["source"]) == {"seed"}
    assert set(placed["rule"]) == {ops_engine._PH_OWNER_TRANSFORM_RULE}
    for site in w["dropped"]:
        np.testing.assert_array_equal(
            placed.loc[site, ["offset_y", "offset_x"]].to_numpy(float), w["grid"][site])
    return placed


def _fresh(tmp_path, **spec):
    """The same well run fresh with every field present."""
    w = W.well(tmp_path / "fresh", **{**spec, "dropped": ()})
    W.placements(w, merged=False)
    W.cells(w, set(w["grid"]))
    W.own(w)
    return W.table(w)


@pytest.mark.parametrize("keep_record", [True, False],
                         ids=["recorded_placements", "table_before_1168"])
def test_untouched_fields_stay_fixed_after_the_merge_refined_them(tmp_path, keep_record):
    """Plate A well B1: first pass on the seed, the merge re-solved, then a refill."""
    spec = dict(rows=4, cols=5, dropped={7, 13}, seed=1)
    w = W.well(tmp_path / "w", **spec)
    before = W.first_run(w)
    if not keep_record:
        W.drop_record(w)
    report, after = W.refill(w)
    _check(w, before, report, after)
    assert report["refill"]["frozen_source_counts"] == {"seed": 18}
    assert all(v["residual_px"] == 0.0
               for v in report["refill"]["frozen_sources"].values())
    W.same_ownership(after, _fresh(tmp_path, **spec))


@pytest.mark.parametrize("rows,dropped", [(1, {2}), (2, {2, 7})],
                         ids=["one_field_bridge", "column_bridge"])
def test_a_refilled_field_that_bridges_two_groups(tmp_path, rows, dropped):
    """The dropped middle column split the well in two; the refill joins them."""
    spec = dict(rows=rows, cols=5, dropped=dropped, seed=5)
    w = W.well(tmp_path / "w", **spec)
    before = W.first_run(w)
    left = {s for s in w["grid"] if s % 5 < 2}
    right = {s for s in w["grid"] if s % 5 > 2}
    shared = before.groupby("component")["site"].agg(set)
    assert not any(c & left and c & right for c in shared)
    report, after = W.refill(w)
    _check(w, before, report, after)
    joined = after.groupby("component")["site"].agg(set)
    assert any(c & set(dropped) and c & left for c in joined)
    assert any(c & set(dropped) and c & right for c in joined)
    for site in dropped:
        info = report["refill"]["placed"][str(site)]
        assert {s % 5 for s in info["anchors"]} == {1, 3}
        assert info["source"] == "seed" and info["seam_shift_px"] < 8.0
    W.same_ownership(after, _fresh(tmp_path, **spec))


# --------------------------------------------------------------------------
# 1168b: reown-fields reads the placement the stored rows were made with.
# --------------------------------------------------------------------------

def _seed_history(tmp_path, *, keep_record):
    w = W.well(tmp_path / "w", rows=3, cols=4, seed=6)
    before = W.first_run(w)
    if not keep_record:
        W.drop_record(w)
    return w, before


@pytest.mark.parametrize("keep_record", [True, False],
                         ids=["recorded_placements", "table_before_1168"])
def test_reown_uses_the_seed_a_seed_history_table_was_made_with(tmp_path, monkeypatch,
                                                                keep_record):
    w, before = _seed_history(tmp_path, keep_record=keep_record)
    seen = {}
    real = ops_engine._ph_stored_transforms

    def spy(*args, **kwargs):
        seen["out"] = real(*args, **kwargs)
        return seen["out"]

    monkeypatch.setattr(ops_engine, "_ph_stored_transforms", spy)
    result = ops_engine.reown_cross_field(str(w["root"]), wells=["A1"], db=w["db"],
                                          settings=w["settings"], dry_run=True)
    transforms, sources = seen["out"]
    assert set(sources.values()) == {"seed"}
    held = pd.read_parquet(ops_engine._ph_cells_path(str(w["root"]), "A1"))
    for site, group in held.groupby("site"):
        np.testing.assert_array_equal(transforms[site][2], w["grid"][site])
        moved = ops_engine._ph_to_well(
            group[["centroid_row", "centroid_col"]].to_numpy(float), transforms[site])
        stored = before.set_index(["site", "label"]).loc[
            [(site, int(v)) for v in group["label"]], ["well_y", "well_x"]]
        assert moved.tobytes() == stored.to_numpy(float).tobytes()
    assert result["owners_changed"] == 0


def test_reown_refuses_a_table_whose_placement_is_unknown(tmp_path):
    w, _before = _seed_history(tmp_path, keep_record=False)
    path = ops_engine._ph_cross_field_path(str(w["root"]), "A1")
    stored = pd.read_parquet(path)
    stored.loc[stored["site"] == 5, "well_y"] += 0.5
    stored.to_parquet(path)
    with pytest.raises(ValueError, match=r"well A1.*\[5\].*ph_rebuild"):
        ops_engine.reown_cross_field(str(w["root"]), wells=["A1"], db=w["db"],
                                     settings=w["settings"], dry_run=True)


# --------------------------------------------------------------------------
# 1168c: a manual ops_retry_missing re-own is the same refill; ph_rebuild is
# the deliberate whole-well re-own.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("named", [False, True], ids=["found", "ops_ph_sites"])
def test_a_manual_retry_of_one_field_keeps_the_others_byte_identical(tmp_path, named):
    w = W.well(tmp_path / "w", rows=4, cols=5, dropped={12}, seed=7)
    before = W.first_run(w)
    W.cells(w, set(w["grid"]))
    report = W.own(w, ops_retry_missing=True, **({"ops_ph_sites": "12"} if named else {}))
    assert report["refill"]["recovered"] == [12]
    _check(w, before, report, W.table(w))


def test_a_retry_with_nothing_new_leaves_the_table_as_it_is(tmp_path):
    w = W.well(tmp_path / "w", rows=3, cols=4, seed=8)
    before = W.first_run(w)
    report = W.own(w, ops_retry_missing=True)
    assert report["refill"]["recovered"] == []
    pd.testing.assert_frame_equal(W.keyed(before), W.keyed(W.table(w)), check_exact=True)


def test_ph_rebuild_re_owns_the_whole_well_even_with_retry_on(tmp_path):
    spec = dict(rows=3, cols=4, dropped={5}, seed=9)
    w = W.well(tmp_path / "w", **spec)
    W.first_run(w)
    W.restamp(w, [0, 1])            # a mixed table: a refill would refuse it
    W.cells(w, set(w["grid"]))
    token = ops_engine._FULL_REOWN.set(True)
    try:
        report = W.own(w, ops_retry_missing=True)
    finally:
        ops_engine._FULL_REOWN.reset(token)
    assert "refill" not in report
    W.same_ownership(W.table(w), _fresh(tmp_path, **spec))


@pytest.mark.parametrize("ask", [{"phases": ["ph_rebuild"]},
                                 {"settings": {"ops_phases": "ph_rebuild"}}],
                         ids=["phases", "ops_phases"])
def test_run_ops_marks_a_ph_rebuild_as_a_full_re_own(monkeypatch, ask):
    seen = []

    def stop(settings, phases):
        seen.append(ops_engine._FULL_REOWN.get())
        raise RuntimeError("stop")

    monkeypatch.setattr(ops_engine, "_run_phases", stop)
    with pytest.raises(RuntimeError, match="stop"):
        ops_engine.run_ops(dict(ask.get("settings", {})), phases=ask.get("phases"))
    assert seen == [True] and ops_engine._FULL_REOWN.get() is False
    seen.clear()
    with pytest.raises(RuntimeError, match="stop"):
        ops_engine.run_ops({}, phases=["ph_ownership"])
    assert seen == [False]


# --------------------------------------------------------------------------
# One tolerance rule for refill and reown: frozen within
# _PH_PLACEMENT_TOLERANCE_PX with source and residual recorded, else refused.
# --------------------------------------------------------------------------

def _nudged(tmp_path, by):
    """A table from before 1168 with field 3's stored positions moved ``by`` px."""
    w = W.well(tmp_path / "w", rows=3, cols=5, dropped={7}, seed=10)
    W.first_run(w)
    W.drop_record(w)
    path = ops_engine._ph_cross_field_path(str(w["root"]), "A1")
    stored = pd.read_parquet(path)
    stored.loc[stored["site"] == 3, "well_y"] += by
    stored.to_parquet(path)
    return w, stored


def test_a_field_within_the_tolerance_is_frozen_with_its_source_and_residual(tmp_path):
    by = 0.5 * ops_engine._PH_PLACEMENT_TOLERANCE_PX
    w, before = _nudged(tmp_path, by)
    report, after = W.refill(w)
    frozen = report["refill"]["frozen_sources"]
    assert frozen["3"]["source"] == "seed"
    assert frozen["3"]["residual_px"] == pytest.approx(by, rel=1e-3)
    assert frozen["0"] == {"source": "seed", "residual_px": 0.0}
    old, new = W.keyed(before), W.keyed(after)
    keys = [k for k in old.index if k[0] != 7]
    assert old.loc[keys, "well_y"].to_numpy().tobytes() == \
        new.loc[keys, "well_y"].to_numpy().tobytes()


def test_a_field_beyond_the_tolerance_is_refused_by_refill_and_reown_alike(tmp_path):
    w, before = _nudged(tmp_path, 100 * ops_engine._PH_PLACEMENT_TOLERANCE_PX)
    path = ops_engine._ph_cross_field_path(str(w["root"]), "A1")
    with pytest.raises(ValueError) as by_reown:
        ops_engine.reown_cross_field(str(w["root"]), wells=["A1"], db=w["db"],
                                     settings=w["settings"], dry_run=True)
    with pytest.raises(ValueError) as by_refill:
        W.refill(w)
    assert str(by_refill.value) == str(by_reown.value)
    assert "well A1" in str(by_refill.value) and "[3]" in str(by_refill.value)
    assert "ph_rebuild" in str(by_refill.value)
    pd.testing.assert_frame_equal(pd.read_parquet(path), before)
