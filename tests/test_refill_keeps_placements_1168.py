"""A field refill re-places only the refilled fields against frozen placements (item 1168).

A synthetic well of overlapping fields with known true offsets is owned with
some fields missing (the ``ph_ownership`` phase), the merge then re-solves
the fields' transforms (``refined_*`` in ``ops_phenotype``, as on plate A
well B1), and the missing fields are refilled. Every field the refill did not
run must keep its ``well_y``/``well_x`` byte for byte, every cell outside the
refilled fields and their seam neighbours must keep its ownership row byte
for byte, and the refilled fields must land where the truth puts them, in
the frame of the fields they are anchored to.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("scipy")

from spacr import ops_engine                                      # noqa: E402
from spacr.ops_merge import field_footprint, overlapping_fields   # noqa: E402
from spacr.ops_store import write_table                           # noqa: E402

PLATE = "P1"
SIDE = 400
STEP = 320
SPACING = 26.0
EDGE = 10


def _well(root, *, rows, cols, dropped, seed=0, jitter=3.0, noise=0.25,
          history="seed"):
    """Write a well; ``history`` says which transforms the first pass used.

    ``'seed'``: the first ``ph_ownership`` ran on the raster seed (no merge
    yet), as every fresh run does; ``'refined'``: on the merge's re-solved
    transforms (a well whose ownership was run again after its merge).
    Returns the truth: ``{"origins", "centres", "settings", "db"}``.
    """
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    grid = {r * cols + c: np.array([r * STEP, c * STEP], float)
            for r in range(rows) for c in range(cols)}
    truth = {s: g + rng.uniform(-jitter, jitter, 2) for s, g in grid.items()}
    refined = {s: o + rng.normal(0, noise, 2) for s, o in truth.items()}
    height = (rows - 1) * STEP + SIDE
    width = (cols - 1) * STEP + SIDE
    ys = np.arange(EDGE + 6, height - EDGE - 6, SPACING)
    xs = np.arange(EDGE + 6, width - EDGE - 6, SPACING)
    centres = np.array([(y, x) for y in ys for x in xs], float)
    centres += rng.uniform(-3, 3, centres.shape)
    db = str(root / "measurements.db")
    settings = ops_engine.ops_defaults({"ops_align_model": "similarity"})
    return {"root": root, "db": db, "grid": grid, "truth": truth,
            "refined": refined, "centres": centres, "dropped": set(dropped),
            "settings": settings, "history": history}


def _placements(well, *, merged):
    """Write ``ops_phenotype``: the seed, and the merge's ``refined_*`` once merged."""
    rows = []
    for site, origin in well["grid"].items():
        row = {"plate": PLATE, "well": "A1", "site": site,
               "centre_y": origin[0] + SIDE / 2, "centre_x": origin[1] + SIDE / 2,
               "is_anchor": 0, "scale": 1.0, "rotation_deg": 0.0,
               "offset_y": float(origin[0]), "offset_x": float(origin[1]),
               "field_height": SIDE, "field_width": SIDE,
               "transform_source": "raster", "refined": 0,
               "refined_scale": np.nan, "refined_rotation_deg": np.nan,
               "refined_offset_y": np.nan, "refined_offset_x": np.nan}
        if merged:
            fit = well["refined"][site]
            row.update({"refined": 1, "refined_scale": 1.0,
                        "refined_rotation_deg": 0.0,
                        "refined_offset_y": float(fit[0]),
                        "refined_offset_x": float(fit[1])})
        rows.append(row)
    write_table(well["db"], "ops_phenotype", pd.DataFrame(rows))


def _cells(well, sites):
    """Write the cell and mask-pass tables of ``sites`` (every field's parts gathered)."""
    table = []
    for site in sorted(sites):
        rng = np.random.default_rng(1000 + site)
        origin = well["truth"][site]
        label = 0
        for y, x in well["centres"]:
            r, c = y - origin[0], x - origin[1]
            if not (0 <= r < SIDE and 0 <= c < SIDE):
                continue
            label += 1
            dy, dx = rng.normal(0, 0.3, 2)
            cut = bool(min(r, c, SIDE - r, SIDE - c) < EDGE)
            table.append({"plate": PLATE, "well": "A1", "site": site,
                          "label": label, "centroid_row": r + dy,
                          "centroid_col": c + dx, "touches_field_edge": cut,
                          "nucleus_touches_field_edge": cut})
    frame = pd.DataFrame(table)
    root = str(well["root"])
    frame.drop(columns=["touches_field_edge", "nucleus_touches_field_edge"]
               ).to_parquet(ops_engine._ph_cells_path(root, "A1"))
    frame[["plate", "well", "site", "label", "touches_field_edge",
           "nucleus_touches_field_edge"]].assign(cell_px=300).to_parquet(
        ops_engine._ph_maskpass_path(root, "A1"))


def _own(well):
    return ops_engine._ph_cross_field_ownership(
        well["db"], PLATE, "A1", well["settings"], str(well["root"]))


def _table(well):
    return pd.read_parquet(ops_engine._ph_cross_field_path(str(well["root"]), "A1"))


def _first_run(well):
    """The run with the dropped fields missing, then its merge."""
    present = set(well["grid"]) - well["dropped"]
    _placements(well, merged=well["history"] == "refined")
    _cells(well, present)
    _own(well)
    _placements(well, merged=True)
    return _table(well)


def _refill(well, *, keep_record=True):
    """The refill: the dropped fields' parts are back and the well phases run again."""
    if not keep_record:
        import os
        os.remove(ops_engine._ph_owner_placements_path(str(well["root"]), "A1"))
    _cells(well, set(well["grid"]))
    token = ops_engine._REFILL_SITES.set({"phenotype": set(well["dropped"]),
                                          "sbs": set()})
    try:
        report = _own(well)
    finally:
        ops_engine._REFILL_SITES.reset(token)
    return report, _table(well)


def _keyed(table):
    return table.set_index(["site", "label"]).sort_index()


def _neighbours(well):
    prints = {s: field_footprint((1.0, np.eye(2), o), (SIDE, SIDE))
              for s, o in well["truth"].items()}
    near = overlapping_fields(prints)
    return {n for s in well["dropped"] for n in near[s]} - well["dropped"]


def _check(well, before, report, after):
    """The three promises of item 1168."""
    old, new = _keyed(before), _keyed(after)
    kept = old.index.intersection(new.index)
    untouched = [k for k in old.index if k[0] not in well["dropped"]]
    assert set(untouched) <= set(new.index)
    for column in ("well_y", "well_x"):
        assert old.loc[untouched, column].to_numpy().tobytes() == \
            new.loc[untouched, column].to_numpy().tobytes(), column
    allowed = well["dropped"] | _neighbours(well)
    assert set(report["refill"]["seam_neighbours"]) <= _neighbours(well)
    far = [k for k in kept if k[0] not in allowed]
    assert far, "the well must have fields away from the refill"
    pd.testing.assert_frame_equal(old.loc[far], new.loc[far], check_exact=True)
    changed = {k[0] for k in kept
               if not old.loc[[k]].equals(new.loc[[k]])}
    assert changed <= allowed
    assert set(new.index.get_level_values(0)) >= well["dropped"]
    placed = pd.read_parquet(ops_engine._ph_owner_placements_path(
        str(well["root"]), "A1")).set_index("site")
    for site in well["dropped"]:
        assert placed.loc[site, "source"] == "refill_anchored"
    return placed


def _seam_gap(table, site=None):
    """Median distance between linked copies: of one field's copies to the
    others', or, with no ``site``, between every two linked copies."""
    rows = table[table["n_copies"] > 1]
    own = rows if site is None else rows[rows["site"] == site]
    other = rows[(rows["site"] != site) & rows["component"].isin(own["component"])]
    joined = own.merge(other, on="component", suffixes=("", "_o"))
    joined = joined[joined["site"] != joined["site_o"]]
    return float(np.median(np.hypot(joined["well_y"] - joined["well_y_o"],
                                    joined["well_x"] - joined["well_x_o"])))


@pytest.mark.parametrize("keep_record", [True, False],
                         ids=["recorded_placements", "table_before_1168"])
def test_untouched_fields_stay_fixed_after_the_merge_refined_them(tmp_path, keep_record):
    """Plate A well B1: first pass on the seed, the merge re-solved, then a refill."""
    well = _well(tmp_path / "w", rows=4, cols=5, dropped={7, 13}, seed=1)
    before = _first_run(well)
    report, after = _refill(well, keep_record=keep_record)
    placed = _check(well, before, report, after)
    sources = report["refill"]["frozen_source_counts"]
    assert sources == ({"recorded": 18} if keep_record else {"seed": 18})
    for site in well["dropped"]:
        # Anchored to frozen neighbours that sit on the seed (truth +- 3 px):
        # near the truth, and seamless with the neighbours.
        offset = placed.loc[site, ["offset_y", "offset_x"]].to_numpy(float)
        assert np.hypot(*(offset - well["truth"][site])) < 4.5
        assert _seam_gap(after, site) <= _seam_gap(before) + 0.5


def test_a_plain_rerun_moves_every_field_so_b1_moved(tmp_path):
    """The cause: a rerun outside the refill freeze takes the merge's re-solved transforms."""
    well = _well(tmp_path / "w", rows=3, cols=4, dropped={5}, seed=2)
    before = _first_run(well)
    _own(well)
    after = _table(well)
    old, new = _keyed(before), _keyed(after)
    common = old.index.intersection(new.index)
    moved = np.hypot(old.loc[common, "well_y"] - new.loc[common, "well_y"],
                     old.loc[common, "well_x"] - new.loc[common, "well_x"])
    assert (moved > 0.05).groupby(level=0).all().all()


def test_a_well_owned_after_its_merge_does_not_move_on_a_rerun(tmp_path):
    """Plate A wells A1/A2: their table was already made on the re-solved transforms."""
    well = _well(tmp_path / "w", rows=3, cols=4, dropped={5}, seed=3,
                 history="refined")
    before = _first_run(well)
    _own(well)
    after = _table(well)
    common = _keyed(before).index
    assert _keyed(before)["well_y"].to_numpy().tobytes() == \
        _keyed(after).loc[common, "well_y"].to_numpy().tobytes()


def test_a_refill_on_a_refined_history_lands_on_the_truth(tmp_path):
    well = _well(tmp_path / "w", rows=4, cols=5, dropped={6, 7}, seed=4,
                 history="refined")
    before = _first_run(well)
    report, after = _refill(well)
    placed = _check(well, before, report, after)
    assert report["refill"]["frozen_source_counts"] == {"recorded": 18}
    for site in well["dropped"]:
        offset = placed.loc[site, ["offset_y", "offset_x"]].to_numpy(float)
        assert np.hypot(*(offset - well["truth"][site])) < 1.0


@pytest.mark.parametrize("rows,dropped", [(1, {2}), (2, {2, 7})],
                         ids=["one_field_bridge", "column_bridge"])
def test_a_refilled_field_that_bridges_two_groups(tmp_path, rows, dropped):
    """The dropped middle column split the well in two; the refill joins them."""
    well = _well(tmp_path / "w", rows=rows, cols=5, dropped=dropped, seed=5,
                 history="refined")
    before = _first_run(well)
    left = {s for s in well["grid"] if s % 5 < 2}
    right = {s for s in well["grid"] if s % 5 > 2}
    shared = before.groupby("component")["site"].agg(set)
    assert not any(c & left and c & right for c in shared)
    report, after = _refill(well)
    placed = _check(well, before, report, after)
    joined = after.groupby("component")["site"].agg(set)
    assert any(c & set(dropped) and c & left for c in joined)
    assert any(c & set(dropped) and c & right for c in joined)
    for site in dropped:
        info = report["refill"]["placed"][str(site)]
        assert {s % 5 for s in info["anchors"]} == {1, 3}
        offset = placed.loc[site, ["offset_y", "offset_x"]].to_numpy(float)
        assert np.hypot(*(offset - well["truth"][site])) < 1.0


# --------------------------------------------------------------------------
# 1168b: reown-fields reads the placement the stored rows were made with.
# --------------------------------------------------------------------------

def _seed_history(tmp_path, *, keep_record):
    well = _well(tmp_path / "w", rows=3, cols=4, dropped=set(), seed=6)
    before = _first_run(well)
    if not keep_record:
        import os
        os.remove(ops_engine._ph_owner_placements_path(str(well["root"]), "A1"))
    return well, before


@pytest.mark.parametrize("keep_record", [True, False],
                         ids=["recorded_placements", "table_before_1168"])
def test_reown_uses_the_seed_a_seed_history_table_was_made_with(tmp_path, monkeypatch,
                                                                keep_record):
    well, before = _seed_history(tmp_path, keep_record=keep_record)
    seen = {}
    real = ops_engine._ph_stored_transforms

    def spy(*args, **kwargs):
        seen["out"] = real(*args, **kwargs)
        return seen["out"]

    monkeypatch.setattr(ops_engine, "_ph_stored_transforms", spy)
    result = ops_engine.reown_cross_field(str(well["root"]), wells=["A1"],
                                          db=well["db"], settings=well["settings"],
                                          dry_run=True)
    transforms, sources = seen["out"]
    assert set(sources.values()) == ({"recorded"} if keep_record else {"seed"})
    cells = pd.read_parquet(ops_engine._ph_cells_path(str(well["root"]), "A1"))
    for site, group in cells.groupby("site"):
        np.testing.assert_array_equal(transforms[site][2], well["grid"][site])
        moved = ops_engine._ph_to_well(
            group[["centroid_row", "centroid_col"]].to_numpy(float), transforms[site])
        stored = before.set_index(["site", "label"]).loc[
            [(site, int(v)) for v in group["label"]], ["well_y", "well_x"]]
        assert moved.tobytes() == stored.to_numpy(float).tobytes()
    assert result["owners_changed"] == 0


def test_reown_refuses_a_table_whose_placement_is_unknown(tmp_path):
    well, before = _seed_history(tmp_path, keep_record=False)
    path = ops_engine._ph_cross_field_path(str(well["root"]), "A1")
    table = pd.read_parquet(path)
    table.loc[table["site"] == 5, "well_y"] += 0.5
    table.to_parquet(path)
    with pytest.raises(ValueError, match=r"well A1.*\[5\].*ph_rebuild"):
        ops_engine.reown_cross_field(str(well["root"]), wells=["A1"], db=well["db"],
                                     settings=well["settings"], dry_run=True)


# --------------------------------------------------------------------------
# 1168c: a manual ops_retry_missing re-own is the same refill; ph_rebuild is
# the deliberate whole-well re-own.
# --------------------------------------------------------------------------

def _own_with(well, **extra):
    settings = ops_engine.ops_defaults({**well["settings"], **extra})
    return ops_engine._ph_cross_field_ownership(
        well["db"], PLATE, "A1", settings, str(well["root"]))


@pytest.mark.parametrize("named", [False, True], ids=["found", "ops_ph_sites"])
def test_a_manual_retry_of_one_field_keeps_the_others_byte_identical(tmp_path, named):
    well = _well(tmp_path / "w", rows=4, cols=5, dropped={12}, seed=7)
    before = _first_run(well)
    _cells(well, set(well["grid"]))
    report = _own_with(well, ops_retry_missing=True,
                       **({"ops_ph_sites": "12"} if named else {}))
    after = _table(well)
    assert report["refill"]["recovered"] == [12]
    _check(well, before, report, after)


def test_a_retry_with_nothing_new_leaves_the_table_as_it_is(tmp_path):
    well = _well(tmp_path / "w", rows=3, cols=4, dropped=set(), seed=8)
    before = _first_run(well)
    report = _own_with(well, ops_retry_missing=True)
    assert report["refill"]["recovered"] == []
    pd.testing.assert_frame_equal(_keyed(before), _keyed(_table(well)), check_exact=True)


def test_ph_rebuild_re_owns_the_whole_well_even_with_retry_on(tmp_path):
    well = _well(tmp_path / "w", rows=3, cols=4, dropped={5}, seed=9)
    before = _first_run(well)
    _cells(well, set(well["grid"]))
    token = ops_engine._FULL_REOWN.set(True)
    try:
        report = _own_with(well, ops_retry_missing=True)
    finally:
        ops_engine._FULL_REOWN.reset(token)
    assert "refill" not in report
    old, new = _keyed(before), _keyed(_table(well))
    common = old.index.intersection(new.index)
    moved = np.hypot(old.loc[common, "well_y"] - new.loc[common, "well_y"],
                     old.loc[common, "well_x"] - new.loc[common, "well_x"])
    assert (moved > 0.05).groupby(level=0).all().all()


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
# One tolerance rule for refill and reown (item 1168): frozen within
# _PH_PLACEMENT_TOLERANCE_PX with source and residual recorded, else refused.
# --------------------------------------------------------------------------

def _nudged(tmp_path, by):
    """A seed-history well from before 1168 with field 3's stored positions moved ``by`` px."""
    import os

    well = _well(tmp_path / "w", rows=3, cols=5, dropped={7}, seed=10)
    before = _first_run(well)
    os.remove(ops_engine._ph_owner_placements_path(str(well["root"]), "A1"))
    path = ops_engine._ph_cross_field_path(str(well["root"]), "A1")
    table = pd.read_parquet(path)
    table.loc[table["site"] == 3, "well_y"] += by
    table.to_parquet(path)
    return well, table


def test_a_field_within_the_tolerance_is_frozen_with_its_source_and_residual(tmp_path):
    by = 0.5 * ops_engine._PH_PLACEMENT_TOLERANCE_PX
    well, before = _nudged(tmp_path, by)
    report, after = _refill(well)
    frozen = report["refill"]["frozen_sources"]
    assert frozen["3"]["source"] == "seed"
    assert frozen["3"]["residual_px"] == pytest.approx(by, rel=1e-3)
    assert frozen["0"] == {"source": "seed", "residual_px": 0.0}
    old, new = _keyed(before), _keyed(after)
    keys = [k for k in old.index if k[0] != 7]
    assert old.loc[keys, "well_y"].to_numpy().tobytes() == \
        new.loc[keys, "well_y"].to_numpy().tobytes()


def test_a_field_beyond_the_tolerance_is_refused_by_refill_and_reown_alike(tmp_path):
    well, before = _nudged(tmp_path, 100 * ops_engine._PH_PLACEMENT_TOLERANCE_PX)
    path = ops_engine._ph_cross_field_path(str(well["root"]), "A1")
    with pytest.raises(ValueError) as by_reown:
        ops_engine.reown_cross_field(str(well["root"]), wells=["A1"], db=well["db"],
                                     settings=well["settings"], dry_run=True)
    with pytest.raises(ValueError) as by_refill:
        _refill(well)
    assert str(by_refill.value) == str(by_reown.value)
    assert "well A1" in str(by_refill.value) and "[3]" in str(by_refill.value)
    assert "run ph_ownership (or ph_rebuild)" in str(by_refill.value)
    pd.testing.assert_frame_equal(pd.read_parquet(path), before)
