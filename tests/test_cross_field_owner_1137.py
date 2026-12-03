"""Item 1137: one seam owner per physical cell, on the right side of the cutoff.

Fig 2D (A1): the owner of a cell imaged in two fields was chosen per copy,
each copy's own centroid against its own field centre. The copies' centroids
differ by a few pixels between fields while the competing distances differ
by a pixel or two, so near the bisector the winner was noise. Under
``ops_cross_field_owner_centroid`` ``'linked'`` (settings schema 1004) the
owner is the field whose centre is nearest ONE linked centroid per cell,
equal distances go to the lowest field id, a cell whose nearest field holds
no whole copy is owned by the nearest field that does (``owner_fallback``),
and every physical cell has exactly one owner or, when every copy is cut by
its field edge, an exclusion status (item 1137b, ``owner_status``
``'cut_single'`` / ``'cut_everywhere'``; 4,648 and 130 on A1).
``spacr store reown-fields`` rebuilds the ownership table of a finished run
from its stored copies.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from spacr import ops_merge as FO
from spacr import settings as S
from spacr.cli_store import main as store_main
from spacr.ops_merge import field_transform
from spacr.ops_store import write_table

SIDE = 200
PLATE = "P1"


def _transform(offset):
    return (1.0, np.eye(2), np.asarray(offset, float))


def _centres(offsets):
    return {s: FO._field_centre(_transform(o), (SIDE, SIDE))
            for s, o in offsets.items()}


def _seam(seed=0, cells=300, jitter=5.0):
    """Fields 1 and 2 side by side, overlapping in well x 120-200.

    The centres are x = 100 and x = 220, so the bisector is x = 160. Every
    physical cell in the overlap has a copy in each field, each copy's
    centroid jittered by up to +-5 px on each axis.
    """
    rng = np.random.default_rng(seed)
    offsets = {1: (0.0, 0.0), 2: (0.0, 120.0)}
    rows, truth = [], []
    for k, (y, x) in enumerate(zip(rng.uniform(20, 180, cells),
                                   rng.uniform(125, 195, cells))):
        for site in (1, 2):
            dy, dx = rng.uniform(-jitter, jitter, 2)
            rows.append({"site": site, "label": k + 1, "area": 80.0,
                         "whole": True, "well_y": y + dy, "well_x": x + dx})
    frame = pd.DataFrame(rows)
    edges = pd.DataFrame({"site_a": 1, "label_a": np.arange(1, cells + 1),
                          "site_b": 2, "label_b": np.arange(1, cells + 1),
                          "distance": 1.0})
    return offsets, frame, edges


def _one_owner_per_component(owned):
    """Exactly one owner, or none and an exclusion status, per component."""
    per = owned.groupby("component").agg(
        owners=("is_owner", "sum"), status=("owner_status", "nunique"),
        first=("owner_status", "first"))
    return bool(((per.status == 1)
                 & (per.owners == (per["first"] == "owned").astype(int))
                 & per["first"].isin(["owned", "cut_single",
                                      "cut_everywhere"])).all())


def test_every_owner_agrees_with_the_bisector_side():
    offsets, cells, edges = _seam()
    owned = FO._assign_field_owners(cells, edges, centres=_centres(offsets))
    linked = owned.groupby("component")["well_x"].transform("mean")
    side = np.where(linked < 160.0, 1, 2)
    assert (owned["owner_field"].to_numpy(int) == side).all()
    assert (owned["nearest_field"].to_numpy(int) == side).all()
    assert not owned["owner_fallback"].any()
    assert _one_owner_per_component(owned)
    # Every copy of a cell reports the same owner.
    assert (owned.groupby("component")[["owner_field", "owner_label"]]
            .nunique() == 1).all().all()


def test_the_per_copy_rule_puts_owners_on_the_wrong_side():
    """The bug as it was: the per-copy distances pick the far field."""
    offsets, cells, edges = _seam()
    owned = FO._assign_field_owners(cells, edges, centres=_centres(offsets),
                                    centroid="per_copy")
    linked = owned.groupby("component")["well_x"].transform("mean")
    side = np.where(linked < 160.0, 1, 2)
    assert (owned["owner_field"].to_numpy(int) != side).any()


def test_a_four_way_tie_goes_to_the_lowest_field():
    offsets = {7: (0.0, 0.0), 3: (0.0, 120.0), 9: (120.0, 0.0),
               5: (120.0, 120.0)}
    # The linked centroid (160, 160) is equidistant from all four centres;
    # the copies differ only by float rounding around it.
    points = {7: (160.0 + 1e-9, 160.0), 3: (160.0, 160.0 - 1e-9),
              9: (160.0 - 1e-9, 160.0), 5: (160.0, 160.0 + 1e-9)}
    cells = pd.DataFrame({"site": list(points), "label": [4, 3, 2, 1],
                          "area": 80.0, "whole": True,
                          "well_y": [p[0] for p in points.values()],
                          "well_x": [p[1] for p in points.values()]})
    edges = pd.DataFrame({"site_a": [7, 7, 7], "label_a": [4, 4, 4],
                          "site_b": [3, 9, 5], "label_b": [3, 2, 1],
                          "distance": 0.0})
    for order in (list(range(4)), [3, 2, 1, 0], [2, 0, 3, 1]):
        owned = FO._assign_field_owners(cells.iloc[order], edges,
                                        centres=_centres(offsets))
        assert set(owned["owner_field"].astype(int)) == {3}
        assert set(owned["nearest_field"].astype(int)) == {3}
        assert int(owned["is_owner"].sum()) == 1
        assert not owned["owner_fallback"].any()


def test_a_nearest_field_without_a_copy_is_a_flagged_fallback():
    """Field 3 is nearest the cell but holds no copy (a missed nucleus)."""
    offsets = {1: (0.0, 0.0), 2: (0.0, 120.0), 3: (120.0, 60.0)}
    cells = pd.DataFrame({"site": [1, 2], "label": [1, 1], "area": 80.0,
                          "whole": True, "well_y": [215.0, 217.0],
                          "well_x": [158.0, 162.0]})
    edges = pd.DataFrame({"site_a": [1], "label_a": [1], "site_b": [2],
                          "label_b": [1], "distance": 4.5})
    owned = FO._assign_field_owners(cells, edges, centres=_centres(offsets))
    assert set(owned["nearest_field"]) == {3}
    assert owned["owner_fallback"].all()
    assert set(owned["owner_field"].astype(int)) == {1}  # tie to the lower
    assert _one_owner_per_component(owned)


def test_cut_cells_are_edge_exclusions_with_a_status():
    """Item 1137b: a cell whose copies are all cut is never owned.

    A single copy cut by its field edge is ``'cut_single'``; a cell cut on
    both sides of a seam is ``'cut_everywhere'``; whole-copy cells are owned
    as before, and the owned cells are the per-copy rule's owned cells.
    """
    offsets, cells, edges = _seam(cells=40)
    extra = pd.DataFrame({"site": [1, 2, 1], "label": [900, 900, 901],
                          "area": 40.0, "whole": False,
                          "well_y": [5.0, 6.0, 100.0],
                          "well_x": [150.0, 151.0, 2.0]})
    cells = pd.concat([cells, extra], ignore_index=True)
    edges = pd.concat([edges, pd.DataFrame({
        "site_a": [1], "label_a": [900], "site_b": [2], "label_b": [900],
        "distance": 1.0})], ignore_index=True)
    owned = FO._assign_field_owners(cells, edges, centres=_centres(offsets))
    assert _one_owner_per_component(owned)
    cut = owned[owned.label >= 900]
    assert not cut["is_owner"].any() and cut["owner_field"].isna().all()
    assert not cut["owner_fallback"].any()
    assert cut.loc[cut.label == 900, "owner_status"].tolist() == [
        "cut_everywhere"] * 2
    assert cut.loc[cut.label == 901, "owner_status"].tolist() == [
        "cut_single"]
    whole = owned[owned.label < 900]
    assert (whole["owner_status"] == "owned").all()
    assert int(whole["is_owner"].sum()) == 40
    for centroid in ("per_copy", "linked_970"):
        old = FO._assign_field_owners(cells, edges,
                                      centres=_centres(offsets),
                                      centroid=centroid)
        assert FO._owner_counts(old) == FO._owner_counts(owned)
        has = old.groupby("component")["is_owner"].any()
        assert has.equals(owned.groupby("component")["is_owner"].any())


# --- the re-own command -----------------------------------------------------

def _run(tmp_path, seed=3):
    """A finished ph_ownership run of two seam fields, per stored files."""
    rng = np.random.default_rng(seed)
    db = str(tmp_path / "measurements.db")
    rows = []
    for site, cx in ((0, 100.0), (1, 220.0)):
        transform = field_transform(1.0, 0.0, (100.0, cx), (SIDE, SIDE))
        rows.append({"plate": PLATE, "well": "A1", "site": site,
                     "centre_y": 100.0, "centre_x": cx, "is_anchor": 1,
                     "scale": 1.0, "rotation_deg": 0.0,
                     "offset_y": float(transform[2][0]),
                     "offset_x": float(transform[2][1]),
                     "field_height": SIDE, "field_width": SIDE,
                     "transform_source": "anchor", "refined": 0})
    write_table(db, "ops_phenotype", pd.DataFrame(rows))
    cells = []
    labels = {0: 0, 1: 0}
    # Two cells cut by the outer edge of the only field that holds them.
    xs = list(rng.uniform(5, 315, 120)) + [2.0, 318.0]
    for y, x in zip(list(rng.uniform(15, 185, 120)) + [60.0, 140.0], xs):
        for site, origin in ((0, 0.0), (1, 120.0)):
            local = x - origin
            if not 0 <= local < SIDE:
                continue
            labels[site] += 1
            dy, dx = rng.uniform(-4, 4, 2)
            cells.append({"plate": PLATE, "well": "A1", "site": site,
                          "label": labels[site],
                          "centroid_row": y + dy, "centroid_col": local + dx,
                          "touches_field_edge": bool(min(local, SIDE - local)
                                                     < 6)})
    frame = pd.DataFrame(cells)
    frame.drop(columns="touches_field_edge").to_parquet(
        ops_engine._ph_cells_path(str(tmp_path), "A1"))
    frame[["plate", "well", "site", "label", "touches_field_edge"]].assign(
        cell_px=80).to_parquet(ops_engine._ph_maskpass_path(str(tmp_path),
                                                            "A1"))
    return db


def _own(db, tmp_path, **extra):
    settings = ops_engine.ops_defaults({"ops_align_model": "similarity",
                                        **extra})
    return ops_engine._ph_cross_field_ownership(db, PLATE, "A1", settings,
                                                str(tmp_path))


def test_reown_equals_a_fresh_merge_and_dry_run_writes_nothing(tmp_path):
    db = _run(tmp_path, seed=5)  # a seed whose per-copy owners differ
    path = ops_engine._ph_cross_field_path(str(tmp_path), "A1")
    report = _own(db, tmp_path)
    assert report["cells_cut_single"] >= 2
    assert report["cells_without_owner"] == (report["cells_cut_single"]
                                             + report["cells_cut_everywhere"])
    fresh = pd.read_parquet(path)
    assert _one_owner_per_component(fresh)
    # The stored table as the per-copy rule (schema before 970) wrote it.
    _own(db, tmp_path, ops_cross_field_owner_centroid="per_copy")
    old = pd.read_parquet(path)
    assert int(old["is_owner"].sum()) == int(fresh["is_owner"].sum())
    before = os.stat(path).st_mtime_ns, open(path, "rb").read()

    dry = ops_engine.reown_cross_field(str(tmp_path), dry_run=True)
    assert open(path, "rb").read() == before[1]
    assert os.stat(path).st_mtime_ns == before[0]
    assert dry["dry_run"] and dry["owners_changed"] > 0
    assert dry["wells"][0]["owners_changed"] == dry["owners_changed"]

    done = ops_engine.reown_cross_field(str(tmp_path))
    assert done["owners_changed"] == dry["owners_changed"]
    rebuilt = pd.read_parquet(path)
    pd.testing.assert_frame_equal(rebuilt, fresh, check_exact=True)
    again = ops_engine.reown_cross_field(str(tmp_path), dry_run=True)
    assert again["owners_changed"] == 0


def test_reown_cli_dry_run(tmp_path, capsys):
    db = _run(tmp_path)
    _own(db, tmp_path, ops_cross_field_owner_centroid="per_copy")
    path = ops_engine._ph_cross_field_path(str(tmp_path), "A1")
    before = open(path, "rb").read()
    capsys.readouterr()
    assert store_main(["reown-fields", str(tmp_path), "--dry-run",
                       "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["dry_run"] and result["wells"][0]["well"] == "A1"
    assert open(path, "rb").read() == before
    assert store_main(["reown-fields", str(tmp_path), "--well", "A1",
                       "--dry-run"]) == 0
    assert "A1: would change" in capsys.readouterr().out
    assert store_main(["reown-fields", str(tmp_path / "missing")]) == 1


def test_settings_stamped_before_1004_replay_the_old_rule():
    from spacr.cli import _in_its_own_era
    from spacr.ops_settings import OPS_DEFAULTS

    assert S.SETTINGS_SCHEMA_VERSION >= 1004
    assert S.DEFAULT_CHANGES[1004] == {
        "ops_cross_field_owner_centroid": "linked"}
    known = set(OPS_DEFAULTS)
    for version in (970, 990, 1003):
        old = _in_its_own_era({S.SETTINGS_VERSION_KEY: version}, known)
        assert old["ops_cross_field_owner_centroid"] == "linked_970"
    assert _in_its_own_era({S.SETTINGS_VERSION_KEY: 969}, known)[
        "ops_cross_field_owner_centroid"] == "per_copy"
    now = _in_its_own_era({S.SETTINGS_VERSION_KEY: 1004}, known)
    assert "ops_cross_field_owner_centroid" not in now
    options = ops_engine._ph_cross_field_options(
        ops_engine.ops_defaults(dict(old)))
    assert options["centroid"] == "linked_970"
