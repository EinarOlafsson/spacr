"""Item 1139, stage C: a moved seam cell that lands on a nearest-field cell.

On WS f243 A1, 11 of the 17 nearest-missed cells could not be rescued
because the moved mask landed on a cell the nearest field already had. The
nearest field had segmented something there, so the cell was not missing but
had never been linked. The causes, each on a synthetic two-field seam:

(1) the same cell segmented in both fields and not linked (here its centroid
    in the nearest field is off by 30 px, past the 24 px link radius; IoU
    of the moved mask and that cell >= 0.6) -> linked as one component and
    owned in the nearest field, ``owner_status`` ``'relinked'``;
(2) the nearest field merged two cells into one -> the merged copy never
    owns ('merged', excluded and counted); each constituent is owned once,
    through its own copy, ``'split_in_source'``; a merged copy that is its
    component's only copy keeps owning, flagged ``'merged'``;
(3) a different, larger cell covers most of the moved mask (IoU < 0.6) ->
    refused, ``rescue_failed`` ``'overlaps_cell'``.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from spacr.ops_merge import field_transform
from spacr.ops_store import write_table

SIDE = 200
PLATE = "P1"
ORIGINS = {0: (0.0, 0.0), 1: (0.0, 120.0)}
#: Cells owned where they are, in both fields, nowhere near the cases.
NORMAL = [{"sites": (0, 1), "cell": [(40.0, 135.0, 12)],
           "nucleus": [(40.0, 135.0, 5)]},
          {"sites": (0, 1), "cell": [(170.0, 150.0, 12)],
           "nucleus": [(170.0, 150.0, 5)]}]


def _obj(sites, cell, nucleus, shift=None):
    """One segmented object: the fields that hold it, its cell and nucleus
    disks ``(well y, well x, radius)``, and per field a shift of its stored
    centroid (a centroid that misses the link radius)."""
    return {"sites": tuple(sites), "cell": cell, "nucleus": nucleus,
            "shift": dict(shift or {})}


def _run(tmp_path, objects):
    """Store a two-field run of ``objects`` and run ph_ownership on it."""
    db = str(tmp_path / "measurements.db")
    rows = []
    for site, (oy, ox) in ORIGINS.items():
        transform = field_transform(1.0, 0.0, (oy + 100.0, ox + 100.0),
                                    (SIDE, SIDE))
        rows.append({"plate": PLATE, "well": "A1", "site": site,
                     "centre_y": oy + 100.0, "centre_x": ox + 100.0,
                     "is_anchor": 1, "scale": 1.0, "rotation_deg": 0.0,
                     "offset_y": float(transform[2][0]),
                     "offset_x": float(transform[2][1]),
                     "field_height": SIDE, "field_width": SIDE,
                     "transform_source": "anchor", "refined": 0})
    write_table(db, "ops_phenotype", pd.DataFrame(rows))
    yy, xx = np.mgrid[:SIDE, :SIDE]
    table = []
    folder = tmp_path / "A1" / "phenotype_masks"
    folder.mkdir(parents=True)
    for site, (oy, ox) in ORIGINS.items():
        arrays = {name: np.zeros((SIDE, SIDE), np.uint32)
                  for name in ("cells", "nuclei", "nuclei_raw")}
        label = 0
        for obj in objects:
            if site not in obj["sites"]:
                continue
            label += 1
            for name, disks in (("cells", obj["cell"]),
                                ("nuclei", obj["nucleus"])):
                if isinstance(disks, dict):
                    disks = disks[site]
                for y, x, r in disks:
                    arrays[name][np.hypot(yy - (y - oy), xx - (x - ox))
                                 <= r] = label
            arrays["nuclei_raw"][arrays["nuclei"] == label] = label
            y = float(np.mean([d[0] for d in obj["nucleus"]]))
            x = float(np.mean([d[1] for d in obj["nucleus"]]))
            dy, dx = obj.get("shift", {}).get(site, (0.0, 0.0))
            table.append({"plate": PLATE, "well": "A1", "site": site,
                          "label": label, "centroid_row": y + dy - oy,
                          "centroid_col": x + dx - ox,
                          "touches_field_edge": False,
                          "nucleus_touches_field_edge": False})
        np.savez_compressed(folder / f"site-{site}.npz", **arrays)
    frame = pd.DataFrame(table)
    frame.drop(columns=["touches_field_edge",
                        "nucleus_touches_field_edge"]).to_parquet(
        ops_engine._ph_cells_path(str(tmp_path), "A1"))
    frame[["plate", "well", "site", "label", "touches_field_edge",
           "nucleus_touches_field_edge"]].assign(cell_px=450).to_parquet(
        ops_engine._ph_maskpass_path(str(tmp_path), "A1"))
    settings = ops_engine.ops_defaults({"ops_align_model": "similarity",
                                        "ops_ph_image_format": "npz"})
    report = ops_engine._ph_cross_field_ownership(db, PLATE, "A1", settings,
                                                  str(tmp_path))
    table = pd.read_parquet(ops_engine._ph_cross_field_path(str(tmp_path),
                                                            "A1"))
    return report, table


#: Owner statuses the area invariant leaves out: flagged, not resolved.
FLAGGED = ("nearest_missed", "merged")


def _no_area_owned_twice(root, table, origins=None):
    """INVARIANT: no well pixel is owned by two physical cells.

    Every owner copy (the rescued ones from their rescue masks), except
    the flagged statuses of :data:`FLAGGED`, is drawn into the well frame;
    two components may never cover one pixel.
    """
    origins = origins or ORIGINS
    height = SIDE + int(max(o[0] for o in origins.values()))
    width = SIDE + int(max(o[1] for o in origins.values()))
    canvas = np.zeros((height, width), np.int64)
    owners = table[table.is_owner.astype(bool)
                   & ~table.owner_status.isin(FLAGGED)]
    for row in owners.itertuples():
        site = int(row.site)
        path = root / "A1" / "phenotype_masks" / f"site-{site}.npz"
        rescue = ops_engine._ph_rescue_path(str(root), "A1", site)
        labels = np.load(path)["cells"]
        mask = labels == int(row.label)
        if not mask.any() and os.path.exists(rescue):
            mask = ops_engine._ph_read_masks(rescue)["cells"] == int(row.label)
        assert mask.any(), (site, row.label)
        oy, ox = (int(v) for v in origins[site])
        window = canvas[oy:oy + SIDE, ox:ox + SIDE]
        clash = window[mask]
        assert not ((clash > 0) & (clash != row.component + 1)).any(), (
            f"area of {site}/{row.label} is owned twice")
        window[mask] = row.component + 1


def test_an_unlinked_same_cell_is_relinked_and_owned_by_the_nearest_field(
        tmp_path):
    seam = _obj((0, 1), [(100.0, 175.0, 12)], [(100.0, 175.0, 5)],
                shift={1: (0.0, 30.0)})
    report, table = _run(tmp_path, NORMAL + [seam])
    assert report["nearest_missed_before"] == 1
    assert report["relinked"] == 1 and report["cells_relinked"] == 1
    assert report["still_missed"] == 0 and report["rescued"] == 0
    assert report["physical_cells"] == 3  # the two copies are one cell
    cell = table[table.owner_status == "relinked"]
    assert sorted(cell["site"].astype(int)) == [0, 1]
    assert cell["component"].nunique() == 1
    assert cell.loc[cell.is_owner, "site"].astype(int).tolist() == [1]
    assert (table.loc[table.owner_status != "relinked", "owner_status"]
            == "owned").all()
    # The re-own command links them the same way.
    again = ops_engine.reown_cross_field(str(tmp_path), dry_run=True)
    assert again["owners_changed"] == 0 and again["wells"][0]["relinked"] == 1
    _no_area_owned_twice(tmp_path, table)


def _merged_seam(linked: bool):
    """Two cells whole in field 0, one merged cell in field 1 covering both.

    ``linked``: the merged cell's nucleus sits 2 px from the first cell's,
    so the centroid match links it to that cell; otherwise its stored
    centroid is 40 px off and it is linked to nothing.
    """
    first = _obj((0,), [(100.0, 165.0, 10)], [(100.0, 165.0, 4)])
    second = _obj((0,), [(100.0, 189.0, 10)], [(100.0, 189.0, 4)])
    merged = _obj((1,), [(100.0, 165.0, 10), (100.0, 189.0, 10),
                         (100.0, 177.0, 6)], [(100.0, 167.0, 4)],
                  shift=None if linked else {1: (40.0, 0.0)})
    return NORMAL + [first, second, merged]


def test_a_merged_cell_never_owns_and_each_cell_is_owned_once(tmp_path):
    report, table = _run(tmp_path, _merged_seam(linked=True))
    assert report["merged_excluded"] == 1 and report["merged_kept"] == 0
    assert report["cells_merged"] == 1
    assert report["split_in_source"] == report["cells_split_in_source"] == 2
    assert report["relinked"] == 0 and report["still_missed"] == 0
    blob = table[(table.site == 1) & (table.label == 3)]
    assert blob["owner_status"].tolist() == ["merged"]
    assert not blob["is_owner"].any() and blob["owner_field"].isna().all()
    split = table[table.owner_status == "split_in_source"]
    owners = split[split.is_owner]
    assert sorted(owners[["site", "label"]].astype(int).values.tolist()) == [
        [0, 3], [0, 4]]  # each constituent, once, by its own copy
    assert owners["component"].nunique() == 2
    _no_area_owned_twice(tmp_path, table)


def test_a_merged_only_copy_keeps_owning_flagged(tmp_path):
    report, table = _run(tmp_path, _merged_seam(linked=False))
    assert report["merged_kept"] == 1 and report["merged_excluded"] == 0
    assert report["split_in_source"] == 2
    blob = table[(table.site == 1) & (table.label == 3)]
    assert blob["owner_status"].tolist() == ["merged"]
    assert blob["is_owner"].all()


def test_a_different_larger_cell_is_refused_as_an_overlap(tmp_path):
    lost = _obj((0,), [(100.0, 175.0, 12)], [(100.0, 175.0, 5)])
    bigger = _obj((1,), [(100.0, 180.0, 22)], [(100.0, 185.0, 5)],
                  shift={1: (40.0, 0.0)})
    report, table = _run(tmp_path, NORMAL + [lost, bigger])
    assert report["nearest_missed_before"] == 1
    assert report["relinked"] == report["merged_excluded"] == 0
    assert report["still_missed"] == 1
    assert report["still_missed_reasons"] == {"overlaps_cell": 1}
    still = table[table.owner_status == "nearest_missed"]
    assert set(still["rescue_failed"]) == {"overlaps_cell"}
    # The refused cell is flagged, so it is left out of the invariant.
    _no_area_owned_twice(tmp_path, table)


def test_the_overlap_kinds_and_the_threshold():
    """IoU >= 0.6 on one source cell is a relink; below, an overlap."""
    eye = (1.0, np.eye(2), np.zeros(2))
    yy, xx = np.mgrid[:60, :60]
    here = (np.hypot(yy - 30, xx - 30) <= 10).astype(np.int32)
    moved = here.astype(bool)
    assert ops_engine._RELINK_MIN_IOU == 0.6
    for radius, kind in ((10, "relink"), (12, "relink"), (16, "overlap")):
        there = (np.hypot(yy - 30, xx - 30) <= radius).astype(np.int32) * 7
        assert ops_engine._ph_overlap_kind(moved, there, here, eye, eye) == (
            kind, 7)
    two = here.copy()
    two[np.hypot(yy - 30, xx - 52) <= 10] = 2
    there = ((np.hypot(yy - 30, xx - 30) <= 10)
             | (np.hypot(yy - 30, xx - 52) <= 10)).astype(np.int32) * 7
    assert ops_engine._ph_overlap_kind(moved, there, two, eye, eye) == (
        "merged", 7)


@pytest.mark.parametrize("raw", [True, False])
def test_rescued_seams_own_no_area_twice(tmp_path, monkeypatch, raw):
    """The invariant on the stage-B rescue fixture (a: raw nucleus, b: none)."""
    from tests import test_seam_rescue_1139b as B

    B._run(tmp_path, B.NORMAL + [B.SEAM], raw=raw, monkeypatch=monkeypatch)
    table = pd.read_parquet(ops_engine._ph_cross_field_path(str(tmp_path),
                                                            "A1"))
    assert (table.owner_status == "rescued").any()
    _no_area_owned_twice(tmp_path, table, {0: (0.0, 0.0), 1: (0.0, 120.0)})


def test_the_outcome_table_and_truly_unsegmented_cells(tmp_path):
    """Original reason by outcome; a no_copy cell whose nearest field holds
    no cell, no raw nucleus and nothing else there is truly unsegmented."""
    lost = _obj((0,), [(100.0, 175.0, 12)], [(100.0, 175.0, 5)])
    report, _table = _run(tmp_path, NORMAL + [lost])
    # The phase reaches no images, so the cell is still missed, with why.
    assert report["nearest_missed_outcomes"] == {
        "no_copy": {"still_missed_no_images": 1}}
    assert report["no_copy_truly_unsegmented"] == 0  # not rescued
    dry = ops_engine.reown_cross_field(str(tmp_path), dry_run=True)
    well = dry["wells"][0]
    assert well["nearest_missed_outcomes"] == {"no_copy": {"rescued": 1}}
    assert well["no_copy_truly_unsegmented"] == 1
    assert ("outcomes {'no_copy': {'rescued': 1}}, no_copy truly "
            "unsegmented 1" in well["summary"])


def test_the_outcome_table_keeps_the_reason_of_relinked_and_split_cells(
        tmp_path):
    seam = _obj((0, 1), [(100.0, 175.0, 12)], [(100.0, 175.0, 5)],
                shift={1: (0.0, 30.0)})
    report, _table = _run(tmp_path, NORMAL + [seam])
    assert report["nearest_missed_outcomes"] == {"no_copy": {"relinked": 1}}
    assert report["no_copy_truly_unsegmented"] == 0  # its field had a cell
    report, _table = _run(tmp_path / "merged", _merged_seam(linked=True))
    assert report["nearest_missed_outcomes"] == {
        "no_copy": {"split_in_source": 1}}
