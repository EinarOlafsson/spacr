"""Item 1139, stage A: catch a seam cell not owned by its nearest field.

Fig 2D #25 (Home plate A, A1): cell 244/227 lies wholly on field 228's side
of the seam, and cpsam_v2 found its nucleus in 228 (nucleus 189) but no
cell. The pairing drops a nucleus without a cell (``ops_ph_cellless_nuclei``
``'drop'``), so 228 held no copy and the cell fell back to 244. Stage A
flags every such cell, owner unchanged: ``owner_status``
``'nearest_missed'`` with ``nearest_missed_reason`` ``'cut'`` (the nearest
field's copy is cut by its edge), ``'no_copy'`` (it holds none) or
``'cellless_nucleus'`` (its stored masks hold the nucleus with no cell).
The cellless case needs the masks before pairing (``nuclei_raw``, kept with
``ops_store_raw_masks``) or ``'nucleus_only'`` paired nuclei; with the
default ``'drop'`` and no raw masks the dropped nucleus is stored nowhere,
so the cell stays ``'no_copy'``. ``spacr store reown-fields --dry-run``
counts the statuses per well from the stored run folder alone.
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
from spacr.cli_store import main as store_main
from spacr.ops_merge import field_transform
from spacr.ops_store import write_table

SIDE = 200
PLATE = "P1"
#: Field 0 covers well x 0-200 (centre 100), field 1 x 120-320 (centre 220);
#: the bisector is x = 160.
ORIGIN = {0: 0.0, 1: 120.0}
#: The planted cells: (well y, well x). Cell "seam" is on field 1's side;
#: its field-1 copy is deleted (the cell was not segmented there).
NORMAL = [(40.0, 135.0), (100.0, 150.0), (160.0, 185.0)]
SEAM = (100.0, 175.0)


def _transform(origin):
    """The identity-scale transform of a field whose left edge is ``origin``."""
    return (1.0, np.eye(2), np.array([0.0, origin]))


# --- the owner table --------------------------------------------------------

def _three_fields():
    """Field 3 is nearest the cell but holds no copy; fields 1 and 2 do."""
    offsets = {1: (0.0, 0.0), 2: (0.0, 120.0), 3: (120.0, 60.0)}
    centres = {s: FO._field_centre((1.0, np.eye(2), np.asarray(o, float)),
                                   (SIDE, SIDE)) for s, o in offsets.items()}
    cells = pd.DataFrame({"site": [1, 2, 1, 2], "label": [1, 1, 2, 2],
                          "area": 80.0, "whole": True,
                          "well_y": [215.0, 217.0, 60.0, 61.0],
                          "well_x": [158.0, 162.0, 150.0, 151.0]})
    edges = pd.DataFrame({"site_a": [1, 1], "label_a": [1, 2],
                          "site_b": [2, 2], "label_b": [1, 2],
                          "distance": [4.5, 1.0]})
    return cells, edges, centres


def test_a_cellless_nucleus_in_the_nearest_field_is_caught():
    cells, edges, centres = _three_fields()
    owned = FO._assign_field_owners(cells, edges, centres=centres)
    missed = owned[owned.label == 1]
    normal = owned[owned.label == 2]
    assert set(missed["owner_status"]) == {"nearest_missed"}
    assert set(missed["nearest_missed_reason"]) == {"no_copy"}
    assert set(missed["owner_field"].astype(int)) == {1}  # owner unchanged
    assert set(normal["owner_status"]) == {"owned"}
    assert normal["nearest_missed_reason"].isna().all()
    asked = []

    def probe(site, points):
        """Field 3 holds a nucleus without a cell at every point asked."""
        asked.append((site, np.asarray(points).round(1).tolist()))
        return np.ones(len(points), bool)

    FO._mark_cellless_nucleus(owned, probe)
    assert asked == [(3, [[216.0, 160.0]])]  # the linked centroid
    assert set(owned.loc[owned.label == 1, "nearest_missed_reason"]) == {
        "cellless_nucleus"}
    assert owned.loc[owned.label == 2, "nearest_missed_reason"].isna().all()
    assert owned.attrs["nearest_missed_probe"] == {"checked": 1,
                                                   "undecided": 0}


def test_without_evidence_the_cell_stays_no_copy():
    cells, edges, centres = _three_fields()
    owned = FO._assign_field_owners(cells, edges, centres=centres)
    FO._mark_cellless_nucleus(owned, lambda site, points: None)
    assert set(owned.loc[owned.label == 1, "nearest_missed_reason"]) == {
        "no_copy"}
    assert owned.attrs["nearest_missed_probe"] == {"checked": 1,
                                                   "undecided": 1}


def test_the_old_centroid_rules_write_no_flag():
    cells, edges, centres = _three_fields()
    for centroid in ("linked_970", "per_copy"):
        owned = FO._assign_field_owners(cells, edges, centres=centres,
                                        centroid=centroid)
        assert "owner_status" not in owned
        assert "nearest_missed_reason" not in owned


# --- a stored run: the phase, the re-own dry run and the CLI ----------------

def _run(tmp_path, *, raw: bool):
    """A finished two-field seam run whose field 1 lost the seam cell.

    Field 1's segmentation found the seam cell's nucleus but no cell, so
    the pairing dropped it: the paired masks and the tables hold no copy.
    With ``raw`` the field also keeps ``nuclei_raw`` (``ops_store_raw_masks``).
    """
    db = str(tmp_path / "measurements.db")
    rows = []
    for site, origin in ORIGIN.items():
        transform = field_transform(1.0, 0.0, (100.0, origin + 100.0),
                                    (SIDE, SIDE))
        rows.append({"plate": PLATE, "well": "A1", "site": site,
                     "centre_y": 100.0, "centre_x": origin + 100.0,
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
    for site, origin in ORIGIN.items():
        nuclei = np.zeros((SIDE, SIDE), np.uint32)
        cells = np.zeros((SIDE, SIDE), np.uint32)
        raw_nuclei = np.zeros((SIDE, SIDE), np.uint32)
        label = 0
        for k, (y, x) in enumerate(NORMAL + [SEAM]):
            col = x - origin
            disk = np.hypot(yy - y, xx - col)
            raw_nuclei[disk <= 5] = k + 1
            if (y, x) == SEAM and site == 1:
                continue  # the nucleus without a cell, dropped by pairing
            label += 1
            nuclei[disk <= 5] = label
            cells[disk <= 12] = label
            table.append({"plate": PLATE, "well": "A1", "site": site,
                          "label": label, "centroid_row": y,
                          "centroid_col": col, "touches_field_edge": False,
                          "nucleus_touches_field_edge": False})
        arrays = {"nuclei": nuclei, "cells": cells}
        if raw:
            arrays["nuclei_raw"] = raw_nuclei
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
    return report


@pytest.mark.parametrize("raw", [True, False])
def test_the_phase_flags_the_seam_cell(tmp_path, raw):
    report = _run(tmp_path, raw=raw)
    reason = "cellless_nucleus" if raw else "no_copy"
    assert report["physical_cells"] == 4
    assert report["cells_owned"] == 3
    assert report["cells_nearest_missed"] == 1
    assert report["cells_cut_single"] == report["cells_cut_everywhere"] == 0
    assert report[f"nearest_missed_{reason}"] == 1
    assert report["nearest_missed_cut"] == 0
    evidence = report["nearest_missed_evidence"]
    assert evidence["nuclei_raw" if raw else "paired_masks"] == 1
    assert evidence["undecided"] == (0 if raw else 1)
    table = pd.read_parquet(ops_engine._ph_cross_field_path(str(tmp_path),
                                                            "A1"))
    missed = table[table.owner_status == "nearest_missed"]
    assert len(missed) == 1  # the one copy, in field 0
    assert missed[["site", "owner_field", "nearest_field"]].astype(
        int).values.tolist() == [[0, 0, 1]]
    assert missed["nearest_missed_reason"].tolist() == [reason]
    normal = table[table.owner_status == "owned"]
    assert normal["nearest_missed_reason"].isna().all()
    assert int(normal["is_owner"].sum()) == 3
    # Stage B: no phenotype images reachable, so no rescue, with a reason.
    assert report["still_missed_reasons"] == {"no_images": 1}
    assert missed["rescue_failed"].tolist() == ["no_images"]


def test_a_paired_nucleus_without_a_link_is_not_cellless(tmp_path):
    """Field 1 holds the nucleus paired to a cell: a link failure, no_copy."""
    _run(tmp_path, raw=True)
    path = tmp_path / "A1" / "phenotype_masks" / "site-1.npz"
    with np.load(path) as saved:
        arrays = dict(saved)
    yy, xx = np.mgrid[:SIDE, :SIDE]
    arrays["cells"][np.hypot(yy - SEAM[0], xx - (SEAM[1] - 120.0)) <= 12] = 99
    np.savez_compressed(path, **arrays)
    result = ops_engine.reown_cross_field(str(tmp_path), dry_run=True)
    assert result["wells"][0]["nearest_missed_no_copy"] == 1
    assert result["wells"][0]["nearest_missed_cellless_nucleus"] == 0


def test_reown_dry_run_reports_the_counts_and_writes_nothing(tmp_path,
                                                             capsys):
    _run(tmp_path, raw=True)
    path = ops_engine._ph_cross_field_path(str(tmp_path), "A1")
    before = os.stat(path).st_mtime_ns, open(path, "rb").read()
    capsys.readouterr()
    assert store_main(["reown-fields", str(tmp_path), "--well", "A1",
                       "--dry-run", "--json"]) == 0
    out = capsys.readouterr()
    result = json.loads(out.out)
    well = result["wells"][0]
    # Stage B: the phase had no images, so the cell stayed missed; the dry
    # run, from the masks alone, would rescue it (owner moves to field 1).
    assert result["dry_run"] and well["owners_changed"] == 1
    assert (well["cells_owned"], well["cells_cut_single"],
            well["cells_cut_everywhere"], well["cells_nearest_missed"],
            well["cells_rescued"]) == (3, 0, 0, 0, 1)
    assert well["nearest_missed_cellless_nucleus"] == 1
    assert (well["nearest_missed_before"], well["rescued"],
            well["still_missed"]) == (1, 1, 0)
    assert "nearest_missed 0 (cut 0, no_copy 0, cellless_nucleus 1)" in (
        well["summary"])
    assert out.err.strip().splitlines() == [well["summary"]]
    assert open(path, "rb").read() == before[1]
    assert os.stat(path).st_mtime_ns == before[0]
    assert store_main(["reown-fields", str(tmp_path), "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "P1/A1: 4 cells; owned 3, cut_single 0, cut_everywhere 0" in text
