"""Item 1230: a moved well keeps its rescue provenance and its geometry.

Report (Home, Funk plate A, 2026-12-17): well A1 was moved to the NAS and
its raw data deleted; the moved files no longer said which field each
rescued cell came from, while the live store merge table did
(``rescue_source_field``, ``rescue_source_label``,
``rescue_clipped_fraction``, ``owner_status``). The well could no longer be
audited for rescue adjacency.

RATCHET: a two-field seam well with one rescued cell is moved with
:func:`spacr.ops_run_infra.archive_well` (local files deleted), in both
layouts. From the moved copy ALONE the ``(field, rescue_source_field)``
pairs equal the pairs of the live store, and the geometry of a
field-overlap test survives too: the field placements
(``ops_field_placements_<well>``) and every copy's stitched-frame centroid
(``well_y``, ``well_x`` of ``ops_cross_field_<well>``), and the placements
record each field image shape (``field_height``, ``field_width``), so every
field rectangle is rebuilt in well coordinates as placement plus shape
times scale: each copy lies inside its field and the two seam fields
overlap. Before the fix a ``v2`` well lost every run-file table
(``measurements/run/*_<well>.*``) in the move, and no placement recorded a
field shape.
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine, ops_run_infra, store
from spacr.project_layout import Layout
from tests.test_seam_rescue_1139b import NORMAL, PLATE, SEAM, SIDE, _run, _settings


def _live_pairs(root):
    """``(field, rescue_source_field)`` of every rescued cell in the live store."""
    with store.open(os.path.join(str(root), "measurements")) as opened:
        cells = opened.query(table="cell")
    rescued = cells[cells["rescue_source_field"].notna()]
    return {(int(f), int(s)) for f, s in zip(rescued["field"],
                                              rescued["rescue_source_field"])}


def _to_v2(root):
    """Lay the finished v1 run folder out as a ``v2`` project."""
    images = root / "images"
    images.mkdir(exist_ok=True)
    (images / "zarr.json").write_text(json.dumps(
        {"zarr_format": 3, "node_type": "group",
         "attributes": {"spacr": {"layout": "v2"}}}))
    run = root / "measurements" / "run"
    wells = root / "measurements" / "wells"
    run.mkdir(parents=True, exist_ok=True)
    wells.mkdir(parents=True, exist_ok=True)
    shutil.move(str(root / "A1"), str(wells / "A1"))
    for name in os.listdir(root):
        if name.endswith("_A1.parquet"):
            shutil.move(str(root / name), str(run / name))
    assert Layout.of(str(root)).is_v2


def _moved(archive, name):
    """The one file called ``name`` in the moved copy."""
    found = [os.path.join(here, name) for here, _d, files in os.walk(archive)
             if name in files]
    assert len(found) == 1, (name, found)
    return found[0]


@pytest.mark.parametrize("layout", ["v1", "v2"])
def test_a_moved_well_keeps_its_rescue_links_and_geometry(tmp_path,
                                                          monkeypatch, layout):
    root = tmp_path / "run"
    root.mkdir()
    db, report = _run(root, NORMAL + [SEAM], raw=True,
                      monkeypatch=monkeypatch)
    assert report["cells_rescued"] == 1
    ops_engine._ph_tables(db, PLATE, ["A1"], _settings(), str(root))
    live = _live_pairs(root)
    assert live == {(1, 0)}
    if layout == "v2":
        _to_v2(root)
    archive = tmp_path / "nas"
    copied = ops_run_infra.archive_well(str(root), str(archive), PLATE, "A1",
                                        phases=["ph_ownership"],
                                        delete_local=True)
    assert copied["deleted_local"] == copied["files"] > 0
    assert not any(n.endswith("_A1.parquet") for _h, _d, files in
                   os.walk(root) for n in files)

    owners = pd.read_parquet(_moved(archive, "ops_cross_field_A1.parquet"))
    rescued = owners[owners["is_owner"].astype(bool)
                     & owners["rescue_source_field"].notna()]
    assert set(rescued["owner_status"]) == {"rescued"}
    assert {(int(f), int(s)) for f, s in zip(
        rescued["site"], rescued["rescue_source_field"])} == live
    assert rescued["rescue_source_label"].notna().all()
    assert "rescue_clipped_fraction" in rescued

    cells = pd.read_parquet(_moved(archive, "ops_phenotype_rescued_A1.parquet"))
    assert set(ops_engine._PH_OWNER_PROVENANCE) <= set(cells.columns)
    assert {(int(f), int(s)) for f, s in zip(
        cells["site"], cells["rescue_source_field"])} == live

    placements = pd.read_parquet(_moved(archive,
                                        "ops_field_placements_A1.parquet"))
    assert set(placements["site"].astype(int)) == {0, 1}
    assert np.isfinite(placements[["offset_y", "offset_x"]].to_numpy(float)
                       ).all()
    assert owners[["well_y", "well_x"]].notna().all().all()

    rectangles = {}
    for row in placements.to_dict("records"):
        height, width = int(row["field_height"]), int(row["field_width"])
        rotation = np.array([[row["a11"], row["a12"]],
                             [row["a21"], row["a22"]]], float)
        corners = np.array([[0, 0], [height, 0], [0, width],
                            [height, width]], float)
        placed = (row["scale"] * corners @ rotation.T
                  + [row["offset_y"], row["offset_x"]])
        rectangles[int(row["site"])] = (placed.min(axis=0), placed.max(axis=0))
    assert {s: (int(r["field_height"]), int(r["field_width"]))
            for s, r in placements.set_index("site").iterrows()} == {
        0: (SIDE, SIDE), 1: (SIDE, SIDE)}
    for site, group in owners.groupby("site"):
        low, high = rectangles[int(site)]
        points = group[["well_y", "well_x"]].to_numpy(float)
        assert ((points >= low) & (points <= high)).all(), site
    (low0, high0), (low1, high1) = rectangles[0], rectangles[1]
    assert (np.minimum(high0, high1) > np.maximum(low0, low1)).all()
