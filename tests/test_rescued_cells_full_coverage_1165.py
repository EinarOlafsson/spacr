"""Item 1165: a rescued cell is a full cell everywhere.

Item 1139h writes the seam rescue's cells to the small
``ops_phenotype_rescued_<well>.parquet`` beside the per-copy table, and the
store, merge and aggregate read it through ``_ph_cell_parts`` /
``_ph_read_cell_parts``. RATCHET: the crops, the cell-cycle phase, OPS live
and the field refill inspection read it through the same helpers, so a
rescued cell on the fixture well gets a crop (cut from its rescue masks laid
over the field's), a cell-cycle call, and appears in OPS live and in
``inspect_fields``.
"""
from __future__ import annotations

import os
import types

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from tests.test_seam_rescue_1139b import NORMAL, PLATE, SEAM, _run, _settings


@pytest.fixture
def rescued_well(tmp_path, monkeypatch):
    """The two-field seam well of item 1139b after its rescue (one rescued
    cell in field 1, written beside the per-copy table)."""
    _db, report = _run(tmp_path, NORMAL + [SEAM], raw=True,
                       monkeypatch=monkeypatch)
    assert report["cells_rescued"] == 1
    rescued = pd.read_parquet(ops_engine._ph_rescued_path(str(tmp_path), "A1"))
    assert len(rescued) == 1
    return tmp_path, int(rescued["site"].iloc[0]), int(rescued["label"].iloc[0])


def test_the_rescue_masks_lay_over_the_field_masks(rescued_well):
    root, site, label = rescued_well
    with np.load(root / "A1" / "phenotype_masks" / f"site-{site}.npz") as saved:
        field_cells = saved["cells"]
    cells, nuclei = ops_engine._ph_field_masks(
        str(root / "A1" / "phenotype_masks" / f"site-{site}.npz"),
        ops_engine._ph_rescue_path(str(root), "A1", site))
    assert not (field_cells == label).any() and (cells == label).sum() > 0
    assert (nuclei == label).sum() > 0
    kept = field_cells > 0
    assert np.array_equal(cells[kept], field_cells[kept].astype(np.int32))
    both = ops_engine._ph_source_masks(
        (str(root / "A1" / "phenotype_masks" / f"site-{site}.npz"),
         ops_engine._ph_rescue_path(str(root), "A1", site)))
    assert np.array_equal(both[0], cells) and np.array_equal(both[1], nuclei)


@pytest.mark.parametrize("save", [True, False])
def test_a_rescued_cell_gets_a_crop(rescued_well, monkeypatch, save):
    from spacr.crop_store import read_commit, read_crops

    root, site, label = rescued_well
    stack = np.full((200, 200, 2), float(site + 1), np.float32)
    monkeypatch.setattr(ops_engine, "_ph_read_field",
                        lambda files, channels, unreadable, secondary=None: stack)
    task = {"site": site, "files": {"DAPI": "a.tif"}, "channels": ("DAPI", "GFP"),
            "crop_channels": ("DAPI", "GFP"),
            "mask_path": str(root / "A1" / "phenotype_masks" / f"site-{site}.npz"),
            "rescue_mask_path": ops_engine._ph_rescue_path(str(root), "A1", site),
            "labels": {label: ("linked", 900)}, "size": 32, "flat_folder": None,
            "masks": True, "secondary": None, "plate": PLATE, "well": "A1",
            "crop_format": "ome-zarr", "save": save}
    result = ops_engine._ph_crop_field(task)
    source = {"read": {"channels": ["DAPI", "GFP"], "crop_channels": ["DAPI", "GFP"],
                       "flat_folder": None, "flat_mean_one": False},
              "sites": {str(site): {"files": task["files"], "secondary": None,
                                    "mask_path": task["mask_path"],
                                    "rescue_mask_path": task["rescue_mask_path"]}}}
    project = str(root / ("crops_saved" if save else "crops_streamed"))
    ops_engine._ph_write_crop_pool(project, PLATE, "A1", [result], ("DAPI", "GFP"), 2,
                                   {} if save else {"streamed": True},
                                   source=None if save else source)
    rows = read_commit(project, PLATE, "A1", "cell")["rows"]
    assert [int(r["object_label"]) for r in rows] == [label]
    (pixels, mask), = read_crops(project, rows)
    assert pixels.shape == (2, 32, 32)
    assert mask.any(), "the crop's mask is the rescued cell"
    # Cut from the nearest field's own pixels (field s reads as s + 1).
    assert np.all(pixels[:, mask > 0] == site + 1)


def test_a_rescued_cell_gets_a_cell_cycle_call(tmp_path):
    """The phase on a well whose last cells are in the rescued table equals
    the phase on the same cells in the per-copy table."""
    from spacr import ops_cell_cycle as cc
    from spacr.ops_store import read_table
    from tests.test_ops_cell_cycle_990 import PLATE as CC_PLATE, _base, _cells

    base = _base(tmp_path)
    out = {}
    for name in ("one_table", "rescued"):
        destination = tmp_path / name
        destination.mkdir()
        for well, rows in _cells().groupby("well"):
            rows = rows.drop(columns=["well", "stage", "true_phase"]).reset_index(drop=True)
            main, extra = (rows, rows.iloc[:0]) if name == "one_table" or well != "A1" \
                else (rows.iloc[:-5], rows.iloc[-5:])
            main.to_parquet(ops_engine._ph_cells_path(str(destination), well), index=False)
            if len(extra):
                extra.assign(owner_status="rescued", rescue_source_field=0,
                             rescue_source_label=1).to_parquet(
                    ops_engine._ph_rescued_path(str(destination), well), index=False)
        settings = {"ops_cell_cycle": "DNA", "ops_cell_cycle_base_model": base,
                    "nucleus_channel": "dapi"}
        db = str(destination / "measurements.db")
        cc.run_cell_cycle_phase(db, CC_PLATE, ["A1", "A2"], settings,
                                str(destination), permutations=20)
        out[name] = read_table(db, "ops_cell_cycle")
    assert len(out["rescued"]) == len(out["one_table"])
    pd.testing.assert_frame_equal(out["one_table"], out["rescued"])


def test_a_rescued_cell_appears_in_the_field_inspection(rescued_well):
    from spacr.ops_run_infra import _paths, inspect_fields

    root, site, _label = rescued_well
    assert _paths(str(root), "A1")["rescued"] == ops_engine._ph_rescued_path(str(root), "A1")
    found = inspect_fields(str(root), "A1", _settings(), fields=[0, 1])
    by_field = {f["field"]: f for f in found["phenotype"]}
    assert by_field[site]["rescued_cells"] == 1
    assert by_field[1 - site]["rescued_cells"] == 0


def test_a_rescued_cell_appears_in_ops_live(rescued_well, tmp_path):
    from spacr import ops_live
    from spacr.ops_store import write_table

    root, _site, _label = rescued_well
    db = str(root / "measurements.db")
    write_table(db, "ops_objects", pd.DataFrame({
        "plate": PLATE, "well": "A1", "object_id": [1], "centroid_y": [10.0],
        "centroid_x": [10.0]}))
    write_table(db, "ops_barcodes", pd.DataFrame({
        "plate": PLATE, "well": "A1", "object_id": [1], "barcode": ["x"],
        "mapped_guide": ["AAAA"]}))
    live = tmp_path / "live"
    live.mkdir()
    ctx = types.SimpleNamespace(folder=live, well="A1", test_root=None,
                                settings={"dst_root": str(root)})
    live_db = str(live / "measurements.db")
    used = ops_live._aggregation_inputs(ctx, live_db, PLATE)
    assert used["kind"] == "run"
    copied = ops_engine._ph_rescued_path(str(live), "A1")
    assert os.path.isfile(copied)
    assert open(copied, "rb").read() == open(
        ops_engine._ph_rescued_path(str(root), "A1"), "rb").read()
    cells = ops_engine._ph_read_cell_parts(ops_engine._ph_cell_parts(str(live), "A1"),
                                           ["site", "label"])
    rescued = pd.read_parquet(copied)
    assert set(zip(rescued["site"], rescued["label"])) <= set(
        zip(cells["site"], cells["label"]))
