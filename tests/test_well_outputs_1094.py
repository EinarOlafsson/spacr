"""Item 1094: the public per-well output API, old and one-store layouts."""
from __future__ import annotations

import multiprocessing as mp
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("zarr")

from spacr import ops_field_store as fs
from spacr import store
from spacr.image_store import PlateWriter
from spacr.ops_store import _store_project, _write_well, _stored

PLATE = "P1"


def _frame(plate, well, n=3):
    return pd.DataFrame({"plate": plate, "well": well, "site": range(n),
                         "label": range(n), "value": np.arange(n, dtype=float)})


def _tables(dst, wells):
    db = os.path.join(dst, "measurements.db")
    for well in wells:
        for table in ("ops_sbs_cells", "ops_reads", "ops_barcodes"):
            fr = _frame(PLATE, well)
            fr["object_id"] = range(len(fr))
            _write_well(db, table, fr, PLATE, well)


def _plate_labels(dst, wells):
    writer = PlateWriter(dst, PLATE, store_path=fs.plate_store_path(str(dst)), shards=True)
    for well in wells:
        for site in (1, 2):
            writer.commit_labels(well, site, {"nuclei": np.full((8, 8), site, np.uint32)},
                                 set_name="final", record={"options_digest": "d"})
    return writer


def _old_masks(dst, wells):
    for well in wells:
        folder = dst / well / "phenotype_masks"
        folder.mkdir(parents=True)
        np.savez(folder / "site-1.npz", nuclei=np.ones((4, 4), np.uint32))


def _crops(dst, wells):
    for well in wells:
        (dst / "crop.ome.zarr" / f"plate={PLATE}" / f"well={well}" / "cell").mkdir(parents=True)


def _kinds(dst, well):
    return {k for k, _ in store.well_outputs(str(dst), PLATE, well)}


@pytest.mark.parametrize("layout", ["old", "plate"])
def test_lists_every_kind_and_drops_one(tmp_path, layout):
    wells = ["B03", "B04"]
    if layout == "old":
        _old_masks(tmp_path, wells)
    else:
        _plate_labels(tmp_path, wells)
    _tables(str(tmp_path), wells)
    _crops(tmp_path, wells)
    assert _kinds(tmp_path, "B03") == {"masks", "sbs_cells", "decode", "crops"}
    assert [loc for k, loc in store.well_outputs(str(tmp_path), PLATE, "B03", "decode")] \
        == ["barcodes", "reads"]
    assert store.well_outputs(str(tmp_path), PLATE, "B03", "ph_tables") == []
    before = {w: store.well_outputs(str(tmp_path), PLATE, w) for w in wells}
    for kind in ("masks", "sbs_cells", "decode", "crops"):
        store.drop_well_outputs(str(tmp_path), PLATE, "B03", kind)
        assert store.well_outputs(str(tmp_path), PLATE, "B03", kind) == []
        assert store.well_outputs(str(tmp_path), PLATE, "B04") == before["B04"]
    assert store.well_outputs(str(tmp_path), PLATE, "B03") == []
    assert _kinds(tmp_path, "B04") == {"masks", "sbs_cells", "decode", "crops"}


def test_drop_one_kind_keeps_other_kinds(tmp_path):
    _plate_labels(tmp_path, ["B03"])
    _tables(str(tmp_path), ["B03"])
    store.drop_well_outputs(str(tmp_path), PLATE, "B03", "sbs_cells")
    assert _kinds(tmp_path, "B03") == {"masks", "decode"}
    store.drop_well_outputs(str(tmp_path), PLATE, "B03", "masks")
    assert _kinds(tmp_path, "B03") == {"decode"}
    with pytest.raises(ValueError):
        store.well_outputs(str(tmp_path), PLATE, "B03", "nope")


def test_ph_tables_kind(tmp_path):
    db = os.path.join(str(tmp_path), "measurements.db")
    for well in ("B03", "B04"):
        for table in ("cell", "nucleus", "ops_funnel_P1"):
            fr = _frame(PLATE, well)
            fr["object_key"] = range(len(fr))
            _write_well(db, "ops_funnel_P1" if table == "ops_funnel_P1" else "ops_phenotype",
                        fr, PLATE, well)
    assert ("ph_tables", "funnel_P1") in store.well_outputs(str(tmp_path), PLATE, "B03")
    store.drop_well_outputs(str(tmp_path), PLATE, "B03", "ph_tables")
    assert store.well_outputs(str(tmp_path), PLATE, "B03", "ph_tables") == []
    assert ("ph_tables", "funnel_P1") in store.well_outputs(str(tmp_path), PLATE, "B04")


def _dropper(dst, ready, done):
    ready.wait(30)
    store.drop_well_outputs(dst, PLATE, "A01", "masks")
    store.drop_well_outputs(dst, PLATE, "A01", "sbs_cells")
    done.set()


def _writer(dst, ready, done, wells):
    ready.wait(30)
    plate = PlateWriter(dst, PLATE, store_path=fs.plate_store_path(dst), shards=True)
    db = os.path.join(dst, "measurements.db")
    for well in wells:
        for site in (1, 2, 3):
            plate.commit_labels(well, site, {"nuclei": np.ones((8, 8), np.uint32)},
                                set_name="final", record={"options_digest": "d"})
        _write_well(db, "ops_sbs_cells", _frame(PLATE, well), PLATE, well)
    done.set()


def test_two_processes_drop_one_well_while_another_writes_another(tmp_path):
    dst = str(tmp_path)
    _plate_labels(tmp_path, ["A01"])
    _tables(dst, ["A01"])
    ctx = mp.get_context("spawn")
    ready, d1, d2 = ctx.Event(), ctx.Event(), ctx.Event()
    wells = [f"B{n:02d}" for n in range(1, 7)]
    procs = [ctx.Process(target=_dropper, args=(dst, ready, d1)),
             ctx.Process(target=_writer, args=(dst, ready, d2, wells))]
    for p in procs:
        p.start()
    ready.set()
    for p in procs:
        p.join(120)
        assert p.exitcode == 0
    assert {k for k, _ in store.well_outputs(dst, PLATE, "A01")} == {"decode"}
    for well in wells:
        assert {k for k, _ in store.well_outputs(dst, PLATE, well)} == {"masks", "sbs_cells"}
        assert len(fs.committed_label_fields(fs.plate_store_path(dst), well)) == 3
        assert (PLATE, well) in (_stored(_store_project(os.path.join(dst, "measurements.db")),
                                         "sbs_cells") or {})


def test_drop_only_keeps_other_locations_of_the_kind(monkeypatch):
    """Item 1125: ``only`` removes just the named locations of a kind."""
    from spacr import well_outputs as wo

    dropped = []
    monkeypatch.setattr(wo, "well_outputs", lambda *a, **k: [
        ("ph_tables", "cell"), ("ph_tables", "image"), ("ph_tables", "cells_P_1")])
    monkeypatch.setattr(wo, "_project", lambda dst: "proj")
    import spacr.store as st
    monkeypatch.setattr(st, "_drop_tables", lambda project, tables, plate, wells: dropped.extend(tables))
    wo.drop_well_outputs("/tmp/x", "P", "1", "ph_tables", only=["cell", "image"])
    assert dropped == ["cell", "image"]
