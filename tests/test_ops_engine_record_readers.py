"""Small readers and rewriters of spacr.ops_engine with their fallbacks (synthetic data only)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from spacr import crop_store
from spacr import ops_engine as engine
from spacr import ops_field_store


def _report(folder, version):
    folder.mkdir(parents=True)
    (folder / "ops_report.json").write_text(
        json.dumps({"provenance": {"software": {"cellpose": version}}}), encoding="utf-8")


def _zarr_root(path, version):
    path.mkdir(parents=True)
    (path / "zarr.json").write_text(
        json.dumps({"attributes": {"spacr": {"software": {"cellpose": version}}}}), encoding="utf-8")


def test_recorded_cellpose_versions_come_from_reports_the_plate_store_and_mask_stores(tmp_path, monkeypatch):
    run = tmp_path / "run"
    _report(run / "A1", "4.0.1")
    bad = run / "B2"
    bad.mkdir()
    (bad / "ops_report.json").write_text("{not json", encoding="utf-8")
    _report(run / "C3", "")
    _zarr_root(run / "A1" / "phenotype_masks" / "s1.ome.zarr", "4.0.2")
    (run / "A1" / "phenotype_masks" / "s2.ome.zarr").mkdir()
    (run / "fov.ome.zarr").mkdir()
    monkeypatch.setattr(ops_field_store, "read_provenance",
                        lambda held: {"A1": {"software": {"cellpose": "4.0.3"}},
                                      "B2": {"software": {}}})
    found = engine._recorded_cellpose_versions(str(run))
    assert found == {
        str(run / "A1" / "ops_report.json"): "4.0.1",
        str(run / "fov.ome.zarr"): "4.0.3",
        str(run / "A1" / "phenotype_masks" / "s1.ome.zarr"): "4.0.2",
    }


def test_recorded_cellpose_versions_of_an_empty_folder_is_empty(tmp_path):
    assert engine._recorded_cellpose_versions(str(tmp_path)) == {}


def _reads(sites, ys):
    rows = []
    for site, y in zip(sites, ys):
        rows += [{"site": site, "read_id": 1, "cycle": c, "y": y, "x": 5.0, "base": "A"}
                 for c in (1, 2)]
    return pd.DataFrame(rows)


def test_refill_reads_returns_the_new_reads_when_none_are_stored(monkeypatch):
    new = _reads([1], [4.0])
    monkeypatch.setattr(engine, "_well_rows", lambda *a: None)
    assert engine._refill_reads("db", new, "P", "A1", [1]) is new


def test_refill_reads_keeps_other_fields_and_renumbers_every_read(monkeypatch):
    stored = _reads([1, 2], [9.0, 1.0])
    new = _reads([2], [5.0])
    monkeypatch.setattr(engine, "_well_rows", lambda *a: stored)
    merged = engine._refill_reads("db", new, "P", "A1", [2])
    first = merged.drop_duplicates("read_id").set_index("read_id")
    # ordered by y: refilled field 2 (y 5) comes before the kept field 1 (y 9)
    assert first.loc[1, ["site", "y"]].tolist() == [2, 5.0]
    assert first.loc[2, ["site", "y"]].tolist() == [1, 9.0]
    assert list(merged["cycle"]) == [1, 2, 1, 2]


def test_refill_reads_of_nothing_stored_and_nothing_new_is_empty(monkeypatch):
    stored = _reads([1], [9.0])
    monkeypatch.setattr(engine, "_well_rows", lambda *a: stored)
    merged = engine._refill_reads("db", stored.iloc[:0], "P", "A1", [1])
    assert merged.empty


def _cells_table(path, flags):
    table = pa.table({"label": pa.array(range(len(flags)), pa.int64()),
                      "rescue_source_field": pa.array(flags, pa.int64())})
    pq.write_table(table, path, row_group_size=2)


def test_drop_embedded_rescues_leaves_a_table_without_the_column_alone(tmp_path):
    path = str(tmp_path / "t.parquet")
    pq.write_table(pa.table({"label": [1, 2]}), path)
    assert engine._ph_drop_embedded_rescues(path) == 0
    assert pq.read_table(path).num_rows == 2


def test_drop_embedded_rescues_leaves_a_table_with_only_empty_values_alone(tmp_path):
    path = str(tmp_path / "t.parquet")
    _cells_table(path, [None, None, None])
    assert engine._ph_drop_embedded_rescues(path) == 0
    assert pq.read_table(path).num_rows == 3


def test_drop_embedded_rescues_rewrites_the_table_without_the_rescued_rows(tmp_path):
    path = str(tmp_path / "t.parquet")
    _cells_table(path, [None, 7, None, 8, None])
    assert engine._ph_drop_embedded_rescues(path) == 2
    assert pq.read_table(path).column("label").to_pylist() == [0, 2, 4]


def test_crop_box_cuts_the_cell_with_a_mask_marking_its_nucleus():
    image = np.arange(2 * 12 * 12, dtype=np.uint16).reshape(2, 12, 12)
    cells = np.zeros((12, 12), np.int32)
    cells[3:7, 4:8] = 5
    nuclei = np.zeros((12, 12), np.int32)
    nuclei[4:6, 5:7] = 5
    cut = crop_store.cut_crops(image, cells, margin=1)[0]
    crop, mask, centre, edge, box = engine._ph_crop_box(cut, nuclei, 5, True)
    assert crop.shape == (2, 6, 6) and edge == 0
    assert centre == (4, 5)  # the centroid 4.5, 5.5 is rounded in crop coordinates, half to even
    assert (mask == 2).sum() == 4 and (mask == 1).sum() == 12
    assert box["bbox_y0"] == 2 and box["bbox_x1"] == 9
    _, no_mask, _, _, _ = engine._ph_crop_box(cut, nuclei, 5, False)
    assert no_mask is None


def test_transfer_mask_moves_a_mask_between_fields_of_one_frame():
    identity = (1.0, np.eye(2), np.zeros(2))
    source = np.zeros((10, 10), bool)
    source[2:4, 3:5] = True
    out, inside = engine._ph_transfer_mask(source, identity, identity, (10, 10))
    assert inside and out.sum() == 4 and out[2:4, 3:5].all()


def test_transfer_mask_of_a_mask_outside_the_target_field_is_empty():
    source = np.zeros((10, 10), bool)
    source[2:4, 3:5] = True
    far = (1.0, np.eye(2), np.array([500.0, 500.0]))
    out, inside = engine._ph_transfer_mask(source, (1.0, np.eye(2), np.zeros(2)), far, (10, 10))
    assert not inside and not out.any() and out.shape == (10, 10)
