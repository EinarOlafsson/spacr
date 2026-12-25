"""Mask overlay, overlap kind and image-row replacement of spacr.ops_engine (synthetic data only)."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from spacr import ops_engine as engine
from spacr import store
from spacr.tabular import read_table, write_database

_IDENTITY = (1.0, np.eye(2), np.zeros(2))


def _masks(path, cells, nuclei):
    np.savez(path, cells=cells, nuclei=nuclei)
    return str(path)


def test_field_masks_lay_rescued_cells_over_the_masks(tmp_path):
    cells = np.zeros((4, 4), np.int16)
    cells[0, 0] = 1
    nuclei = np.zeros((4, 4), np.int16)
    base = _masks(tmp_path / "m.npz", cells, nuclei)
    rescue = _masks(tmp_path / "r.npz", np.pad(np.full((1, 1), 9), ((2, 1), (2, 1))), np.zeros((4, 4)))
    got_cells, got_nuclei = engine._ph_field_masks((base, rescue))
    assert got_cells.dtype == np.int32 and got_cells[0, 0] == 1 and got_cells[2, 2] == 9
    assert not got_nuclei.any()
    plain, _ = engine._ph_field_masks(base, str(tmp_path / "absent.npz"))
    assert plain[2, 2] == 0


def test_field_masks_refuse_a_rescue_of_another_shape(tmp_path):
    base = _masks(tmp_path / "m.npz", np.zeros((4, 4)), np.zeros((4, 4)))
    rescue = _masks(tmp_path / "r.npz", np.zeros((3, 3)), np.zeros((3, 3)))
    with pytest.raises(ValueError, match=r"cells \(3, 3\) does not match the field's \(4, 4\)"):
        engine._ph_field_masks(base, rescue)


def _label_square(shape, labelled):
    out = np.zeros(shape, np.int32)
    for value, (y0, y1, x0, x1) in labelled.items():
        out[y0:y1, x0:x1] = value
    return out


def test_overlap_kind_is_overlap_when_the_moved_cell_covers_no_cell():
    there = np.zeros((10, 10), np.int32)
    moved = np.zeros((10, 10), bool)
    moved[2:4, 2:4] = True
    assert engine._ph_overlap_kind(moved, there, there, _IDENTITY, _IDENTITY) == ("overlap", 0)


def test_overlap_kind_names_a_cell_cut_in_two_as_merged():
    there = _label_square((10, 12), {4: (2, 6, 1, 11)})
    here = _label_square((10, 12), {1: (2, 6, 1, 6), 2: (2, 6, 6, 11)})
    moved = np.zeros((10, 12), bool)
    moved[2:6, 1:6] = True
    assert engine._ph_overlap_kind(moved, there, here, _IDENTITY, _IDENTITY) == ("merged", 4)


def test_overlap_kind_names_one_cell_segmented_twice_as_relink_and_a_partial_cover_as_overlap():
    there = _label_square((10, 10), {4: (2, 6, 2, 6)})
    here = _label_square((10, 10), {1: (2, 6, 2, 6)})
    moved = np.zeros((10, 10), bool)
    moved[2:6, 2:6] = True
    assert engine._ph_overlap_kind(moved, there, here, _IDENTITY, _IDENTITY) == ("relink", 4)
    small = np.zeros((10, 10), bool)
    small[2:3, 2:3] = True
    assert engine._ph_overlap_kind(small, there, here, _IDENTITY, _IDENTITY) == ("overlap", 4)


def test_overlap_kind_reads_the_source_field_by_window_when_given_a_reader():
    there = _label_square((10, 12), {4: (2, 6, 1, 11)})
    here = _label_square((10, 12), {1: (2, 6, 1, 6), 2: (2, 6, 6, 11)})
    moved = np.zeros((10, 12), bool)
    moved[2:6, 1:6] = True
    boxes = []

    def read_here(box):
        boxes.append(box)
        return here, (0, 0)

    kind = engine._ph_overlap_kind(moved, there, None, _IDENTITY, _IDENTITY, read_here=read_here)
    assert kind == ("merged", 4) and len(boxes) == 1


def _frame(images, value):
    return pd.DataFrame({"prcfo": [f"{i}_o1" for i in images], "v": value})


def test_replace_image_rows_replaces_the_rows_of_the_named_images(tmp_path):
    db = str(tmp_path / "m.db")
    write_database(_frame(["a", "b"], 1), db, "t", if_exists="replace")
    engine._st_replace_image_rows(db, "t", _frame(["b"], 2), "b")
    got = read_table(db, table="t", canonicalise=False, report=None)
    assert dict(zip(got["prcfo"], got["v"])) == {"a_o1": 1, "b_o1": 2}


def test_replace_image_rows_with_an_empty_frame_drops_the_rows_of_the_images(tmp_path):
    db = str(tmp_path / "m.db")
    write_database(_frame(["a", "b"], 1), db, "t", if_exists="replace")
    engine._st_replace_image_rows(db, "t", pd.DataFrame(), ["b"])
    got = read_table(db, table="t", canonicalise=False, report=None)
    assert got["prcfo"].tolist() == ["a_o1"]


def test_replace_image_rows_with_an_empty_frame_changes_nothing_for_unknown_images(tmp_path):
    db = str(tmp_path / "m.db")
    write_database(_frame(["a"], 1), db, "t", if_exists="replace")
    engine._st_replace_image_rows(db, "t", pd.DataFrame(), "zz")
    assert read_table(db, table="t", canonicalise=False, report=None)["prcfo"].tolist() == ["a_o1"]
    write_database(pd.DataFrame({"x": [1]}), db, "u", if_exists="replace")
    engine._st_replace_image_rows(db, "u", pd.DataFrame(), "a")
    assert read_table(db, table="u", canonicalise=False, report=None)["x"].tolist() == [1]


def test_replace_image_rows_with_an_empty_frame_and_no_table_writes_nothing(tmp_path):
    db = str(tmp_path / "m.db")
    engine._st_replace_image_rows(db, "t", pd.DataFrame(), "a")
    assert not (tmp_path / "m.db").exists()


def _catalog_with_cell_parts(root, paths):
    conn = duckdb.connect(str(root / store.CATALOG))
    conn.execute("CREATE TABLE spacr_files (table_name TEXT, path TEXT, plate TEXT, well TEXT, kind TEXT)")
    for path in paths:
        conn.execute("INSERT INTO spacr_files VALUES ('cell', ?, 'P', 'A1', 'parquet')", [path])
    conn.close()


def test_stored_mitotic_is_none_without_a_catalog_or_a_usable_part(tmp_path):
    assert engine._ph_stored_mitotic(str(tmp_path), "P", "A1") is None
    _catalog_with_cell_parts(tmp_path, ["gone.parquet", "other.parquet"])
    pq.write_table(pa.table({"object_key": [1, 2]}), str(tmp_path / "other.parquet"))
    assert engine._ph_stored_mitotic(str(tmp_path), "P", "A1") is None


def test_stored_mitotic_reads_the_calls_of_every_part_with_both_columns(tmp_path):
    _catalog_with_cell_parts(tmp_path, ["a.parquet", "b.parquet"])
    pq.write_table(pa.table({"fieldID": ["f7", "f7"], "object_label": [1, 2], "mitotic": [1.0, None]}),
                   str(tmp_path / "a.parquet"))
    pq.write_table(pa.table({"fieldID": ["f8"], "object_label": [3], "mitotic": [0.0]}), str(tmp_path / "b.parquet"))
    got = engine._ph_stored_mitotic(str(tmp_path), "P", "A1")
    from spacr.ops_run_infra import integer_cell_key

    assert got["object_key"].tolist() == integer_cell_key(1, 1, [7, 7, 8], [1, 2, 3]).tolist()
    assert got["mitotic"].tolist()[0] == 1.0 and np.isnan(got["mitotic"].tolist()[1])
    assert got["mitotic"].tolist()[2] == 0.0
