"""Table readers of spacr.ops_engine and their refusals (synthetic data only)."""
from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from spacr import ops_engine as engine
from spacr import ops_store


def _part(path, sites=(1, 1, 2, 3), with_site=True):
    data = {"v": list(range(len(sites))), "w": [10 * i for i in range(len(sites))]}
    if with_site:
        data["site"] = list(sites)
    pq.write_table(pa.table(data), str(path), row_group_size=2)
    return str(path)


def test_genotype_frame_reads_a_file_whole_or_by_the_columns_it_has(tmp_path):
    path = tmp_path / "g.csv"
    pd.DataFrame({"a": [1], "b": [2]}).to_csv(path, index=False)
    assert list(engine._ph_genotype_frame("db", "P", str(path)).columns) == ["a", "b"]
    parquet = tmp_path / "g.parquet"
    pd.DataFrame({"a": [1], "b": [2]}).to_parquet(parquet)
    got = engine._ph_genotype_frame("db", "P", str(parquet), columns=["b", "missing"])
    assert list(got.columns) == ["b"]


def test_genotype_frame_is_none_for_a_name_that_is_neither_a_file_nor_a_cells_table():
    assert engine._ph_genotype_frame("db", "P", "no_such_thing") is None


def test_genotype_frame_reads_a_cells_table_of_the_store_by_columns(monkeypatch):
    frame = pd.DataFrame({"a": [1], "b": [2]})
    monkeypatch.setattr(ops_store, "_read_rows", lambda db, name: frame)
    assert list(engine._ph_genotype_frame("db", "P", "ops_cells_P", columns=["b", "z"]).columns) == ["b"]
    assert engine._ph_genotype_frame("db", "P", "ops_cells_P") is frame


def test_decoded_wells_are_the_wells_asked_for_or_those_with_barcodes(monkeypatch):
    assert engine._decoded_wells("db", "P", ["b2", "a1"]) == ["A1", "B2"]
    monkeypatch.setattr(ops_store, "row_count", lambda db, table: 3)
    monkeypatch.setattr(ops_store, "read_table", lambda db, table: pd.DataFrame(
        {"plate": ["P", "P", "Q"], "well": ["B2", "A1", "C3"]}))
    assert engine._decoded_wells("db", "P", None) == ["A1", "B2"]


def test_decoded_wells_refuse_a_database_without_barcodes(monkeypatch):
    monkeypatch.setattr(ops_store, "row_count", lambda db, table: None)
    with pytest.raises(ValueError, match="no ops_barcodes in db; run the decode phase"):
        engine._decoded_wells("db", "P", None)


def test_cell_parts_give_only_the_asked_columns_in_chunks(tmp_path):
    path = _part(tmp_path / "a.parquet")
    frames = list(engine._ph_iter_cell_parts([path], ["v", "absent"], chunk_rows=1))
    assert [list(f.columns) for f in frames] == [["v"]] * 4
    assert pd.concat(frames)["v"].tolist() == [0, 1, 2, 3]


def test_a_cell_part_without_a_wanted_column_gives_a_frame_of_its_row_count(tmp_path):
    path = _part(tmp_path / "a.parquet")
    frames = list(engine._ph_iter_cell_parts([path], ["absent"]))
    assert len(frames) == 1 and len(frames[0]) == 4 and frames[0].shape[1] == 0


def test_cell_parts_are_cut_to_the_sites_asked_for(tmp_path):
    path = _part(tmp_path / "a.parquet")
    got = pd.concat(list(engine._ph_iter_cell_parts([path], ["v"], sites=[2, 3])))
    assert got["v"].tolist() == [2, 3]
    only_rows = list(engine._ph_iter_cell_parts([path], ["absent"], sites=[1]))
    assert [len(f) for f in only_rows] == [2]


def test_cell_parts_of_a_site_that_is_in_no_row_give_one_empty_frame(tmp_path):
    path = _part(tmp_path / "a.parquet", sites=(1, 1, 2, 2))
    frames = list(engine._ph_iter_cell_parts([path], ["v"], sites=[2], chunk_rows=10))
    assert pd.concat(frames)["v"].tolist() == [2, 3]
    none = list(engine._ph_iter_cell_parts([path], ["v"], sites=[9]))
    assert len(none) == 1 and none[0].empty and list(none[0].columns) == ["v"]


def test_cell_parts_refuse_a_site_choice_on_a_part_without_a_site_column(tmp_path):
    path = _part(tmp_path / "a.parquet", with_site=False)
    with pytest.raises(ValueError, match="has no site column to choose fields by"):
        list(engine._ph_iter_cell_parts([path], ["v"], sites=[1]))
