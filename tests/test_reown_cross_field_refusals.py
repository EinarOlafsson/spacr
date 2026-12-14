"""Refusals of ops_engine.reown_cross_field on a run folder that lacks what it reads (synthetic data only)."""
from __future__ import annotations

import pandas as pd
import pytest

from spacr import ops_engine as engine


def _table(path, plates=("P1", "P1")):
    pd.DataFrame({
        "plate": list(plates), "site": [1, 2], "label": [1, 1], "area": [50.0, 40.0],
        "well_y": [10.0, 12.0], "well_x": [10.0, 11.0], "touches_field_edge": [False, True],
        "component": [1, 1], "owner_field": [1, 1], "owner_label": [1, 1],
    }).to_parquet(path)


def test_a_folder_without_ownership_tables_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no ops_cross_field_<well>.parquet in"):
        engine.reown_cross_field(str(tmp_path), dry_run=True)


def test_a_named_well_without_its_table_is_refused(tmp_path):
    with pytest.raises(ValueError, match=r"no ownership table for well A1 at .*ops_cross_field_A1\.parquet"):
        engine.reown_cross_field(str(tmp_path), wells=["A1"], dry_run=True)


def test_a_table_that_holds_two_plates_is_refused(tmp_path):
    _table(tmp_path / "ops_cross_field_A1.parquet", plates=("P1", "P2"))
    with pytest.raises(ValueError, match=r"ops_cross_field_A1\.parquet holds 2 plates; expected 1"):
        engine.reown_cross_field(str(tmp_path), dry_run=True)


def test_a_well_without_phenotype_rows_in_the_run_database_is_refused(tmp_path, monkeypatch):
    _table(tmp_path / "ops_cross_field_A1.parquet")
    monkeypatch.setattr(engine, "_well_rows", lambda *a: None)
    with pytest.raises(ValueError, match="well A1 has no ops_phenotype rows in"):
        engine.reown_cross_field(str(tmp_path), db=str(tmp_path / "m.db"), dry_run=True)


def test_fields_without_a_placement_are_named(tmp_path, monkeypatch):
    _table(tmp_path / "ops_cross_field_A1.parquet")
    monkeypatch.setattr(engine, "_well_rows", lambda *a: pd.DataFrame({"site": [1]}))
    with pytest.raises(ValueError, match=r"well A1: fields \[2\] have no placement in"):
        engine.reown_cross_field(str(tmp_path), db=str(tmp_path / "m.db"), dry_run=True)


def _mask_pass(destination, **columns):
    frame = {"site": [1, 2], "label": [1, 1], **columns}
    pd.DataFrame(frame).to_parquet(destination / "ops_maskpass_A1.parquet")


def _ownership(destination, settings, db="m.db"):
    return engine._ph_cross_field_ownership(str(destination / db), "P1", "A1", settings, str(destination))


def test_ownership_can_be_switched_off():
    assert engine._ph_cross_field_ownership("db", "P1", "A1", {"ops_cross_field_ownership": False}, "d") == {
        "skipped": "ops_cross_field_ownership is off"}


def test_ownership_needs_the_mask_pass_of_the_well(tmp_path):
    with pytest.raises(ValueError, match=r"needs the mask pass of well A1 at .*ops_maskpass_A1\.parquet"):
        _ownership(tmp_path, {})


def test_the_largest_owner_rule_needs_the_cell_sizes_of_the_mask_pass(tmp_path):
    _mask_pass(tmp_path)
    with pytest.raises(ValueError, match="the 'largest' owner rule needs cell_px"):
        _ownership(tmp_path, {"ops_cross_field_rule": "largest"})


def test_ownership_needs_phenotype_rows_for_the_well(tmp_path, monkeypatch):
    _mask_pass(tmp_path, cell_px=[10, 0], rescue_source_field=[None, None])
    monkeypatch.setattr(engine, "_well_rows", lambda *a: None)
    with pytest.raises(ValueError, match="well A1 has no ops_phenotype rows in"):
        _ownership(tmp_path, {"ops_cross_field_rule": "largest"})


def test_a_centroid_rule_needs_the_phenotype_cell_table(tmp_path, monkeypatch):
    _mask_pass(tmp_path)
    monkeypatch.setattr(engine, "_well_rows", lambda *a: pd.DataFrame({"site": [1, 2]}))
    with pytest.raises(ValueError, match=r"needs the phenotype cell table of well A1 at .*"):
        _ownership(tmp_path, {"ops_cross_field_rule": "nearest_centre"})


def test_stored_transforms_refuse_a_well_without_a_placements_record_or_cell_table(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "_ph_owner_transform", lambda record: "identity")
    stored = pd.DataFrame({"site": [1]})
    placed = pd.DataFrame({"site": [1]})
    with pytest.raises(ValueError, match=r"well A1: the ownership table has no placements record .*ops_field_placements_A1"):
        engine._ph_stored_transforms(str(tmp_path), "A1", stored, placed)


def test_stored_transforms_name_the_fields_that_no_placement_explains(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "_ph_owner_transform", lambda record: "identity")
    monkeypatch.setattr(engine, "_ph_refill_frozen", lambda *a, **k: ({}, {}, None))
    stored = pd.DataFrame({"site": [1, 2]})
    placed = pd.DataFrame({"site": [1, 2]})
    cells = pd.DataFrame({"site": [1], "label": [1], "centroid_row": [1.0], "centroid_col": [2.0]})
    with pytest.raises(ValueError, match=r"well A1: fields \[1, 2\] have no placement"):
        engine._ph_stored_transforms(str(tmp_path), "A1", stored, placed, cells=cells)


def test_stitch_route_refuses_a_field_without_a_stage_position():
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="has no stage position for phenotype field 1"):
        engine._merge_stitch_route(pd.DataFrame(), {1: SimpleNamespace(scale=1.0)}, None, {2: (0.0, 0.0)},
                                   {"min_votes": 3}, 5.0)
