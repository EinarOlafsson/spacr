"""Refusals of the flat-field, mask-pass and crop-pool phases of spacr.ops_engine (synthetic data only)."""
from __future__ import annotations

import json
import os

import pytest

from spacr import crop_store
from spacr import ops_engine as engine


def test_mask_pass_names_the_well_without_masks(tmp_path):
    with pytest.raises(ValueError, match=r"well A1 has no masks in .*A1/phenotype_masks; run ph_segment first"):
        engine._ph_masks("P1", "A1", {}, str(tmp_path))


def test_flatfield_refuses_a_field_list_that_names_fields_without_tiles(tmp_path):
    listing = tmp_path / "fields.json"
    listing.write_text(json.dumps([["A1", 9]]), encoding="utf-8")
    index = {"A1": {1: {1: {"DAPI": "t.tif"}}}}
    with pytest.raises(ValueError, match=r"ops_flatfield_field_list names fields without phenotype tiles: \[\('A1', 9\)\]"):
        engine._ph_flatfield("P1", ["A1"], index, {"ops_flatfield_field_list": str(listing)},
                             str(tmp_path / "run"), str(tmp_path / "m.db"))


def test_flatfield_refuses_a_run_with_no_field_to_build_maps_from(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "_well_rows", lambda *a: None)
    with pytest.raises(ValueError, match="no phenotype field to build flat-field maps from"):
        engine._ph_flatfield("P1", ["A1"], {}, {}, str(tmp_path / "run"), str(tmp_path / "m.db"))


def test_object_flatfield_needs_the_maps_folder_first(tmp_path):
    with pytest.raises(ValueError, match="ph_flatfield_objects needs the maps folder"):
        engine._ph_flatfield_objects("P1", ["A1"], {}, {}, str(tmp_path))


def test_object_flatfield_reuses_finished_maps(tmp_path):
    folder = engine._ph_flat_folder({}, str(tmp_path))
    os.makedirs(folder)
    with open(os.path.join(folder, "flat_info.json"), "w", encoding="utf-8") as handle:
        json.dump({"pending": [], "md5": {"DAPI": "abc"}, "method": {}}, handle)
    got = engine._ph_flatfield_objects("P1", ["A1"], {}, {}, str(tmp_path))
    assert got == {"reused": folder, "md5": {"DAPI": "abc"}}


def test_crop_pool_does_not_replace_the_crops_of_another_source(tmp_path, monkeypatch):
    base = crop_store.class_dir(str(tmp_path), "P1", "A1", "cell")
    base.mkdir(parents=True)
    monkeypatch.setattr(crop_store, "pool_attributes", lambda *a: {"source": "measure"})
    with pytest.raises(ValueError, match="OPS crops would replace another crop source at"):
        engine._ph_write_crop_pool(str(tmp_path), "P1", "A1", [], ["DAPI"], 10, {})
    assert base.exists()


def test_secondary_registration_is_skipped_without_a_second_acquisition(monkeypatch):
    monkeypatch.setattr(engine, "_ph_secondary", lambda settings: None)
    monkeypatch.setattr(engine, "_well_rows", lambda *a: None)
    assert engine._ph_secondary_shifts("db", "P1", "A1", {}, {}) == {
        "skipped": "no second acquisition to register"}
    monkeypatch.setattr(engine, "_ph_secondary", lambda settings: {"registration": "none"})
    assert engine._ph_secondary_shifts("db", "P1", "A1", {}, {}) == {
        "skipped": "no second acquisition to register"}


def test_secondary_registration_needs_the_placed_fields_of_the_well(monkeypatch):
    monkeypatch.setattr(engine, "_ph_secondary", lambda settings: {"registration": "ncc"})
    monkeypatch.setattr(engine, "_well_rows", lambda *a: None)
    with pytest.raises(ValueError, match="well A1 has no ops_phenotype rows in db; run the phenotype phase first"):
        engine._ph_secondary_shifts("db", "P1", "A1", {}, {})


def test_dataset_thresholds_are_skipped_unless_the_mapped_rule_with_decoys_ran(tmp_path):
    got = engine._dataset_thresholds("db", "P1", ["A1"], {}, {}, {}, False, None, str(tmp_path))
    assert list(got) == ["skipped"]
    assert "tunes the rule (a) decode only" in got["skipped"]
    assert "the thresholds stay as entered" in got["skipped"]


def test_dataset_thresholds_are_skipped_when_no_well_kept_its_field_caches(tmp_path, monkeypatch):
    from spacr import ops_decode

    monkeypatch.setattr(ops_decode, "decode_rule", lambda resolved: {"active": True, "decoy_k": 5})
    monkeypatch.setattr(engine, "_cell_rule", lambda settings, library: ("mapped", None))
    got = engine._dataset_thresholds("db", "P1", ["A1"], {}, {}, {}, False, ["guide"], str(tmp_path))
    assert got == {"skipped": "no well of this run stored its field caches"}
