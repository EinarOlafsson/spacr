"""Item 1191: a legacy crop project is refused, with a reason, when its records cannot be trusted.

A real Measure run writes a tiny PNG-crop project once; each case copies it,
damages one record in its measurements database the way a hand edit or an old
tool would, and checks that the conversion plan names the problem.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pytest

pytest.importorskip("zarr")

from spacr import ome_zarr_convert as oz
from spacr.crops import MERGED_LAYOUT_SIDECAR
from tests import store_sql
from tests.test_ome_zarr_round_trip_986 import _measure

WHAT = ("merged", "masks", "crops")


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    """One real PNG-crop project written by Measure and made a legacy project."""
    base = tmp_path_factory.mktemp("plans1191")
    project = _measure(base / "png", "png")
    store_sql.to_legacy(project / "measurements" / "measurements.db")
    (project / "merged" / MERGED_LAYOUT_SIDECAR).write_text(json.dumps({
        "version": 1, "intensity_channels": [0, 1],
        "mask_plane_order": ["cell", "nucleus"],
        "mask_dims": {"cell": 2, "nucleus": 3}}), encoding="utf-8")
    return project


@pytest.fixture
def project(measured, tmp_path):
    """A private copy of the measured project with its recorded paths moved along."""
    target = tmp_path / "proj"
    shutil.copytree(measured, target)
    with sqlite3.connect(target / "measurements" / "measurements.db") as connection:
        connection.execute("UPDATE png_list SET png_path = replace(png_path, ?, ?)",
                           (str(measured), str(target)))
    return target


def _sql(project, *statements):
    """Run SQL statements against the project database."""
    with sqlite3.connect(project / "measurements" / "measurements.db") as connection:
        for statement in statements:
            connection.execute(statement)
    sqlite3.connect(project / "measurements" / "measurements.db").close()


def _problems(project):
    """The plan problems for converting every asset."""
    return oz._plan(oz._path(project), project.parent / "out", WHAT)["problems"]


def test_an_undamaged_project_plans_every_crop(project):
    """The control: untouched records plan without a problem."""
    plan = oz._plan(oz._path(project), project.parent / "out", WHAT)
    assert plan["problems"] == []
    assert len(plan["crops"]) == 15


def test_crop_pngs_without_a_database_or_table_are_refused(project):
    """The crop records must exist before PNGs can be converted."""
    _sql(project, "DROP TABLE png_list")
    assert any("no png_list metadata" in p for p in _problems(project))
    shutil.rmtree(project / "measurements")
    assert any("no measurements database" in p for p in _problems(project))


def test_an_existing_crop_index_blocks_replacement(project):
    """An empty index is replaceable; one with rows is not."""
    _sql(project, "CREATE TABLE ssCell_Crops (crop_key TEXT)")
    assert _problems(project) == []
    _sql(project, "INSERT INTO ssCell_Crops VALUES ('x')")
    assert any("already has a crop-store index" in p for p in _problems(project))


def test_conflicting_saved_crop_policies_block_the_plan(project):
    """Two runs that disagreed on the margin leave no safe policy."""
    settings = project / "settings"
    (settings / "measure_crop_settings.csv").write_text(
        "Key,Value\ncrop_margin_px,1\n", encoding="utf-8")
    (settings / "measure_settings.csv").write_text(
        "Key,Value\ncrop_margin_px,2\n", encoding="utf-8")
    assert any("policies conflict" in p for p in _problems(project))


@pytest.mark.parametrize("statement,message", [
    ("UPDATE png_list SET rowID = NULL WHERE _rowid_ = 1", "plate, row, column and field"),
    ("UPDATE png_list SET nucleus_id = 'o2' WHERE _rowid_ = 1", "ambiguous"),
    ("UPDATE png_list SET png_path = (SELECT png_path FROM png_list WHERE _rowid_ = 2) "
     "WHERE _rowid_ = 1", "reuse one PNG path"),
    ("UPDATE png_list SET cell_id = 'o0' WHERE cell_id IS NOT NULL AND _rowid_ = 1",
     "positive object label"),
    ("UPDATE png_list SET plateID = 'ghost' WHERE _rowid_ = 1", "no matching merged field"),
    ("UPDATE cell SET object_label = 0 WHERE _rowid_ = 1", "ambiguous labels"),
    ("DELETE FROM cell WHERE _rowid_ = 1", "absent from its object measurement table"),
])
def test_a_damaged_crop_record_is_named(project, statement, message):
    """Each damaged record produces a problem that says what to restore."""
    _sql(project, statement)
    assert any(message in p for p in _problems(project))


def test_an_object_table_that_is_missing_is_tolerated(project):
    """Without an object table the crop rows alone describe the objects."""
    _sql(project, "DROP TABLE cell")
    assert not [p for p in _problems(project) if "object measurement table" in p]


@pytest.mark.parametrize("column,first,second,message", [
    ("annotation", "'a'", "'b'", "disagree in annotation"),
    ("object_id", "''", "''", "nonempty unique string"),
    ("object_id", "'dup'", "'dup'", "not unique"),
    ("offset", "1", "1", "reserved crop-store columns"),
    ("timepoint", "1", "1", "Timed crop identities"),
    ("class_score", "'abc'", "'abc'", "native scalar type"),
    ("n_pathogens", "'1.5'", "'1.5'", "native scalar type"),
])
def test_extra_crop_columns_are_checked(project, column, first, second, message):
    """Added columns may not clash with the object table, the store schema or each other."""
    statements = [f"ALTER TABLE png_list ADD COLUMN {column}",
                  f"UPDATE png_list SET {column} = {first} WHERE _rowid_ = 1",
                  f"UPDATE png_list SET {column} = {second} WHERE _rowid_ = 2"]
    if column == "annotation":
        statements = [f"ALTER TABLE png_list ADD COLUMN {column}",
                      f"ALTER TABLE cell ADD COLUMN {column}",
                      f"UPDATE png_list SET {column} = {first}",
                      f"UPDATE cell SET {column} = {second}"]
    _sql(project, *statements)
    assert any(message in p for p in _problems(project))


def test_a_scalar_count_and_a_parent_label_are_converted(project):
    """Text counts and a parent label spelled as an id become numbers."""
    _sql(project,
         "ALTER TABLE png_list ADD COLUMN n_pathogens",
         "UPDATE png_list SET n_pathogens = '2'",
         "ALTER TABLE png_list ADD COLUMN parent_cell_id",
         "UPDATE png_list SET parent_cell_id = 'o1'",
         "ALTER TABLE png_list ADD COLUMN class_score",
         "UPDATE png_list SET class_score = '0.5'")
    plan = oz._plan(oz._path(project), project.parent / "out", WHAT)
    assert plan["problems"] == []
    assert {record["metadata"]["n_pathogens"] for record in plan["crops"]} == {2}
    assert {record["metadata"]["class_score"] for record in plan["crops"]} == {0.5}
    assert {record["metadata"]["parent_cell_id"] for record in plan["crops"]} == {1}


def _contract_inputs(tmp_path):
    """A source row, field entry and project root that prove a raw masked PNG recipe."""
    folder = tmp_path / "cell_png"
    folder.mkdir()
    metadata = {"png_path": str(folder / "a.png"), "crop_intensity": "raw",
                "crop_format": 4, "use_bounding_box": False, "png_size": [8, 8],
                "png_channel_mapping": {"r": 0, "g": 1, "b": None},
                "dialate_pngs": False, "illumination_correction": None}
    entry = {"layout": {"intensity_channels": [0, 1]}, "legacy_png_settings": {},
             "image": {"dtype": "<u2", "shape": [2, 9, 11], "sha256": "x"}}
    return tmp_path, metadata, entry


def test_a_raw_masked_png_recipe_is_proven(tmp_path):
    """Explicit raw, masked, undilated provenance yields a regenerable recipe."""
    src, metadata, entry = _contract_inputs(tmp_path)
    contract = oz._legacy_png_contract(src, metadata, "cell", entry)
    assert contract["method"] == "masked_centroid_raw"
    assert contract["png_size"] == [8, 8] and contract["shape"] == [8, 8, 3]
    metadata["png_channel_mapping"] = {"r": 0, "g": 0, "b": 0}
    assert oz._legacy_png_contract(src, metadata, "cell", entry)["shape"] == [8, 8, 1]
    del metadata["png_channel_mapping"]
    metadata["png_dims"] = [0, 1]
    assert oz._legacy_png_contract(src, metadata, "cell", entry) is not None
    metadata["png_size"] = 8
    assert oz._legacy_png_contract(src, metadata, "cell", entry)["png_size"] == [8, 8]


@pytest.mark.parametrize("change", [
    {"crop_intensity": "normalized"},
    {"illumination_correction": True},
    {"flat_field_sha256": "abc"},
    {"png_path": None},
    {"crop_format": 3},
    {"use_bounding_box": True},
    {"use_bounding_box": None},
    {"dialate_pngs": True},
    {"png_size": [8]},
    {"png_size": [0, 8]},
    {"png_channel_mapping": "bad"},
    {"png_channel_mapping": {"r": True}},
    {"png_channel_mapping": {"r": 7}},
    {"png_channel_mapping": None, "png_dims": None},
])
def test_a_png_recipe_that_cannot_be_proven_is_left_unproven(tmp_path, change):
    """Any missing or contradictory provenance leaves the PNG as legacy-only."""
    src, metadata, entry = _contract_inputs(tmp_path)
    metadata.update(change)
    assert oz._legacy_png_contract(src, metadata, "cell", entry) is None


def test_a_png_recipe_needs_a_consistent_field_and_settings(tmp_path):
    """The field layout, its dtype and the saved settings must support the recipe."""
    src, metadata, entry = _contract_inputs(tmp_path)
    for layout in ({}, {"intensity_channels": [0, 0]}, {"intensity_channels": [True]}):
        assert oz._legacy_png_contract(src, metadata, "cell", {**entry, "layout": layout}) is None
    assert oz._legacy_png_contract(src, metadata, "cell", {**entry, "image": None}) is None
    assert oz._legacy_png_contract(
        src, metadata, "cell", {**entry, "image": {"dtype": "<f4"}}) is None
    assert oz._legacy_png_contract(
        src, metadata, "cell", {**entry, "legacy_png_settings": None}) is None
    assert oz._legacy_png_contract(
        src, metadata, "cell", {**entry, "legacy_png_settings": {"png_size": [4, 4]}}) is None


def test_a_png_recipe_reads_the_crop_folder_marker(tmp_path):
    """A folder marker that records a migration or a box mask rules the recipe out."""
    from spacr.crops import CROP_FORMAT_SIDECAR

    src, metadata, entry = _contract_inputs(tmp_path)
    sidecar = tmp_path / "cell_png" / CROP_FORMAT_SIDECAR
    sidecar.write_text("not json", encoding="utf-8")
    assert oz._legacy_png_contract(src, metadata, "cell", entry) is None
    sidecar.write_text(json.dumps({"spacr_crop_format": 4, "mask_mode": "masked",
                                   "migration": "x"}), encoding="utf-8")
    assert oz._legacy_png_contract(src, metadata, "cell", entry) is None
    sidecar.write_text(json.dumps({"spacr_crop_format": 4, "mask_mode": "boxed"}),
                       encoding="utf-8")
    assert oz._legacy_png_contract(src, metadata, "cell", entry) is None
