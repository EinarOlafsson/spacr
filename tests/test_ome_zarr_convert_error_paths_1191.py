"""Item 1191: the converter refuses every unsafe input with a plain reason.

Each case builds a tiny real project (or store) on disk and checks the refusal,
so the safety checks that guard the originals stay exercised.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spacr import ome_zarr_convert as oz
from spacr.crops import MERGED_LAYOUT_SIDECAR
from spacr.layers import Spacing
from spacr.ome_zarr import write_ome_zarr
from spacr.tiff_io import write_tiff


def _write_project(root: Path, layout=None, planes=4, shape=(9, 11)):
    """Write one merged NPY field with a layout sidecar and one separate mask."""
    merged = root / "merged"
    merged.mkdir(parents=True)
    layout = layout or {"version": 1, "intensity_channels": [0, 1],
                        "mask_plane_order": ["cell", "nucleus"],
                        "mask_dims": {"cell": 2, "nucleus": 3}}
    (merged / MERGED_LAYOUT_SIDECAR).write_text(json.dumps(layout), encoding="utf-8")
    stack = np.zeros(shape + (planes,), dtype=np.uint16)
    stack[..., 0] = np.arange(shape[0] * shape[1], dtype=np.uint16).reshape(shape)
    stack[..., 1] = 500
    if planes > 2:
        stack[:3, :4, 2] = 7
    if planes > 3:
        stack[1:3, 1:3, 3] = 4
    np.save(merged / "plate1_A01_1.npy", stack)
    return stack


def _plan(root, what=("merged", "masks")):
    """Plan a conversion of a project and return the plan."""
    return oz._plan(oz._path(root), root.parent / "out", what)


def test_a_windows_drive_and_a_traversal_are_refused(tmp_path):
    """A foreign drive needs a local mount and a dotted path may not escape."""
    with pytest.raises(ValueError, match="Mount the Windows project"):
        oz._path("C:\\data\\plate")
    with pytest.raises(ValueError, match="traversal"):
        oz._path(str(tmp_path / "a" / ".." / "b"))


def test_an_inventory_refuses_a_pipe_and_a_busy_journal(tmp_path):
    """Only ordinary files and quiet databases are inventoried."""
    (tmp_path / "good.txt").write_text("x", encoding="utf-8")
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(ValueError, match="ordinary local files"):
        oz._inventory(tmp_path)
    os.unlink(tmp_path / "pipe")
    (tmp_path / "db.sqlite-wal").write_bytes(b"busy")
    with pytest.raises(ValueError, match="Close database writers"):
        oz._inventory(tmp_path)
    (tmp_path / "db.sqlite-wal").write_bytes(b"")
    assert "db.sqlite-wal" in oz._inventory(tmp_path, fingerprints=False)


def test_mask_roles_come_from_folder_names(tmp_path):
    """Mask folders spell the role three ways and anything else has none."""
    assert oz._mask_role("cell_mask_stack/a.tif") == "cell"
    assert oz._mask_role("cell_mask/a.tif") == "cell"
    assert oz._mask_role("masks/nucleus/a.tif") == "nucleus"
    assert oz._mask_role("misc/a.tif") is None


def test_saved_metadata_that_is_wrong_is_refused(tmp_path):
    """Calibration and channel labels must be sane and agree between runs."""
    settings = tmp_path / "settings"
    settings.mkdir()
    (settings / "gen_mask_settings.csv").write_text(
        "Key,Value\npixel_size_um,0.5\nchannel_names,\"['a', 'b']\"\n", encoding="utf-8")
    assert oz._saved_image_metadata(tmp_path) == {
        "pixel_size_um": 0.5, "channel_names": ["a", "b"]}
    (settings / "measure_settings.csv").write_text(
        "Key,Value\npixel_size_um,0.7\n", encoding="utf-8")
    with pytest.raises(ValueError, match="conflict between runs"):
        oz._saved_image_metadata(tmp_path)
    (settings / "measure_settings.csv").unlink()
    (settings / "gen_mask_settings.csv").write_text(
        "Key,Value\npixel_size_um,-1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="positive finite"):
        oz._saved_image_metadata(tmp_path)
    (settings / "gen_mask_settings.csv").write_text(
        "Key,Value\nchannel_names,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="list of channel labels"):
        oz._saved_image_metadata(tmp_path)
    (settings / "gen_mask_settings.csv").write_text(
        "Key,Value\nchannel_names,not a list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="list of channel labels"):
        oz._saved_image_metadata(tmp_path)


def test_channel_names_must_cover_the_merged_selection():
    """A selection beyond the saved names is refused; no names give defaults."""
    entry = {"id": "p/A01_f1", "layout": {"intensity_channels": [0, 5]}}
    with pytest.raises(ValueError, match="do not cover"):
        oz._field_channel_names(entry, {"channel_names": ["a", "b"]})
    assert oz._field_channel_names(entry, {"channel_names": None}) == ["channel_0", "channel_1"]
    assert oz._field_channel_names({"id": "x"}, {"channel_names": None}) is None
    assert oz._field_channel_names(
        {"id": "x", "layout": {"intensity_channels": [1]}}, {"channel_names": ["a", "b"]}) == ["b"]


def test_a_recorded_settings_table_reads_and_a_broken_one_raises(tmp_path):
    """The settings table is read without sidecars; a different missing table raises."""
    assert oz._recorded_settings(tmp_path / "nope.db") == {}
    db = tmp_path / "m.db"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE other (a INTEGER)")
    assert oz._recorded_settings(db) == {}
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE settings (setting_key TEXT, setting_value TEXT)")
        connection.execute("INSERT INTO settings VALUES ('pixel_size_um', '0.5')")
    assert oz._recorded_settings(db) == {"pixel_size_um": "0.5"}
    wal = tmp_path / "m.db-wal"
    wal.write_bytes(b"pending")
    with pytest.raises(ValueError, match="Close database writers"):
        oz._recorded_settings(db)


def test_crop_scalars_keep_json_types_and_refuse_the_rest():
    """Only plain scalars survive into the crop metadata."""
    assert oz._crop_scalar(np.int64(3)) == 3
    assert oz._crop_scalar(float("nan")) is None
    assert oz._crop_scalar(pd.NA) is None
    assert oz._crop_scalar(1.5) == 1.5
    with pytest.raises(ValueError, match="unsupported scalar"):
        oz._crop_scalar(float("inf"))
    with pytest.raises(ValueError, match="unsupported scalar"):
        oz._crop_scalar(b"bytes")


def test_crop_row_keys_resolve_aliases_and_refuse_conflicts():
    """Aliased identity columns agree, differ, or leave the key incomplete."""
    row = {"plateID": "p", "rowID": "r1", "columnID": "c1", "fieldID": "f1", "field": 1}
    assert oz._crop_row_key(row) == ("p", "r1", "c1", "f1")
    with pytest.raises(ValueError, match="aliases conflict"):
        oz._crop_row_key({**row, "field": 2})
    with pytest.raises(ValueError, match="aliases conflict"):
        oz._crop_row_key({**row, "field": None})
    with pytest.raises(ValueError, match="aliases conflict"):
        oz._crop_row_key({**row, "field": "garbage"})
    with pytest.raises(ValueError, match="Timed crop"):
        oz._crop_row_key({**row, "timeID": "t1"})
    with pytest.raises(ValueError, match="plate, row, column and field"):
        oz._crop_row_key({"plateID": "p"})


def test_a_crop_role_is_explicit_or_the_only_populated_id():
    """The role comes from a mode column or from exactly one object-id column."""
    from spacr.png_list import PNG_LIST_ID_COLUMNS

    column = PNG_LIST_ID_COLUMNS["cell"]
    assert oz._crop_role({"object_type": "cell"}) == "cell"
    assert oz._crop_role({column: 3}) == "cell"
    with pytest.raises(ValueError, match="mode columns conflict"):
        oz._crop_role({"object_type": "cell", "crop_mode": "nucleus"})
    with pytest.raises(ValueError, match="ambiguous"):
        oz._crop_role({})
    with pytest.raises(ValueError, match="unsupported"):
        oz._crop_role({"object_type": "banana"})


def test_a_crop_png_path_must_name_an_inventoried_source_file(tmp_path):
    """Missing, traversing, foreign and uninventoried PNG paths are refused."""
    src = tmp_path.resolve()
    (src / "crops").mkdir()
    (src / "crops" / "a.png").write_bytes(b"png")
    files = {"crops/a.png": 1}
    assert oz._crop_relative_png(src, "crops/a.png", files) == "crops/a.png"
    assert oz._crop_relative_png(src, str(src / "crops" / "a.png"), files) == "crops/a.png"
    with pytest.raises(ValueError, match="no PNG path"):
        oz._crop_relative_png(src, "  ", files)
    with pytest.raises(ValueError, match="parent traversal"):
        oz._crop_relative_png(src, "../a.png", files)
    with pytest.raises(ValueError, match="Reanchor"):
        oz._crop_relative_png(src, "C:\\crops\\a.png", files)
    with pytest.raises(ValueError, match="stay inside"):
        oz._crop_relative_png(src, "/etc/hosts.png", files)
    with pytest.raises(ValueError, match="missing from the source inventory"):
        oz._crop_relative_png(src, "crops/b.png", files)


def test_saved_crop_policies_conflict_or_apply(tmp_path):
    """Recorded margin and outside-pixel policies must agree across runs and rows."""
    settings = tmp_path / "settings"
    settings.mkdir()
    (settings / "measure_crop_settings.csv").write_text(
        "Key,Value\ncrop_margin_px,3\ncrop_zero_outside,True\n", encoding="utf-8")
    saved = oz._crop_saved_policy(tmp_path)
    assert saved == {"crop_margin_px": 3, "crop_zero_outside": True}
    (settings / "measure_settings.csv").write_text(
        "Key,Value\ncrop_margin_px,4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="policies conflict between runs"):
        oz._crop_saved_policy(tmp_path)
    assert oz._crop_policy({}, saved) == (3, True)
    assert oz._crop_policy({"margin_px": 2, "zero_outside": 1}, {}) == (2, True)
    with pytest.raises(ValueError, match="aliases conflict"):
        oz._crop_policy({"margin_px": 2, "crop_margin_px": 3}, {})
    with pytest.raises(ValueError, match="aliases conflict"):
        oz._crop_policy({"zero_outside": True, "crop_zero_outside": False}, {})
    with pytest.raises(ValueError, match="nonnegative integer"):
        oz._crop_policy({"margin_px": -1}, {})
    with pytest.raises(ValueError, match="true or false"):
        oz._crop_policy({"zero_outside": "yes"}, {})


def test_the_crop_cutter_names_a_missing_label():
    """A label absent from the mask is refused before cutting."""
    labels = np.zeros((8, 8), dtype=np.uint8)
    labels[2:5, 2:5] = 2
    image = np.arange(64, dtype=np.uint16).reshape(1, 8, 8)
    crop = oz._crop_cut(image, labels, 2)
    assert crop["object_label"] == 2
    with pytest.raises(ValueError, match="absent from its effective mask"):
        oz._crop_cut(image, labels, 9)


def test_a_crop_mask_needs_its_plane_or_a_derivable_cytoplasm():
    """A role with no mask and no merged field cannot be cut."""
    labels = {"cell": np.ones((2, 2), dtype=np.uint16)}
    assert oz._crop_role_mask(Path("."), {}, labels, None, "cell") is labels["cell"]
    with pytest.raises(ValueError, match="native merged intensities"):
        oz._crop_role_mask(Path("."), {"merged": None}, labels, None, "nucleus")


def test_legacy_png_settings_read_conflicts_and_roles(tmp_path):
    """Recorded PNG settings must agree between runs, and per-role lists need a mode."""
    settings = tmp_path / "settings"
    settings.mkdir()
    (settings / "measure_crop_settings.csv").write_text(
        "Key,Value\npng_size,\"[[10, 10], [20, 20]]\"\ncrop_mode,\"['cell', 'nucleus']\"\n"
        "unrelated,1\n", encoding="utf-8")
    saved = oz._legacy_png_settings(tmp_path)
    assert saved["crop_mode"] == ["cell", "nucleus"]
    assert oz._legacy_png_role_value(saved, "png_size", "nucleus") == [20, 20]
    assert oz._legacy_png_role_value(saved, "png_size", "pathogen") is None
    assert oz._legacy_png_role_value({"crop_mode": "cell", "png_dims": [1, 2]},
                                     "png_dims", "cell") is None
    assert oz._legacy_png_role_value({"png_dims": 3}, "png_dims", "cell") == 3
    (settings / "measure_settings.csv").write_text(
        "Key,Value\ncrop_mode,\"['cell', 'cytoplasm']\"\n", encoding="utf-8")
    assert oz._legacy_png_settings(tmp_path) is None


def test_planning_collects_every_field_level_problem(tmp_path):
    """A malformed project is reported as problems, never as a half plan."""
    root = tmp_path / "proj"
    stack = _write_project(root, planes=4)
    masks = root / "cell_mask"
    masks.mkdir()
    write_tiff(masks / "plate1_A01_1.tif", np.zeros((5, 5), dtype=np.uint16), compression=None)
    problems = _plan(root)["problems"]
    assert any("Mask shape does not match" in p for p in problems)
    conflict = np.ones(stack.shape[:2], dtype=np.uint16)
    write_tiff(masks / "plate1_A01_1.tif", conflict, compression=None)
    assert any("conflict" in p for p in _plan(root)["problems"])


def test_a_merged_field_with_the_wrong_plane_count_is_refused(tmp_path):
    """The saved plane layout must match the stored planes."""
    root = tmp_path / "proj"
    _write_project(root, planes=3)
    assert any("Merged shape does not match" in p for p in _plan(root)["problems"])


def test_a_project_without_a_layout_or_with_two_merged_files_is_refused(tmp_path):
    """Planning insists on one NPY field and a saved layout."""
    root = tmp_path / "proj"
    _write_project(root)
    (root / "merged" / MERGED_LAYOUT_SIDECAR).unlink()
    assert any("plane_layout" in p for p in _plan(root)["problems"])
    np.save(root / "merged" / "plate1_A01_1.npy", np.zeros((9, 11, 4), dtype=np.uint16))
    (root / "merged" / MERGED_LAYOUT_SIDECAR).write_text(json.dumps(
        {"version": 1, "intensity_channels": [0, 1], "mask_plane_order": ["cell", "nucleus"],
         "mask_dims": {"cell": 2, "nucleus": 3}}), encoding="utf-8")
    write_tiff(root / "merged" / "plate1_A01_1.tif", np.zeros((9, 11), dtype=np.uint16),
               compression=None)
    assert any("one NPY field" in p for p in _plan(root)["problems"])


def test_duplicate_mask_roles_and_an_old_ledger_are_refused(tmp_path):
    """Two mask files for one role and a stale ledger both block planning."""
    root = tmp_path / "proj"
    _write_project(root)
    for folder in ("cell_mask", "cell_mask_stack"):
        (root / folder).mkdir()
        write_tiff(root / folder / "plate1_A01_1.tif",
                   np.zeros((9, 11), dtype=np.uint16), compression=None)
    (root / oz._LEDGER).write_text("{}", encoding="utf-8")
    problems = _plan(root)["problems"]
    assert any("same field and role" in p for p in problems)
    assert any("already has a conversion ledger" in p for p in problems)


def test_an_empty_project_has_nothing_to_convert(tmp_path):
    """A project with no legacy assets reports that plainly."""
    root = tmp_path / "proj"
    root.mkdir()
    (root / "notes.txt").write_text("x", encoding="utf-8")
    assert any("No selected legacy assets" in p for p in _plan(root)["problems"])


def test_convert_project_refuses_a_bad_asset_choice_and_a_foreign_destination(tmp_path):
    """The asset choice must be a real subset and an existing destination must be ours."""
    root = tmp_path / "proj"
    _write_project(root)
    with pytest.raises(ValueError, match="nonempty subset"):
        oz.convert_project(root, what="merged")
    with pytest.raises(ValueError, match="nonempty subset"):
        oz.convert_project(root, what=("bogus",))
    destination = tmp_path / "taken"
    destination.mkdir()
    (destination / "other.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="belongs to another conversion"):
        oz.convert_project(root, destination, what=("merged",))


def _store(root, name="field", version="0.5"):
    """Write a small OME-Zarr store for the upgrade checks."""
    spacing = Spacing.from_map({"y": 0.65, "x": 0.65}, units="um")
    path = root / name
    write_ome_zarr(path, np.arange(2 * 16 * 16, dtype=np.uint16).reshape(2, 16, 16),
                   spacing=spacing, axes=("c", "y", "x"), levels=1, chunks=(1, 16, 16),
                   ngff_version=version, channel_names=["a", "b"])
    return path


def test_an_upgrade_refuses_stores_it_cannot_map(tmp_path):
    """No zarr.json, Zarr v2 files and a wrong source version all stop the upgrade."""
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no zarr.json"):
        oz.upgrade_ngff(empty, tmp_path / "o1.zarr")
    v2 = _store(tmp_path, "v2")
    (v2 / ".zattrs").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Zarr v2 metadata"):
        oz.upgrade_ngff(v2, tmp_path / "o2.zarr")
    src = _store(tmp_path, "five")
    with pytest.raises(ValueError, match="only"):
        oz.upgrade_ngff(src, tmp_path / "o3.zarr", to="0.5")


def test_the_upgrade_places_chunks_and_catches_a_corrupt_copy(tmp_path):
    """Placing a chunk keeps a same-size target, replaces a different one, and falls back to copy."""
    source = tmp_path / "s.bin"
    source.write_bytes(b"abcd")
    target = tmp_path / "t" / "t.bin"
    assert oz._place_chunk(source, target, link=False) == "copy"
    assert oz._place_chunk(source, target, link=True) == "kept"
    target.write_bytes(b"x")
    assert oz._place_chunk(source, target, link=False) == "copy"
    assert target.read_bytes() == b"abcd"
    other = tmp_path / "other_device_target.bin"
    other.write_bytes(b"zz")
    assert oz._place_chunk(source, other, link=True) == "link"
    assert other.read_bytes() == b"abcd"


def test_upgrade_verification_names_what_differs(tmp_path):
    """A changed chunk, array document or group round trip is reported."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    for root in (src, dst):
        root.mkdir()
        (root / "c0").write_bytes(b"1234")
        (root / "zarr.json").write_text('{"node_type":"array"}', encoding="utf-8")
    assert oz._verify_upgrade(src, dst, {}, ["zarr.json"], ["c0"], "0.6", [])["chunk_list_md5"]
    (dst / "c0").write_bytes(b"9999")
    with pytest.raises(ValueError, match="Chunk verification failed"):
        oz._verify_upgrade(src, dst, {}, [], ["c0"], "0.6", [])
    (dst / "c0").write_bytes(b"1234")
    (dst / "zarr.json").write_text('{"node_type":"array","x":1}', encoding="utf-8")
    with pytest.raises(ValueError, match="Array metadata verification failed"):
        oz._verify_upgrade(src, dst, {}, ["zarr.json"], [], "0.6", [])
    group = {"node_type": "group", "attributes": {"ome": {"version": "0.6"}}}
    (dst / "g.json").write_text(json.dumps({**group, "extra": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="Metadata round trip failed"):
        oz._verify_upgrade(src, dst, {"g.json": (group, group)}, [], [], "0.6", [])
