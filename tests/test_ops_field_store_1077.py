"""Item 1077 S2: the phenotype field store locators and readers, both layouts."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("zarr")

from spacr import ops_engine, ops_field_store as fs
from spacr.image_store import PlateWriter

SETTINGS = {"ops_ph_image_format": "ome-zarr"}


def _masks(seed, shape=(24, 24)):
    rng = np.random.default_rng(seed)
    nuclei = rng.integers(0, 5, shape).astype(np.uint32)
    return {"nuclei": nuclei, "cells": (nuclei * 2).astype(np.uint32)}


def _old_store(dest, well, sites, folder="phenotype_masks"):
    mask_dir = dest / well / folder
    mask_dir.mkdir(parents=True)
    writer = PlateWriter(mask_dir, "P1", channel_names=[])
    data = {}
    for site in sites:
        data[site] = _masks(site)
        writer.write_field(well, site, None, data[site])
    return data


def _old_npz(dest, well, sites):
    mask_dir = dest / well / "phenotype_masks"
    mask_dir.mkdir(parents=True)
    data = {}
    for site in sites:
        data[site] = _masks(100 + site)
        np.savez(mask_dir / f"site-{site}.npz", **data[site])
    return data


def _new_store(dest, wells, set_name="final", sets=("final",)):
    writer = PlateWriter(dest, "P1", store_path=fs.plate_store_path(str(dest)),
                         shards=True)
    data = {}
    for well in wells:
        for site in (1, 2):
            for name in sets:
                arrays = {fs.stored_label_name(k, name): v
                          for k, v in _masks(hash((well, site, name)) % 1000).items()}
                writer.commit_labels(well, site, arrays, set_name=name,
                                     record={"options_digest": "d1"})
                data[(well, site, name)] = {fs.plain_label_name(k, name): v
                                            for k, v in arrays.items()}
    return writer, data


def test_old_layout_reads_identical_through_delegates(tmp_path):
    zarr_data = _old_store(tmp_path, "B03", (1, 2))
    npz_data = _old_npz(tmp_path, "B04", (1, 2))
    for well, data in (("B03", zarr_data), ("B04", npz_data)):
        paths = ops_engine._ph_mask_paths(str(tmp_path), "P1", well, SETTINGS)
        assert sorted(paths) == [1, 2]
        assert fs.detect_layout(str(tmp_path), "P1", well, SETTINGS) == fs.SPLIT
        for site, arrays in data.items():
            got = ops_engine._ph_read_masks(paths[site])
            assert sorted(got) == sorted(arrays)
            for name in arrays:
                assert got[name].dtype == arrays[name].dtype
                np.testing.assert_array_equal(got[name], arrays[name])
            only = fs.read_ph_masks(paths[site], "final", ("cells",))
            assert list(only) == ["cells"]


def test_raw_folder_uses_old_locator(tmp_path):
    _old_store(tmp_path, "B03", (1,), folder="phenotype_masks_raw")
    assert sorted(ops_engine._ph_mask_paths(str(tmp_path), "P1", "B03", SETTINGS,
                                            "phenotype_masks_raw")) == [1]
    assert ops_engine._ph_mask_paths(str(tmp_path), "P1", "B03", SETTINGS) == {}


def test_new_layout_reads_back_same_arrays(tmp_path):
    writer, data = _new_store(tmp_path, ["B03"], sets=("final", "uncorrected"))
    paths = ops_engine._ph_mask_paths(str(tmp_path), "P1", "B03", SETTINGS)
    assert sorted(paths) == [1, 2]
    for site in (1, 2):
        got = ops_engine._ph_read_masks(paths[site])
        for name, array in data[("B03", site, "final")].items():
            np.testing.assert_array_equal(got[name], array)
        assert sorted(got) == ["cells", "nuclei"]
    raw = ops_engine._ph_mask_paths(str(tmp_path), "P1", "B03", SETTINGS,
                                    "phenotype_masks_raw")
    assert sorted(raw) == [1, 2]
    got = fs.read_ph_masks(raw[1], "uncorrected", ("nuclei",))
    assert list(got) == ["nuclei"]
    np.testing.assert_array_equal(got["nuclei"], data[("B03", 1, "uncorrected")]["nuclei"])
    assert fs.read_ph_masks(paths[1], "final", ("nuclei", "nope")).keys() == {"nuclei"}


def test_committed_fields_options_digest_and_missing_group(tmp_path):
    writer, _ = _new_store(tmp_path, ["B03"])
    store = fs.plate_store_path(str(tmp_path))
    assert sorted(fs.committed_label_fields(store, "B03")) == [1, 2]
    assert fs.committed_label_fields(store, "B03", options_digest="other") == {}
    assert fs.committed_label_fields(store, "B03", "uncorrected") == {}
    assert fs.committed_label_fields(store, "C01") == {}


def test_layout_detection_per_well_and_mixed_plate(tmp_path):
    _old_store(tmp_path, "B03", (1,))
    _new_store(tmp_path, ["C05"])
    args = (str(tmp_path), "P1")
    assert fs.detect_layout(*args, "B03", SETTINGS) == fs.SPLIT
    assert fs.detect_layout(*args, "C05", SETTINGS) == fs.PLATE
    assert fs.detect_layout(*args, "D07", SETTINGS) is None
    assert sorted(ops_engine._ph_mask_paths(*args, "B03", SETTINGS)) == [1]
    assert sorted(ops_engine._ph_mask_paths(*args, "C05", SETTINGS)) == [1, 2]
    assert ops_engine._ph_mask_paths(*args, "D07", SETTINGS) == {}


def test_both_layouts_follow_setting(tmp_path):
    _old_store(tmp_path, "B03", (1,))
    _new_store(tmp_path, ["B03"])
    args = (str(tmp_path), "P1", "B03")
    assert fs.detect_layout(*args, SETTINGS) == fs.SPLIT
    assert fs.detect_layout(*args, {**SETTINGS, "ops_ph_store_layout": "plate"}) == fs.PLATE


def test_layout_setting_defaults_to_split():
    assert fs.ph_store_layout({}) == "split"
    assert fs.ph_store_layout({"ops_ph_store_layout": "plate"}) == "plate"
    assert fs.ph_store_layout({"ops_ph_store_layout": "plate",
                               "ops_ph_image_format": "npz"}) == "split"
    with pytest.raises(ValueError):
        fs.ph_store_layout({"ops_ph_store_layout": "x"})


def test_options_marker_and_label_roles(tmp_path):
    writer, _ = _new_store(tmp_path, ["B03"])
    store = str(writer.path)
    assert fs.read_options_marker(store, "final", "B03") is None
    fs.set_options_marker(writer, "final", "B03", {"diameter": 30})
    fs.set_options_marker(writer, "final", "B03", {"diameter": 30})
    fs.set_options_marker(writer, "final", "C01", {"diameter": 12})
    assert fs.read_options_marker(store, "final", "B03") == {"diameter": 30}
    assert fs.read_options_marker(store, "final", "C01") == {"diameter": 12}
    with pytest.raises(ValueError):
        fs.set_options_marker(writer, "final", "B03", {"diameter": 31})
    assert fs.label_roles(store)["nuclei"] == "nucleus"
    assert fs.label_roles(None) == fs.LABEL_ROLES
    # the markers survive a later commit
    writer.commit_labels("B03", 3, {"nuclei": np.ones((8, 8), np.uint32)})
    assert fs.read_options_marker(store, "final", "B03") == {"diameter": 30}


def test_ph_frame_stack_matches_projection():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 60000, (3, 20, 20)).astype(np.uint16)
    entry = {"source_channels": ["DAPI", "A", "B"]}
    plain = fs._ph_frame_stack(frame, entry, ["B", "DAPI"])
    assert plain.dtype == np.float32 and plain.shape == (20, 20, 2)
    np.testing.assert_array_equal(plain[..., 0], frame[2].astype(np.float32))
    sec = {"channels": ["B"], "dy": 2, "dx": -1}
    moved = fs._ph_frame_stack(frame, entry, ["B", "DAPI"], sec)
    expected = ops_engine._ph_projected([frame[2], frame[0]], ["B", "DAPI"], {"B"}, (2, -1))
    np.testing.assert_array_equal(moved, expected)
    np.testing.assert_array_equal(moved[..., 1], plain[..., 1])
