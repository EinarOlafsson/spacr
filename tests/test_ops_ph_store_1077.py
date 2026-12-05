"""Items 1077 S3 and 1138: ph_segment and ph_measure with the masks inside the image field.

The same small synthetic plate is run with the masks as ``site-<n>.npz``
files (``ops_ph_image_format='npz'``, the older split layout) and as labels
of the image field in ``fov.ome.zarr`` (item 1138, every new run); masks
and measurement tables must be identical. A run killed in the middle of a
well resumes field by field, and a well started in the split layout keeps
its finished fields there.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("tifffile")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from spacr import ops_field_store as field_store
import tests.test_ops_engine_phenotype_coverage as cover

WELLS = ("A1", "B2")
SITES = (0, 1, 2)


def _tiles(tmp_path):
    folder = tmp_path / "pheno"
    for well in WELLS:
        cover._write_fields(folder, well=well, sites=SITES)
    return ops_engine._index_tiles(str(folder), "uncycled")


def _settings(layout):
    settings = dict(cover.SETTINGS, ops_store_raw_masks=True)
    if layout == "split":
        settings["ops_ph_image_format"] = "npz"
    return settings


def _run(root, index, settings, monkeypatch, wells=WELLS):
    monkeypatch.setattr(ops_engine, "_cellpose_model",
                        lambda s, g, key="cellpose_model": cover._ThresholdModel(
                            grow=0 if "nucleus" in key else 5))
    os.makedirs(root, exist_ok=True)
    db = os.path.join(root, "measurements.db")
    reports = {}
    for well in wells:
        os.makedirs(os.path.join(root, well), exist_ok=True)
        cover._placed(db, well=well, sites=SITES)
        reports[well] = ops_engine._ph_fields(
            db, cover.PLATE, well, index[well], settings, False, str(root),
            segment=True, measure=True)
    return reports


def _masks(root, settings, well):
    paths = ops_engine._ph_mask_paths(str(root), cover.PLATE, well, settings)
    return {site: field_store.read_ph_masks(path) for site, path in paths.items()}


@pytest.fixture
def runs(tmp_path, monkeypatch):
    index = _tiles(tmp_path)
    out = {}
    for name, layout in (("split", "split"), ("plate", None)):
        settings = _settings(layout)
        root = tmp_path / name
        out[name] = (root, settings, _run(str(root), index, settings, monkeypatch))
    return out, index


def test_masks_are_labels_of_the_image_field(runs):
    """Item 1138: one store, the masks under Make Masks class names in each field, no well mask store."""
    import json

    out, _index = runs
    root, settings, _ = out["plate"]
    store = root / "fov.ome.zarr"
    assert os.path.isfile(store / "zarr.json")
    for well in WELLS:
        assert not [n for n in os.listdir(root / well / "phenotype_masks")
                    if n.endswith(".ome.zarr") or n.endswith(".npz")]
        paths = ops_engine._ph_mask_paths(str(root), cover.PLATE, well, settings)
        assert sorted(paths) == list(SITES)
        for path in paths.values():
            labels = sorted(n for n in os.listdir(os.path.join(path, "labels"))
                            if os.path.isdir(os.path.join(path, "labels", n))
                            and not n.startswith("."))
            assert labels == ["cell", "cell_raw", "nucleus", "nucleus_raw"]
            assert os.path.isfile(os.path.join(path, "0", "zarr.json"))
    assert field_store.detect_layout(str(root), cover.PLATE, "A1", settings) == "field"
    attrs = json.loads((store / "zarr.json").read_text())["attributes"]["spacr"]
    assert attrs["merged_layout"]["mask_plane_order"] == ["cell", "nucleus"]
    assert set(attrs["cellpose_models"]) == {"cell", "nucleus"}
    assert set(attrs["ph_segment"]["wells"]) == set(WELLS)
    assert "label_sets" not in attrs and "layout" not in attrs
    split_root, split_settings, _ = out["split"]
    assert field_store.detect_layout(str(split_root), cover.PLATE, "A1",
                                     split_settings) == "split"
    assert not os.path.exists(split_root / "fov.ome.zarr")


def test_masks_and_tables_equal_between_layouts(runs):
    out, _index = runs
    (split_root, split_settings, split_reports) = out["split"]
    (plate_root, plate_settings, plate_reports) = out["plate"]
    for well in WELLS:
        old = _masks(split_root, split_settings, well)
        new = _masks(plate_root, plate_settings, well)
        assert sorted(old) == sorted(new) == list(SITES)
        for site in SITES:
            assert sorted(old[site]) == sorted(new[site]) == [
                "cells", "cells_raw", "nuclei", "nuclei_raw"]
            for name in old[site]:
                assert old[site][name].dtype == new[site][name].dtype
                assert old[site][name].tobytes() == new[site][name].tobytes()
        pd.testing.assert_frame_equal(
            pd.read_parquet(ops_engine._ph_cells_path(str(split_root), well)),
            pd.read_parquet(ops_engine._ph_cells_path(str(plate_root), well)))
        assert (split_reports[well]["ph_measure"]["cells"]
                == plate_reports[well]["ph_measure"]["cells"] > 0)


def test_acquired_planes_are_in_the_store_and_read_back_equal(runs):
    from spacr.image_store import verify_store

    out, index = runs
    root, _settings_, _ = out["plate"]
    store = str(root / "fov.ome.zarr")
    check = verify_store(store)
    assert check["mismatches"] == [] and check["unrecorded"] == []
    channels = ops_engine._ph_channels(cover.SETTINGS)
    for well in WELLS:
        for site in SITES:
            tiles = ops_engine._ph_read_field(index[well][min(index[well])][site],
                                              channels, [])
            stored, _shape = ops_engine._ph_stored_field(
                {"store": store, "name": ops_engine._ph_field_name(cover.PLATE, well, site)},
                channels, None, [])
            assert stored.dtype == tiles.dtype and np.array_equal(stored, tiles)


def test_a_split_well_keeps_its_fields_and_adds_new_ones_as_field_labels(tmp_path, monkeypatch):
    """Item 1138: a run started in the split layout resumes; finished fields stay where they are."""
    index = _tiles(tmp_path)
    root = str(tmp_path / "mixed")
    split = dict(_settings("split"), ops_ph_sites=[0])
    _run(root, index, split, monkeypatch, wells=("A1",))
    npz = os.path.join(root, "A1", "phenotype_masks", "site-0.npz")
    assert os.path.isfile(npz)
    before = os.stat(npz).st_mtime_ns
    _run(root, index, _settings(None), monkeypatch, wells=("A1",))
    paths = ops_engine._ph_mask_paths(root, cover.PLATE, "A1", _settings(None))
    assert sorted(paths) == list(SITES)
    assert paths[0] == npz and os.stat(npz).st_mtime_ns == before
    assert all("fov.ome.zarr" in paths[s] for s in SITES[1:])


def test_resume_after_a_kill_on_the_field_layout(tmp_path, monkeypatch, runs):
    out, index = runs
    whole_root, whole_settings, _ = out["plate"]
    settings = _settings(None)
    root = str(tmp_path / "killed")
    real = ops_engine._ph_segment_field
    calls = {"n": 0}

    def dying(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("killed after field 0")
        return real(*args, **kwargs)

    monkeypatch.setattr(ops_engine, "_ph_segment_field", dying)
    with pytest.raises(KeyboardInterrupt):
        _run(root, index, settings, monkeypatch, wells=("A1",))
    monkeypatch.setattr(ops_engine, "_ph_segment_field", real)
    assert len(ops_engine._ph_mask_paths(root, cover.PLATE, "A1", settings)) == 1
    calls = {"n": 0}

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(ops_engine, "_ph_segment_field", counting)
    reports = _run(root, index, settings, monkeypatch)
    assert calls["n"] == 2 + len(SITES)  # the 2 left of A1, all 3 of B2
    assert reports["A1"]["ph_segment"]["resumed"] == 1
    for well in WELLS:
        old = _masks(whole_root, whole_settings, well)
        new = _masks(root, settings, well)
        for site in SITES:
            for name in old[site]:
                assert old[site][name].tobytes() == new[site][name].tobytes()
        pd.testing.assert_frame_equal(
            pd.read_parquet(ops_engine._ph_cells_path(str(whole_root), well)),
            pd.read_parquet(ops_engine._ph_cells_path(root, well)))


def test_changed_options_are_refused_on_the_field_layout(tmp_path, monkeypatch):
    index = _tiles(tmp_path)
    root = str(tmp_path / "r")
    _run(root, index, _settings(None), monkeypatch, wells=("A1",))
    with pytest.raises(ValueError):
        _run(root, index, dict(_settings(None), ops_ph_downsample=2), monkeypatch,
             wells=("A1",))
