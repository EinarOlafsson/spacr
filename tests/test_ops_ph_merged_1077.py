"""Item 1077 S4 and S9: ph_merged and the provenance guard on the plate layout.

The same small synthetic plate is run in the older ``split`` layout (npz
masks) and in the field layout every run writes since item 1138 (masks as
labels of the image field in ``fov.ome.zarr``). The image rows ph_merged
makes, the optional ``merged/`` export and the weights record the md5 guard
reads must be equal between them.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("tifffile")
pytest.importorskip("pyarrow")
pytest.importorskip("zarr")

from spacr import ops_engine
import tests.test_ops_engine_phenotype_coverage as cover
from tests.test_ops_ph_store_1077 import SITES, WELLS, _run, _settings, _tiles

WELL = "A1"


def _merge(root, index, settings, well=WELL):
    return ops_engine._ph_merged(
        os.path.join(root, "measurements.db"), cover.PLATE, well,
        index[well], settings, str(root))


@pytest.fixture
def runs(tmp_path, monkeypatch):
    index = _tiles(tmp_path)
    out = {}
    # item 1138: _settings("split") is the older npz split layout; any other
    # value is the field layout every new run writes
    for name, layout, extra in (("split", "split", {}), ("plate", "plate", {}),
                                ("export", "plate", {"ops_ph_merged_export": True})):
        settings = dict(_settings(layout), **extra)
        root = tmp_path / name
        reports = _run(str(root), index, settings, monkeypatch, wells=(WELL,))
        merged = _merge(str(root), index, settings)
        out[name] = (root, settings, reports, merged)
    return out, index


def _split_rows(root, settings):
    paths = ops_engine._ph_merged_paths(str(root), cover.PLATE, WELL, settings)
    return {site: ops_engine._ph_read_merged(path)["meta"]["image"]
            for site, path in paths.items()}


def _plate_rows(root):
    rows = ops_engine._ph_read_image_rows(os.path.join(root, "measurements.db"),
                                          cover.PLATE, WELL)
    assert not [n for n in os.listdir(root) if n.startswith("ops_image_rows")]
    return rows


def test_plate_rows_equal_split_rows(runs):
    out, _ = runs
    split = _split_rows(out["split"][0], out["split"][1])
    assert sorted(split) == list(SITES)
    for name in ("plate", "export"):
        assert _plate_rows(out[name][0]) == split
        report = out[name][3]
        assert report["layout"] == "field" and report["written"] == len(SITES)


def test_export_off_writes_no_merged_folder(runs):
    out, _ = runs
    assert not os.path.exists(out["plate"][0] / "merged")
    assert out["plate"][3]["merged_export"] is False
    assert os.path.isdir(out["split"][0] / "merged")


def test_export_on_equals_split(runs):
    out, _ = runs
    split_root, split_settings = out["split"][:2]
    export_root, export_settings = out["export"][:2]
    old = ops_engine._ph_merged_paths(str(split_root), cover.PLATE, WELL, split_settings)
    new = ops_engine._ph_merged_paths(str(export_root), cover.PLATE, WELL, export_settings)
    assert sorted(old) == sorted(new) == list(SITES)
    for site in SITES:
        a = ops_engine._ph_read_merged(old[site])
        b = ops_engine._ph_read_merged(new[site])
        assert sorted(a) == sorted(b)
        for name in a:
            if name == "meta":
                assert a[name]["image"] == b[name]["image"]
            else:
                assert a[name].dtype == b[name].dtype
                assert a[name].tobytes() == b[name].tobytes(), name


def test_registration_rows_are_written_through_the_writer(tmp_path, monkeypatch):
    index = _tiles(tmp_path)
    settings = dict(_settings("plate"), ome_zarr_store_registration=True,
                    ome_zarr_ngff_version="0.6")
    root = tmp_path / "reg"
    _run(str(root), index, settings, monkeypatch, wells=(WELL,))
    report = _merge(str(root), index, settings)
    assert report["registered"] == len(SITES)
    assert not os.path.exists(root / "merged")
    from spacr.image_store import verify_store

    store = str(root / "fov.ome.zarr")
    assert verify_store(store)["mismatches"] == []
    from spacr.image_store import field_key

    for site in SITES:
        with open(os.path.join(store, field_key(WELL, site), "zarr.json"),
                  encoding="utf-8") as handle:
            scale = json.load(handle)["attributes"]["ome"]["multiscales"][0]
        assert len(scale["coordinateSystems"]) > 1


def test_provenance_md5_per_role_is_equal_between_layouts(runs):
    out, _ = runs
    records = {}
    for name in ("split", "plate"):
        root, settings, reports, _merged = out[name]
        report = reports[WELL]
        assert report["provenance"]["cellpose_models"].keys() == {"ph_nuclei", "ph_cells"}
        if name == "split":  # the run writes ops_report.json; the plate one is read from the store
            block = ops_engine._well_provenance(settings, ("ph_segment",), {"ph_fields": report})
            with open(root / WELL / "ops_report.json", "w", encoding="utf-8") as handle:
                json.dump({"provenance": block}, handle)
        records[name] = {role: ops_engine._recorded_mask_provenance(
            "", cover.PLATE, str(root), WELL, role) for role in ("ph_nuclei", "ph_cells")}
    assert not os.path.exists(out["plate"][0] / WELL / "ops_report.json")
    for role in ("ph_nuclei", "ph_cells"):
        split_record, split_source = records["split"][role]
        plate_record, plate_source = records["plate"][role]
        assert split_record and plate_record
        assert plate_source == str(out["plate"][0] / "fov.ome.zarr")
        assert plate_record["md5"] == split_record["md5"]
        assert plate_record["settings_digest"] == split_record["settings_digest"]
    # item 1138: the store root records the weights per mask class, as Make Masks does
    store = out["plate"][0] / "fov.ome.zarr"
    attrs = json.loads((store / "zarr.json").read_text())["attributes"]["spacr"]
    models = attrs["cellpose_models"]
    assert set(models) == {"nucleus", "cell"}
    assert {models[c]["role"] for c in models} == {"ph_nuclei", "ph_cells"}
    for cls, role in (("nucleus", "ph_nuclei"), ("cell", "ph_cells")):
        assert models[cls]["md5"] == records["split"][role][0]["md5"]
