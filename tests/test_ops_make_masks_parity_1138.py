"""Item 1138 stage 1: Make Masks and the OPS phenotype writer store a field the same way.

Maintainer decision (2026-12-03): "both modules save images and masks in
the same way, using the same database, OME-Zarr and parquet structure, so
all downstream modules can be made compatible."

One small synthetic plate is run through Make Masks (Cellpose replaced by a
CPU stand-in). The channels and masks of one of its fields are then written
by the OPS phenotype writer: the channels as single-channel TIFFs read and
committed by :func:`spacr.ops_engine._ph_ingest_field`, the masks by
:func:`spacr.ops_field_store.write_ph_labels` and the root record by
:func:`spacr.ops_field_store.record_ph_segment`, the calls ``ph_segment``
makes. The two field groups must agree in their group tree, array axes,
dtype rules, chunk and shard shapes, codecs and metadata keys. Documented
OPS-only extras: the raw label classes ``cell_raw`` / ``nucleus_raw`` and
the root attribute ``ph_segment`` (the per-well options and provenance).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("zarr")
tifffile = pytest.importorskip("tifffile")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg", force=True)

from tests.test_a_rerun_trusts_nothing_a_killed_run_left import (  # noqa: E402,F401
    _RUN, _settings, fake_cellpose,
)

#: Root ``spacr`` keys only the OPS writer adds (the per-well options and provenance).
OPS_ONLY_ROOT_KEYS = {"ph_segment"}

#: Label classes only OPS writes (the pre-pairing masks, ``ops_store_raw_masks``).
OPS_ONLY_CLASSES = {"cell_raw", "nucleus_raw"}


def _make_masks(plate):
    """Run Make Masks on the synthetic plate; returns its fov.ome.zarr."""
    from spacr.core import preprocess_generate_masks

    run = dict(_RUN, keep_intermediate=False, preprocess=True)
    preprocess_generate_masks(_settings(plate, **run))
    return Path(plate) / "fov.ome.zarr"


def _json(path):
    """A zarr.json, parsed."""
    return json.loads(Path(path, "zarr.json").read_text(encoding="utf-8"))


def _tree(group):
    """``{relative group or array path: zarr.json}`` under one field group."""
    group = Path(group)
    return {str(p.parent.relative_to(group)): json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(group.rglob("zarr.json"))
            if not any(part.startswith(".") for part in p.relative_to(group).parts)}


def _keys(value, prefix=""):
    """Every key path of a JSON object, values left out; list items by their own keys."""
    out = set()
    if isinstance(value, dict):
        for key, item in value.items():
            out.add(prefix + key)
            out |= _keys(item, prefix + key + ".")
    elif isinstance(value, list):
        for item in value:
            out |= _keys(item, prefix + "[].")
    return out


def _array_layout(meta):
    """What must match between two arrays: rank, chunk/shard grid and codecs (not values)."""
    return {"shape_rank": len(meta["shape"]), "chunk_grid": meta["chunk_grid"],
            "codecs": meta["codecs"], "fill_value": meta["fill_value"],
            "dimension_names": meta.get("dimension_names")}


def _axes(meta):
    """The NGFF axes of a multiscale group."""
    scale = meta["attributes"]["ome"]["multiscales"][0]
    axes = scale.get("axes") or scale["coordinateSystems"][0]["axes"]
    return [(a["name"], a.get("type")) for a in axes]


@pytest.fixture
def both(yokogawa_cellvoyager_dir, fake_cellpose, tmp_path):
    """The Make Masks store and an OPS store holding the same field, written by each pipeline."""
    from spacr import ops_engine
    from spacr import ops_field_store as field_store
    from spacr.image_store import _image_entries, _stack_writer, read_image, read_labels

    store = _make_masks(yokogawa_cellvoyager_dir["src"])
    entries = _image_entries(store)
    name, entry = sorted(entries.items())[0]
    image = read_image(store / entry["key"])
    labels = {role: read_labels(store / entry["key"], role) for role in ("cell", "nucleus")}
    channels = [str(c) for c in entry["source_channels"]]
    plate, well, field = name[:-4].split("_")[0], entry["well"], int(entry["field"])

    tiles = tmp_path / "tiles"
    tiles.mkdir()
    files = {}
    for index, channel in enumerate(channels):
        path = tiles / f"{channel}.tif"
        tifffile.imwrite(path, image[index])
        files[channel] = str(path)
    run = tmp_path / "ops_run"
    run.mkdir()
    writer = _stack_writer(str(run), plate)
    stack = ops_engine._ph_ingest_field(writer, str(run / "fov.ome.zarr"), plate, well, field,
                                        files, channels, None, [])
    assert stack is not None
    arrays = {"nuclei": labels["nucleus"].astype(np.uint32),
              "cells": labels["cell"].astype(np.uint32),
              "nuclei_raw": labels["nucleus"], "cells_raw": labels["cell"]}
    field_store.write_ph_labels(writer, well, field, arrays)
    field_store.record_ph_segment(writer, well, channels, list(arrays), {"seed": 1},
                                  {"cellpose_models": {}})
    ops_key = _image_entries(run / "fov.ome.zarr")[ops_engine._ph_field_name(plate, well, field)]["key"]
    return {"mm": (store, store / entry["key"]),
            "ops": (run / "fov.ome.zarr", run / "fov.ome.zarr" / ops_key),
            "image": image, "labels": labels, "channels": channels}


def test_the_field_group_trees_are_the_same(both):
    mm, ops = _tree(both["mm"][1]), _tree(both["ops"][1])
    extra = {f"labels/{c}" for c in OPS_ONLY_CLASSES} | {f"labels/{c}/0" for c in OPS_ONLY_CLASSES}
    assert set(ops) - extra == set(mm)
    assert extra <= set(ops)


def test_arrays_have_the_same_axes_chunks_shards_codecs_and_dtype_rules(both):
    mm, ops = _tree(both["mm"][1]), _tree(both["ops"][1])
    for path, meta in mm.items():
        if meta.get("node_type") == "array":
            assert _array_layout(ops[path]) == _array_layout(meta), path
            assert ops[path]["data_type"] == meta["data_type"], path
        elif "multiscales" in (meta.get("attributes", {}).get("ome") or {}):
            assert _axes(ops[path]) == _axes(meta), path
    for role in ("cell", "nucleus"):
        assert mm[f"labels/{role}/0"]["data_type"] == "uint16"
        assert ops[f"labels/{role}/0"]["data_type"] == "uint16"
        assert ops[f"labels/{role}_raw/0"]["data_type"] == "uint16"


def test_metadata_keys_are_the_same(both):
    mm, ops = _tree(both["mm"][1]), _tree(both["ops"][1])
    for path, meta in mm.items():
        assert _keys(ops[path].get("attributes", {})) == _keys(meta.get("attributes", {})), path
    for tree in (mm, ops):
        assert [c["label"] for c in tree["."]["attributes"]["ome"]["omero"]["channels"]] == both["channels"]
    labels = ops["labels"]["attributes"]["ome"]["labels"]
    assert set(labels) == {"cell", "nucleus"} | OPS_ONLY_CLASSES


def test_the_store_roots_hold_the_same_spacr_keys(both):
    mm = _json(both["mm"][0])["attributes"]["spacr"]
    ops = _json(both["ops"][0])["attributes"]["spacr"]
    assert set(ops) - OPS_ONLY_ROOT_KEYS == set(mm)
    assert OPS_ONLY_ROOT_KEYS <= set(ops)
    assert set(_keys(ops["merged_layout"])) == set(_keys(mm["merged_layout"]))
    assert ops["merged_layout"]["mask_plane_order"] == ["cell", "nucleus"]
    assert ops["merged_layout"]["intensity_channels"] == both["channels"]


def test_the_values_written_are_the_same(both):
    from spacr import ops_field_store as field_store
    from spacr.image_store import read_image, read_labels

    assert np.array_equal(read_image(both["ops"][1]), both["image"])
    for role, mask in both["labels"].items():
        stored = read_labels(both["ops"][1], role)
        assert stored.dtype == mask.dtype and np.array_equal(stored, mask)
    masks = field_store.read_ph_masks(str(both["ops"][1]))
    assert set(masks) == {"nuclei", "cells", "nuclei_raw", "cells_raw"}
    assert masks["cells"].dtype == np.uint32
    assert np.array_equal(masks["cells"], both["labels"]["cell"])


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
