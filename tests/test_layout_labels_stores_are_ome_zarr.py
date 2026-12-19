"""Layout v2 keeps the two labels-only stores under ``images/labels/``.

These are the SBS raw window masks (``sbs_windows/<plate>.ome.zarr``) and a
well's rescued seam cells (``rescue/<well>.ome.zarr``). The maintainer keeps
them there on one condition: both must be OME-Zarr plate stores whose fields
hold NGFF label images. Both are written here through the run's own writers
and their metadata is checked.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

pytest.importorskip("zarr")

from spacr import ops_engine
from spacr import project_layout as pl
from spacr.image_store import field_key, read_labels
from spacr.ops_field_store import label_store_writer, write_label_field


def _attributes(folder):
    with open(os.path.join(folder, "zarr.json"), encoding="utf-8") as handle:
        record = json.load(handle)
    assert record.get("zarr_format") == 3 and record.get("node_type") == "group", folder
    return record.get("attributes") or {}


def _assert_ngff_label_store(store, well, field, names, mask):
    """``store`` is an OME-Zarr plate whose field ``well/field`` holds NGFF label images ``names``."""
    assert store.endswith(".ome.zarr") and os.path.isdir(store)
    ome = _attributes(store).get("ome") or {}
    assert "plate" in ome and ome.get("version"), sorted(ome)
    key = field_key(well, field)
    labels = os.path.join(store, *key.split("/"), "labels")
    listed = (_attributes(labels).get("ome") or {}).get("labels") or []
    assert sorted(listed) == sorted(names)
    for name in names:
        image = _attributes(os.path.join(labels, name)).get("ome") or {}
        assert "image-label" in image and image.get("multiscales"), (name, sorted(image))
        assert np.array_equal(np.asarray(read_labels(store, name, key=key)), mask)


def test_both_labels_only_stores_of_a_v2_project_are_ngff_label_stores(tmp_path):
    root = tmp_path / "run"
    pl.start(root, {"output_layout": "v2"})
    layout = pl.Layout.of(root)
    assert layout.is_v2
    mask = np.zeros((32, 32), np.int32)
    mask[4:10, 4:10] = 1
    mask[20:28, 15:25] = 2

    ops_engine._objects_raw_writer(str(root / "measurements.db"), "P1").write_field(
        "A1", 0, None, {"cell": mask})
    windows = ops_engine._objects_raw_store(str(root / "measurements.db"), "P1")
    assert windows == os.path.join(str(root), "images", "labels", "sbs_windows", "P1.ome.zarr")
    _assert_ngff_label_store(windows, "A1", 0, ["cell"], mask)

    folder, name = layout.rescue_store("A1")
    write_label_field(label_store_writer(folder, "P1", {}, name), "A1", 0,
                      {"cells": mask, "nuclei": mask})
    rescue = os.path.join(folder, f"{name}.ome.zarr")
    assert rescue == os.path.join(str(root), "images", "labels", "rescue", "A1.ome.zarr")
    stored = [n for n in os.listdir(os.path.join(rescue, *field_key("A1", 0).split("/"), "labels"))
              if not n.endswith(".json")]
    _assert_ngff_label_store(rescue, "A1", 0, stored, mask)
