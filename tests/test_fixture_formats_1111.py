"""Item 1111: processed test fixtures are in spaCR formats, and readable offline.

``tests/data/lineage_cil10524/fov.ome.zarr`` (was ``bud_excerpt.npz``) is an
OME-Zarr 0.6 field with its labels, and ``tests/data/ops_e2e_l6/`` (was three
parquet files) is a spaCR store whose tables hold the counts its
``PROVENANCE_l6.json`` records. ``tools/convert_test_fixtures_1111.py verify``
proves both equal, array for array and row for row, to the files they
replaced; ``docs/notes/1111_fixture_audit.md`` lists every fixture and why
the raw ones stay raw.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent / "data"


def test_bud_excerpt_is_an_ngff_06_field_with_labels():
    from spacr.image_store import read_image, read_labels

    store = DATA / "lineage_cil10524" / "fov.ome.zarr"
    root = json.loads((store / "zarr.json").read_text())["attributes"]
    assert root["ome"]["version"] == "0.6"
    assert root["spacr"]["first_frame"] == 2
    field = json.loads((store / "A" / "1" / "1" / "zarr.json").read_text())["attributes"]
    axes = [a["name"] for a in field["ome"]["multiscales"][0]["coordinateSystems"][0]["axes"]]
    assert axes == ["t", "y", "x"]
    imc1 = read_image(store, key=("A01", 1))
    labels = read_labels(store, "parasite", key=("A01", 1))
    assert imc1.shape == labels.shape == (8, 48, 48)
    assert (imc1.dtype, labels.dtype) == (np.uint16, np.int32)
    assert 8 in np.unique(labels)
    assert not (DATA / "lineage_cil10524" / "bud_excerpt.npz").exists()


def test_ops_l6_references_are_one_store_with_the_recorded_counts():
    from spacr import store

    folder = DATA / "ops_e2e_l6"
    counts = json.loads((folder / "PROVENANCE_l6.json").read_text())["counts"]
    with store.open(str(folder), verify="full") as opened:
        assert set(opened.tables()) >= {"ops_objects", "ops_barcodes", "ops_phenotype_cells"}
        assert opened.count("ops_objects") == counts["objects"]
        assert opened.count("ops_barcodes") == counts["barcodes"]
        assert opened.count("ops_phenotype_cells") == counts["phenotype_cells"]
        objects = opened.query(table="ops_objects")
    assert objects["object_id"].is_unique
    assert set(objects["well"]) == {"A1"}
    assert not list(folder.glob("*.parquet"))


@pytest.mark.parametrize("folder", ["lineage_cil10524", "ops_e2e_l6"])
def test_converted_fixtures_hold_no_lock_or_pending_files(folder):
    root = DATA / folder
    assert not list(root.rglob("*.lock"))
    assert not (root / "_pending").exists()
