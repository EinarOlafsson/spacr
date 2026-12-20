"""Item 1223: a run writes no ``.npz`` mask; the raw and the rescue masks of earlier runs are read.

The raw masks the flat-field maps are fitted on and the rescued seam cells are
labels-only OME-Zarr stores beside where ``site-<n>.npz`` was written.
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("skimage")
pytest.importorskip("pyarrow")
pytest.importorskip("tifffile")

from spacr import ops_engine
from spacr.ops_field_store import label_store_writer, mask_paths, read_ph_masks, write_label_field
from tests import test_run_builds_its_flat_maps_1216 as base
from tests.test_reown_writes_store_1139h import _tiled_well
from tests.test_run_builds_its_flat_maps_1216 import PLACED, PLATE, _maps, _measured

SETTINGS = {"ops_flatfield_fields_per_well": "all"}
RAW = "phenotype_masks_raw"


def _npz(folder):
    """Every NPZ file below a folder."""
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*.npz*"))


def _to_npz(folder, paths):
    """Write the fields of a labels-only store as an earlier version did, and remove the store."""
    for site, path in paths.items():
        np.savez_compressed(folder / f"site-{site}.npz", **read_ph_masks(path))
    for store in folder.glob("*.ome.zarr"):
        shutil.rmtree(store)


@pytest.fixture(scope="module")
def tiles(tmp_path_factory):
    """Two wells of four fields each."""
    return base._write_plate(tmp_path_factory.mktemp("small") / "tiles", sites=4, wells=("A1", "A2"))


@pytest.fixture(scope="module")
def built(tiles, tmp_path_factory):
    """A run that built its own maps."""
    run = tmp_path_factory.mktemp("built") / "run"
    base._run(run, tiles, ["A1"], **SETTINGS)
    return run


def test_a_run_that_builds_its_own_maps_leaves_no_npz(built):
    build = built / "flatfield" / "build"
    assert _npz(built) == []
    for well in ("A1", "A2"):
        paths = mask_paths(str(build), PLATE, well, {}, RAW)
        assert sorted(paths) == [0, 1, 2, 3]
        for path in paths.values():
            assert path.startswith(str(build / well / RAW / f"{PLATE}.ome.zarr"))
            masks = read_ph_masks(path)
            assert set(masks) == {"nuclei", "cells"}
            assert all(m.dtype == np.uint32 and m.max() > 0 for m in masks.values())


@pytest.mark.parametrize("stopped", [False, True])
def test_a_build_with_npz_masks_resumes_and_reads_them(built, tiles, tmp_path, stopped):
    """The NPZ masks of a stopped build are not segmented again and give the same maps and cells."""
    run = tmp_path / "run"
    (run / "flatfield").mkdir(parents=True)
    build = run / "flatfield" / "build"
    shutil.copytree(built / "flatfield" / "build", build)
    for well in ("A1", "A2"):
        _to_npz(build / well / RAW, mask_paths(str(build), PLATE, well, {}, RAW))
    missing = 0
    if stopped:
        missing = 1
        (build / "A2" / "flat_sample.json").unlink()
        (build / "A2" / RAW / "site-3.npz").unlink()
    before = {p: p.read_bytes() for p in build.rglob("*.npz")}
    _out, fed = base._run(run, tiles, ["A1"], **SETTINGS)
    assert sum(role == "nucleus" for role, _p in fed) == missing + len(PLACED)
    assert {p: p.read_bytes() for p in run.rglob("*.npz")} == before
    written = {w: sorted(ops_engine._ph_committed_fields(str(build / w / RAW), PLATE, w))
               for w in ("A1", "A2")}
    assert written == {"A1": [], "A2": [3] if stopped else []}
    assert _maps(run / "flatfield")[1]["md5"] == _maps(built / "flatfield")[1]["md5"]
    pd.testing.assert_frame_equal(_measured(run, "A1"), _measured(built, "A1"), check_exact=True)


def test_the_key_of_a_finished_sample_does_not_change_with_the_file_format(tmp_path):
    """A well finished by an earlier version, whose raw pass was set to NPZ, is taken as it is."""
    import hashlib

    folder = tmp_path / "A1"
    folder.mkdir()
    asked = hashlib.md5(json.dumps(
        [[0, 1], 0, [], {"ops_ph_image_format": "npz", "plate": PLATE}],
        sort_keys=True).encode()).hexdigest()
    (folder / "flat_sample.json").write_text(json.dumps(
        {"asked": asked, "used": [0, 1], "replaced": 0, "left_out": {}}))
    for settings in ({"plate": PLATE}, {"plate": PLATE, "ops_ph_image_format": "ome-zarr"}):
        assert ops_engine._ph_segment_sample("", PLATE, "A1", {}, [], [1, 0], 0, {}, settings,
                                             False, str(tmp_path)) == ([0, 1], {}, 0)


@pytest.fixture(scope="module")
def rescued(tmp_path_factory):
    """A well with rescued seam cells: ``(folder, settings, folder before the rescue)``."""
    root = tmp_path_factory.mktemp("rescued") / "run"
    settings = _tiled_well(root)
    shutil.rmtree(root / "A1" / "phenotype_rescue", ignore_errors=True)
    earlier = root.parent / "earlier"
    shutil.copytree(root, earlier)
    report = ops_engine.reown_cross_field(str(root), settings=settings, n_workers=1)
    assert report["wells"][0]["rescued"] > 3
    return root, settings, earlier


def _rescue_sites(root):
    return sorted(ops_engine._ph_rescued_sites(str(root), "A1"))


def test_a_rescue_leaves_no_npz(rescued):
    root, _settings, _earlier = rescued
    assert _npz(root / "A1" / "phenotype_rescue") == []
    assert len(_rescue_sites(root)) > 1
    for site in _rescue_sites(root):
        path = ops_engine._ph_rescue_path(str(root), "A1", site)
        assert os.path.join("phenotype_rescue", "rescue.ome.zarr") in path
        assert read_ph_masks(path)["cells"].max() > 0


def test_the_npz_rescue_of_an_earlier_run_is_read_also_where_the_well_was_moved(rescued, tmp_path):
    from spacr.well_relocation import write_record

    root, _settings, _earlier = rescued
    run, moved = tmp_path / "run", tmp_path / "moved"
    shutil.copytree(root, run)
    sites = _rescue_sites(root)
    fields = {s: str(root / "A1" / "phenotype_masks" / f"site-{s}.npz") for s in sites}
    want = {s: ops_engine._ph_field_masks(fields[s], ops_engine._ph_rescue_path(str(root), "A1", s))
            for s in sites}
    _to_npz(run / "A1" / "phenotype_rescue",
            {s: ops_engine._ph_rescue_path(str(run), "A1", s) for s in sites})

    def same():
        for s in sites:
            path = ops_engine._ph_rescue_path(str(run), "A1", s)
            assert path.endswith(f"site-{s}.npz") and os.path.isfile(path)
            found = ops_engine._ph_field_masks(fields[s], path)
            assert all(np.array_equal(a, b) for a, b in zip(found, want[s], strict=True))

    same()
    moved.mkdir()
    shutil.move(str(run / "A1"), str(moved / "A1"))
    write_record(str(run), "A1", str(moved), "per_well")
    same()


def test_a_second_rescue_over_npz_files_writes_the_store_and_keeps_them(rescued, tmp_path):
    root, settings, earlier = rescued
    run = tmp_path / "run"
    shutil.copytree(earlier, run)
    sites = _rescue_sites(root)
    folder = run / "A1" / "phenotype_rescue"
    folder.mkdir()
    _to_npz(folder, {s: ops_engine._ph_rescue_path(str(root), "A1", s) for s in sites})
    old = {p.name: p.read_bytes() for p in folder.iterdir()}
    ops_engine.reown_cross_field(str(run), settings=settings, n_workers=1)
    assert {n: (folder / n).read_bytes() for n in old} == old
    for s in sites:
        path = ops_engine._ph_rescue_path(str(run), "A1", s)
        assert "rescue.ome.zarr" in path
        with np.load(folder / f"site-{s}.npz") as saved:
            for name, array in read_ph_masks(path).items():
                assert array.dtype == saved[name].dtype and np.array_equal(array, saved[name])
    for name in ("ops_phenotype_rescued_A1.parquet", "ops_cross_field_A1.parquet"):
        assert (run / name).read_bytes() == (root / name).read_bytes(), name


def test_a_field_that_was_not_written_whole_is_not_listed(tmp_path):
    """Labels above 65,535 keep their values; a field without its ledger line is written again."""
    from spacr.image_store import field_key

    labels = np.zeros((300, 280), np.uint32)
    labels[5:9, 7:11] = 70_000
    folder = str(tmp_path / "A1" / RAW)
    writer = label_store_writer(folder, PLATE, {})
    path = write_label_field(writer, "A1", 3, {"nuclei": labels, "cells": labels + 1})
    found = mask_paths(str(tmp_path), PLATE, "A1", {}, RAW)
    assert found == {3: path}
    masks = read_ph_masks(path)
    assert np.array_equal(masks["nuclei"], labels) and np.array_equal(masks["cells"], labels + 1)
    shutil.copytree(path, os.path.join(str(writer.path), field_key("A1", 4)))
    assert sorted(mask_paths(str(tmp_path), PLATE, "A1", {}, RAW)) == [3]
    write_label_field(writer, "A1", 4, {"nuclei": labels, "cells": labels})
    assert sorted(mask_paths(str(tmp_path), PLATE, "A1", {}, RAW)) == [3, 4]


def test_the_explicit_npz_format_still_writes_npz(tiles, tmp_path):
    run = tmp_path / "run"
    base._run(run, tiles, ["A1"], phases=("ph_segment",), ops_ph_image_format="npz", **SETTINGS)
    assert len(list((run / "flatfield" / "build").rglob(f"{RAW}/site-*.npz"))) == 8


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
