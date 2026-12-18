"""A v2 OPS run writes every image store under images/ and the same values (1.6.0.2, stage 2).

The same two-field OPS fixture is run with ``output_layout`` ``v1`` and
``v2``. The ``v2`` run keeps no image store in the run folder itself
(``fov.ome.zarr``, ``crop.ome.zarr``, ``sbs/``, ``sbs_masks/``,
``flatfield/``): they are under ``images/``. Every store table and every
run-folder table holds the same values in the same row order; path-valued
columns differ only by the ``images/`` prefix, and the saved crops read
back bit-identical.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("zarr")

from spacr import ops_engine
from spacr.crop_store import _index_rows, read_crops
from spacr.project_layout import Layout
from tests import test_ops_ome_zarr_defaults_986 as defaults
from tests import test_ops_phenotype_run_v2 as fixture

models = fixture.models

#: Image stores a v1 run keeps in the run folder itself.
V1_IMAGE_ENTRIES = ("fov.ome.zarr", "crop.ome.zarr", "crops.ome.zarr", "sbs",
                    "sbs_masks", "flatfield")


def _run(root, layout, **extra):
    root.mkdir()
    settings = {**defaults._settings(root, False, True), "save_png": True,
                "output_layout": layout, **extra}
    settings.pop("ops_merged_root")
    fixture._write_tiles(root / "tiles", sites=(0, 1))
    run = root / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    fixture._placed(db, sites=(0, 1))
    ops_engine.run_ops(settings, phases=("ph_segment", "ph_measure"))
    from spacr.tabular import read_table

    cells = read_table(ops_engine._ph_cells_path(str(run), "A1"), canonicalise=False,
                       report=None)
    fixture._sequencing(db, root, cells)
    ops_engine.run_ops(settings, phases=fixture.FULL)
    return run


def _unprefixed(frame):
    out = frame.copy()
    for column in out.columns:
        if out[column].dtype == object:
            out[column] = out[column].map(
                lambda v: v.replace("images/crops.ome.zarr", "crop.ome.zarr")
                .replace("images/fov.ome.zarr", "fov.ome.zarr")
                if isinstance(v, str) else v)
    return out


def _tables(run):
    from spacr import store

    project = run / "measurements"
    names = sorted(p.name for p in (project / "tables").iterdir()
                   if p.is_dir() and not p.name.endswith("__keys"))
    return {name: _unprefixed(store.read_frame(str(project), table=name)) for name in names}


def test_v1_and_v2_runs_differ_only_in_paths(tmp_path, models):
    """One v1 and one v2 run of the fixture: the checks below, in order."""
    runs = (_run(tmp_path / "v1", "v1"), _run(tmp_path / "v2", "v2"))
    _images_under_images(runs)
    _store_tables_identical(runs)
    _run_folder_tables_identical(runs)
    _saved_crops_identical(runs)


def _images_under_images(runs):
    v1, v2 = runs
    assert Layout.of(v1).version == "v1" and Layout.of(v2).version == "v2"
    assert (v1 / "fov.ome.zarr").is_dir()
    assert not (v2 / "cache").exists() and not (v2 / ".ops_tile_index").exists()
    assert not [name for name in V1_IMAGE_ENTRIES if (v2 / name).exists()]
    assert (v2 / "images" / "fov.ome.zarr" / "zarr.json").is_file()
    assert (v2 / "images" / "crops.ome.zarr").is_dir()
    assert not glob.glob(str(v2 / "*.ome.zarr"))
    assert not glob.glob(str(v2 / "[!i]*" / "*.ome.zarr"))


def _store_tables_identical(runs):
    v1, v2 = runs
    first, second = _tables(v1), _tables(v2)
    assert sorted(first) == sorted(second)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name], check_exact=True,
                                      obj=name)


def _run_folder_tables_identical(runs):
    v1, v2 = runs
    names = sorted(os.path.basename(p) for p in glob.glob(str(v1 / "ops_*.parquet")))
    assert names
    assert names == sorted(os.path.basename(p) for p in glob.glob(str(v2 / "ops_*.parquet")))
    for name in names:
        pd.testing.assert_frame_equal(pd.read_parquet(v1 / name), pd.read_parquet(v2 / name),
                                      check_exact=True, obj=name)


def _saved_crops_identical(runs):
    v1, v2 = runs
    rows1 = _index_rows(v1 / "measurements", fixture.PLATE, "A1", "cell")
    rows2 = _index_rows(v2 / "measurements", fixture.PLATE, "A1", "cell")
    assert len(rows1) == len(rows2) == 8
    assert all(str(r["crop_store"]).startswith("images/crops.ome.zarr") for r in rows2
               if r.get("crop_store"))
    for (p1, m1), (p2, m2) in zip(read_crops(str(v1), rows1), read_crops(str(v2), rows2)):
        assert np.array_equal(p1, p2) and np.array_equal(m1, m2)


def test_keep_cache_keeps_the_working_files(tmp_path, models):
    """With keep_cache the v2 run leaves its tile index under cache/."""
    run = _run(tmp_path / "keep", "v2", keep_cache=True)
    assert (run / "cache" / "tile_index").is_dir()
    assert not (run / ".ops_tile_index").exists()


def test_finish_removes_cache_only_after_success_and_keeps_what_is_named(tmp_path):
    """finish runs only at a successful end; a failed run never calls it, so its cache stays."""
    from spacr.project_layout import finish, start

    project = tmp_path / "p"
    start(project, {"output_layout": "v2"})
    for name in ("tile_index", "decode.zarr", "flatfield_build"):
        (project / "cache" / name).mkdir(parents=True)
    assert finish(project, {"keep_cache": True}) == []
    removed = finish(project, {}, keep=("decode.zarr",))
    assert sorted(os.path.basename(p) for p in removed) == ["flatfield_build", "tile_index"]
    assert (project / "cache" / "decode.zarr").is_dir()
    finish(project, {})
    assert not (project / "cache").exists()
    v1 = tmp_path / "v1"
    (v1 / "fov.ome.zarr").mkdir(parents=True)
    (v1 / "cache").mkdir()
    assert finish(v1, {}) == [] and (v1 / "cache").is_dir()
