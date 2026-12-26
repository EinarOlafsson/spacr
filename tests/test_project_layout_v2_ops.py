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
import re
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
from tests.layout_equivalence import text_column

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
        if text_column(out[column]):
            out[column] = out[column].map(
                lambda v: v.replace("images/crops.ome.zarr", "crop.ome.zarr")
                .replace("images/fov.ome.zarr", "fov.ome.zarr")
                if isinstance(v, str) else v).astype(out[column].dtype)
    return out


def _tables(run):
    from spacr import store

    project = run / "measurements"
    with store.open(str(project)) as opened:
        names = sorted(n for n in opened.tables() if not n.endswith(("__keys", "__rows")))
    return {name: _unprefixed(store.read_frame(str(project), table=name)) for name in names}


def test_v1_and_v2_runs_differ_only_in_paths(tmp_path, models):
    """One v1 and one v2 run of the fixture: the checks below, in order."""
    runs = (_run(tmp_path / "v1", "v1"), _run(tmp_path / "v2", "v2"))
    from spacr.store_seal import is_sealed

    assert not any(is_sealed(str(run / "measurements")) for run in runs)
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
    assert (v1 / "A1" / "ops_report.json").is_file() and not (v2 / "A1").exists()
    assert (v2 / "measurements" / "wells" / "A1" / "ops_report.json").is_file()
    six = {"images", "measurements", "settings", "logs", "reports", "cache"}
    assert set(os.listdir(v2)) <= six - {"cache"}, sorted(os.listdir(v2))
    assert (v1 / "merged").is_dir() == (v2 / "images" / "merged").is_dir()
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
    assert names and not glob.glob(str(v2 / "ops_*"))
    run = v2 / "measurements" / "run"
    assert names == sorted(os.path.basename(p) for p in glob.glob(str(run / "ops_*.parquet")))
    for name in names:
        pd.testing.assert_frame_equal(pd.read_parquet(v1 / name), pd.read_parquet(run / name),
                                      check_exact=True, obj=name)
    exports = sorted(os.path.basename(p) for p in glob.glob(str(v1 / "ops_*.csv")))
    assert exports and exports == sorted(
        os.path.basename(p) for p in glob.glob(str(v2 / "reports" / "ops" / "ops_*.csv")))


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


def _file_md5s(folder):
    import hashlib

    found = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            found[str(path.relative_to(folder))] = hashlib.md5(path.read_bytes()).hexdigest()
    return found


@pytest.mark.usefixtures("project_moves_on")
def test_a_reorganized_v1_run_equals_a_native_v2_run(tmp_path, models):
    """A v1 run moved by ``spacr store reorganize`` holds what a v2 run writes:
    the same files outside measurements/ and cache/, byte for byte, the same
    store tables with no path left to strip, and the same saved crops."""
    from spacr.project_layout import reorganize

    old, native = _run(tmp_path / "v1", "v1"), _run(tmp_path / "v2", "v2")
    images_before = _file_md5s(old / "fov.ome.zarr")
    done = reorganize(old, dry_run=False)
    from spacr.store_seal import is_sealed

    assert not is_sealed(str(old / "measurements"))
    assert done["moved"] > 0 and done["patched"]
    assert Layout.of(old).version == "v2"
    assert _file_md5s(old / "images" / "fov.ome.zarr") == images_before
    assert (old / "cache" / "tile_index").exists() and not (old / ".ops_tile_index").exists()
    skip = ("measurements", "cache")
    assert done["record"] and os.path.isfile(done["record"])
    mine = {k: v for k, v in _file_md5s(old).items() if k.split("/")[0] not in skip
            and not k.startswith("logs/reorganize/")}
    theirs = {k: v for k, v in _file_md5s(native).items() if k.split("/")[0] not in skip}
    assert sorted(mine) == sorted(theirs)
    differ = sorted(k for k in mine if mine[k] != theirs[k])
    assert all(k.endswith(".json") for k in differ), differ
    for key in differ:
        a, b = _flat(_record(old / key, old)), _flat(_record(native / key, native))
        assert a == b, (key, {k: (a.get(k), b.get(k)) for k in set(a) | set(b)
                              if a.get(k) != b.get(k)})
    first, second = _tables(old), _tables(native)
    raw = {name: store_read(old, name) for name in first}
    assert sorted(first) == sorted(second)
    for name in first:
        pd.testing.assert_frame_equal(raw[name], store_read(native, name), check_exact=True,
                                      obj=name)
    _saved_crops_identical((native, old))
    from spacr.crops import _crops_intact
    from spacr.project_layout import _cut_records

    records = _cut_records(str(old))
    assert records and all(
        _crops_intact(str(old), plate, well,
                      str(old / "measurements"), done)
        for _path, plate, well, done in records)
    assert reorganize(old, dry_run=False)["moved"] == 0


#: Record fields that differ between any two runs (clocks, timings, hosts)
#: and the layout setting itself.
_VOLATILE = re.compile(r"(time|_at$|^at$|elapsed|seconds|duration|pid|host|started|finished|date|stamp|wall|commit|version|rss|memory|_gb$|^run_id$|^output_layout$)", re.I)


def _record(path, run):
    """A JSON record with its clock fields dropped and the run folder written as ``<run>``."""
    import json

    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if not _VOLATILE.search(str(k))}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, str):
            return value.replace(str(run.parent), "<run>")
        return value

    return clean(json.loads(path.read_text()))


def _flat(value, prefix=""):
    """A nested record as ``{dotted key: leaf}``."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            out.update(_flat(v, f"{prefix}{k}."))
        return out
    if isinstance(value, list):
        out = {}
        for i, v in enumerate(value):
            out.update(_flat(v, f"{prefix}{i}."))
        return out
    return {prefix.rstrip("."): repr(value)}


def store_read(run, name):
    from spacr import store

    return store.read_frame(str(run / "measurements"), table=name)
