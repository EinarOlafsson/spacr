"""Temporary files of the classic writers go under cache/ in a v2 project (1.6.0.2).

The volumetric TIFF ingest stages its stacks in a temporary folder before it
links them into ``stack/``, and ``generate_dataset`` writes one temporary tar
per worker before it merges them. In a ``v2`` project both folders are made
under ``cache/`` (:func:`spacr.project_layout.cache_dir`) and removed with
``cache/`` itself when the step ends; a ``v1`` project keeps the folders it
used before.
"""
from __future__ import annotations

import os
import sqlite3
import tarfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from spacr import project_layout as pl


def test_cache_dir_is_under_cache_in_v2_and_unchanged_in_v1(tmp_path):
    v2 = tmp_path / "v2"
    pl.start(v2, {"output_layout": "v2"})
    folder = pl.cache_dir(v2, "temp_tars", v1=str(v2 / "elsewhere"))
    assert folder == str(v2 / "cache" / "temp_tars") and os.path.isdir(folder)
    (v2 / "cache" / "keep").mkdir()
    pl.release_cache_dir(v2, folder)
    assert not os.path.exists(folder) and (v2 / "cache" / "keep").is_dir()
    (v2 / "cache" / "keep").rmdir()
    inner = pl.cache_dir(v2, "a", "b")
    (v2 / "cache" / "a" / "b" / "f.bin").write_bytes(b"x")
    pl.release_cache_dir(v2, inner)
    assert not (v2 / "cache").exists()

    v1 = tmp_path / "v1"
    (v1 / "fov.ome.zarr").mkdir(parents=True)
    assert pl.cache_dir(v1, "temp_tars", v1=str(v1 / "datasets" / "temp_tars")) == str(
        v1 / "datasets" / "temp_tars")
    assert pl.cache_dir(v1) == str(v1)
    assert not (v1 / "cache").exists() and not (v1 / "datasets").exists()


def test_volumetric_ingest_stages_under_cache_in_v2(tmp_path, monkeypatch):
    import tempfile

    import spacr.io as IO
    from tests.test_raw_volumetric_tiffs_f551 import _settings, _write

    root = tmp_path / "vol"
    root.mkdir()
    pl.start(root, {"output_layout": "v2"})
    _write(root, 1)
    made = []
    real = tempfile.mkdtemp

    def recording(*args, **kwargs):
        path = real(*args, **kwargs)
        made.append(path)
        return path

    monkeypatch.setattr(IO.tempfile, "mkdtemp", recording)
    IO._preprocess_volume_tiffs(_settings(root))
    staged = [p for p in made if os.path.basename(p).startswith(".spacr-volume-")]
    assert staged and all(os.path.dirname(p) == str(root / "cache") for p in staged)
    assert not (root / "cache").exists()
    assert not [n for n in os.listdir(root) if n.startswith(".spacr-volume-")]
    assert (root / "images" / "stack" / ".spacr_volume_ingest.json").is_file()


def _png(path):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    Image.fromarray(np.full((8, 8, 3), 200, np.uint8)).save(str(path))
    return str(path)


def test_dataset_temporary_tars_are_under_cache_in_v2(tmp_path, monkeypatch):
    import spacr.io as IO

    src = tmp_path / "plate1"
    pl.start(src, {"output_layout": "v2"})
    (src / "measurements").mkdir(parents=True)
    paths = [_png(src / "data" / "cell_png" / f"plate1_r1_c{i % 2 + 1}_f1_o{i + 1}.png")
             for i in range(6)]
    with sqlite3.connect(src / "measurements" / "measurements.db") as con:
        pd.DataFrame({"png_path": paths, "cell_id": [f"o{i + 1}" for i in range(6)]}
                     ).to_sql("png_list", con, index=False)
    read = []
    real = tarfile.open

    def recording(name=None, mode="r", *args, **kwargs):
        if str(mode).startswith("r"):
            read.append(str(name))
        return real(name, mode, *args, **kwargs)

    monkeypatch.setattr(IO.tarfile, "open", recording)
    tar = IO.generate_dataset({"src": str(src), "file_metadata": None,
                               "experiment": "e1", "sample": None})
    temporary = [p for p in read if os.path.basename(p).startswith("temp_")]
    if not temporary:
        pytest.skip("the selected crops were written in one process, without temporary tars")
    assert all(os.path.dirname(p) == str(src / "cache" / "temp_tars") for p in temporary)
    assert os.path.dirname(tar) == str(src / "measurements" / "datasets")
    assert not (src / "cache").exists()
    assert not (src / "measurements" / "datasets" / "temp_tars").exists()
