"""Item 1092: OME-Zarr 0.5 (and 0.6) arrays carry ``dimension_names``.

0.5 stores written before lacked the field and failed ome-zarr-models 0.5
validation. New ones write the axis names; old ones still read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("zarr")

from spacr.ome_zarr import read_ome_zarr_array, write_ome_zarr  # noqa: E402


def _write(path: Path, version: str, axes=("c", "y", "x")) -> np.ndarray:
    data = np.arange(3 * 64 * 64, dtype=np.uint16).reshape(3, 64, 64)
    write_ome_zarr(path, data, ngff_version=version, axes=list(axes), levels=2,
                   overwrite=True)
    return data


@pytest.mark.parametrize("version", ["0.5", "0.6"])
def test_every_level_names_its_dimensions(tmp_path, version):
    store = tmp_path / "a.ome.zarr"
    _write(store, version)
    for level in ("0", "1"):
        meta = json.loads((store / level / "zarr.json").read_text())
        assert meta["dimension_names"] == ["c", "y", "x"]


def test_05_store_validates_with_ome_zarr_models(tmp_path):
    pytest.importorskip("ome_zarr_models.v05")
    import zarr
    from ome_zarr_models.v05.image import Image

    store = tmp_path / "a.ome.zarr"
    _write(store, "0.5")
    image = Image.from_zarr(zarr.open_group(str(store), mode="r"))
    axes = [axis.name for axis in image.attributes.ome.multiscales[0].axes]
    assert axes == ["c", "y", "x"]


def test_old_05_store_without_dimension_names_still_reads(tmp_path):
    store = tmp_path / "old.ome.zarr"
    data = _write(store, "0.5")
    for level in ("0", "1"):
        path = store / level / "zarr.json"
        meta = json.loads(path.read_text())
        meta.pop("dimension_names")
        path.write_text(json.dumps(meta))
    assert np.array_equal(np.asarray(read_ome_zarr_array(store)), data)
