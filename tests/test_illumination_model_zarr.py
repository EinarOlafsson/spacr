"""The illumination model is saved as a Zarr v3 group and reads back exactly as the ``.npz`` did.

spaCR 1.6.0.2 writes ``<plate>/illumination/illumination_model.zarr``. A path
ending in ``.npz`` still writes the legacy file (explicit opt-in), and a
saved ``.npz`` still loads. The proof that nothing computed changes: the same
model saved both ways loads to the same arrays, bit for bit, with the same
manifest, and corrects a field to the same bytes.
"""
from __future__ import annotations

import dataclasses
import os

import numpy as np
import pytest

pytest.importorskip("zarr")

from spacr import illumination as ill
from spacr.checkpoint import file_hash


def _model():
    """A model with a plain field (with a darkfield) and a nuclear field (with a block map)."""
    rng = np.random.default_rng(7)
    plain = ill.IlluminationField(
        plate="plate1", channels=(0, 1),
        flatfield=rng.uniform(0.5, 1.5, (2, 16, 12)).astype(np.float32),
        dark=np.asarray([100.0, 90.0], np.float32), n_fields=12,
        estimator="polynomial", degree=4, bin_size=2, floored=3,
        darkfield=rng.uniform(0, 5, (2, 16, 12)).astype(np.float32))
    nuclear = ill.NuclearIlluminationField(
        plate="plate2", channels=(0,),
        flatfield=rng.uniform(0.5, 1.5, (1, 16, 12)).astype(np.float32),
        dark=np.asarray([10.0], np.float32), n_fields=30,
        estimator=ill.NUCLEAR_ESTIMATOR, degree=2, bin_size=1,
        restore=(True,), block_maps={0: rng.uniform(0.8, 1.2, (4, 3)).astype(np.float32)},
        map_records={0: {"nuclei": 120, "blocks": 12}})
    return ill.IlluminationModel(fields={"plate1": plain, "plate2": nuclear},
                                 meta={"src": ["/data/plate1/merged"], "channels": [0, 1]})


def _same(a, b):
    """Every dataclass value of two fields, arrays compared bit for bit."""
    assert type(a) is type(b)
    for item in dataclasses.fields(a):
        left, right = getattr(a, item.name), getattr(b, item.name)
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
            assert np.asarray(left).dtype == np.asarray(right).dtype, item.name
            assert np.array_equal(left, right), item.name
        elif isinstance(left, dict) and left and isinstance(next(iter(left.values())), np.ndarray):
            assert left.keys() == right.keys(), item.name
            for key in left:
                assert np.array_equal(left[key], right[key]), (item.name, key)
        else:
            assert left == right, item.name


def test_zarr_and_npz_load_the_same_model(tmp_path):
    model = _model()
    zarr_path = model.save(str(tmp_path / "illumination" / ill.MODEL_NAME))
    npz_path = model.save(str(tmp_path / "legacy" / ill.LEGACY_MODEL_NAME))
    assert os.path.isdir(zarr_path) and zarr_path.endswith(".zarr")
    assert os.path.isfile(npz_path)
    from_zarr = ill.IlluminationModel.load(zarr_path)
    from_npz = ill.IlluminationModel.load(npz_path)
    assert from_zarr.meta == from_npz.meta == model.meta
    assert sorted(from_zarr.fields) == sorted(from_npz.fields) == ["plate1", "plate2"]
    for key in model.fields:
        _same(from_zarr.fields[key], from_npz.fields[key])
        _same(from_zarr.fields[key], model.fields[key])


def test_a_field_is_corrected_to_the_same_bytes(tmp_path):
    model = _model()
    from_zarr = ill.IlluminationModel.load(model.save(str(tmp_path / ill.MODEL_NAME)))
    from_npz = ill.IlluminationModel.load(model.save(str(tmp_path / ill.LEGACY_MODEL_NAME)))
    window = np.random.default_rng(1).integers(0, 4000, (16, 12, 2)).astype(np.uint16)
    left = from_zarr.field_for("plate1").correct_window(window, [0, 1])
    right = from_npz.field_for("plate1").correct_window(window, [0, 1])
    assert left.dtype == right.dtype
    assert left.tobytes() == right.tobytes()


def test_the_default_save_path_is_zarr_and_writes_no_npz(tmp_path):
    model = _model()
    model.meta["src"] = [str(tmp_path / "plate1" / "merged")]
    path = ill.enable_illumination_correction(model, verbose=False)
    try:
        written = os.environ[ill.MODEL_ENV_VAR]
        assert written == str(tmp_path / "plate1" / "illumination" / ill.MODEL_NAME)
        assert os.path.isdir(written)
        assert not any(name.endswith(".npz") for _d, _s, files in os.walk(tmp_path)
                       for name in files)
        ok, _why = ill.worker_delivery_status()
        assert ok
    finally:
        ill.disable_illumination_correction()
    assert path


def test_a_folder_with_only_the_legacy_model_is_still_found(tmp_path):
    folder = tmp_path / "illumination"
    assert ill.model_path_in(str(folder)) == str(folder / ill.MODEL_NAME)
    _model().save(str(folder / ill.LEGACY_MODEL_NAME))
    assert ill.model_path_in(str(folder)) == str(folder / ill.LEGACY_MODEL_NAME)
    _model().save(str(folder / ill.MODEL_NAME))
    assert ill.model_path_in(str(folder)) == str(folder / ill.MODEL_NAME)


def test_a_saved_model_folder_has_a_stable_digest(tmp_path):
    model = _model()
    first = model.save(str(tmp_path / "a" / ill.MODEL_NAME))
    second = model.save(str(tmp_path / "b" / ill.MODEL_NAME))
    assert file_hash(first) == file_hash(second)
    again = model.save(first)
    assert file_hash(again) == file_hash(second)
