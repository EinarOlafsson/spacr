"""Item 1086: flat-field maps live in a zarr store, legacy .npy still loads."""
import json
import os

import numpy as np

from spacr import ops_flatfield as of


def _maps():
    rng = np.random.default_rng(0)
    return {"DAPI": rng.random((8, 8)).astype(np.float32) + 0.5,
            "GFP": rng.random((8, 8)).astype(np.float32) + 0.5}


def _method():
    return {c: {"how": "zoom", "offset": 1.5} for c in ("DAPI", "GFP")}


def test_roundtrip_bit_identical_and_no_npy(tmp_path):
    maps = _maps()
    folder = str(tmp_path / "f")
    info = of.write_flat_maps(folder, "P1", maps, _method(), [("A1", 1)])
    assert not [n for n in os.listdir(folder) if n.endswith(".npy")]
    got, offsets, rec = of.load_flat_maps(folder, ["dapi", "GFP"])
    for c, key in (("dapi", "DAPI"), ("GFP", "GFP")):
        assert got[c].dtype == np.float32
        assert got[c].tobytes() == maps[key].tobytes()
    assert offsets["GFP"] == 1.5
    assert rec["md5"]["DAPI"] == info["md5"]["DAPI"] == of.flat_md5(maps["DAPI"])
    attrs = of.flat_map_attrs(folder, "GFP")
    assert attrs["channel"] == "GFP" and attrs["plate"] == "P1"


def test_never_overwritten(tmp_path):
    import pytest

    folder = str(tmp_path / "f")
    of.write_flat_maps(folder, "P1", _maps(), _method(), [("A1", 1)])
    with pytest.raises(FileExistsError):
        of.write_flat_maps(folder, "P1", _maps(), _method(), [("A1", 1)])


def test_legacy_npy_fallback(tmp_path):
    maps = _maps()
    folder = tmp_path / "old"
    folder.mkdir()
    for c, m in maps.items():
        np.save(folder / f"flat_P1_{c}.npy", m)
    (folder / "flat_info.json").write_text(json.dumps(
        {"plate": "P1", "method": _method()}))
    got, _off, info = of.load_flat_maps(str(folder), ["DAPI"])
    assert got["DAPI"].tobytes() == maps["DAPI"].tobytes()
    assert info["md5"]["DAPI"]
    assert not (folder / of.FLAT_STORE).exists()
    assert of.holds_flat_maps(str(folder))


def test_nuclear_copy_from_legacy_base(tmp_path):
    maps = _maps()
    base = tmp_path / "old"
    base.mkdir()
    for c, m in maps.items():
        np.save(base / f"flat_P1_{c}.npy", m)
    (base / "flat_info.json").write_text(json.dumps(
        {"plate": "P1", "method": _method()}))
    new = str(tmp_path / "new")
    nuc = maps["DAPI"] * 2
    of.write_nuclear_flat(new, "P1", "DAPI", nuc,
                          {"estimator": "nuclear_median", "offset": 1.0}, base=str(base))
    assert not [n for n in os.listdir(new) if n.endswith(".npy")]
    assert of.load_flat_map(new, "GFP").tobytes() == maps["GFP"].tobytes()
    assert of.load_flat_map(new, "DAPI").tobytes() == nuc.astype(np.float32).tobytes()
