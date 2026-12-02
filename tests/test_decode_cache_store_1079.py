"""Item 1079: the decode field cache is a zarr store artifact, legacy .npz still reads."""
import os

import numpy as np

from spacr import ops_decode
from spacr.ops_field_cache import (field_cache_exists, field_cache_sites,
                                   load_field_cache, save_field_arrays)


def _evidence():
    rng = np.random.default_rng(1)
    return {"strength": rng.random(7).astype(np.float32),
            "values": rng.random((7, 3, 4)).astype(np.float32),
            "gap": rng.random((7, 2)).astype(np.float32),
            "id0": np.arange(7, dtype=np.int32), "owned0": np.ones(7, bool),
            "empty": np.zeros((0, 3), np.float64), "pix_names": np.array(["ab", "cde"]),
            "scalar": np.array(5, np.int64)}


def _same(a, b):
    assert sorted(a.files if hasattr(a, "files") else a) == sorted(b.files if hasattr(b, "files") else b)
    for key in (a.files if hasattr(a, "files") else a):
        assert a[key].dtype == b[key].dtype and np.array_equal(a[key], b[key]), key


def _folder(tmp_path):
    return str(tmp_path / "dst" / "A1" / "decode_cache")


def test_store_equals_npz_bit_for_bit(tmp_path):
    ev = _evidence()
    path = ops_decode.save_field_cache(_folder(tmp_path), 3, ev)
    ref = tmp_path / "ref.npz"
    np.savez_compressed(ref, **ev)
    with load_field_cache(path) as got, np.load(ref) as want:
        _same(got, want)
    assert os.path.isdir(tmp_path / "dst" / "decode_cache.zarr" / "A1" / "site0003")


def test_no_npz_written_by_default(tmp_path):
    ops_decode.save_field_cache(_folder(tmp_path), 1, _evidence())
    assert not [p for p in tmp_path.rglob("*.npz")]
    save_field_arrays(_folder(tmp_path), 2, _evidence(), legacy_npz=True)
    assert [p.name for p in tmp_path.rglob("*.npz")] == ["site0002.npz"]


def test_legacy_npz_fallback_reads_and_lists(tmp_path):
    folder = _folder(tmp_path)
    os.makedirs(folder)
    ev = _evidence()
    np.savez_compressed(os.path.join(folder, "site0005.npz"), **ev)
    ops_decode.save_field_cache(folder, 6, ev)
    assert field_cache_sites(folder) == [5, 6]
    assert [os.path.basename(p) for p in ops_decode._cache_paths(folder, [6])] == ["site0006.npz"]
    legacy = os.path.join(folder, "site0005.npz")
    assert field_cache_exists(legacy)
    with load_field_cache(legacy) as got:
        _same(got, ev)
    assert not field_cache_exists(os.path.join(folder, "site0009.npz"))
    assert not (tmp_path / "dst" / "decode_cache.zarr" / "A1" / "site0005").exists()


def test_revote_reads_store_cache(tmp_path):
    from spacr import ops_engine

    folder = _folder(tmp_path)
    ev = _evidence()
    path = ops_decode.save_field_cache(folder, 1, ev)
    rule = {"ring": {}}
    got = ops_decode._cached_evidence(path, rule, None)
    _same(got, ev)
    out = ops_engine._revote_field({"site": 1, "cycles": ["c1"], "revote": path,
                                    "rule_a": rule})
    assert "no field cache" not in str(out.get("skipped", ""))
    missing = ops_engine._revote_field({"site": 2, "cycles": ["c1"],
                                        "revote": os.path.join(folder, "site0002.npz"),
                                        "rule_a": rule})
    assert missing["skipped"] == "no field cache to revote from"
