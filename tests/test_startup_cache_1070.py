"""Item 1070: the tile index is walked once per run, and recording provenance stays light."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import pytest

from spacr import ops_engine, utils


def _plate(root, wells=("A1", "B2"), sites=(0, 1, 2)):
    """A synthetic phenotype plate: two folders of empty tiles."""
    for folder in ("phenotype", os.path.join("phenotype", "extra")):
        os.makedirs(root / folder, exist_ok=True)
    for well in wells:
        for site in sites:
            for channel in ("DAPI", "GFP"):
                name = f"20X_DAPI-GFP_{well}_{channel}_Site-{site}.tif"
                (root / "phenotype" / name).write_bytes(b"x")
    (root / "phenotype" / "extra" / "20X_DAPI-GFP_C3_DAPI_Site-0.tif").write_bytes(b"x")
    (root / "phenotype" / "junk.tif.lftp-pget-status").write_bytes(b"x")
    return str(root / "phenotype")


def _age(source, seconds=60):
    """Make every folder under ``source`` look ``seconds`` old (a settled plate)."""
    import time
    old = time.time() - seconds
    for base, _dirs, _files in os.walk(source):
        os.utime(base, (old, old))


def _cache_files(destination):
    folder = destination / ops_engine._TILE_INDEX_CACHE
    return sorted(folder.glob("*.json")) if folder.is_dir() else []


def _same(one, two):
    """Equal, and in the same key order at every level."""
    return json.dumps(one) == json.dumps(two)


def test_a_cached_index_equals_a_fresh_walk(tmp_path):
    source, run = _plate(tmp_path / "src"), tmp_path / "run"
    _age(source)
    fresh = ops_engine._index_tiles(source, "uncycled")
    first = ops_engine._cached_tile_index(str(run), source, "uncycled")
    assert _same(first, fresh) and len(_cache_files(run)) == 1
    walks = []
    real = ops_engine._index_tiles
    ops_engine._index_tiles = lambda *a, **k: (walks.append(a), real(*a, **k))[1]
    try:
        second = ops_engine._cached_tile_index(str(run), source, "uncycled")
    finally:
        ops_engine._index_tiles = real
    assert walks == []
    assert _same(second, fresh)


def test_a_changed_folder_mtime_invalidates_the_cache(tmp_path):
    source, run = _plate(tmp_path / "src"), tmp_path / "run"
    _age(source)
    before = ops_engine._cached_tile_index(str(run), source, "uncycled")
    added = os.path.join(source, "extra", "20X_DAPI-GFP_D4_DAPI_Site-0.tif")
    open(added, "wb").close()
    os.utime(os.path.dirname(added), (1.5e9, 1.5e9))
    after = ops_engine._cached_tile_index(str(run), source, "uncycled")
    assert "D4" in after and "D4" not in before
    assert _same(after, ops_engine._index_tiles(source, "uncycled"))
    os.remove(added)
    os.utime(os.path.dirname(added), (1.4e9, 1.4e9))
    assert "D4" not in ops_engine._cached_tile_index(str(run), source, "uncycled")


@pytest.mark.parametrize("damage", [b"", b"{not json", b"[]", b'{"key": 1}',
                                    b'{"key": "x", "folders": 3, "index": []}'])
def test_a_corrupt_cache_falls_back_to_the_walk(tmp_path, damage):
    source, run = _plate(tmp_path / "src"), tmp_path / "run"
    _age(source)
    ops_engine._cached_tile_index(str(run), source, "uncycled")
    for path in _cache_files(run):
        path.write_bytes(damage)
    again = ops_engine._cached_tile_index(str(run), source, "uncycled")
    assert _same(again, ops_engine._index_tiles(source, "uncycled"))


def test_a_cache_with_a_wrong_index_shape_is_not_trusted(tmp_path):
    source, run = _plate(tmp_path / "src"), tmp_path / "run"
    _age(source)
    ops_engine._cached_tile_index(str(run), source, "uncycled")
    for path in _cache_files(run):
        saved = json.loads(path.read_text())
        saved["index"] = ["wrong"]
        path.write_text(json.dumps(saved))
    assert _same(ops_engine._cached_tile_index(str(run), source, "uncycled"),
                 ops_engine._index_tiles(source, "uncycled"))


def test_the_cache_never_goes_into_the_source_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    source = _plate(tmp_path / "src")
    ops_engine._cached_tile_index(source, source, "uncycled")
    assert not os.path.exists(os.path.join(source, ops_engine._TILE_INDEX_CACHE))
    assert os.path.isdir(tmp_path / "xdg" / "spacr" / "ops_tile_index")


def test_acquisition_folders_are_walked_once(tmp_path):
    source, run = _plate(tmp_path / "src"), tmp_path / "run"
    _age(source)
    acquisitions = {"folders": [(source, ["DAPI", "GFP"])], "register_on": "DAPI"}
    fresh = ops_engine._ph_acquisition_index(source, acquisitions)
    first = ops_engine._ph_acquisition_index(source, acquisitions, str(run))
    assert len(_cache_files(run)) >= 1
    walks = []
    real = ops_engine._index_tiles
    ops_engine._index_tiles = lambda *a, **k: (walks.append(a), real(*a, **k))[1]
    try:
        second = ops_engine._ph_acquisition_index(source, acquisitions, str(run))
    finally:
        ops_engine._index_tiles = real
    assert walks == [] and _same(first, fresh) and _same(second, fresh)


def test_the_weights_md5_is_kept_between_processes(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    weights = tmp_path / "w.bin"
    weights.write_bytes(b"abc" * 100)
    expected = hashlib.md5(weights.read_bytes()).hexdigest()
    monkeypatch.setattr(utils, "_CPSAM_MD5_SEEN", {})
    assert utils.weights_md5(str(weights)) == expected
    monkeypatch.setattr(utils, "_CPSAM_MD5_SEEN", {})
    monkeypatch.setattr(utils, "_file_md5", lambda path: pytest.fail("re-read"))
    assert utils.weights_md5(str(weights)) == expected
    # corrupt store: recomputed, never wrong
    (tmp_path / "xdg" / "spacr" / "weights_md5.json").write_text("{bad")
    monkeypatch.setattr(utils, "_CPSAM_MD5_SEEN", {})
    monkeypatch.undo()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert utils.weights_md5(str(weights)) == expected


def test_software_versions_keep_their_fields():
    versions = ops_engine._software_versions.__wrapped__()
    assert list(versions) == ["spacr", "cellpose", "torch", "torch_cuda", "cudnn"]
    from spacr import __version__
    assert versions["spacr"] == str(__version__)


def test_importing_the_provenance_module_does_not_pull_the_heavy_libraries():
    code = ("import sys, spacr.ops_engine; "
            "bad = [m for m in ('torch', 'cellpose', 'napari', 'PySide6', 'PyQt6', "
            "'sklearn') if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr

