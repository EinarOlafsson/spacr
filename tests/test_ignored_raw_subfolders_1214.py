"""Subfolders named ``_...`` or ``.``... hold no tiles of a run (item 1214).

``c2/_quarantine_truncated_1203`` held the damaged copies of tiles fetched
again; the index took it for a second acquisition and refused the plate.
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest

pytest.importorskip("pyarrow")
tifffile = pytest.importorskip("tifffile")

from spacr import ops_engine                                           # noqa: E402
from spacr.raw_integrity import (check_raw_main, raw_files_in,          # noqa: E402
                                 walk_raw_folders)
from tests.test_ops_phenotype_run_v2 import models                     # noqa: E402,F401
from tests.test_ops_raw_exclusion_1214 import _prepared, _run, _tile    # noqa: E402

SBS = "10X_c{cycle}_A1_CY5_Site-{site}.tif"
NAMES = ["_quarantine_truncated_1203", ".trash"]


def _sbs(root, cycles=(1, 2), sites=(0, 1)):
    """A small sequencing folder, one subfolder per cycle."""
    for cycle in cycles:
        (root / f"c{cycle}").mkdir(parents=True)
        for site in sites:
            (root / f"c{cycle}" / SBS.format(cycle=cycle, site=site)).write_bytes(b"II")
    return root


def _set_aside(folder, name, files):
    """Put copies of ``files`` in ``folder/name`` and one more file below it."""
    below = folder / name / "deeper"
    below.mkdir(parents=True)
    for path in files:
        shutil.copy(path, folder / name)
    (below / "note.txt").write_text("x")
    return folder / name


@pytest.mark.parametrize("name", NAMES)
def test_a_set_aside_folder_is_no_second_acquisition(tmp_path, name):
    root = _sbs(tmp_path / "plate")
    want = ops_engine._index_tiles(str(root), "cycled")
    tile = root / "c2" / SBS.format(cycle=2, site=0)
    folder = _set_aside(root / "c2", name, [tile])
    aside = []
    assert ops_engine._index_tiles(str(root), "cycled", aside=aside) == want
    assert aside == [{"folder": str(folder), "files": 2}]
    (root / "again").mkdir()
    shutil.copy(tile, root / "again")
    with pytest.raises(ValueError, match="two acquisitions"):
        ops_engine._index_tiles(str(root), "cycled")


@pytest.mark.parametrize("name", NAMES)
def test_a_source_path_with_such_a_name_is_searched(tmp_path, name):
    root = _sbs(tmp_path / name / "_plate")
    index = ops_engine._index_tiles(str(root), "cycled")
    assert sorted(index["A1"]) == [1, 2]
    assert len(raw_files_in(str(root), recursive=True)) == 4
    assert [f for f, _names in walk_raw_folders(str(root))][0] == str(root)


def test_the_cached_index_keeps_the_list_and_follows_the_folder(tmp_path, monkeypatch):
    root = _sbs(tmp_path / "plate")
    folder = _set_aside(root / "c2", NAMES[0], [])
    run = str(tmp_path / "run")
    first, second, third = [], [], []
    index = ops_engine._cached_tile_index(run, str(root), "cycled", aside=first)
    with monkeypatch.context() as patch:
        patch.setattr(ops_engine, "_index_tiles", None)
        assert ops_engine._cached_tile_index(run, str(root), "cycled", aside=second) == index
    assert first == second == [{"folder": str(folder), "files": 1}]
    (folder / "deeper" / "more.txt").write_text("x")
    later = (folder / "deeper").stat().st_mtime_ns + 10 ** 9           # two writes can share one clock tick
    os.utime(folder / "deeper", ns=(later, later))
    ops_engine._cached_tile_index(run, str(root), "cycled", aside=third)
    assert third[0]["files"] == 2


def test_acquisition_folders_follow_the_same_rule(tmp_path):
    """Below an acquisition folder the rule holds; a folder the setting names is read."""
    for folder in ("first", "_second"):
        (tmp_path / folder).mkdir()
    (tmp_path / "first" / "20X_DAPI-GFP_A1_DAPI_Site-0.tif").write_bytes(b"II")
    (tmp_path / "_second" / "20X_A594_A1_A594_Site-0.tif").write_bytes(b"II")
    _set_aside(tmp_path / "first", "_old", [tmp_path / "first" / "20X_DAPI-GFP_A1_DAPI_Site-0.tif"])
    aside = []
    index, _ignored = ops_engine._ph_acquisition_index(
        str(tmp_path), ops_engine._ph_acquisitions({
            "ops_ph_acquisitions": {"first": "DAPI", "_second": "A594"}}), aside=aside)
    [files] = [f for sites in index["A1"].values() for f in sites.values()]
    assert {os.path.basename(os.path.dirname(p)) for p in files.values()} == {"first", "_second"}
    assert [os.path.basename(e["folder"]) for e in aside] == ["_old"]


def test_a_run_reports_the_folders_it_did_not_search(tmp_path, models, capsys):
    root = _prepared(tmp_path / "well")
    _set_aside(root / "tiles", NAMES[0], [_tile(root, 1), _tile(root, 2)])
    want = [{"source": "phenotype_source", "folder": NAMES[0], "files": 3}]
    out = _run(root)
    assert out["raw_check"].startswith("the check before the run is a sample")
    assert "checked in full when it is read" in out["wells"]["A1"]["raw_check"]
    assert out["ignored_subfolders"] == want
    assert f"subfolder {NAMES[0]} was not searched (3 file(s))" in capsys.readouterr().out
    path = root / "run" / "A1" / "ops_report.json"
    assert json.loads(path.read_text())["ignored_subfolders"] == want
    shutil.rmtree(root / "tiles" / NAMES[0])
    assert "ignored_subfolders" not in _run(root)
    assert not json.loads(path.read_text()).get("ignored_subfolders")


def test_check_raw_lists_such_a_folder_and_does_not_scan_it(tmp_path, capsys):
    image = np.random.default_rng(0).integers(100, 4000, (64, 64), dtype="uint16")
    tifffile.imwrite(tmp_path / "a.tif", image)
    (tmp_path / NAMES[0]).mkdir()
    (tmp_path / NAMES[0] / "cut.tif").write_bytes(b"II*\0")
    assert check_raw_main([str(tmp_path), "--recursive"]) == 0
    assert f"NOTE ignored_subfolder {tmp_path / NAMES[0]}: 1 file(s)" in capsys.readouterr().out
    assert check_raw_main([str(tmp_path / NAMES[0])]) == 1


def test_hidden_companion_files_are_no_tiles_but_an_underscore_name_is(tmp_path):
    """macOS writes ``._name.tif`` beside ``name.tif``; it is neither indexed nor checked."""
    from spacr import raw_integrity

    plane = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64)
    for name in ("10X_c1_A1_DAPI_Site-0.tif", "_10X_c1_A1_DAPI_Site-1.tif"):
        tifffile.imwrite(tmp_path / name, plane)
        (tmp_path / f"._{name}").write_bytes(b"\x00\x05\x16\x07" + bytes(60))
    found = [os.path.basename(p) for p in raw_integrity.raw_files_in(str(tmp_path))]
    assert found == ["10X_c1_A1_DAPI_Site-0.tif", "_10X_c1_A1_DAPI_Site-1.tif"]
    assert raw_integrity.raw_files_in(str(tmp_path), recursive=True) == raw_integrity.raw_files_in(str(tmp_path))
    raw_integrity.require_intact_raw(raw_integrity.raw_files_in(str(tmp_path)))
    index = str(ops_engine._index_tiles(str(tmp_path)))
    assert "10X_c1_A1_DAPI_Site-0.tif" in index and "._" not in index


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
