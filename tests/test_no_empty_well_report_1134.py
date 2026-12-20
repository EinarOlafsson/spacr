"""Item 1134: a plate-level phase leaves no folder or report on a well without tiles."""
from __future__ import annotations

import json
import os
import shutil

import pytest

pytest.importorskip("tifffile")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from tests.test_flatfield_wells_1100 import PLATE, SETTINGS, _prepare


def _run(root, tiles, wells):
    return ops_engine.run_ops({**SETTINGS, "dst_root": str(root), "plate": PLATE,
                               "phenotype_source": str(tiles)},
                              wells=wells, phases=["ph_flatfield"])


def _absent_a1(root):
    tiles = _prepare(root)
    for path in tiles.glob("*_A1_*"):
        path.unlink()
    shutil.rmtree(root / "A1")
    return tiles


def test_absent_well_gets_no_folder_or_report(tmp_path):
    tiles = _absent_a1(tmp_path)
    out = _run(tmp_path, tiles, ["A1", "A2"])
    assert not os.path.exists(tmp_path / "A1")
    assert "A1" not in out["wells"]
    assert "ph_flatfield" in json.loads((tmp_path / "A2" / "ops_report.json").read_text())
    assert (tmp_path / f"ops_flatfield_{PLATE}.json").is_file()


def test_wells_with_tiles_unchanged(tmp_path):
    tiles = _prepare(tmp_path)
    out = _run(tmp_path, tiles, ["A1", "A2"])
    assert sorted(out["wells"]) == ["A1", "A2"]
    for well in ("A1", "A2"):
        assert "ph_flatfield" in json.loads((tmp_path / well / "ops_report.json").read_text())


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
