"""``tools/check_rescued_measured.py`` on a small synthetic run.

A two-field run whose seam cell is rescued at its new field's edge gets
its store written with the edge rule from before the fix (the rescued
owner left out, as on Home FINAL_A1 site 203). The tool copies the run,
re-runs ``ph_tables`` on the copy (the synthetic run has no images to
measure or merge), and reports the rescued cell measured, the invariant
holding, and every other value the same; the original run folder is not
changed by a byte.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os

import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from tests.test_rescued_edge_cell_measured import (ORIGINS, EDGE_SEAM, _links,
                                                   _rescued_owner)
from tests.test_seam_rescue_1139b import NORMAL, PLATE, _run, _settings

_TOOL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(
    __file__))), "tools", "check_rescued_measured.py")


def _tool():
    """The tool, imported from its path."""
    spec = importlib.util.spec_from_file_location("check_rescued_measured", _TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _digest(folder):
    """Every file under ``folder`` with its sha256."""
    out = {}
    for base, _dirs, files in os.walk(folder):
        for name in files:
            path = os.path.join(base, name)
            with open(path, "rb") as handle:
                out[os.path.relpath(path, folder)] = hashlib.sha256(
                    handle.read()).hexdigest()
    return out


@pytest.fixture
def old_store(tmp_path, monkeypatch):
    """The synthetic run with its store written by the old edge rule."""
    root = tmp_path / "run"
    root.mkdir()
    db, report = _run(root, NORMAL + [EDGE_SEAM], raw=True, origins=ORIGINS,
                      monkeypatch=monkeypatch)
    assert report["cells_rescued"] == 1
    _links(root, db)
    owner = _rescued_owner(root)
    key = (int(owner["site"].iloc[0]), int(owner["label"].iloc[0]))
    real = ops_engine._ph_owned_cells
    with monkeypatch.context() as patch:
        def old_rule(destination, well, cells, settings, counts=None, sites=None):
            """The edge rule before the fix."""
            owned = real(destination, well, cells, settings, counts=counts,
                         sites=sites)
            hit = ((cells["site"].astype(int) == key[0])
                   & (cells["label"].astype(int) == key[1])).to_numpy()
            return owned & ~hit
        patch.setattr(ops_engine, "_ph_owned_cells", old_rule)
        patch.setattr(ops_engine, "_ph_require_linked_measured",
                      lambda *a, **k: None)
        ops_engine._ph_tables(db, PLATE, ["A1"], _settings(), str(root))
    return tmp_path, root, key


def test_the_tool_reports_the_rescued_cell_measured_on_a_copy(old_store):
    tmp_path, root, key = old_store
    tool = _tool()
    before = _digest(root)
    copy = tool.copy_run(str(root), str(tmp_path / "copy"))
    settings = dict(_settings(), plate=PLATE)
    tool.rerun(copy, "A1", ["ph_tables"], settings)
    report = tool.compare(str(root), copy, "A1", [key])
    assert report["ok"], report["problems"]
    assert report["expected"] == [{"site": key[0], "label": key[1],
                                   "measured_now": True,
                                   "measured_before": False}]
    assert report["linked_unmeasured_before"] == [key]
    assert report["linked_unmeasured"] == []
    assert report["owners_unmeasured_before"] == [key]
    assert report["owners_unmeasured"] == []
    for table in ("cell", "nucleus", "cytoplasm"):
        found = report["tables"][table]
        assert found["added"] == [key] and found["lost"] == []
        assert found["differing_columns"] == {}
    assert _digest(root) == before, "the original run folder was written"
    with pytest.raises(SystemExit):
        tool.copy_run(str(root), copy)
    with pytest.raises(SystemExit):
        tool.copy_run(str(root), str(root / "inside"))


def test_direct_count_finds_an_owner_cell_absent_from_merge(old_store):
    tmp_path, root, key = old_store
    tool = _tool()
    parts = tool.store_parts(str(root), "A1")
    only_cell = {"cell": parts["cell"]}
    assert tool.linked_unmeasured(str(root), "A1", only_cell) == []
    assert tool.owners_unmeasured(str(root), "A1", only_cell) == [key]


def test_the_tool_fails_on_rows_it_was_not_told_to_expect(old_store):
    tmp_path, root, key = old_store
    tool = _tool()
    copy = tool.copy_run(str(root), str(tmp_path / "copy"))
    tool.rerun(copy, "A1", ["ph_tables"], dict(_settings(), plate=PLATE))
    report = tool.compare(str(root), copy, "A1", [(key[0], key[1] + 1)])
    assert not report["ok"]
    assert any("unexpected added rows" in p for p in report["problems"])
    assert any("still not measured" in p for p in report["problems"])


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
