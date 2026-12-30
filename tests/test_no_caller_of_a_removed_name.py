"""A merged duplicate leaves no caller behind (D1, one implementation).

Each name below was a copy that was deleted when its cluster was merged onto
one owner. ``tools/find_callers.py`` searches spacr/, tools/, tests/,
scripts/, services/, Notebooks/ and the docs (API manifest included) for an
import, an attribute read, a ``setattr``/``getattr`` by string or the dotted
name as text. Any hit is a caller that would now fail with an
``ImportError`` or ``AttributeError``.
"""
from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

REMOVED = (
    ("spacr.ops_reference", "_sha256", "spacr.checkpoint.file_hash"),
    ("spacr.ops_cell_cycle", "_sha256", "spacr.checkpoint.file_hash"),
    ("spacr.ops_scoring", "_sha256", "spacr.checkpoint.file_hash"),
    ("spacr.architecture_training", "_sha256", "spacr.checkpoint.file_hash"),
    ("spacr.power_ops", "_sha256", "spacr.checkpoint.file_hash"),
    ("spacr.example_data", "_digest", "spacr.checkpoint.file_hash"),
    ("spacr.embedder_bench", "_file_sha256", "spacr.checkpoint.file_hash"),
    ("spacr.illumination", "_file_sha256", "spacr.checkpoint.file_hash"),
    ("spacr.utils", "_union_find_root", "spacr.ops_objects._root"),
    ("spacr.plot", "_generate_mask_random_cmap", "spacr.plot.generate_mask_random_cmap"),
    ("spacr.utils", "_generate_mask_random_cmap", "spacr.plot.generate_mask_random_cmap"),
    ("spacr.deep_spacr", "_FLOWVIEW_TRUE_VALUES", "spacr.ml._FLOWVIEW_TRUE_VALUES"),
    ("spacr.qt.annotate_engine", "_ensure_cache_budget_sweep", "spacr.crops._ensure_cache_budget_sweep"),
    ("spacr.qt.widgets.timelapse_movie", "_ensure_cache_budget_sweep", "spacr.crops._ensure_cache_budget_sweep"),
    ("spacr.qt.widgets.timelapse_preview", "_ensure_cache_budget_sweep", "spacr.crops._ensure_cache_budget_sweep"),
    ("spacr.cli", "_archive_metadata_object", "spacr.cli._unique_keys"),
    ("spacr.qt.mask_engine", "_yolo_unique_object", "spacr.cli._unique_keys"),
    ("spacr.qt.screens.power", "_arrayed_plan_unique_keys", "spacr.cli._unique_keys"),
    ("spacr.figures.distributions", "_column", "spacr.columns._first_column"),
    ("spacr.figures.panels", "_column", "spacr.columns._first_column"),
    ("spacr.plate_qc", "_first_column", "spacr.columns._first_column"),
    ("spacr.trial_metrics", "_first_column", "spacr.columns._first_column"),
    ("spacr.cli_download", "_Parser", "spacr.cli._Parser"),
    ("spacr.foreign", "_sample", "spacr.resume._sample_fields"),
    ("spacr.qt.screens.hit_list", "_number", "spacr.hits._fmt"),
    ("spacr.timelapse", "_event_source_hash", "spacr.checkpoint.file_hash"),
    ("spacr.flowview.panel", "_MissingQtWidget", "spacr.flowview.items._MissingQtItem"),
)


def _finder():
    spec = importlib.util.spec_from_file_location("find_callers", ROOT / "tools" / "find_callers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_no_caller_of_a_removed_name():
    hits = _finder().find_references([(module, name) for module, name, _owner in REMOVED])
    owners = {(module, name): owner for module, name, owner in REMOVED}
    assert not hits, "callers of removed copies (use the owner named):\n" + "\n".join(
        "%s:%d %s -> %s" % (path, line, kind, owners.get(tuple(kind.split(" ", 1)[1].rsplit(".", 1)), "?"))
        for path, line, kind in hits)


@pytest.mark.parametrize("module,name,owner", REMOVED)
def test_the_removed_copy_is_gone_and_its_owner_is_there(module, name, owner):
    if module.startswith("spacr.qt."):
        pytest.importorskip("PySide6")
    assert not hasattr(importlib.import_module(module), name)
    owner_module, owner_name = owner.rsplit(".", 1)
    assert callable(getattr(importlib.import_module(owner_module), owner_name)) or owner_name.isupper()
