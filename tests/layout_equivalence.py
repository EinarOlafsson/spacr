"""Helpers for the v1 / reorganized-v1 / native-v2 equivalence tests.

Each module's test runs one fixture three ways and asks for identical
tables (row order included), crops and masks. Only path text may differ.
"""
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

#: v2 path text -> the v1 spelling, for path-valued table columns.
_PATH_SWAPS = (("images/crops.ome.zarr", "crop.ome.zarr"),
               ("images/fov.ome.zarr", "fov.ome.zarr"),
               ("images/labels/masks", "masks"), ("images/stack", "stack"),
               ("images/orig", "orig"), ("measurements/data", "data"),
               ("measurements/datasets", "datasets"), ("images/merged", "merged"))


def text_column(series):
    """True for a column of text: object dtype (pandas 2) or a string dtype
    (the default for text under pandas 3)."""
    return series.dtype == object or isinstance(series.dtype, pd.StringDtype)


def unprefixed(frame, project=None):
    out = frame.copy()
    for column in out.columns:
        if text_column(out[column]):
            def swap(value):
                if isinstance(value, str):
                    if project is not None:
                        value = value.replace(str(project), "<project>")
                    for new, old in _PATH_SWAPS:
                        value = value.replace(new, old)
                return value
            out[column] = out[column].map(swap).astype(out[column].dtype)
    return out


def three_copies(source, root):
    """Copy ``source`` to ``root/{v1,re,v2}``; returns the three paths."""
    paths = []
    for name in ("v1", "re", "v2"):
        target = Path(root) / name
        shutil.copytree(source, target)
        paths.append(target)
    return paths


def store_tables(project):
    from spacr import store

    folder = str(Path(project) / "measurements")
    with store.open(folder) as opened:
        names = sorted(n for n in opened.tables() if not n.endswith(("__keys", "__rows")))
    return {name: unprefixed(store.read_frame(folder, table=name), project) for name in names}


#: Run provenance (ids, clocks, settings echoes) differs between any two runs.
PROVENANCE = ("settings_history", "run_history", "runs", "run_log", "run_records")


def assert_tables_identical(a, b):
    first, second = store_tables(a), store_tables(b)
    for name in PROVENANCE:
        first.pop(name, None)
        second.pop(name, None)
    assert sorted(first) == sorted(second)
    for tables in (first, second):
        if "measure_fields" in tables:
            # The size and modification time of a field's files, for a resume.
            tables["measure_fields"] = tables["measure_fields"].drop(
                columns="source_stamp", errors="ignore")
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name], check_exact=True, obj=name)


def tree(base, skip=(".json", ".lock", ".jsonl", ".part")):
    """``{relative path: bytes}`` of every data file below ``base``."""
    found = {}
    base = Path(base)
    if not base.exists():
        return found
    for path in sorted(base.rglob("*")):
        if path.is_file() and not path.name.endswith(skip) and not path.name.startswith("."):
            found[path.relative_to(base).as_posix()] = path.read_bytes()
    return found


def assert_trees_identical(a, b):
    first, second = tree(a), tree(b)
    assert sorted(first) == sorted(second), (sorted(first)[:5], sorted(second)[:5])
    for key in first:
        assert first[key] == second[key], key
