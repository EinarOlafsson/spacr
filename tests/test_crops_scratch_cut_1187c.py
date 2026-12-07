"""Item 1187c: ``spacr crops <project> --out DIR`` is a scratch cut with no side effects.

Before, a cut with ``--out`` put its crops under ``DIR`` but still wrote
their ``crop_index`` rows into the PROJECT's store. Now the crops and their
index both go under ``DIR`` (``DIR/measurements``) and every file of the
project's store is unchanged, unless ``--register`` (``register=True``) is
given. The ``ph_crops`` phase (no ``out``) registers exactly as before: the
1187 equality tests cover its bytes and rows.
"""
from __future__ import annotations

import hashlib
import os

import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("zarr")

from spacr import crops as crops_module
from spacr.crop_store import _index_rows
from tests.test_cut_project_crops_1187 import built, models  # noqa: F401
from tests import test_ops_phenotype_run_v2 as fixture


def _store_files(store):
    """sha256 of every file of a store folder, by relative path."""
    found = {}
    for folder, _dirs, names in os.walk(store):
        for name in names:
            path = os.path.join(folder, name)
            with open(path, "rb") as handle:
                found[os.path.relpath(path, store)] = hashlib.sha256(
                    handle.read()).hexdigest()
    return found


def test_a_cut_with_out_leaves_the_project_store_unchanged(built, tmp_path):
    from spacr.__main__ import main

    root, _settings, _report, _files, rows = built
    project_store = root / "run" / "measurements"
    before = _store_files(project_store)
    scratch = tmp_path / "scratch"
    assert main(["crops", str(root / "run"), "--out", str(scratch)]) == 0
    assert _store_files(project_store) == before
    cut = _index_rows(scratch / "measurements", fixture.PLATE, "A1", "cell")
    assert len(cut) == len(rows) == 8
    assert {r["crop_key"] for r in cut} == {r["crop_key"] for r in rows}


def test_register_writes_the_rows_to_the_project_store(built, tmp_path):
    root, _settings, _report, _files, rows = built
    project_store = root / "run" / "measurements"
    before = _store_files(project_store)
    scratch = tmp_path / "scratch"
    report = crops_module.cut_project_crops(root / "run", out=scratch,
                                            fields=[1], register=True)
    assert report["wells"]["A1"]["crops"] == 4
    assert _store_files(project_store) != before
    kept = _index_rows(project_store, fixture.PLATE, "A1", "cell")
    assert {int(r["site"]) for r in kept} == {1}
    assert not (scratch / "measurements").exists()
