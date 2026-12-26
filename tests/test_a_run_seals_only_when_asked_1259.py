"""A finished run leaves its store as Parquet parts unless sealing is asked for (item 1259).

``ops_seal_store`` asks for it, and so does a store that was sealed before: a
run unseals it to write and seals it again at its end. ``spacr store unseal``
ends that, and ``spacr store reorganize --apply`` seals nothing new.
"""
from __future__ import annotations

import os

import pytest

from spacr import store, store_seal
from spacr.ops_settings import OPS_DEFAULTS
from spacr.project_layout import finish, reorganize, start
from tests.test_store_seal import _build, _frame


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "run"
    start(root, {"output_layout": "v2"})
    _build(str(root / "measurements"))
    return root


def _write(root):
    folder = str(root / "measurements")
    store.write_table(folder, "cells", _frame(7), plate="p1", well="B2")
    store.write_table(folder, "nucleus", _frame(8), plate="p1", well="B2")
    store.register(folder)


def test_a_new_run_is_not_sealed_unless_the_setting_is_on(run):
    assert OPS_DEFAULTS["ops_seal_store"] is False
    for settings in ({}, None, {"ops_seal_store": False}):
        finish(run, settings)
        assert not store_seal.is_sealed(str(run / "measurements"))
    finish(run, {"ops_seal_store": True})
    assert store_seal.is_sealed(str(run / "measurements"))


def test_a_sealed_project_stays_sealed_until_it_is_unsealed_by_name(run):
    folder = str(run / "measurements")
    store_seal.seal(folder)
    _write(run)
    assert "cells" not in _sealed(folder)
    finish(run, {"ops_seal_store": False})
    assert {"cells", "nucleus"} <= _sealed(folder)
    store_seal.unseal(folder)
    finish(run, {})
    assert {"cells", "nucleus"} <= _sealed(folder)
    store_seal._unseal_for_good(folder)
    _write(run)
    finish(run, {})
    assert _sealed(folder) == set()


def _sealed(folder):
    conn = store._connect(os.path.join(folder, store.CATALOG), read_only=True)
    try:
        return set(store_seal.sealed_tables(conn))
    finally:
        conn.close()


@pytest.mark.usefixtures("project_moves_on")
@pytest.mark.parametrize("sealed", [False, True])
def test_reorganize_leaves_the_store_as_it_found_it(tmp_path, sealed):
    """Paths in the tables are rewritten in both; only a sealed store is sealed after it."""
    import pandas as pd

    root = tmp_path / "run"
    (root / "fov.ome.zarr").mkdir(parents=True)
    (root / "fov.ome.zarr" / "zarr.json").write_text("{}", encoding="utf-8")
    folder = str(root / "measurements")
    store.write_table(folder, "crops", pd.DataFrame({
        "object_key": [1], "pool_store": ["fov.ome.zarr/A/1/0"]}), plate="p1", well="A1")
    store.register(folder)
    if sealed:
        store_seal.seal(folder)
    reorganize(root, dry_run=False)
    assert store_seal.is_sealed(folder) is sealed
    with store.open(folder) as opened:
        assert opened.sql("SELECT pool_store FROM crops")["pool_store"].tolist() == [
            "images/fov.ome.zarr/A/1/0"]
