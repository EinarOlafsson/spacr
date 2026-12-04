"""Item 1139h: ``reown-fields`` writes the store, the one source of truth.

Before, a non-dry ``spacr store reown-fields`` wrote the new owners and the
rescued cells only to the run folder's per-copy tables
(``ops_phenotype_cells_<well>``, ``ops_maskpass_<well>``,
``ops_cross_field_<well>``); the store's ``cell`` table, which the Database
Browser, Classify, the aggregate's readers and ``ph_tables`` users read,
kept the OLD ownership.

RATCHET: a store written from a stale ownership table (one owner flipped
to the other copy, the seam cell not rescued) is re-owned without a dry
run; afterwards the store ``cell`` table equals the new ownership table row
for row -- the owned set, ``owner_status`` and the rescue provenance
(``rescue_source_field``, ``rescue_source_label``,
``rescue_clipped_fraction``) in the key vocabulary's dtypes -- and a dry
run leaves every byte of the store as it was. ``ph_tables``, ``merge`` and
``aggregate`` carry ``owner_status`` to their outputs.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine, store
from tests.test_seam_rescue_1139b import NORMAL, PLATE, SEAM, _run, _settings
from tests.test_ops_phenotype_run_v2 import (  # noqa: F401  (fixtures)
    FULL, _run as _run_v2, measured, models)

_PROVENANCE = list(ops_engine._PH_OWNER_PROVENANCE)


def _stale(root):
    """Make the ownership table an older one: the seam cell not rescued
    (owned by its farther copy) and one normal seam cell owned by its other
    copy. Returns the table as it was."""
    path = ops_engine._ph_cross_field_path(str(root), "A1")
    good = pd.read_parquet(path)
    table = good[~(good["is_owner"] & good["rescue_source_field"].notna())
                 ].copy()
    seam = table["owner_status"] == "rescued"
    for name in ("rescue_source_field", "rescue_source_label",
                 "rescue_clipped_fraction"):
        table.loc[seam, name] = np.nan
    first = table[seam].iloc[0]
    table.loc[seam, ["owner_field", "owner_label"]] = [first["site"],
                                                       first["label"]]
    table.loc[seam, "owner_status"] = "nearest_missed"
    pairs = table[(table["n_copies"] == 2) & ~seam]
    component = pairs["component"].iloc[0]
    other = pairs[(pairs["component"] == component) & ~pairs["is_owner"]
                  ].iloc[0]
    mine = table["component"] == component
    table.loc[mine, ["owner_field", "owner_label"]] = [other["site"],
                                                       other["label"]]
    table["is_owner"] = ((table["site"] == table["owner_field"])
                         & (table["label"] == table["owner_label"]))
    table.to_parquet(path)
    return good


def _store_cells(root):
    """The store ``cell`` table, every column."""
    with store.open(os.path.join(str(root), "measurements")) as opened:
        return opened.query(table="cell")


def _owned_rows(root):
    """The owned, whole copies of the ownership table, as the store keys them."""
    table = pd.read_parquet(ops_engine._ph_cross_field_path(str(root), "A1"))
    owned = table[table["is_owner"].astype(bool)
                  & ~table["touches_field_edge"].astype(bool)]
    return owned.assign(field=owned["site"].astype(np.int64),
                        object_label=owned["label"].astype(np.int64))


def _compare(cells, owned):
    """The store rows equal the owned copies, row for row."""
    key = ["field", "object_label"]
    found = cells.assign(field=cells["field"].astype(np.int64),
                         object_label=cells["object_label"].astype(np.int64)
                         ).sort_values(key).reset_index(drop=True)
    expected = owned.sort_values(key).reset_index(drop=True)
    assert found[key].values.tolist() == expected[key].values.tolist()
    assert found["owner_status"].tolist() == expected["owner_status"].tolist()
    for name in ("rescue_source_field", "rescue_source_label"):
        assert (found[name].astype("Float64").tolist()
                == pd.array(expected[name], dtype="Float64").tolist()), name
    assert np.allclose(found["rescue_clipped_fraction"].to_numpy(float),
                       expected["rescue_clipped_fraction"].to_numpy(float),
                       equal_nan=True)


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
def stale_store(tmp_path, monkeypatch):
    """A two-field run whose store was written from a stale ownership table."""
    db, report = _run(tmp_path, NORMAL + [SEAM], raw=True,
                      monkeypatch=monkeypatch)
    assert report["cells_rescued"] == 1
    good = _stale(tmp_path)
    ops_engine._ph_tables(db, PLATE, ["A1"], _settings(), str(tmp_path))
    return tmp_path, db, good


def test_a_reown_writes_the_store_cell_table_row_for_row(stale_store):
    root, _db, good = stale_store
    before = _store_cells(root)
    assert "rescued" not in set(before["owner_status"])
    assert len(before) == len(_owned_rows(root))

    result = ops_engine.reown_cross_field(str(root), settings=_settings())
    well = result["wells"][0]
    assert well["owners_changed"] == 2
    assert well["store"]["tables"] == ["cell", "cytoplasm", "nucleus"]

    table = pd.read_parquet(ops_engine._ph_cross_field_path(str(root), "A1"))
    pd.testing.assert_frame_equal(table, good)
    cells = _store_cells(root)
    owned = _owned_rows(root)
    _compare(cells, owned)
    rescued = cells[cells["owner_status"] == "rescued"]
    assert len(rescued) == 1
    assert int(rescued["field"].iloc[0]) == 1
    assert int(rescued["rescue_source_field"].iloc[0]) == 0
    assert (cells["owner_status"] == "rescued").sum() == 1
    assert (cells.loc[cells["owner_status"] != "rescued",
                      "rescue_source_field"].isna().all())
    # The merged-away and excluded copies left the store: one row per cell.
    assert len(cells) == len(owned) == int(owned["component"].nunique())
    with store.open(os.path.join(str(root), "measurements")) as opened:
        parts = [f for f in opened._files if f["table_name"] == "cell"
                 and f["kind"] == "parquet"]
        assert len(parts) == 1
        for name in ("nucleus", "cytoplasm"):
            other = opened.query(table=name)
            assert sorted(other["object_key"]) == sorted(cells["object_key"])
            assert other["owner_status"].notna().all()
    import pyarrow.parquet as pq

    schema = pq.ParquetFile(os.path.join(str(root), "measurements",
                                         parts[0]["path"])).schema_arrow
    assert {n: str(schema.field(n).type) for n in _PROVENANCE} == {
        "owner_status": "string", "rescue_source_field": "int32",
        "rescue_source_label": "uint32", "rescue_clipped_fraction": "float"}


def test_a_dry_run_leaves_the_store_untouched(stale_store):
    root, _db, _good = stale_store
    folder = os.path.join(str(root), "measurements")
    before = _digest(folder)
    result = ops_engine.reown_cross_field(str(root), settings=_settings(),
                                          dry_run=True)
    assert result["wells"][0]["owners_changed"] == 2
    assert "store" not in result["wells"][0]
    assert _digest(folder) == before


def test_a_run_without_ph_tables_is_left_for_ph_tables(tmp_path, monkeypatch):
    """No store cell table yet: the re-own says so and writes no store."""
    _run(tmp_path, NORMAL + [SEAM], raw=True, monkeypatch=monkeypatch)
    result = ops_engine.reown_cross_field(str(tmp_path), settings=_settings())
    assert "no cell table" in result["wells"][0]["store"]["skipped"]
    with store.open(str(tmp_path / "measurements")) as opened:
        assert "cell" not in opened.tables()


def test_ph_tables_carries_owner_status_and_rescue_provenance(tmp_path,
                                                             monkeypatch):
    db, _report = _run(tmp_path, NORMAL + [SEAM], raw=True,
                       monkeypatch=monkeypatch)
    ops_engine._ph_tables(db, PLATE, ["A1"], _settings(), str(tmp_path))
    _compare(_store_cells(tmp_path), _owned_rows(tmp_path))
    with store.open(os.path.join(str(tmp_path), "measurements")) as opened:
        found = opened.query(table="cell", features=["owner_status"])
    assert set(found["owner_status"]) == {"owned", "rescued"}


def test_merge_and_aggregate_carry_owner_status(measured):
    out = _run_v2(measured, ("ph_masks", "ph_ownership", "merge",
                             "aggregate", "ph_tables"),
                  ops_ph_measure_gpu=False)
    run = measured / "run"
    owners = pd.read_parquet(ops_engine._ph_cross_field_path(str(run), "A1"))
    status = {(int(s), int(l)): v for s, l, v in zip(
        owners["site"], owners["label"], owners["owner_status"])}
    cells = ops_engine.read_ops_output(out["aggregate"]["outputs"], "cells")
    assert set(_PROVENANCE) <= set(cells.columns)
    assert cells["owner_status"].notna().all()
    assert [status[(int(s), int(l))] for s, l in zip(
        cells["site"], cells["label"])] == cells["owner_status"].tolist()
    from spacr.ops_store import read_table

    links = read_table(str(run / "measurements.db"), "ops_merge")
    assert set(_PROVENANCE) <= set(links.columns)
    assert [status.get((int(s), int(l))) for s, l in zip(
        links["site"], links["label"])] == links["owner_status"].tolist()
    stored = _store_cells(run)
    assert stored["owner_status"].notna().all()


def test_the_provenance_join_keeps_order_and_nulls_unlisted_copies(tmp_path):
    root = tmp_path
    pd.DataFrame({"plate": PLATE, "well": "A1", "site": [0, 1, 1],
                  "label": [1, 1, 2], "owner_status": ["owned", "owned",
                                                       "rescued"],
                  "rescue_source_field": [np.nan, np.nan, 0.0],
                  "rescue_source_label": [np.nan, np.nan, 7.0],
                  "rescue_clipped_fraction": [np.nan, np.nan, 0.25]}
                 ).to_parquet(ops_engine._ph_cross_field_path(str(root), "A1"))
    cells = pd.DataFrame({"well": "A1", "site": [1, 0, 3], "label": [2, 1, 9],
                          "x": [10, 20, 30]}, index=[5, 6, 7])
    out = ops_engine._ph_with_owner_provenance(cells, str(root), ["A1"],
                                               _settings())
    assert out.index.tolist() == [5, 6, 7] and out["x"].tolist() == [10, 20, 30]
    assert out["owner_status"].tolist()[:2] == ["rescued", "owned"]
    assert pd.isna(out["owner_status"].iloc[2])
    assert str(out["rescue_source_field"].dtype) == "Int32"
    assert str(out["rescue_source_label"].dtype) == "UInt32"
    assert out["rescue_clipped_fraction"].dtype == np.float32
    assert int(out["rescue_source_label"].iloc[0]) == 7
    off = ops_engine._ph_with_owner_provenance(
        cells, str(root), ["A1"], _settings(ops_cross_field_policy="flag_only"))
    assert off is cells
