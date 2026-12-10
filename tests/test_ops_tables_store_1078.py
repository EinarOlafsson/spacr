"""Item 1078: the aggregate tables and the SBS cell pairing live in the spaCR store.

Synthetic and fast. The frames the aggregate phase pooled come back from the
store with the values they were written with (exact dtypes, NaN, booleans),
the catalog lists the tables, per-well rows are replaced well by well, and the
readers (the report, the genotype reader) find them in the store.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from spacr import ops_engine, store
from spacr.ops_engine import read_ops_output
from spacr.ops_store import _read_rows, _store_project, read_table, write_table
from tests.test_ops_aggregate_blockwise import PLATE, _plate, _settings


def _catalog(db):
    with store.open(_store_project(db)) as opened:
        return set(opened.tables())


def test_the_aggregate_tables_are_in_the_catalog_with_the_pooled_values(tmp_path):
    db, wells, _ = _plate(tmp_path)
    report = ops_engine._ph_aggregate(
        db, PLATE, wells, _settings(tmp_path), str(tmp_path), keep_cells=True)
    out = report["outputs"]
    names = {out[f"{k}_table"] for k in ("funnel", "cells", "guides", "genes")}
    assert names == {f"ops_{k}_{PLATE}" for k in ("funnel", "cells", "guides", "genes")}
    assert {n[4:] for n in names} <= _catalog(db)
    # No Parquet beside the run any more but each well's frozen mitotic scale
    # (item 1207); the CSV export stays and equals the table.
    assert not [f for f in os.listdir(tmp_path) if f.startswith("ops_")
                and f.endswith(".parquet") and "phenotype_cells" not in f
                and not f.startswith("ops_mitotic_scale_")]
    assert sorted(report["mitotic_scale_rebuilt"]) == sorted(wells)
    for kind in ("guides", "genes"):
        frame = read_ops_output(out, kind)
        exported = pd.read_csv(out[f"{kind}_csv"])
        pd.testing.assert_frame_equal(frame, exported, check_dtype=False,
                                      check_exact=False, rtol=1e-12)
        assert frame.dtypes.equals(read_table(db, out[f"{kind}_table"]).dtypes)
    cells = read_ops_output(out, "cells")
    assert cells["mitotic"].dtype == bool and cells["plate"].eq(PLATE).all()
    assert read_ops_output(out, "funnel") is not None


def test_a_tagged_run_keeps_its_own_table_and_leaves_the_full_one(tmp_path):
    db, wells, _ = _plate(tmp_path)
    full = ops_engine._ph_aggregate(db, PLATE, wells, _settings(tmp_path),
                                    str(tmp_path))
    part = ops_engine._ph_aggregate(
        db, PLATE, wells, {**_settings(tmp_path), "ops_pool_wells": "A1, B1"},
        str(tmp_path))
    assert part["outputs"]["genes_table"] == f"ops_genes_{PLATE}_wells-A1-B1"
    assert f"genes_{PLATE}_wells-A1-B1" in _catalog(db)
    again = read_ops_output(full["outputs"], "genes")
    assert len(again) and set(again["gene"])


def test_the_sbs_pairing_is_a_store_table_replaced_per_well(tmp_path):
    db = str(tmp_path / "measurements.db")

    def rows(well, n, area):
        return pd.DataFrame({"plate": PLATE, "well": well, "site": 0,
                             "label": np.arange(1, n + 1, dtype=np.int64),
                             "has_cell": [True, False] * (n // 2) + [True] * (n % 2),
                             "cell_area_px": np.full(n, area, np.int64),
                             "owned": True})
    first = rows("A1", 5, 300)
    ops_engine._replace_well_rows(db, "ops_sbs_cells", first, PLATE, "A1")
    ops_engine._replace_well_rows(db, "ops_sbs_cells", rows("B1", 3, 7), PLATE, "B1")
    ops_engine._replace_well_rows(db, "ops_sbs_cells", rows("A1", 4, 11), PLATE, "A1")
    assert "sbs_cells" in _catalog(db)
    a1 = ops_engine._well_rows(db, "ops_sbs_cells", PLATE, "A1")
    pd.testing.assert_frame_equal(a1, rows("A1", 4, 11))
    assert len(ops_engine._well_rows(db, "ops_sbs_cells", PLATE, "B1")) == 3
    assert ops_engine._stored_masks_exist(db, PLATE, str(tmp_path), "A1",
                                          "sbs_cells", {})
    assert not ops_engine._stored_masks_exist(db, PLATE, str(tmp_path), "C3",
                                              "sbs_cells", {})


def test_the_readers_find_the_tables_in_the_store(tmp_path):
    db = str(tmp_path / "measurements.db")
    cells = pd.DataFrame({"plate": PLATE, "well": ["A1", "A1"], "site": [0, 1],
                          "label": [3, 4], "sgRNA": ["g1", None],
                          "gene": ["G", None], "mitotic": [True, False],
                          "call_source": ["read", None]})
    write_table(db, f"ops_cells_{PLATE}", cells)
    got = ops_engine._ph_genotype_frame(db, PLATE, None, ("well", "site", "gene"))
    pd.testing.assert_frame_equal(got, cells[["well", "site", "gene"]])
    assert ops_engine._ph_genotype_frame(db, "other", None) is None
    assert _read_rows(db, f"ops_cells_{PLATE}")["mitotic"].dtype == bool
