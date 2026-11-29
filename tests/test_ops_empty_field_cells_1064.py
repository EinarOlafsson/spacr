"""Item 1064: a field with no nuclei and SBS cells on stores an empty table.

The empty pairing table must carry the columns and dtypes of a filled one
(integer ids, bool flags), so the report sums work.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("pyarrow")

from spacr import ops_engine


def _store(folder, ids):
    os.makedirs(folder, exist_ok=True)
    db = os.path.join(str(folder), "m.db")
    n = len(ids)
    cells = np.zeros((40, 40), np.int32)
    seeds = np.zeros((40, 40), np.int32)
    if n:
        seeds[5:10, 5:10] = 1
        cells[3:20, 3:20] = 1
    task = {"site": 1, "ids": ids, "owned": [True] * n}
    field = {"cells": cells, "seeds": seeds, "has_cell": np.ones(n, bool),
             "cell_area": np.full(n, 5, np.int64)}
    report = ops_engine._sbs_store_cells(db, "p", "A1", {"method": "watershed"}, [task],
                                         [{"site": 1, "sbs_cells": field}])
    return report, ops_engine._well_rows(db, "ops_sbs_cells", "p", "A1")


def test_field_without_nuclei_gives_empty_typed_table(tmp_path):
    report, frame = _store(tmp_path / "e", [])
    assert report["nuclei"] == 0 and report["nuclei_with_cell"] == 0
    assert len(frame) == 0


def test_empty_and_filled_tables_share_columns_and_dtypes(tmp_path):
    _, empty = _store(tmp_path / "e", [])
    _, full = _store(tmp_path / "f", [7])
    assert list(empty.columns) == list(full.columns)
    assert empty.dtypes.to_dict() == full.dtypes.to_dict()
    assert len(full) == 1


def _empty_field_task():
    return {"site": 1, "ids": [], "owned": [], "centroids": np.zeros((0, 2)),
            "areas": np.zeros(0),
            "sbs_cells": {"method": "watershed", "foreground": 0.0}}


@pytest.mark.parametrize("made_by", ["decode", "sbs_cells"])
def test_both_store_paths_and_the_reuse_path_take_an_empty_field(tmp_path, made_by):
    task = _empty_field_task()
    stack = np.random.default_rng(1).normal(100, 5, (3, 4, 40, 40)).astype(np.float32)
    field = ops_engine._sbs_field_cells(task, stack, False, [])
    assert len(field["has_cell"]) == 0 and len(field["cell_area"]) == 0
    db = os.path.join(str(tmp_path), "m.db")
    report = ops_engine._sbs_store_cells(db, "p", "A1", {"method": "watershed"}, [task],
                                         [{"site": 1, "sbs_cells": field}], made_by)
    assert report["made_by"] == made_by and report["nuclei"] == 0
    stored = ops_engine._sbs_stored_fields(db, "p", "A1", [task])
    assert stored is not None and len(stored[1]["has_cell"]) == 0
    again = ops_engine._sbs_reused_report(db, "p", "A1", {"method": "watershed"},
                                          [{"site": 1, "sbs_cells": stored[1]}])
    assert again["nuclei"] == 0 and again["nuclei_with_cell"] == 0
