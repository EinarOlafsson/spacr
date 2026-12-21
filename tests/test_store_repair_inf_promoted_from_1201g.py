"""Item 1201g: a promoted record gives the type a part was written with by its FROM type, never its TO type.

Plate A's dry run on 1201f still failed on 5 to 11 columns per cell, each
"compared as float32 (the part's promoted record)": the item 1195 refill
reopened those parts and widened the columns from float16 to float32,
recording ``{"recorded": "float16", "stored": "float32"}``, and 1201f
read the record's TO type. The rows written before the widening hold
float16 values. The written type is now the narrowest of the measuring
commit's dtype map and the FROM type of every promoted record, capped at
the part's type; columns the store registry adds (ownership provenance)
are neither compared nor reported.

The store is the two-field OPS store of ``test_store_repair_inf_ops_layout_1201c``.
One cell intensity statistic its writer kept as float32 (the map with
item 1201's ``least_float``) is turned into a column written as float16
and widened after: its values rounded to float16 and kept as float32,
with a promoted record float16 -> float32 in every cell part.

RATCHET: that store passes the dry run m of m, compared as float16 by the
record's FROM type, and the apply patches every cell; a value changed to
another float16 value still fails, compared as float16; a stored value
that is not exact in float16 was not written as float16 and is compared
at the part's float32 (one float32 step off fails).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")
pytest.importorskip("scipy")
pytest.importorskip("tifffile")

from spacr import store, store_inf_repair
from spacr.store_columns import least_float
from tests.test_ops_phenotype_run_v2 import models  # noqa: F401  (fixture)
from tests.test_store_repair_inf_1201 import _catalog
from tests.test_store_repair_inf_ops_layout_1201c import ops_store  # noqa: F401  (fixture)
from tests.test_store_repair_inf_written_dtype_1201f import (
    _first_field_cell, _parts, _set)

FROM = "the FROM type of the part's promoted record (float16)"


def _refilled(project):
    """A float32 cell intensity statistic made float16-precise, with a promoted record float16 -> float32 in every cell part; its name."""
    parts = _parts(project, "cell")
    first = pq.read_table(os.path.join(project, parts[0]))
    name = next(
        f.name for f in first.schema
        if f.type == pa.float32() and "dapi" not in f.name
        and least_float(f.name) == "float32"
        and f.name.endswith("_mean_intensity")
        and np.isfinite(first.column(f.name).to_numpy()).all()
        and float(np.abs(first.column(f.name).to_numpy()).max()) < 60000
        and not np.array_equal(first.column(f.name).to_numpy(),
                               first.column(f.name).to_numpy()
                               .astype(np.float16).astype(np.float32)))
    for rel in parts:
        values = pq.read_table(os.path.join(project, rel)).column(name).to_numpy()
        _set(project, rel, name, values.astype(np.float16).astype(np.float32))
        _catalog(project, "UPDATE spacr_files SET promoted = ? WHERE path = ?",
                 [json.dumps([{"column": name, "recorded": "float16",
                               "stored": "float32", "reason": "range"}]), rel])
    return name


def test_a_part_widened_after_writing_is_compared_at_the_from_type(
        ops_store, tmp_path):
    project = ops_store[0]
    name = _refilled(project)
    work = str(tmp_path / "work")
    report = store_inf_repair.repair_inf(project, dry_run=True, work=work)
    check = report["measure_check"]
    assert check["ok"], check["first"]
    assert check["reproduced"] == check["cells"]
    assert check["written"]["narrower"]["cell"][name]["written"] == "float16"
    assert check["written"]["narrower"]["cell"][name]["source"] == FROM
    with open(os.path.join(work, "dry_run", "code.json"),
              encoding="utf-8") as handle:
        code = json.load(handle)
    assert code["writer_map"][name] == "float32"
    cells = [rel for rel in code["written"] if name in code["written"][rel]]
    assert cells and all(code["written"][rel][name] == {
        "dtype": "float16", "source": FROM} for rel in cells)
    for rel, columns in code["written"].items():
        assert "rescue_clipped_fraction" not in columns
    unknown = [c for names in check["written"]["unknown"].values()
               for c in names]
    assert "rescue_clipped_fraction" not in unknown
    applied = store_inf_repair.repair_inf(project, work=str(tmp_path / "w"))
    assert not applied["refused_fields"] and not applied["unreproduced"]
    assert applied["inf_after"] == {}
    assert applied["diff"]["ok"], applied["diff"]["violations"]


def test_a_value_beyond_the_from_precision_still_fails(ops_store, tmp_path):
    project = ops_store[0]
    name = _refilled(project)
    cell = _first_field_cell(project, "cell")
    values = pq.read_table(os.path.join(project, cell["path"])).column(
        name).to_numpy().copy()
    stored = float(values[cell["row"]])
    values[cell["row"]] = np.float16(stored * 1.5 + 1.0)
    _set(project, cell["path"], name, values)
    report = store_inf_repair.repair_inf(project, dry_run=True,
                                         work=str(tmp_path / "work"))
    check = report["measure_check"]
    assert not check["ok"]
    found = check["first"]["diffs"]
    assert [d["column"] for d in found] == [name]
    assert found[0]["dtype"] == "float16" and found[0]["source"] == FROM
    values[cell["row"]] = np.nextafter(np.float32(stored), np.float32(np.inf))
    assert np.float16(values[cell["row"]]) == np.float16(stored)
    _set(project, cell["path"], name, values)
    report = store_inf_repair.repair_inf(project, dry_run=True,
                                         work=str(tmp_path / "work"))
    found = report["measure_check"]["first"]["diffs"]
    assert [d["column"] for d in found] == [name]
    assert found[0]["dtype"] == "float32"
    assert "not exact in float16" in found[0]["source"]


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
