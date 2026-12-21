"""Item 1201f: ``spacr-store repair-inf`` compares each value at the dtype it was WRITTEN with.

Plate A's dry run failed the strict check of item 1201e on every cell:
columns the f914 writer stored as float16 were widened to float32 later
(``check-store --dtype-drift --apply``, a register widening), so they hold
float16 values in a float32 column, and a new float32 measurement never
equals them. The written type of each part column is now resolved (the
part's ``promoted`` record, a copy taken before an earlier repair, the
measuring commit's own writer dtype map, else unknown), recorded with its
source in ``code.json``, and both values are cast to it before comparing.

The store is the two-field OPS store of ``test_store_repair_inf_ops_layout_1201c``,
one nucleus column that its writer stored as float16 (float16 in the
writer dtype map, not an intensity statistic) widened to float32 in every
nucleus part.

RATCHET: the widened store passes the dry run m of m and the apply patches
every cell; code.json names the written float16 and its source; a value
perturbed beyond float16 precision still fails, compared as float16; a
float32 column never widened is still compared at float32 (a change below
float16 precision fails); the sources are taken in order per part, and a
written type is never wider than the part holds.
"""
from __future__ import annotations

import glob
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
from spacr.cli_store import main as store_main
from tests.test_ops_phenotype_run_v2 import models  # noqa: F401  (fixture)
from tests.test_store_repair_inf_1201 import OTHER, _catalog, _rewrite
from tests.test_store_repair_inf_ops_layout_1201c import ops_store  # noqa: F401  (fixture)

SOURCE = "the store_dtypes.json of the measuring commit with its least_float"


def _parts(project, table):
    return sorted(rel for rel, (t, _p, _w) in store._part_index(project).items()
                  if t == table)


def _set(project, rel, name, values, kind=None):
    full = os.path.join(project, rel)
    data = pq.read_table(full)
    kind = kind or data.schema.field(name).type
    data = data.set_column(data.schema.get_field_index(name),
                           pa.field(name, kind), pa.array(values, kind))
    _rewrite(project, rel, data)


def _measured_names(project, folder):
    """The columns the measurement gives, from one dry run into ``folder``."""
    store_inf_repair.repair_inf(project, dry_run=True, work=str(folder))
    names = set()
    for path in glob.glob(os.path.join(str(folder), "dry_run", "*", "*",
                                       "*.parquet")):
        names |= set(pq.read_schema(path).names)
    assert names
    return names


def _widen(project, folder):
    """The first measured nucleus column the writer stored as float16 by its dtype map, widened to float32 in every nucleus part as check-store --dtype-drift --apply leaves it; its name."""
    recorded = store._dtype_map().get("columns") or {}
    measured = _measured_names(project, folder)
    parts = _parts(project, "nucleus")
    schema = pq.read_schema(os.path.join(project, parts[0]))
    name = next(f.name for f in schema if f.type == pa.float16()
                and (recorded.get(f.name) or {}).get("dtype") == "float16"
                and f.name.startswith("nucleus_dapi") and f.name in measured)
    for rel in parts:
        data = pq.read_table(os.path.join(project, rel))
        assert data.schema.field(name).type == pa.float16()
        assert np.isfinite(data.column(name).to_numpy().astype(float)).all()
        _set(project, rel, name,
             data.column(name).to_numpy().astype(np.float32), pa.float32())
    _catalog(project, "UPDATE spacr_columns SET stored_type = 'float' "
             "WHERE table_name = 'nucleus' AND column_name = ?", [name])
    return name


def _first_field_cell(project, table):
    fields, cells, _refused = store_inf_repair._targets(
        store.find_inf(project), project)
    first = min(fields)
    return next(c for c in cells if c["table"] == table
                and (c["plate"], c["well"], c["site"], c["rescued"]) == first)


def test_a_widened_float16_column_is_compared_as_written(ops_store, tmp_path,
                                                         capsys):
    project = ops_store[0]
    widened = _widen(project, tmp_path / "probe")
    work = str(tmp_path / "work")
    report = store_inf_repair.repair_inf(project, dry_run=True, work=work)
    check = report["measure_check"]
    assert check["ok"], check["first"]
    assert check["reproduced"] == check["cells"]
    assert check["written"]["narrower"]["nucleus"][widened] == {
        "written": "float16", "now": "float32", "source": SOURCE,
        "parts": len(_parts(project, "nucleus"))}
    with open(os.path.join(work, "dry_run", "code.json"),
              encoding="utf-8") as handle:
        code = json.load(handle)
    assert code["writer_map"][widened] == "float16"
    assert code["writer_map_source"] == SOURCE
    nucleus = [rel for rel in code["written"] if "nucleus" in rel]
    assert nucleus
    for rel in nucleus:
        assert code["written"][rel][widened] == {"dtype": "float16",
                                                 "source": SOURCE}
    capsys.readouterr()
    assert store_main(["repair-inf", project, "--dry-run", "--work",
                       work]) == 0
    out = capsys.readouterr().out
    line = next(text for text in out.splitlines()
                if text.startswith("WRITTEN nucleus: ")
                and "written as float16, stored as float32 now, compared as "
                    f"float16 ({SOURCE}): " in text)
    assert widened in line
    applied = store_inf_repair.repair_inf(project, work=str(tmp_path / "w"))
    assert not applied["refused_fields"] and not applied["unreproduced"]
    assert applied["inf_after"] == {}
    assert applied["diff"]["ok"], applied["diff"]["violations"]


def test_a_value_beyond_float16_precision_still_fails(ops_store, tmp_path):
    project = ops_store[0]
    widened = _widen(project, tmp_path / "probe")
    cell = _first_field_cell(project, "nucleus")
    data = pq.read_table(os.path.join(project, cell["path"]))
    values = data.column(widened).to_numpy().copy()
    values[cell["row"]] = np.float16(values[cell["row"]] * 1.5 + 0.25)
    _set(project, cell["path"], widened, values)
    report = store_inf_repair.repair_inf(project, dry_run=True,
                                         work=str(tmp_path / "work"))
    check = report["measure_check"]
    assert not check["ok"]
    found = check["first"]["diffs"]
    assert [d["column"] for d in found] == [widened]
    assert found[0]["dtype"] == "float16" and found[0]["source"] == SOURCE


def test_a_column_never_widened_is_compared_at_its_own_dtype(ops_store,
                                                             tmp_path):
    project = ops_store[0]
    cell = _first_field_cell(project, "cell")
    data = pq.read_table(os.path.join(project, cell["path"]))
    assert data.schema.field(OTHER).type == pa.float32()
    values = data.column(OTHER).to_numpy().copy()
    values[cell["row"]] = np.nextafter(np.float32(values[cell["row"]]),
                                       np.float32(np.inf))
    assert np.float16(values[cell["row"]]) == np.float16(
        data.column(OTHER)[cell["row"]].as_py())
    _set(project, cell["path"], OTHER, values)
    report = store_inf_repair.repair_inf(project, dry_run=True,
                                         work=str(tmp_path / "work"))
    check = report["measure_check"]
    assert not check["ok"]
    found = check["first"]["diffs"]
    assert [d["column"] for d in found] == [OTHER]
    assert found[0]["dtype"] == "float32"


def _two_wells(tmp_path):
    project = str(tmp_path / "s")
    for well in ("A1", "B3"):
        store.write_table(project, "cell", pa.table({
            "object_key": pa.array([1], pa.int64()),
            **{name: pa.array([1.0], pa.float32())
               for name in ("a", "b", "c", "d", "e", "f",
                            "rescue_clipped_fraction")}}),
            plate="P", well=well, sort_by=())
    store.register(project)
    return project


def test_the_written_dtype_sources_are_taken_in_order_per_part(tmp_path):
    project = _two_wells(tmp_path)
    first, second = _parts(project, "cell")
    _catalog(project, "UPDATE spacr_files SET promoted = ? WHERE path = ?",
             [json.dumps([{"column": "a", "recorded": "float16",
                           "stored": "float32", "reason": "range"},
                          {"column": "c", "recorded": "float32",
                           "stored": "float64", "reason": "range"}]), first])
    work = str(tmp_path / "work")
    copy = os.path.join(work, "before", first)
    os.makedirs(os.path.dirname(copy))
    data = pq.read_table(os.path.join(project, first))
    data = data.set_column(data.schema.get_field_index("b"),
                           pa.field("b", pa.float16()),
                           data.column("b").cast(pa.float16()))
    pq.write_table(data, copy)
    writer = {"a": "float32", "c": "float16", "e": "float64"}
    measured = ["a", "b", "c", "d", "e", "rescue_clipped_fraction"]
    written = store_inf_repair._written_dtypes(
        project, [first, second], writer, "the map", work, measured=measured)
    mine = written[first]
    assert mine["a"] == ("float16", "the FROM type of the part's promoted "
                                    "record (float16)")
    assert mine["b"][0] == "float16" and mine["b"][1].startswith(
        "the copy taken before an earlier repair")
    assert mine["c"] == ("float16", "the map")
    assert mine["d"] == ("float32", store_inf_repair.UNKNOWN_WRITTEN)
    assert mine["e"] == ("float32", "the part's own type (the map names float64)")
    assert "f" not in mine and "rescue_clipped_fraction" not in mine
    other = written[second]
    assert other["a"] == ("float32", "the map")
    assert other["b"] == ("float32", store_inf_repair.UNKNOWN_WRITTEN)
    summary = store_inf_repair._written_summary(project, written)
    assert summary["unknown"] == {"cell": ["b", "d"]}
    assert summary["narrower"]["cell"]["c"]["parts"] == 2
    assert summary["narrower"]["cell"]["a"]["parts"] == 1
    everything = store_inf_repair._written_dtypes(
        project, [first], writer, "the map", work)[first]
    assert "f" in everything and "rescue_clipped_fraction" not in everything


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
