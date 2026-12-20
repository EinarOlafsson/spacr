"""Item 1201c: ``spacr-store repair-inf`` matches inf rows to their cells in an OPS plate store.

Plate B's store (written by the OPS ``ph_tables`` code before item 1148)
holds per-well ``cell``, ``cytoplasm`` and ``nucleus`` tables keyed by
``fieldID`` (``'f<n>'``) and ``object_label``, with no integer ``field``;
the nucleus and cytoplasm rows are their cell's (``parent_cell_key`` is
the cell's ``object_key``). Item 1201 read only ``field`` and
``object_label`` and refused every row of it.

A synthetic OPS well is run end to end with DAPI discs at 65,520 (above
the float16 maximum), its three tables rewritten as the old writer left
them (no ``field`` column), and the overflow planted in each: the
``cell`` and ``nucleus`` DAPI maxima stored as float16 (65,520 becomes
+inf) and one cell and one cytoplasm DAPI mean set to inf. The run is
stamped with the current commit.

RATCHET: the dry run counts every inf value, names each table's key
layout and writes nothing; the repair measures the cells again, puts back
exactly the values the run measured in all three tables, adds no column,
and a store-diff shows that only the patched cells and widened columns
changed; a second run changes nothing. The key layouts are read from the
columns (Measure's ``field``, OPS ``fieldID`` or ``site`` and ``label``,
the integer ``object_key``, ``prcfo``), and a table whose key columns
name different cells is refused whole, by name.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")
pytest.importorskip("scipy")
pytest.importorskip("tifffile")

from spacr import ops_engine, store, store_inf_repair
from spacr.__main__ import main
from spacr.cli_store import main as store_main
from spacr.ops_run_infra import integer_cell_key
from tests import test_ops_phenotype_run_v2 as run_v2
from tests.test_ops_phenotype_run_v2 import models  # noqa: F401  (fixture)
from tests.test_store_repair_inf_1201 import BRIGHT, _catalog, _head, _rewrite

TABLES = ("cell", "nucleus", "cytoplasm")
HALF = {"cell": "cell_dapi_max_intensity",
        "nucleus": "nucleus_dapi_max_intensity"}
ONE_INF = {"cell": "cell_dapi_mean_intensity",
           "cytoplasm": "cytoplasm_dapi_mean_intensity"}


def _base(table):
    return table[:-len(store._KEYS)] if table.endswith(store._KEYS) else table


@pytest.fixture
def ops_store(tmp_path, monkeypatch, models):
    """An OPS run store as the pre-1148 writer left it, with the float16 overflow planted."""
    plain = run_v2._field

    def bright(site):
        planes = plain(site)
        planes["DAPI"][planes["DAPI"] > 150] = BRIGHT
        return planes

    monkeypatch.setattr(run_v2, "_field", bright)
    run_v2._write_tiles(tmp_path / "tiles")
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    run_v2._placed(db)
    run_v2._run(tmp_path, ("ph_segment", "ph_measure"))
    run_v2._sequencing(db, tmp_path, pd.read_parquet(
        ops_engine._ph_cells_path(str(run), "A1")))
    run_v2._run(tmp_path, run_v2.FULL)
    project = str(run / "measurements")
    measured, planted = {}, {}
    for rel, (table, _plate, _well) in sorted(store._part_index(project).items()):
        if _base(table) not in TABLES:
            continue
        data = pq.read_table(os.path.join(project, rel))
        data = data.drop_columns(["field"])
        if table in TABLES:
            measured[table] = (rel, data)
        if table in HALF:
            name = HALF[table]
            assert data.column(name).to_numpy().max() == BRIGHT
            data = data.set_column(
                data.schema.get_field_index(name), pa.field(name, pa.float16()),
                data.column(name).cast(pa.float16()))
        if table in ONE_INF:
            name = ONE_INF[table]
            values = data.column(name).to_numpy().copy()
            values[0] = np.inf
            data = data.set_column(data.schema.get_field_index(name), name,
                                   pa.array(values, data.schema.field(name).type))
        _rewrite(project, rel, data)
        if table in TABLES:
            planted[table] = data
    names = [t for t in {t for t, _p, _w in store._part_index(project).values()}
             if _base(t) in TABLES]
    _catalog(project, "DELETE FROM spacr_columns WHERE column_name = 'field' "
             f"AND table_name IN ({', '.join('?' for _ in names)})", names)
    for table, name in HALF.items():
        _catalog(project, "UPDATE spacr_columns SET stored_type = 'halffloat' "
                 "WHERE table_name = ? AND column_name = ?", [table, name])
    _catalog(project, "UPDATE spacr_runs SET code_sha = ?", [_head()])
    return project, measured, planted


def _infinite(table, name):
    return int(np.isinf(table.column(name).to_numpy().astype(float)).sum())


def test_the_dry_run_names_each_table_layout(ops_store, tmp_path, capsys):
    project, _measured, planted = ops_store
    work = str(tmp_path / "work")
    report = store_inf_repair.repair_inf(project, dry_run=True, work=work)
    assert report["inf_before"] == {
        "cell": {HALF["cell"]: _infinite(planted["cell"], HALF["cell"]),
                 ONE_INF["cell"]: 1},
        "cytoplasm": {ONE_INF["cytoplasm"]: 1},
        "nucleus": {HALF["nucleus"]: _infinite(planted["nucleus"],
                                               HALF["nucleus"])}}
    assert report["inf_before"]["nucleus"][HALF["nucleus"]] > 2
    assert not report["refused"] and report["cells"] > 2
    assert report["code_sha"] == _head() and report["fields"] == 2
    assert list(report["layouts"]["cell"]) == [
        "ops_fieldID: fieldID and object_label"]
    for table in ("nucleus", "cytoplasm"):
        assert list(report["layouts"][table]) == [
            "ops_fieldID: fieldID and object_label, each row its cell's "
            "(parent_cell_key)"]
    assert report["measure_check"]["ok"]
    assert sorted(os.listdir(work)) == ["dry_run", "job-dry_run.json"]
    for table, data in planted.items():
        rel = next(r for r, (t, _p, _w) in store._part_index(project).items()
                   if t == table)
        assert pq.read_table(os.path.join(project, rel)).equals(data)
    assert store_main(["repair-inf", project, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "KEYS cytoplasm: ops_fieldID: fieldID and object_label" in out
    assert "LEFT" not in out


def test_the_repair_patches_all_three_tables(ops_store, tmp_path, capsys):
    project, measured, _planted = ops_store
    work = str(tmp_path / "work")
    report = store_inf_repair.repair_inf(project, work=work)
    assert report["inf_after"] == {}, report["unreproduced"]
    assert not report["unreproduced"] and not report["still_inf"]
    assert report["widened"] == {t: {n: "float32"} for t, n in HALF.items()}
    assert report["diff"]["ok"], report["diff"]["violations"]
    assert {c["table"] for c in report["patched"]} == set(TABLES)
    for table, (rel, data) in measured.items():
        now = pq.read_table(os.path.join(project, rel))
        assert "field" not in now.column_names
        assert now.equals(data), table
    with open(os.path.join(work, "patched.json"), encoding="utf-8") as handle:
        plan = json.load(handle)
    assert sorted(plan["parts"]) == sorted(rel for rel, _d in measured.values())
    assert main(["store-diff", os.path.join(work, "before"), project,
                 "--patched", os.path.join(work, "patched.json")]) == 0
    assert main(["store-diff", os.path.join(work, "before"), project]) == 1
    capsys.readouterr()
    again = store_inf_repair.repair_inf(project, work=work)
    assert again["inf_before"] == {} and not again["patched"]
    assert again["diff"] is None
    for table, (rel, data) in measured.items():
        assert pq.read_table(os.path.join(project, rel)).equals(data)


def _store(tmp_path, columns, table="cell"):
    project = str(tmp_path / "s")
    store.write_table(project, table, pa.table(columns), plate="P",
                      well="B3", sort_by=())
    store.register(project)
    return project


def _targets(project):
    layouts = {}
    fields, cells, refused = store_inf_repair._targets(
        store.find_inf(project), project, layouts)
    return fields, cells, refused, layouts


def test_site_and_label_name_the_cell(tmp_path):
    project = _store(tmp_path, {
        "site": pa.array([4, 5], pa.int64()), "label": pa.array([7, 9], pa.int64()),
        "x": pa.array([np.inf, 1.0], pa.float32())}, table="cells")
    fields, cells, refused, layouts = _targets(project)
    assert not refused and list(fields) == [("P", "B3", 4, False)]
    assert (cells[0]["site"], cells[0]["label"]) == (4, 7)
    assert list(layouts["cells"]) == ["ops_site: site and label"]


def test_an_integer_key_alone_names_the_cell_of_its_well(tmp_path):
    keys = integer_cell_key(2, 3, [6, 6], [11, 12])
    project = _store(tmp_path, {
        "object_key": pa.array(keys, pa.int64()),
        "x": pa.array([1.0, -np.inf], pa.float32())})
    fields, cells, refused, layouts = _targets(project)
    assert not refused and fields == {("P", "B3", 6, False): {12}}
    assert list(layouts["cell"]) == ["object_key: the integer object_key"]
    other = integer_cell_key(1, 1, [6], [12])
    project = _store(tmp_path / "o", {
        "object_key": pa.array(other, pa.int64()),
        "x": pa.array([np.inf], pa.float32())})
    _fields, cells, refused, _layouts = _targets(project)
    assert not cells and "not a cell key of well B3" in refused[0]["why"]


def test_a_prcfo_alone_names_the_cell(tmp_path):
    project = _store(tmp_path, {
        "prcfo": pa.array(["P_x_r2_c3_f8_o5"]),
        "x": pa.array([np.inf], pa.float32())})
    fields, _cells, refused, layouts = _targets(project)
    assert not refused and fields == {("P", "B3", 8, False): {5}}
    assert list(layouts["cell"]) == ["prcfo: the prcfo text key"]


def test_a_compartment_row_is_its_cell(tmp_path):
    parent = integer_cell_key(2, 3, [1], [40])
    project = _store(tmp_path, {
        "fieldID": pa.array(["f1"]), "object_label": pa.array([3], pa.uint32()),
        "parent_cell_key": pa.array(parent, pa.int64()),
        "nucleus_x": pa.array([np.inf], pa.float32())}, table="nucleus")
    fields, cells, refused, _layouts = _targets(project)
    assert not refused and fields == {("P", "B3", 1, False): {40}}
    assert cells[0]["table"] == "nucleus"


def test_ambiguous_keys_refuse_the_table_by_name(tmp_path):
    project = _store(tmp_path, {
        "fieldID": pa.array(["f3", "f4"]), "site": pa.array([3, 5], pa.int64()),
        "object_label": pa.array([1, 2], pa.uint32()),
        "x": pa.array([np.inf, np.inf], pa.float32())})
    fields, cells, refused, _layouts = _targets(project)
    assert not fields and not cells and len(refused) == 2
    assert all(r["why"].startswith("ambiguous keys in table cell") and
               "refused whole" in r["why"] for r in refused)
    keyless = _store(tmp_path / "k", {"x": pa.array([np.inf], pa.float32())})
    report = store_inf_repair.repair_inf(keyless, dry_run=True,
                                         code_sha=_head())
    assert report["layouts"] == {"cell": {"none: none": 1}}
    assert report["refused"][0]["why"].startswith(
        "no field and object_label keys: table cell holds none of")


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
