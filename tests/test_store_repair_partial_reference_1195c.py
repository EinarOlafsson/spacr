"""Items 1195c/1195d: the dtype-drift repair and store-diff on the real plate layout.

Production dry runs on plate A found: (1195c) every cell, nucleus and
cytoplasm part (and its ``__keys`` part) refused for the 1139h ownership
provenance the OPS phenotype writer adds, which the registry did not
declare for those tables, and the refusal hid the type drift of the same
part; (1195d) ``store-diff`` crashed on a partial backup holding a copy of
the catalog (which lists parts the backup does not hold), and a run folder
given as the store found 0 parts silently.

RATCHET: the provenance and ``field`` are declared for every phenotype
store table in the writer's types; a refused part prints its drift lines
too; the repair covers every table of the reference; a partial reference
with a catalog copy compares the parts on disk and lists the others as
absent from reference; a run folder is refused naming ``<run>/measurements``.
"""
from __future__ import annotations

import glob
import os
import shutil

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")

from spacr import store, store_columns
from spacr.__main__ import main
from spacr.store import StoreError

PLATE = "P"
WELLS = ("A1", "A2", "B1")
REFILLED = "B1"
TABLES = ("cell", "nucleus", "cytoplasm")


def _rows(table, n=6, kind="float16", seed=0):
    values = np.random.default_rng(seed).normal(100, 20, n)
    return pa.table({
        "object_key": pa.array(np.arange(1, n + 1), pa.int64()),
        f"{table}_dapi_max_intensity": pa.array(values.astype(kind)),
        f"{table}_pftas_0": pa.array(np.linspace(0, 1, n).astype(kind))})


def _store(root):
    project = str(root)
    for table in TABLES:
        for index, well in enumerate(WELLS):
            store.write_table(project, table, _rows(table, seed=index),
                              plate=PLATE, well=well, sort_by=())
    store.register(project)
    return project


def _parts(project, table="*", well="*"):
    return sorted(glob.glob(os.path.join(
        project, "tables", table, f"plate={PLATE}", f"well={well}",
        "*.parquet")))


def _backup(project, reference, wells=WELLS, catalog=False):
    for path in _parts(project):
        if not any(f"well={w}" in path for w in wells):
            continue
        rel = os.path.relpath(path, project)
        os.makedirs(os.path.dirname(os.path.join(reference, rel)),
                    exist_ok=True)
        shutil.copy2(path, os.path.join(reference, rel))
    if catalog:
        shutil.copy2(os.path.join(project, store.CATALOG),
                     os.path.join(reference, store.CATALOG))
    return reference


def _widen_all(project):
    for table in TABLES:
        store.write_table(
            project, table, _rows(table, kind="float32", seed=9),
            plate=PLATE, well=REFILLED, sort_by=(),
            retypes_columns=[f"{table}_dapi_max_intensity",
                             f"{table}_pftas_0"])
    store.register(project)


def test_the_phenotype_tables_declare_the_writer_provenance():
    from spacr import ops_engine

    names = {"int32": pa.int32(), "uint32": pa.uint32(), "float": pa.float32(),
             "string": pa.string()}
    written = {f.name: f.type for f in ops_engine._ph_owner_provenance_fields()}
    for table in ("cell", "nucleus", "cytoplasm", "cell_wide"):
        types = store_columns.declared(table)
        for name, kind in written.items():
            assert names[types[name]] == kind, (table, name)
        assert types["field"] == "int32"
    derived = store._field_numbers(pa.array(["f3", "f12"]))
    assert derived.type == pa.int32()


def test_provenance_added_to_a_keys_part_is_declared(tmp_path):
    from spacr import ops_engine

    folder = tmp_path / "tables" / "nucleus__keys" / "plate=P" / "well=A1"
    folder.mkdir(parents=True)
    before, after = str(folder / "old.parquet"), str(folder / "new.parquet")
    base = pa.table({"object_key": pa.array([1, 2], pa.int64())})
    pq.write_table(base, before)
    extra = base
    for f in ops_engine._ph_owner_provenance_fields():
        extra = extra.append_column(f, pa.nulls(2, f.type))
    extra = extra.append_column("field", pa.array([1, 2], pa.int32()))
    pq.write_table(extra, after)
    report = store.compare_parts(before, after)
    assert report["ok"], report["violations"]


def test_the_repair_covers_every_table(tmp_path, capsys):
    project = _store(tmp_path / "store")
    reference = _backup(project, str(tmp_path / "backup"))
    _widen_all(project)
    assert main(["check-store", project, "--dtype-drift", "--reference",
                 reference, "--well", REFILLED]) == 0
    out = capsys.readouterr().out
    for table in TABLES:
        assert f"RESTORE {table} " in out
        assert f"{table}_dapi_max_intensity float -> halffloat" in out
    assert main(["check-store", project, "--dtype-drift", "--reference",
                 reference, "--well", REFILLED, "--apply",
                 "--conform-others"]) == 0
    for path in _parts(project):
        schema = pq.read_schema(path)
        for name in schema.names:
            if name.endswith(("_dapi_max_intensity", "_pftas_0")):
                assert pa.types.is_float16(schema.field(name).type), path


def test_a_refusal_still_reports_the_drift(tmp_path, capsys):
    project = _store(tmp_path / "store")
    reference = _backup(project, str(tmp_path / "backup"))
    _widen_all(project)
    path = _parts(project, "nucleus", "A2")[0]
    data = pq.read_table(path)
    pq.write_table(data.append_column(
        "nucleus_unknown", pa.array(np.zeros(data.num_rows))), path)
    assert main(["check-store", project, "--dtype-drift", "--reference",
                 reference, "--well", REFILLED]) == 1
    out = capsys.readouterr().out
    rel = os.path.relpath(path, project)
    assert f"REFUSE nucleus {rel}: undeclared added column nucleus_unknown" in out
    assert (f"DRIFT nucleus {rel} nucleus_dapi_max_intensity float -> "
            "halffloat") in out
    assert "RESTORE cytoplasm " in out


def test_a_partial_reference_with_a_catalog_copy(tmp_path, capsys):
    project = _store(tmp_path / "store")
    reference = _backup(project, str(tmp_path / "backup"), wells=("A1",),
                        catalog=True)
    _widen_all(project)
    result = store.store_diff(reference, project, [REFILLED])
    assert result["absent"] and all("well=A1" not in r
                                    for r in result["absent"])
    assert {p["well"] for p in result["parts"]} == {"A1"}
    assert result["ok"] is False
    assert main(["store-diff", reference, project, "--well", REFILLED]) == 1
    out = capsys.readouterr().out
    assert "ABSENT tables/" in out and "absent from reference" in out
    assert main(["check-store", project, "--dtype-drift", "--reference",
                 reference, "--well", REFILLED]) == 0
    out = capsys.readouterr().out
    assert "ABSENT tables/" in out and "RESTORE cell " in out


def test_a_run_folder_is_refused_naming_its_store(tmp_path, capsys):
    run = tmp_path / "run"
    project = _store(run / "measurements")
    reference = _backup(project, str(tmp_path / "backup"))
    hint = f"no store found at {run}; did you mean {run / 'measurements'}?"
    assert main(["check-store", str(run), "--null-types"]) == 2
    assert hint in capsys.readouterr().err
    assert main(["check-store", str(run), "--dtype-drift", "--reference",
                 reference]) == 2
    assert hint in capsys.readouterr().err
    assert main(["check-store", project, "--dtype-drift", "--reference",
                 str(run)]) == 2
    assert hint in capsys.readouterr().err
    assert main(["store-diff", reference, str(run)]) == 2
    assert hint in capsys.readouterr().err
    with pytest.raises(StoreError, match="did you mean"):
        store.repair_dtype_drift(str(run), reference)
