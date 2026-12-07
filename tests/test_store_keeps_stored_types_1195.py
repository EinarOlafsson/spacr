"""Item 1195: a backfill never changes the stored type of a registered column.

Production failure: a plate A B1 refill registered a part whose cell
measurements were float32 while the other wells stored them as float16.
The register promoted the table's declared schema to float32
(:func:`spacr.store._promoted_type`) and the 1190 additive backfill rewrote
20 parts of the other wells, adding the declared columns AND widening 24
float16 columns to float32.

RATCHET: a refill with a wider float and an added column leaves every other
part's float16 column float16 and bit-identical, in the same row order; the
refilled part is cast to the stored type; a rewrite that would change an
existing column's type is refused with :class:`spacr.store.DtypeChangeError`
unless the writer names it in ``retypes_columns``; ``spacr check-store
--dtype-drift --reference`` reports without writing and, with ``--apply``,
narrows a widened store back to the reference exactly, refusing a value
mismatch; ``spacr store-diff`` passes a clean backfill and fails a widened
type, a changed value, an undeclared added column and a missing row.
"""
from __future__ import annotations

import glob
import hashlib
import os
import shutil

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")

from spacr import store, store_columns
from spacr.__main__ import main
from spacr.store import DtypeChangeError, StoreError

PLATE = "P"
WELLS = ("A1", "A2", "B1")
REFILLED = "B1"
#: A column declared for ``cell`` in the registry (1190), so a backfill adds it.
DECLARED = "crop_png"


@pytest.fixture(autouse=True)
def _declared_column(monkeypatch):
    monkeypatch.setitem(store_columns.ADDED_COLUMNS, "cell",
                        {DECLARED: "string"})


def _rows(n=6, kind="float16", seed=0):
    values = np.random.default_rng(seed).normal(100, 20, n)
    return pa.table({
        "object_key": pa.array(np.arange(1, n + 1), pa.int64()),
        "cell_dapi_median_intensity": pa.array(values.astype(kind)),
        "pftas_0": pa.array(np.linspace(0, 1, n).astype(kind))})


def _store(tmp_path):
    project = str(tmp_path / "store")
    for index, well in enumerate(WELLS):
        store.write_table(project, "cell", _rows(seed=index), plate=PLATE,
                          well=well, sort_by=())
    store.register(project)
    return project


def _parts(project, well=None):
    pattern = os.path.join(project, "tables", "cell", f"plate={PLATE}",
                           f"well={well or '*'}", "*.parquet")
    return sorted(glob.glob(pattern))


def _refill(project, kind="float32", **options):
    new = _rows(kind=kind, seed=9)
    new = new.append_column(DECLARED, pa.array(["x.png"] * new.num_rows))
    store.write_table(project, "cell", new, plate=PLATE, well=REFILLED,
                      sort_by=(), adds_columns=[DECLARED], **options)
    store.register(project)


def _digests(root):
    out = {}
    for folder, _dirs, files in os.walk(root):
        for name in files:
            path = os.path.join(folder, name)
            with open(path, "rb") as handle:
                out[os.path.relpath(path, root)] = hashlib.sha256(
                    handle.read()).hexdigest()
    return out


def test_a_backfill_keeps_float16_bit_identical(tmp_path):
    project = _store(tmp_path)
    before = {p: pq.read_table(p) for p in _parts(project)
              if f"well={REFILLED}" not in p}
    _refill(project)
    for path, old in before.items():
        new = pq.read_table(path)
        assert DECLARED in new.column_names
        for name in old.column_names:
            assert new.schema.field(name).type == old.schema.field(name).type, (
                path, name)
            assert new.column(name).equals(old.column(name)), (path, name)
    refilled = pq.read_schema(_parts(project, REFILLED)[0])
    assert pa.types.is_float16(refilled.field("pftas_0").type)
    with store.open(project) as handle:
        assert len(handle.query("SELECT * FROM cell")) == 18


def test_the_guard_refuses_an_undeclared_type_change(tmp_path):
    project = _store(tmp_path)
    path = _parts(project, "A1")[0]
    schema = pq.read_schema(path).remove_metadata()
    wider = pa.schema([f.with_type(pa.float32())
                       if f.name == "pftas_0" else f for f in schema])
    with pytest.raises(DtypeChangeError, match="pftas_0"):
        store._conformed_part(path, wider, "cell", retypes=())
    store._conformed_part(path, wider, "cell", retypes=["pftas_0"])
    assert pq.read_schema(path).field("pftas_0").type == pa.float32()


def test_a_declared_retype_widens_every_part(tmp_path):
    project = _store(tmp_path)
    _refill(project, retypes_columns=["pftas_0"])
    for path in _parts(project):
        assert pq.read_schema(path).field("pftas_0").type == pa.float32()
        assert pa.types.is_float16(
            pq.read_schema(path).field("cell_dapi_median_intensity").type)


def _widened(tmp_path):
    """A store whose other wells a pre-1195 backfill widened, and its reference."""
    project = _store(tmp_path)
    reference = str(tmp_path / "backup")
    for path in _parts(project):
        rel = os.path.relpath(path, project)
        os.makedirs(os.path.dirname(os.path.join(reference, rel)),
                    exist_ok=True)
        shutil.copy2(path, os.path.join(reference, rel))
    _refill(project, retypes_columns=["cell_dapi_median_intensity",
                                      "pftas_0"])
    return project, reference


def test_the_repair_reports_then_restores_exactly(tmp_path, capsys):
    project, reference = _widened(tmp_path)
    digests = _digests(project)
    assert main(["check-store", project, "--dtype-drift", "--reference",
                 reference, "--well", REFILLED]) == 0
    out = capsys.readouterr().out
    assert "RESTORE cell" in out and "pftas_0 float -> halffloat" in out
    assert "OTHER cell" in out
    assert _digests(project) == digests
    with pytest.raises(StoreError, match="conform_others"):
        store.repair_dtype_drift(project, reference, wells=[REFILLED],
                                 apply=True)
    assert _digests(project) == digests
    assert main(["check-store", project, "--dtype-drift", "--reference",
                 reference, "--well", REFILLED, "--apply",
                 "--conform-others"]) == 0
    for path in _parts(project):
        rel = os.path.relpath(path, project)
        now = pq.read_table(path)
        assert pa.types.is_float16(now.schema.field("pftas_0").type)
        if f"well={REFILLED}" in path:
            continue
        old = pq.read_table(os.path.join(reference, rel))
        for name in old.column_names:
            assert now.column(name).equals(old.column(name)), name
        assert DECLARED in now.column_names
    with store.open(project) as handle:
        assert len(handle.query("SELECT * FROM cell")) == 18
    assert main(["store-diff", reference, project, "--well", REFILLED]) == 0


def test_the_repair_refuses_a_value_mismatch(tmp_path, capsys):
    project, reference = _widened(tmp_path)
    path = _parts(project, "A2")[0]
    data = pq.read_table(path)
    column = data.column("pftas_0").to_numpy().copy()
    column[0] = np.float32(0.1)  # not a float16 value
    index = data.column_names.index("pftas_0")
    data = data.set_column(index, "pftas_0", pa.array(column, pa.float32()))
    pq.write_table(data, path)
    digests = _digests(project)
    assert main(["check-store", project, "--dtype-drift", "--reference",
                 reference, "--well", REFILLED, "--apply",
                 "--conform-others"]) == 1
    assert "REFUSE cell" in capsys.readouterr().out
    assert _digests(project) == digests


def _copy(project, tmp_path):
    before = str(tmp_path / "before")
    shutil.copytree(project, before)
    return before


def test_store_diff_passes_a_clean_backfill(tmp_path, capsys):
    project = _store(tmp_path)
    before = _copy(project, tmp_path)
    _refill(project)
    assert main(["store-diff", before, project, "--well", REFILLED]) == 0
    out = capsys.readouterr().out
    assert "FAIL" not in out and "OK P/A1 cell" in out and "well=B1" in out


def _rewrite(path, change):
    data = change(pq.read_table(path))
    pq.write_table(data, path)


@pytest.mark.parametrize("damage, expected", [
    (lambda t: t.cast(pa.schema([f.with_type(pa.float32())
                                 if f.name == "pftas_0" else f
                                 for f in t.schema])), "pftas_0"),
    (lambda t: t.set_column(t.column_names.index("pftas_0"), "pftas_0",
                            pa.array(np.r_[np.float16(7), t.column(
                                "pftas_0").to_numpy()[1:]])), "pftas_0"),
    (lambda t: t.append_column("cell_new_thing",
                               pa.array(np.zeros(t.num_rows))),
     "cell_new_thing"),
    (lambda t: t.slice(1), "rows"),
])
def test_store_diff_fails_a_damaged_well(tmp_path, capsys, damage, expected):
    project = _store(tmp_path)
    before = _copy(project, tmp_path)
    _rewrite(_parts(project, "A2")[0], damage)
    assert main(["store-diff", before, project, "--well", REFILLED]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and expected in out


def test_store_diff_takes_a_partial_reference(tmp_path):
    project, reference = _widened(tmp_path)
    result = store.store_diff(reference, project, [REFILLED])
    assert not result["ok"]
    assert any("type of pftas_0 changed halffloat -> float" in v
               for v in result["violations"])


def test_store_diff_takes_a_named_column(tmp_path):
    project = _store(tmp_path)
    before = _copy(project, tmp_path)
    _rewrite(_parts(project, "A2")[0], lambda t: t.append_column(
        "cell_extra", pa.array(np.zeros(t.num_rows))))
    assert main(["store-diff", before, project, "--well", REFILLED]) == 1
    assert main(["store-diff", before, project, "--well", REFILLED,
                 "--declare", "cell_extra"]) == 0
