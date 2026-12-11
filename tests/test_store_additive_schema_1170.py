"""Item 1170: additive schema evolution of the store.

``spacr store reown-fields RUN --well A1`` on a staged plate store with
wells A1-A3 and B1-B3 failed after two hours: the re-owned A1 parts brought
``owner_status``, the rescue provenance and ``field``, which the other
wells' parts (written earlier) lacked, and the one-schema guard of the
register refused them. The guard was right; what was missing was an
explicit, ADDITIVE schema-evolution step.

RATCHET: a writer names the new nullable columns it adds
(``adds_columns``; the writer-derived ``field`` and ``object_key`` always),
and the register gives every other registered part of the table, and its
key table, those columns -- typed nulls, ``field`` derived from ``fieldID``
as the writer derives it -- in the SAME transaction, streamed row group by
row group. A reader over all wells sees one schema; every value the other
wells held is unchanged (per-column hashes); an injected failure leaves
the old parts and catalog untouched, and a killed register's copies are
put back by the next one; a second re-own rewrites nothing; a type change
or a column nobody declared is still refused, and no column is ever
dropped.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from spacr import measurement_store, ops_engine, store
from tests.test_reown_writes_store_1139h import (_compare, _owned_rows,
                                                 _store_cells, stale_store)  # noqa: F401
from tests.test_seam_rescue_1139b import _settings

_PROVENANCE = list(ops_engine._PH_OWNER_PROVENANCE)
_TABLES = ("cell", "nucleus", "cytoplasm")


def _files(folder):
    """``path -> (table, plate, well, kind, sha256)`` of the catalog."""
    with store.open(folder, verify="none") as opened:
        return {f["path"]: (f["table_name"], f["plate"], f["well"],
                            f["kind"], f["sha256"]) for f in opened._files}


def _column_hashes(path):
    """``column -> sha256`` of every column of one Parquet part."""
    table = pq.read_table(path)
    return {n: store._column_digest(table.column(n))
            for n in table.column_names}


def _sha(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _old_layout(folder, monkeypatch):
    """Write the store again as an older spaCR left it: wells A1 and A2,
    no provenance columns and no ``field`` (written before items 1139h and
    1148), so a re-own of A1 adds them."""
    with store.open(folder, verify="none") as opened:
        files = list(opened._files)
    conn = store._connect(os.path.join(folder, store.CATALOG),
                          read_only=True)
    try:
        layout = {r[0]: (store.json.loads(r[1] or "[]"),
                         store.json.loads(r[2] or "[]"))
                  for r in conn.execute("SELECT name, sort_by, key_columns "
                                        "FROM spacr_tables").fetchall()}
    finally:
        conn.close()
    copies = {(f["table_name"], f["plate"], f["well"]) for f in files
              if f["kind"] == "zarr"}
    real = store._derived_column
    monkeypatch.setattr(store, "_derived_column",
                        lambda name, data: None if name == "field"
                        else real(name, data))
    for table in _TABLES:
        part = next(f for f in files if f["table_name"] == table
                    and f["kind"] == "parquet")
        data = pq.read_table(os.path.join(folder, part["path"]))
        data = data.drop_columns([c for c in _PROVENANCE + ["field", "plate", "well"]
                                  + list(store._POINTER)
                                  if c in data.column_names])
        sort_by, keys = layout[table]
        for well in ("A1", "A2"):
            with store.writer(folder, table, plate=part["plate"], well=well,
                              sort_by=sort_by, key_columns=keys,
                              row_copy=(store._rows_name(table),
                                        part["plate"], "A1") in copies
                              ) as out:
                out.append(data)
    store.register(folder)
    monkeypatch.setattr(store, "_derived_column", real)


@pytest.fixture
def two_wells(stale_store, monkeypatch):
    root, db, good = stale_store
    folder = os.path.join(str(root), "measurements")
    _old_layout(folder, monkeypatch)
    for path in [p for p, row in _files(folder).items()
                 if row[3] == "parquet" and row[0] in _TABLES]:
        names = pq.read_schema(os.path.join(folder, path)).names
        assert not set(_PROVENANCE + ["field"]) & set(names)
    return root, folder


def _a2_parts(folder):
    """``path -> table`` of A2's main and key parts."""
    return {p: row[0] for p, row in _files(folder).items()
            if row[2] == "A2" and row[3] == "parquet"}


def test_a_reown_of_one_well_backfills_the_others_in_one_schema(two_wells):
    root, folder = two_wells
    before = {p: _column_hashes(os.path.join(folder, p))
              for p in _a2_parts(folder)}

    ops_engine.reown_cross_field(str(root), settings=_settings())

    files = _files(folder)
    for table in _TABLES + tuple(store._keys_name(t) for t in _TABLES):
        parts = [p for p, row in files.items() if row[0] == table
                 and row[3] == "parquet"]
        assert {row[2] for p, row in files.items() if row[0] == table} == {
            "A1", "A2"}
        schemas = {tuple((f.name, str(f.type)) for f in pq.read_schema(
            os.path.join(folder, p)).remove_metadata()) for p in parts}
        assert len(schemas) == 1, table
    with store.open(folder) as opened:
        cells = opened.query(table="cell")
        for table in _TABLES:
            columns = list(opened.columns(table)["name"])
            assert set(_PROVENANCE + ["field"]) <= set(columns)
    a1 = cells[cells["well"] == "A1"]
    _compare(a1, _owned_rows(root))
    a2 = cells[cells["well"] == "A2"]
    assert len(a2) and a2[_PROVENANCE].isna().all().all()
    # field is the writer's derivation from fieldID, never a guess
    assert (a2["field"].astype(int).tolist()
            == [int(str(f)[1:]) for f in a2["fieldID"]])
    for path, table in _a2_parts(folder).items():
        now = _column_hashes(os.path.join(folder, path))
        new = [n for n in now if n not in before[path]]
        assert set(new) <= set(_PROVENANCE + ["field"]), (table, new)
        assert {n: now[n] for n in before[path]} == before[path], table
        data = pq.read_table(os.path.join(folder, path), columns=[
            n for n in new if n != "field"])
        assert all(data.column(n).null_count == data.num_rows
                   for n in data.column_names)
    # the new columns sit where the re-owned part has them
    for table in _TABLES:
        a1_part = next(p for p, row in files.items() if row[0] == table
                       and row[2] == "A1" and row[3] == "parquet")
        assert (pq.read_schema(os.path.join(folder, a1_part)).names
                == opened_names(folder, table))
    assert not _widen_copies(folder)


def opened_names(folder, table):
    """The table's column names as the catalog records them."""
    with store.open(folder, verify="none") as opened:
        return list(opened.columns(table)["name"])


def _widen_copies(folder):
    return [os.path.join(base, n) for base, _d, names in os.walk(folder)
            for n in names if store._WIDEN_BACKUP in n]


def test_a_second_reown_is_idempotent(two_wells):
    root, folder = two_wells
    ops_engine.reown_cross_field(str(root), settings=_settings())
    a2 = {p: _sha(os.path.join(folder, p)) for p in _a2_parts(folder)}
    catalog = {p: row for p, row in _files(folder).items() if row[2] == "A2"}

    ops_engine.reown_cross_field(str(root), settings=_settings())

    assert {p: _sha(os.path.join(folder, p)) for p in _a2_parts(folder)} == a2
    assert {p: row for p, row in _files(folder).items()
            if row[2] == "A2"} == catalog
    _compare(_store_cells(root).query("well == 'A1'"), _owned_rows(root))


@pytest.mark.parametrize("where", ["backfill", "commit"])
def test_a_failure_leaves_the_old_parts_and_catalog(two_wells, monkeypatch,
                                                     where):
    root, folder = two_wells
    files = _files(folder)
    disk = {p: _sha(os.path.join(folder, p)) for p, row in files.items()
            if row[3] == "parquet"}
    if where == "backfill":
        real = store._conformed_part
        seen = []

        def failing(path, reference, table, **options):
            seen.append(path)
            if len(seen) == 2:
                raise OSError("disk full (injected)")
            return real(path, reference, table, **options)

        monkeypatch.setattr(store, "_conformed_part", failing)
    else:
        def failing(conn, project, tables):
            raise OSError("catalog write failed (injected)")

        monkeypatch.setattr(store, "_rebuild_views", failing)
    with pytest.raises(OSError, match="injected"):
        ops_engine.reown_cross_field(str(root), settings=_settings())
    monkeypatch.undo()

    assert _files(folder) == files
    assert {p: _sha(os.path.join(folder, p)) for p in disk} == disk
    assert not _widen_copies(folder)
    with store.open(folder) as opened:
        assert "owner_status" not in list(opened.columns("cell")["name"])
        assert len(opened.query(table="cell"))
    # and the re-own then runs through
    ops_engine.reown_cross_field(str(root), settings=_settings())
    assert "owner_status" in opened_names(folder, "cell")


# Synthetic stores: the guard, the order and the crash recovery.

def _frame(n=40, seed=0, extra=None):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "object_key": np.arange(n, dtype=np.int64),
        "gene": rng.choice(["a", "b"], n),
        "f0": rng.normal(size=n).astype(np.float32),
        "f1": rng.normal(size=n).astype(np.float32)})
    for name, value in (extra or {}).items():
        frame[name] = value
    return frame


def _put(project, well, frame, **kwargs):
    return store.write_table(project, "cell", frame, plate="P", well=well,
                             key_columns=["object_key", "gene"], **kwargs)


def test_a_declared_column_is_added_after_its_neighbour(tmp_path):
    project = str(tmp_path)
    _put(project, "A1", _frame(seed=1))
    _put(project, "A2", _frame(seed=2))
    store.register(project)
    frame = _frame(seed=3)
    frame.insert(2, "status", "owned")
    frame["score"] = np.float32(0.5)
    _put(project, "A1", frame, adds_columns=["status", "score"])
    store.register(project)
    with store.open(project) as opened:
        got = opened.query(table="cell")
        assert list(opened.columns("cell")["name"])[:5] == [
            "object_key", "gene", "status", "f0", "f1"]
    assert got.loc[got["well"] == "A2", ["status", "score"]].isna().all().all()
    assert (got.loc[got["well"] == "A1", "status"] == "owned").all()
    keys = [r for r in _files(project).values() if r[0] == "cell__keys"]
    assert len(keys) == 2
    for path, row in _files(project).items():
        if row[0] == "cell__keys":
            names = pq.read_schema(os.path.join(project, path)).names
            assert "status" in names and "score" not in names


def test_an_undeclared_column_is_still_refused(tmp_path):
    project = str(tmp_path)
    _put(project, "A1", _frame(seed=1))
    _put(project, "A2", _frame(seed=2))
    store.register(project)
    before = _files(project)
    _put(project, "A1", _frame(seed=3, extra={"status": "x"}),
         adds_columns=["other"])
    with pytest.raises(store.StoreError, match="one table has one schema"):
        store.register(project)
    assert _files(project) == before


def test_a_type_change_is_still_refused(tmp_path):
    project = str(tmp_path)
    _put(project, "A1", _frame(seed=1, extra={"n": 3}))
    _put(project, "A2", _frame(seed=2, extra={"n": 4}))
    store.register(project)
    before = _files(project)
    _put(project, "A1", _frame(seed=3, extra={"n": "three", "new": 1.0}),
         adds_columns=["n", "new"])
    with pytest.raises(store.StoreError, match="does not fit"):
        store.register(project)
    assert _files(project) == before


def test_no_column_is_ever_dropped(tmp_path):
    project = str(tmp_path)
    _put(project, "A1", _frame(seed=1))
    _put(project, "A2", _frame(seed=2))
    store.register(project)
    path = next(p for p, row in _files(project).items()
                if row[0] == "cell" and row[2] == "A2")
    full = os.path.join(project, path)
    schema = pq.read_schema(full).remove_metadata()
    narrower = pa.schema([f for f in schema if f.name != "f1"])
    with pytest.raises(store.StoreError, match="one table has one schema"):
        store._conformed_part(full, narrower, "cell")
    # a well written without f1 gets it as null; the table keeps it.
    # Item 1211: where the well's earlier part held f1 values, that is a
    # loss the register refuses unless the caller names f1.
    _put(project, "A1", _frame(seed=3).drop(columns=["f1"]),
         adds_columns=["f1"])
    with pytest.raises(store.NulledColumnError, match="column f1"):
        store.register(project)
    _put(project, "A1", _frame(seed=3).drop(columns=["f1"]),
         adds_columns=["f1"])
    store.register(project, allow_nulled=["f1"])
    with store.open(project) as opened:
        got = opened.query(table="cell")
    assert got.loc[got["well"] == "A1", "f1"].isna().all()
    assert got.loc[got["well"] == "A2", "f1"].notna().all()


def test_a_killed_register_is_put_back_by_the_next(tmp_path):
    project = str(tmp_path)
    _put(project, "A1", _frame(seed=1))
    _put(project, "A2", _frame(seed=2))
    store.register(project)
    path = next(p for p, row in _files(project).items()
                if row[0] == "cell" and row[2] == "A2")
    full = os.path.join(project, path)
    sha = _sha(full)
    # what a register killed between the backfill and the commit leaves
    os.link(full, f"{full}{store._WIDEN_BACKUP}dead")
    schema = pq.read_schema(full).remove_metadata()
    store._conformed_part(full, schema.append(pa.field("x", pa.string())),
                          "cell")
    assert _sha(full) != sha
    assert not any(store._WIDEN_BACKUP in p
                   for p in store.cleanup(project, older_than=0))
    store.register(project)
    assert _sha(full) == sha and not _widen_copies(project)
    with store.open(project, verify="full") as opened:
        assert len(opened.query(table="cell")) == 80


def test_write_rows_adds_a_column_without_rewriting_other_wells(tmp_path):
    project = str(tmp_path)
    frame = pd.DataFrame({"plate": "P", "well": ["A1"] * 5 + ["A2"] * 5,
                          "object_key": np.arange(10, dtype=np.int64),
                          "value": np.arange(10, dtype=np.float64)})
    measurement_store.write_rows(project, "notes", frame)
    a2 = next(p for p, row in _files(project).items()
              if row[0] == "notes" and row[2] == "A2")
    hashes = _column_hashes(os.path.join(project, a2))
    calls = []
    real = measurement_store._existing_wells

    def spy(project_, table, wells=None):
        calls.append(wells)
        return real(project_, table, wells)

    import unittest.mock as mock

    more = frame.iloc[:5].assign(object_key=np.arange(20, 25),
                                 comment="new")
    with mock.patch.object(measurement_store, "_existing_wells", spy):
        measurement_store.write_rows(project, "notes", more)
    assert None not in calls
    now = _column_hashes(os.path.join(project, a2))
    assert {n: now[n] for n in hashes} == hashes
    with store.open(project) as opened:
        got = opened.query(table="notes")
    assert got.loc[got["well"] == "A2", "comment"].isna().all()
    assert (got.loc[got["object_key"] >= 20, "comment"] == "new").all()
