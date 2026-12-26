"""Item 1190 (folds in 1185b): the store adds DECLARED columns for every writer.

Production failures on three plates: a refill of one well brought a column
the table's other wells lacked (``ops_merge`` 1139h provenance, item 1185;
``crop_index`` ``crop_key``/``object_key`` at the ph_crops phase, through
``CropIndex.finish``), and the register refused it. Item 1185 fixed one
writer by declaring every column it wrote, which also let an accidental
column through. Now the store itself (:func:`spacr.store._reconcile`)
adds a new column to every other part as typed nulls when the column is
declared in the store's column registry
(:data:`spacr.store_columns.ADDED_COLUMNS`) or by the writer
(``adds_columns``), whichever writer wrote the part; any other new column
is refused naming the registry file, and the store is unchanged.

RATCHET: every registry entry backfills through a plain writer that
declares nothing; the crop index takes a refill of one well through
``_IndexStream.finish`` and ``_write_crop_index``; the OPS writers take a
per-well replace with a registered column; an accidental column and a type
conflict are refused with the store unchanged; :data:`STORE_WRITERS` names
exactly the functions that call the store's writers.
"""
from __future__ import annotations

import ast
import pathlib

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")

from spacr import ops_engine, store, store_columns
from spacr.ops_store import _read_rows, _write_well
from spacr.ops_store import StoreError as OpsStoreError
from spacr.store import StoreError
from spacr.store_columns import ADDED_COLUMNS, STORE_WRITERS, added_columns

PACKAGE = pathlib.Path(store.__file__).resolve().parent
WELLS = ("A1", "A2", "B1")
PLATE = "plate1"


def _table_of(key):
    """A concrete table name for a registry key (a prefix gets a plate)."""
    return f"{key}{PLATE}" if key.endswith("_") else key


def _base(n=3):
    return pd.DataFrame({"object_id": np.arange(1, n + 1, dtype=np.int64),
                         "value": np.linspace(0.0, 1.0, n)})


def _plain_store(tmp_path, table):
    """A store whose ``table`` holds three wells in the OLD schema."""
    project = str(tmp_path / "store")
    for well in WELLS:
        store.write_table(project, table, _base(), plate=PLATE, well=well,
                          sort_by=())
    store.register(project)
    return project


def _read(project, table):
    with store.open(project) as opened:
        return opened.sql(f'SELECT * FROM "{table}" ORDER BY well, object_id')


def _catalog(project):
    with store.open(project) as opened:
        return sorted((f["table_name"], f["plate"], f["well"], f["path"])
                      for f in opened._files)


@pytest.mark.parametrize("key", sorted(ADDED_COLUMNS))
def test_every_registered_column_backfills_through_a_plain_writer(tmp_path, key):
    table = _table_of(key)
    project = _plain_store(tmp_path, table)
    new = _base()
    for name in ADDED_COLUMNS[key]:
        new[name] = pd.array([1, None, 3], dtype="Int64")
    store.write_table(project, table, new, plate=PLATE, well="B1", sort_by=())
    store.register(project)
    rows = _read(project, table)
    assert len(rows) == 3 * len(WELLS)
    for name in ADDED_COLUMNS[key]:
        assert rows.loc[rows["well"] != "B1", name].isna().all(), name
        assert rows.loc[rows["well"] == "B1", name].notna().sum() == 2, name


def test_an_accidental_column_is_refused_naming_the_registry(tmp_path):
    project = _plain_store(tmp_path, "merge")
    before, files = _read(project, "merge"), _catalog(project)
    store.write_table(project, "merge", _base().assign(debug_score=1.5),
                      plate=PLATE, well="B1", sort_by=())
    with pytest.raises(StoreError) as caught:
        store.register(project)
    message = str(caught.value)
    assert "debug_score" in message and "merge" in message
    assert "spacr/store_columns.py" in message and "ADDED_COLUMNS" in message
    assert _catalog(project) == files
    pd.testing.assert_frame_equal(before, _read(project, "merge"))
    store.write_table(project, "merge", _base(), plate=PLATE, well="B1",
                      sort_by=())
    store.register(project)
    assert "debug_score" not in _read(project, "merge").columns


def test_a_writer_declaration_still_adds_a_column(tmp_path):
    project = _plain_store(tmp_path, "merge")
    store.write_table(project, "merge", _base().assign(score=2.0),
                      plate=PLATE, well="B1", sort_by=(),
                      adds_columns=["score"])
    store.register(project)
    rows = _read(project, "merge")
    assert rows.loc[rows["well"] != "B1", "score"].isna().all()


def test_a_type_conflict_is_still_refused(tmp_path):
    project = _plain_store(tmp_path, "merge")
    before = _read(project, "merge")
    bad = _base().assign(owner_status="owned")
    bad["value"] = ["far", "near", "far"]
    store.write_table(project, "merge", bad, plate=PLATE, well="B1",
                      sort_by=())
    with pytest.raises(StoreError):
        store.register(project)
    pd.testing.assert_frame_equal(before, _read(project, "merge"))


def test_a_registry_prefix_covers_its_family():
    assert added_columns("cells_" + PLATE) == tuple(ADDED_COLUMNS["cells_"])
    assert added_columns("geometry") == ()


def test_ops_writer_no_longer_declares_every_column(tmp_path):
    db = str(tmp_path / "measurements.db")
    for well in WELLS:
        _write_well(db, "ops_merge", pd.DataFrame({
            "plate": PLATE, "well": well, "site": [0, 1], "label": [1, 2],
            "object_id": [10, 11], "distance": [0.5, 1.0]}), PLATE, well)
    before = _read_rows(db, "ops_merge")
    bad = before[before["well"] == "B1"].assign(stray=1)
    with pytest.raises((StoreError, OpsStoreError), match="store_columns"):
        ops_engine._replace_well_rows(db, "ops_merge", bad, PLATE, "B1")
    pd.testing.assert_frame_equal(before, _read_rows(db, "ops_merge"))


def test_the_aggregate_cells_table_takes_a_per_well_replace(tmp_path):
    db = str(tmp_path / "measurements.db")
    table = f"ops_cells_{PLATE}"

    def rows(well):
        return pd.DataFrame({"plate": PLATE, "well": well, "site": [0, 0],
                             "label": [1, 2], "object_id": [5, 6],
                             "gene": "nontargeting"})

    for well in WELLS:
        _write_well(db, table, rows(well), PLATE, well)
    ops_engine._replace_well_rows(db, table, rows("B1").assign(
        owner_status="owned", rescue_biased=[True, False]), PLATE, "B1")
    stored = _read_rows(db, table)
    assert stored.loc[stored["well"] != "B1", "rescue_biased"].isna().all()
    assert stored.loc[stored["well"] == "B1", "owner_status"].eq("owned").all()


def _crop_rows(project, well):
    from spacr.crop_store import CropPoolWriter, cut_crops

    image = np.arange(2 * 50 * 50, dtype=np.uint16).reshape(2, 50, 50)
    labels = np.zeros((50, 50), np.int32)
    labels[4:20, 6:26] = 1
    labels[28:46, 30:48] = 2
    writer = CropPoolWriter(project, PLATE, well, "cell", 2)
    writer.add(cut_crops(image, labels, margin=2), field=1)
    return pd.DataFrame(writer.commit()["rows"])


def _old_crop_index(tmp_path):
    """A crop index of three wells written before crop_key/object_key."""
    from spacr.crop_store import (CROP_INDEX_TABLE, _INDEX_KEYS, _INDEX_ORDER,
                                  _index_folder, _index_frame)

    folder = _index_folder(tmp_path, write=True)
    folder.mkdir(parents=True, exist_ok=True)
    fresh = {}
    for well in WELLS:
        rows = _crop_rows(tmp_path, well)
        fresh[well] = rows
        old = _index_frame(rows).drop(columns=["crop_key", "object_key",
                                               "plate", "well"])
        store.write_table(str(folder), CROP_INDEX_TABLE, old, plate=PLATE,
                          well=well, sort_by=_INDEX_ORDER,
                          key_columns=[k for k in _INDEX_KEYS if k in old])
    store.register(str(folder))
    with store.open(str(folder)) as opened:
        assert "crop_key" not in set(opened.columns(CROP_INDEX_TABLE)["name"])
    return folder, fresh


def _check_refilled_index(folder):
    from spacr.crop_store import CROP_INDEX_TABLE

    with store.open(str(folder)) as opened:
        rows = opened.sql(f"SELECT * FROM {CROP_INDEX_TABLE}")
    assert sorted(rows["well"].unique()) == sorted(WELLS)
    refilled = rows[rows["well"] == "B1"]
    others = rows[rows["well"] != "B1"]
    assert refilled["crop_key"].notna().all()
    assert others["crop_key"].isna().all()
    assert others["object_key"].isna().all()


def test_the_crop_index_refill_through_write_crop_index(tmp_path):
    from spacr.crop_store import _write_crop_index

    folder, fresh = _old_crop_index(tmp_path)
    db = tmp_path / "measurements" / "measurements.db"
    _write_crop_index(db, fresh["B1"], project=tmp_path)
    _check_refilled_index(folder)


def test_the_crop_index_refill_through_the_index_stream(tmp_path):
    import json

    from spacr.crop_store import _IndexStream

    folder, fresh = _old_crop_index(tmp_path)
    stream = _IndexStream(folder, PLATE, "B1", batch=1)
    stream.add(json.dumps(r, default=str)
               for r in fresh["B1"].to_dict("records"))
    stream.finish()
    _check_refilled_index(folder)


_ALIASES = {"store", "_store", "spacr_store", "_spacr_store"}
_CALLS = {"register", "_register_parts", "write_table", "writer", "WellWriter"}


def _scanned_writers():
    """``module:function`` of every call to the store's writers outside it."""
    found = set()
    for path in sorted(PACKAGE.rglob("*.py")):
        module = ".".join(path.relative_to(PACKAGE.parent).with_suffix("").parts)
        if module == "spacr.store":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        stack = []

        class Visitor(ast.NodeVisitor):
            def visit_FunctionDef(self, node):
                stack.append(node.name)
                self.generic_visit(node)
                stack.pop()

            visit_AsyncFunctionDef = visit_FunctionDef
            visit_ClassDef = visit_FunctionDef

            def visit_Call(self, node):
                f = node.func
                if (isinstance(f, ast.Attribute) and f.attr in _CALLS
                        and isinstance(f.value, ast.Name)
                        and f.value.id in _ALIASES):
                    found.add(f"{module}:{'.'.join(stack)}")
                self.generic_visit(node)

        Visitor().visit(tree)
    return found


def test_every_store_writer_is_listed():
    scanned = _scanned_writers()
    missing = sorted(scanned - set(STORE_WRITERS))
    stale = sorted(set(STORE_WRITERS) - scanned)
    assert not missing, (
        f"{missing} write or register store parts but are not in "
        f"STORE_WRITERS of spacr/store_columns.py. List each with its "
        f"tables, and declare in ADDED_COLUMNS any column it adds to a "
        f"table on a write of some wells.")
    assert not stale, f"{stale} are in STORE_WRITERS but write nothing"
    assert store_columns.__all__
