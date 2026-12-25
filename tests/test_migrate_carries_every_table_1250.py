"""``spacr migrate`` carries every table, repairs earlier migrations, or changes nothing (item 1250)."""
from __future__ import annotations

import os
import sqlite3

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from spacr import measurement_store, project_migrate, store  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh():
    """No open store outlives a test."""
    yield
    store.release_shared()
    measurement_store.forget_sessions()


def _old_database(folder, keyed):
    """An older measurements.db whose tables named in ``keyed`` carry ``prcfo``."""
    folder.mkdir(parents=True)
    n = 8
    keys = {"plateID": "plate1", "rowID": "r1", "columnID": ["c1"] * 4 + ["c2"] * 4,
            "fieldID": "f1", "object_label": [1, 2, 3, 4] * 2}
    prcf = [f"plate1_r1_{c}_f1" for c in keys["columnID"]]
    prcfo = [f"{p}_o{i}" for p, i in zip(prcf, keys["object_label"])]
    path = folder / "measurements.db"
    with sqlite3.connect(path) as con:
        for name in ("cell", "nucleus", "pathogen", "cytoplasm"):
            frame = pd.DataFrame({**keys, "prcf": prcf, f"{name}_area": np.arange(n) + 10.0})
            if name in ("nucleus", "pathogen"):
                frame["cell_id"] = frame["object_label"]
            if name in keyed:
                frame["prcfo"] = prcfo
            frame.to_sql(name, con, index=False)
        pd.DataFrame({**{k: v for k, v in keys.items() if k != "object_label"},
                      "prcfo": prcfo, "file_name": prcfo,
                      "png_path": [f"/{p}.png" for p in prcfo],
                      "cell_id": [f"o{i}" for i in keys["object_label"]],
                      "infected": [1, 2] * 4}).to_sql("png_list", con, index=False)
        pd.DataFrame({"setting_key": ["a"], "setting_value": ["1"]}).to_sql(
            "settings", con, index=False)
    con.close()
    return str(path)


TABLES = ["cell", "nucleus", "pathogen", "cytoplasm", "png_list"]


OBJECTS = ("cell", "nucleus", "pathogen", "cytoplasm")
KEYED = pytest.mark.parametrize(
    "keyed", ((), ("cell",), OBJECTS),
    ids=("no prcfo", "one table with prcfo", "every table with prcfo"))


def _merged(path):
    """The rows recruitment and Classify read: every object table and the crops."""
    from spacr.io import _read_and_merge_data

    return _read_and_merge_data([path], list(TABLES))[0]


def _same_rows(after, before):
    """Every column read before the migration holds the same values after it."""
    lost = set(before.columns) - set(after.columns)
    assert not lost, sorted(lost)
    pd.testing.assert_frame_equal(after[list(before.columns)].sort_index(), before.sort_index(),
                                  check_dtype=False)


def _whole(path):
    """Every table is there, with its plate, and png_list with its annotations."""
    assert {*TABLES, "settings"} <= set(measurement_store.tables(path))
    for name in TABLES:
        frame = measurement_store.read(path, name)
        assert len(frame) == 8 and set(frame["plateID"]) == {"plate1"}, name
    assert sorted(measurement_store.read(path, "png_list")["infected"]) == [1] * 4 + [2] * 4


@KEYED
def test_every_table_is_carried_with_its_plate(tmp_path, keyed):
    path = _old_database(tmp_path / "plate1" / "measurements", keyed)
    before = _merged(path)
    report = store.migrate_sqlite(path)
    assert set(report["tables"]) == {*TABLES, "settings"}
    assert all(c["source"] == c["store"] for c in report["tables"].values())
    assert os.path.isfile(path), "the older file is kept"
    with sqlite3.connect(path) as con:
        con.execute("UPDATE cell SET cell_area = -1")
    con.close()
    _whole(path)
    _same_rows(_merged(path), before)


def _as_1_6_0_1_did(path):
    """The store 1.6.0.1 wrote: tables with prcfo only, without plateID, nothing else."""
    from spacr.measure import _write_measure_store

    with sqlite3.connect(path) as con:
        names = [n for n in OBJECTS if "prcfo" in [
            r[1] for r in con.execute(f"PRAGMA table_info({n})")]]
        frames = {n: pd.read_sql_query(f"SELECT * FROM {n}", con) for n in names}
    con.close()
    _write_measure_store(path, {}, tables=names,
                         read=lambda n: frames[n].drop(columns="plateID") if n in frames else None)
    return names


@pytest.mark.parametrize("keyed", (("cell",), OBJECTS), ids=("one table", "every object table"))
def test_running_it_again_repairs_a_project_1_6_0_1_migrated(tmp_path, keyed):
    path = _old_database(tmp_path / "plate1" / "measurements", keyed)
    before = _merged(path)
    assert _as_1_6_0_1_did(path) == list(keyed)
    assert "png_list" not in measurement_store.tables(path)
    assert "plateID" not in measurement_store.read(path, "cell")
    store.release_shared()
    measurement_store.forget_sessions()
    store.migrate_sqlite(path)
    _whole(path)
    _same_rows(_merged(path), before)
    again = store.migrate_sqlite(path)
    assert set(again["tables"]) == {*TABLES, "settings"}
    _whole(path)


def test_the_command_repairs_the_project_too(tmp_path):
    from tests.test_project_migrate_1073 import _old_project

    project = tmp_path / "plate1"
    _old_project(project, tables=False)
    path = _old_database(project / "measurements", OBJECTS)
    first = project_migrate.migrate_project(project, tables=False, printer=lambda *_a: None)
    assert first["status"] == "migrated"
    _as_1_6_0_1_did(path)
    ledger = project_migrate._read_ledger(project)
    ledger["tables"] = {name: {"source": 8, "store": 8} for name in OBJECTS}
    project_migrate._save_ledger(project, ledger)
    report = project_migrate.migrate_project(project, printer=lambda *_a: None)
    assert set(report["table_counts"]) == {*TABLES, "settings"}
    _whole(path)


def test_the_command_converts_tables_without_prcfo(tmp_path):
    from tests.test_project_migrate_1073 import _old_project

    project = tmp_path / "plate1"
    _old_project(project, tables=False)
    path = _old_database(project / "measurements", ())
    plan = project_migrate.migrate_project(project, dry_run=True)
    assert plan["tables"] == {**{name: 8 for name in TABLES}, "settings": 1}
    report = project_migrate.migrate_project(project, printer=lambda *_a: None)
    assert report["status"] == "migrated" and set(report["table_counts"]) == {*TABLES, "settings"}
    assert os.path.isfile(project / "measurements" / "spacr.duckdb")
    _whole(path)


def test_a_failed_migration_leaves_the_older_file_in_use(tmp_path, monkeypatch):
    path = _old_database(tmp_path / "plate1" / "measurements", ("cell",))
    register = store.register

    def full(project, **kw):
        """The disk is full once the catalog is written."""
        register(project, **kw)
        raise OSError("full")

    monkeypatch.setattr(store, "register", full)
    with pytest.raises((OSError, store.StoreError)):
        store.migrate_sqlite(path)
    monkeypatch.undo()
    assert os.listdir(os.path.dirname(path)) == ["measurements.db"]
    assert measurement_store.legacy_database(path) == path
    assert len(measurement_store.read(path, "nucleus")) == 8
    store.migrate_sqlite(path)
    _whole(path)
