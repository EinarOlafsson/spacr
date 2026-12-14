"""Refusals of the exclusion-file reader and the mitotic recovery inputs in spacr.ops_engine (synthetic data only)."""
from __future__ import annotations

import json

import duckdb
import pandas as pd
import pytest

from spacr import ops_engine as engine
from spacr import store


def test_declared_rows_refuse_a_missing_file(tmp_path):
    path = str(tmp_path / "none.csv")
    with pytest.raises(ValueError, match="is not a file"):
        engine._declared_rows(path)


def test_declared_rows_read_a_json_object_with_rows(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"rows": [{"well": "a1", "phase": "SBS", "site": "3", "cycle": "2"}]}))
    rows = engine._declared_rows(str(path))
    assert rows[0]["well"] == "A1" and rows[0]["phase"] == "sbs"
    assert rows[0]["site"] == 3 and rows[0]["cycle"] == 2 and rows[0]["row"] == 1


def test_declared_rows_refuse_a_json_file_that_is_not_a_list_of_objects(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"rows": [1, 2]}))
    with pytest.raises(ValueError, match="must hold a list of objects"):
        engine._declared_rows(str(path))


def test_declared_rows_refuse_a_table_without_the_required_columns(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("well,phase\nA1,sbs\n")
    with pytest.raises(ValueError, match=r"missing column\(s\) \['site'\]"):
        engine._declared_rows(str(path))


def test_declared_rows_refuse_unknown_columns(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("well,phase,site,colour\nA1,sbs,1,red\n")
    with pytest.raises(ValueError, match="unknown column"):
        engine._declared_rows(str(path))


def test_declared_rows_name_every_bad_row(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("well,phase,site\n,sbs,1\nA1,sbs,seven\nA1,other,1\n")
    with pytest.raises(ValueError) as caught:
        engine._declared_rows(str(path))
    text = str(caught.value)
    assert "row 1: well and site are required" in text
    assert "row 2: site and cycle must be integers" in text
    assert "row 3: phase 'other' is not 'sbs' or 'phenotype'" in text


def test_recover_settings_prefers_the_given_settings():
    assert engine._recover_settings("p", "b", None, "A1", {"k": 1}) == ({"k": 1}, "given")


def _catalog(root, rows):
    root.mkdir(parents=True, exist_ok=True)
    path = root / store.CATALOG
    conn = duckdb.connect(str(path))
    conn.execute("CREATE TABLE spacr_runs (run_id TEXT, settings TEXT)")
    conn.execute("CREATE TABLE spacr_files (run_id TEXT, table_name TEXT, well TEXT, plate TEXT)")
    for run_id, settings, well, plate in rows:
        conn.execute("INSERT INTO spacr_runs VALUES (?, ?)", (run_id, settings))
        conn.execute("INSERT INTO spacr_files VALUES (?, 'nucleus', ?, ?)", (run_id, well, plate))
    conn.commit()
    conn.close()


def test_recover_settings_read_the_catalog_of_the_backup_then_the_live_store(tmp_path):
    _catalog(tmp_path / "backup", [("r1", json.dumps({"a": 1}), "A1", "P1")])
    _catalog(tmp_path / "live", [("r2", json.dumps({"b": 2}), "B2", "P1")])
    got = engine._recover_settings(str(tmp_path / "live"), str(tmp_path / "backup"), "P1", "A1", None)
    assert got == ({"a": 1}, "backup spacr_runs")
    got = engine._recover_settings(str(tmp_path / "live"), str(tmp_path / "backup"), None, "B2", None)
    assert got == ({"b": 2}, "live spacr_runs")


def test_recover_settings_refuse_when_no_catalog_has_the_well(tmp_path):
    _catalog(tmp_path / "live", [("r2", json.dumps({"b": 2}), "B2", "P1")])
    with pytest.raises(engine.MitoticRecoveryError, match="A1: no recorded run settings"):
        engine._recover_settings(str(tmp_path / "live"), str(tmp_path / "none"), "P9", "A1", None)


def test_recover_settings_skip_a_catalog_that_cannot_be_queried(tmp_path):
    (tmp_path / "live").mkdir()
    duckdb.connect(str(tmp_path / "live" / store.CATALOG)).close()
    with pytest.raises(engine.MitoticRecoveryError, match="no recorded run settings"):
        engine._recover_settings(str(tmp_path / "live"), str(tmp_path / "none"), None, "A1", None)


def test_recover_scale_table_is_none_when_not_given_and_checked_against_the_rule(tmp_path):
    assert engine._recover_scale_table(None, {"method": "mad"}) is None
    path = str(tmp_path / "scale.parquet")
    pd.DataFrame({"rule": ["mad", "mad"], "group": ["a", "b"], "term": ["m", "s"],
                  "feature": ["f", "f"]}).to_parquet(path)
    got = engine._recover_scale_table(path, {"method": "mad"})
    assert got["path"] == path and got["rows"] == 2 and len(got["digest"]) == 16
    with pytest.raises(engine.MitoticRecoveryError, match=r"frozen scale is of rule \['mad'\], the run's is std"):
        engine._recover_scale_table(path, {"method": "std"})
