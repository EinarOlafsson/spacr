"""A store opens from any working folder, by its folder or its catalog file (item 1221)."""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from spacr import store, tabular
from spacr.measurement_store import ensure_store


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "it's a run" / "measurements"
    folder.mkdir(parents=True)
    ensure_store(str(folder / "measurements.db"))
    rows = pd.DataFrame({"plateID": ["p1"] * 3, "rowID": ["r1"] * 3,
                         "columnID": ["c1"] * 3, "fieldID": ["f1"] * 3,
                         "object_label": [1, 2, 3], "area": [4.0, 5.0, 6.0]})
    tabular.write_database(rows, str(folder / "measurements.db"), "cell")
    return folder


@pytest.mark.parametrize("name", ["", "spacr.duckdb", "measurements.db"])
def test_open_from_another_folder(project, tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    with store.open(str(project / name) if name else str(project)) as opened:
        names = opened.tables()
    assert any("cell" in str(t) for t in names)


def test_a_direct_connection_reads_the_views(project, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    conn = tabular._duckdb_connect(str(project / "spacr.duckdb"),
                                   read_only=True)
    try:
        views = [r[0] for r in conn.execute(
            "SELECT table_name FROM information_schema.tables").fetchall()]
        for view in views:
            conn.execute(f'SELECT count(*) FROM "{view}"').fetchone()
    finally:
        conn.close()
    assert views


def test_the_shared_store_is_closed_when_the_program_ends(project):
    """An open connection at the end makes DuckDB print a list of leaked objects."""
    code = ("import atexit, sys\n"
            "kept = []\n"
            "atexit.register(lambda: print('open' if kept[0]._duck is not None else 'closed'))\n"
            "from spacr import store\n"
            "kept.append(store.shared(sys.argv[1]))\n"
            "assert kept[0].tables() and kept[0]._duck is not None\n")
    root = str(Path(__file__).resolve().parent.parent)
    done = subprocess.run([sys.executable, "-c", code, str(project)], text=True,
                          capture_output=True, check=False, env={**os.environ, "PYTHONPATH": root})
    assert done.returncode == 0, done.stderr
    assert done.stdout.split()[-1] == "closed"
