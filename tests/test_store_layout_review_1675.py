"""The store and layout findings of the review of 1.6.0.2 (train 1675).

``spacr store reorganize --apply`` is switched off in 1.6.0.2: it refuses and
changes nothing, on the command line and in Python. The cases it still loses
are expected failures here, run with the private switch on, until 1.6.0.3
corrects them. The rest holds where figures of a new-layout project go and what
the maintenance readers do to a sealed store.
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from spacr import project_layout as pl
from spacr import store, store_seal
from tests.test_reorganize_apply_record_idempotent import _tree, _v1_project
from tests.test_store_seal import _build


def _crops(root):
    """Three PNG crops under ``data/`` and their table with absolute paths."""
    paths = []
    for number in range(3):
        path = root / "data" / "p1" / "A01" / "cell_png" / f"p1_A01_1_{number}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"png-%d" % number)
        paths.append(str(path))
    return pd.DataFrame({"png_path": paths, "prcfo": [f"p1_r1_c1_f1_o{i}" for i in range(3)]})


def _png_project(root):
    """A v1 store project with three crops, the first two labelled."""
    frame = _crops(root)
    folder = str(root / "measurements")
    store.write_table(folder, "png_list", frame, plate="p1", well="A01")
    store.register(folder)
    rows = [{"key": frame["png_path"][i], "value": i + 1} for i in range(2)]
    assert store.edit(folder, rows, kind="annotation", source="annotator",
                      table="png_list", column="annotate") == 2
    return folder


def _labels(folder):
    with store.open(folder) as opened:
        frame = opened.query(table="png_list_labeled")
    return {os.path.basename(p): None if pd.isna(v) else int(v)
            for p, v in zip(frame["png_path"], frame["annotate"])}


def _paths(folder):
    with store.open(folder) as opened:
        return opened.query(table="png_list")["png_path"].tolist()


@pytest.mark.usefixtures("project_moves_on")
@pytest.mark.xfail(strict=True, reason="the labels of PNG crops keep the old paths as keys; to be corrected in 1.6.0.3")
def test_labels_of_png_crops_survive_the_move(tmp_path):
    root = tmp_path / "run"
    folder = _png_project(root)
    before = _labels(folder)
    assert sorted(v for v in before.values() if v) == [1, 2]
    pl.reorganize(root, dry_run=False)
    assert all(os.path.isfile(p) for p in _paths(folder))
    assert _labels(folder) == before


@pytest.mark.usefixtures("project_moves_on")
@pytest.mark.xfail(strict=True, reason="a stopped move is not finished by the second call; to be corrected in 1.6.0.3")
def test_a_second_call_finishes_a_stopped_move(tmp_path, monkeypatch):
    root = tmp_path / "run"
    folder = _png_project(root)

    def stopped(*_args, **_kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(pl, "_rewrite_path_columns", stopped)
        with pytest.raises(KeyboardInterrupt):
            pl.reorganize(root, dry_run=False)
    assert (root / "measurements" / "data").is_dir()
    pl.reorganize(root, dry_run=False)
    assert all(os.path.isfile(p) for p in _paths(folder))


@pytest.mark.usefixtures("project_moves_on")
@pytest.mark.xfail(strict=True, reason="png_path in an unconverted measurements.db keeps the old place; to be corrected in 1.6.0.3")
def test_an_unconverted_database_names_the_moved_crops(tmp_path):
    root = tmp_path / "run"
    frame = _crops(root)
    (root / "measurements").mkdir()
    database = root / "measurements" / "measurements.db"
    with closing(sqlite3.connect(database)) as conn:
        frame.to_sql("png_list", conn, index=False)
        conn.commit()
    pl.reorganize(root, dry_run=False)
    with closing(sqlite3.connect(database)) as conn:
        found = [r[0] for r in conn.execute("SELECT png_path FROM png_list")]
    assert all(os.path.isfile(p) for p in found)


@pytest.mark.parametrize("project", ["old", "finished"])
def test_a_move_is_refused_and_changes_nothing(tmp_path, project, capsys):
    from spacr.cli_store import main

    root = _v1_project(tmp_path / "run") if project == "old" else tmp_path / "run"
    if project == "finished":
        pl.start(str(root), {pl.LAYOUT_SETTING: pl.V2})
    before = _tree(root)
    with pytest.raises(RuntimeError, match="switched off in this version"):
        pl.reorganize(root, dry_run=False)
    assert main(["reorganize", str(root), "--apply"]) == 1
    said = capsys.readouterr().err
    assert "nothing was changed" in said and "keeps working in its old layout" in said
    assert main(["reorganize", str(root), "--apply", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert _tree(root) == before
    assert pl.reorganize(root)["moved"] == 0
    assert _tree(root) == before


def test_figures_of_a_new_project_go_to_reports(tmp_path):
    from spacr.ml import _figure_folder

    root = tmp_path / "run"
    pl.start(str(root), {pl.LAYOUT_SETTING: pl.V2})
    assert _figure_folder(str(root), True) == str(root / "reports")
    assert (root / "reports").is_dir() and not (root / "results").exists()
    old = tmp_path / "old"
    old.mkdir()
    (old / "fov.ome.zarr").mkdir()
    assert _figure_folder(str(old), True) == str(old / "results")


@pytest.mark.xfail(strict=True, reason="the reader puts the tables of a sealed store back as parts; to be corrected in 1.6.0.3")
@pytest.mark.parametrize("read", ["store_diff", "find_inf", "snapshot_parts"])
def test_maintenance_readers_leave_a_sealed_store_sealed(tmp_path, read):
    folder = str(tmp_path / "sealed")
    _build(folder)
    store_seal.seal(folder)
    arguments = (folder, folder) if read == "store_diff" else (folder,)
    getattr(store, read)(*arguments)
    assert store_seal.is_sealed(folder)
