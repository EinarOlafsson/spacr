"""spacr store reorganize rewrites the project-relative paths of every record it moves (item 1259).

``ops_crop_source.json`` names its image store and masks relative to the
project; it was left as it was, so no crop of a reorganized OPS project could
be read, and the report said nothing. JSON-lines and SQLite records were not
read at all. A path that cannot be mapped now stops the move before it starts.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import pytest

from spacr import project_layout as pl
from tests.test_reorganize_apply_record_idempotent import _tree


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value, indent=1),
                    encoding="utf-8")


@pytest.fixture
def run(tmp_path):
    """A v1 OPS run whose records name files in every form spaCR writes."""
    root = tmp_path / "run"
    _write(root / "fov.ome.zarr" / "zarr.json", "{}")
    _write(root / "fov.ome.zarr" / "A" / "1" / "0" / "zarr.json", "{}")
    _write(root / "merged" / "a.npy", "x")
    _write(root / "masks" / "m.npy", "x")
    cut = root / "crop.ome.zarr" / "plate=P" / "well=A1" / "cell"
    _write(cut / "masks" / "m.npy", "beside")
    _write(cut / "ops_crop_source.json", {
        "store": "fov.ome.zarr", "phase": "merged", "folder": "masks",
        "gone": "fov.ome.zarr/B/9", "beside": "masks/m.npy",
        "sites": {"0": {"mask_path": "fov.ome.zarr/A/1/0", "field": "a.npy"}}})
    lines = [json.dumps({"crop_store": "crop.ome.zarr/plate=P/well=A1", "i": 1.50}),
             '{"note":   "kept as it is"}', "not json", ""]
    _write(cut / "rows.jsonl", "\r\n".join(lines))
    with closing(sqlite3.connect(root / "artifacts.db")) as conn:
        conn.execute("CREATE TABLE artifacts (id INTEGER, path TEXT, kind TEXT)")
        conn.executemany("INSERT INTO artifacts VALUES (?, ?, ?)", [
            (1, str(root / "fov.ome.zarr"), "merged"), (2, "/another/disk/x.csv", "masks")])
        conn.commit()
    return root


@pytest.mark.usefixtures("project_moves_on")
def test_relative_paths_name_the_new_place_and_words_stay(run):
    done = pl.reorganize(run, dry_run=False)
    assert done["unmapped"] == []
    cut = run / "images" / "crops.ome.zarr" / "plate=P" / "well=A1" / "cell"
    source = json.loads((cut / "ops_crop_source.json").read_text(encoding="utf-8"))
    assert source["store"] == "images/fov.ome.zarr"
    assert source["sites"]["0"]["mask_path"] == "images/fov.ome.zarr/A/1/0"
    assert (run / source["sites"]["0"]["mask_path"] / "zarr.json").is_file()
    assert (source["phase"], source["folder"]) == ("merged", "masks")
    assert source["beside"] == "masks/m.npy" and source["gone"] == "fov.ome.zarr/B/9"
    first, second, third, last = (cut / "rows.jsonl").read_bytes().decode().split("\r\n")
    assert json.loads(first) == {"crop_store": "images/crops.ome.zarr/plate=P/well=A1",
                                 "i": 1.5}
    assert (second, third, last) == ('{"note":   "kept as it is"}', "not json", "")
    with closing(sqlite3.connect(run / "measurements" / "artifacts.db")) as conn:
        assert conn.execute("SELECT path, kind FROM artifacts ORDER BY id").fetchall() == [
            (str(run / "images" / "fov.ome.zarr"), "merged"), ("/another/disk/x.csv", "masks")]


@pytest.mark.usefixtures("project_moves_on")
@pytest.mark.parametrize("name, text", [
    ("crop.ome.zarr/plate=P/well=A1/cell/rows.jsonl", '{"file": "/old/disk/run/fov.ome.zarr/A"}\n'),
    ("ops_store_P.json", '{"file": "/old/disk/run/fov.ome.zarr/A"}')])
def test_a_path_that_cannot_be_mapped_is_listed_and_nothing_moves(run, name, text, capsys):
    from spacr.cli_store import main

    _write(run / name, text)
    before = _tree(run)
    plan = pl.reorganize(run)
    assert plan["unmapped"] == [[str(run / name), "/old/disk/run/fov.ome.zarr/A"]]
    with pytest.raises(ValueError, match="nothing was moved"):
        pl.reorganize(run, dry_run=False)
    assert main(["reorganize", str(run)]) == 0
    assert f"UNMAPPED: /old/disk/run/fov.ome.zarr/A in {run / name}" in capsys.readouterr().out
    assert main(["reorganize", str(run), "--apply"]) != 0
    assert _tree(run) == before


@pytest.mark.usefixtures("project_moves_on")
def test_a_text_column_of_the_store_keeps_ordinary_words(run):
    """``merged`` and ``masks`` in a table are words, ``fov.ome.zarr`` is the store."""
    import pandas as pd

    from spacr import store

    root = str(run / "measurements")
    values = ["merged", "masks", "fov.ome.zarr", "fov.ome.zarr/A/1/0"]
    store.write_table(root, "settings", pd.DataFrame({
        "object_key": range(4), "setting_value": values}), plate="P", well="A1")
    store.register(root)
    pl.reorganize(run, dry_run=False)
    with store.open(root) as handle:
        found = handle.sql("SELECT setting_value FROM settings ORDER BY object_key")
    assert found["setting_value"].tolist() == [
        "merged", "masks", "images/fov.ome.zarr", "images/fov.ome.zarr/A/1/0"]
