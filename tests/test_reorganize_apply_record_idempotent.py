"""spacr store reorganize: a dry run by default, refused on conflicts, recorded, idempotent (1.6.0.2).

A small synthetic ``v1`` project (image store, masks, merged stacks, crops,
decode cache, results, settings, an OPS run record with its lock files and a
file no rule names) is planned and
moved. Without ``dry_run=False`` (``--apply`` on the command line) nothing
changes; a destination that exists already is listed by the dry run and
refuses the move with nothing moved; a move writes
``logs/reorganize/<UTC time>.json`` naming every file it moved with its
MD5; a second move changes no file and writes no record.
"""
from __future__ import annotations

import hashlib
import json
import os

import pytest

from spacr import project_layout as pl


def _v1_project(root):
    """A small v1 project, every file with distinct bytes."""
    files = {
        "fov.ome.zarr/zarr.json": b'{"zarr_format": 3, "node_type": "group"}',
        "fov.ome.zarr/A1/0/c/0/0": b"pixels-a1",
        "masks/A1_0_cell.npy": b"mask-bytes",
        "merged/P1_A1_0.npy": b"merged-bytes",
        "crop.ome.zarr/zarr.json": b'{"zarr_format": 3}',
        "crop.ome.zarr/P1/A1/c/0": b"crop-bytes",
        "decode_cache.zarr/zarr.json": b'{"zarr_format": 3}',
        "results/summary.csv": b"a,b\n1,2\n",
        "settings/mask_settings.csv": b"key,value\nchannels,0\n",
        "notes_by_hand.bin": b"unplaced",
        "ops_store_P1.json": b'{"plate": "P1"}',
        ".ops_store_P1.json.lock": b"",
        ".ops_genes_P1.csv.lock": b"",
    }
    for relative, data in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


def _tree(root):
    """``relative path -> md5`` of every file below ``root``."""
    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            out[str(path.relative_to(root)).replace(os.sep, "/")] = hashlib.md5(
                path.read_bytes()).hexdigest()
    return out


def test_reorganize_is_a_dry_run_by_default(tmp_path):
    root = _v1_project(tmp_path / "run")
    before = _tree(root)
    done = pl.reorganize(root)
    assert _tree(root) == before
    assert pl.Layout.of(root).version == pl.V1
    assert done["moved"] == 0 and done["record"] is None and done["conflicts"] == []
    moving = {r["source"]: r["target"] for r in done["plan"] if r["action"] == "move"}
    assert moving["fov.ome.zarr"] == "images/fov.ome.zarr"
    assert moving["crop.ome.zarr"] == "images/crops.ome.zarr"
    assert moving["decode_cache.zarr"] == "cache/decode.zarr"


def test_cli_moves_nothing_without_apply(tmp_path, capsys):
    from spacr.cli_store import main

    root = _v1_project(tmp_path / "run")
    before = _tree(root)
    assert main(["reorganize", str(root)]) == 0
    out = capsys.readouterr().out
    assert "dry run: nothing was moved; moving is switched off in this version" in out
    assert main(["reorganize", str(root), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] and payload["conflicts"] == []
    assert _tree(root) == before
    with pytest.raises(SystemExit):
        main(["reorganize", str(root), "--dry-run", "--apply"])
    assert _tree(root) == before


@pytest.mark.usefixtures("project_moves_on")
def test_dry_run_lists_conflicts_and_apply_refuses_with_nothing_moved(tmp_path, capsys):
    from spacr.cli_store import main

    root = _v1_project(tmp_path / "run")
    clash = root / "images" / "crops.ome.zarr" / "zarr.json"
    clash.parent.mkdir(parents=True)
    clash.write_bytes(b"{}")
    before = _tree(root)
    plan = pl.reorganize(root)
    assert plan["conflicts"] == [os.path.join("images", "crops.ome.zarr", "zarr.json")]
    assert main(["reorganize", str(root)]) == 0
    assert "CONFLICT:" in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        pl.reorganize(root, dry_run=False)
    assert main(["reorganize", str(root), "--apply"]) == 1
    assert _tree(root) == before
    assert not (root / "logs").exists()


@pytest.mark.usefixtures("project_moves_on")
def test_apply_records_every_file_it_moved(tmp_path):
    root = _v1_project(tmp_path / "run")
    before = _tree(root)
    done = pl.reorganize(root, dry_run=False)
    after = _tree(root)
    assert pl.Layout.of(root).version == pl.V2
    record_path = done["record"]
    assert record_path and os.path.dirname(record_path) == str(root / "logs" / "reorganize")
    record = json.loads(open(record_path, encoding="utf-8").read())
    moved = {m["source"]: (m["target"], m["md5"]) for m in record["moved"]}
    assert len(moved) == done["moved"] > 0
    gone = set(before) - set(after)
    assert set(moved) == gone
    for source, (target, md5) in moved.items():
        assert before[source] == md5 == after[target]
    assert moved["fov.ome.zarr/A1/0/c/0/0"][0] == "images/fov.ome.zarr/A1/0/c/0/0"
    assert moved["masks/A1_0_cell.npy"][0] == "images/labels/masks/A1_0_cell.npy"
    assert moved["merged/P1_A1_0.npy"][0] == "images/merged/P1_A1_0.npy"
    assert moved["decode_cache.zarr/zarr.json"][0] == "cache/decode.zarr/zarr.json"
    assert moved["results/summary.csv"][0] == "reports/summary.csv"
    assert moved["ops_store_P1.json"][0] == "measurements/run/ops_store_P1.json"
    assert moved[".ops_store_P1.json.lock"][0] == "measurements/run/.ops_store_P1.json.lock"
    assert moved[".ops_genes_P1.csv.lock"][0] == "reports/ops/.ops_genes_P1.csv.lock"
    assert after["notes_by_hand.bin"] == before["notes_by_hand.bin"]
    assert after["settings/mask_settings.csv"] == before["settings/mask_settings.csv"]
    assert {e["source"] for e in record["entries"]} >= {"fov.ome.zarr", "masks", "merged"}


@pytest.mark.usefixtures("project_moves_on")
def test_a_second_apply_changes_nothing_and_records_nothing(tmp_path, capsys):
    from spacr.cli_store import main

    root = _v1_project(tmp_path / "run")
    pl.reorganize(root, dry_run=False)
    first = _tree(root)
    again = pl.reorganize(root, dry_run=False)
    assert again["moved"] == 0 and again["record"] is None and again["patched"] == []
    assert main(["reorganize", str(root), "--apply", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["moved"] == 0
    assert _tree(root) == first
    assert len(os.listdir(root / "logs" / "reorganize")) == 1
