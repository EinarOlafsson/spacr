"""spacr.project_layout.reorganize: records written through a link are rewritten
whichever spelling of the project is given, a path the rewrite cannot map is
reported, and a rewritten record differs from the original only in its path
strings (same json.dump arguments as the writer: indent=1, insertion order,
ASCII escapes, the original line end)."""
from __future__ import annotations

import difflib
import json
import os

import pytest

from spacr import project_layout as pl
from spacr.checkpoint import _atomic_json


def _put(path, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _project(real):
    """A small v1 OPS run with one well."""
    _put(real / "fov.ome.zarr" / "zarr.json", b"{}")
    _put(real / "sbs" / "fov.ome.zarr" / "zarr.json", b"{}")
    _put(real / "A1" / "phenotype_cells" / "site-1.parquet", b"cells")
    _put(real / "measurements" / "STORE_VERSION")
    return real


def _report(base):
    """An ops_report-like record naming paths under ``base``, keys out of order."""
    return {"well": "A1", "dst_root": str(base), "zeta": 1, "alpha": "\u00b5m",
            "images": str(base / "fov.ome.zarr"),
            "sbs": {"store": str(base / "sbs" / "fov.ome.zarr"), "n": [1, 2.5]},
            "cells": str(base / "A1" / "phenotype_cells" / "site-1.parquet")}


def _write_like_ops_engine(path, record):
    _atomic_json(path, record, indent=1, sort_keys=False, default=str,
                 normalize=False, ensure_ascii=True, newline=False)


def _changed_lines(before, after):
    return [line for line in difflib.ndiff(before.splitlines(), after.splitlines())
            if line[:1] in "+-"]


@pytest.mark.parametrize("call_with", ["real", "link"])
def test_records_written_through_a_link_are_rewritten_either_way(tmp_path, call_with):
    real = _project(tmp_path / "mnt3" / "CP257K")
    (tmp_path / "mnt2").mkdir()
    link = tmp_path / "mnt2" / "CP257K"
    os.symlink(real, link)
    _write_like_ops_engine(real / "A1" / "ops_report.json", _report(link))
    pl.reorganize(real if call_with == "real" else link, dry_run=False)
    report = json.loads((real / "measurements" / "wells" / "A1" / "ops_report.json")
                        .read_text(encoding="utf-8"))
    assert report["images"] == str(link / "images" / "fov.ome.zarr")
    assert report["sbs"]["store"] == str(link / "images" / "sbs.ome.zarr")
    assert report["cells"] == str(link / "measurements" / "wells" / "A1" /
                                  "phenotype_cells" / "site-1.parquet")
    assert report["dst_root"] == str(link)


def test_path_under_an_unknown_root_is_reported(tmp_path):
    real = _project(tmp_path / "CP257K")
    gone = tmp_path / "gone_mount" / "CP257K"
    _write_like_ops_engine(real / "A1" / "ops_report.json", _report(gone))
    with pytest.warns(RuntimeWarning, match="could not rewrite"):
        done = pl.reorganize(real, dry_run=False)
    assert any(path == str(gone / "fov.ome.zarr") for _rec, path in done["unmapped"])


def test_cli_prints_unmapped_paths(tmp_path, capsys):
    from spacr.cli_store import main

    real = _project(tmp_path / "CP257K")
    _write_like_ops_engine(real / "A1" / "ops_report.json",
                           _report(tmp_path / "elsewhere" / "CP257K"))
    with pytest.warns(RuntimeWarning):
        assert main(["reorganize", str(real), "--apply"]) == 0
    assert "WARNING: not rewritten" in capsys.readouterr().err


@pytest.mark.parametrize("writer", ["ops_engine", "crop_store"])
def test_rewritten_record_differs_only_in_path_strings(tmp_path, writer):
    real = _project(tmp_path / "run")
    record = _report(real)
    path = real / "A1" / "ops_report.json"
    if writer == "ops_engine":
        _write_like_ops_engine(path, record)
    else:  # crop_store spacr_commit.json: json.dumps(indent=1) + "\n"
        path.write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    pl.reorganize(real, dry_run=False)
    after = (real / "measurements" / "wells" / "A1" / "ops_report.json").read_text(
        encoding="utf-8")
    assert after != before
    assert after.endswith("\n") == before.endswith("\n")
    assert len(after.splitlines()) == len(before.splitlines())
    keys = {line[2:].split(":")[0].strip() for line in _changed_lines(before, after)}
    assert keys == {'"images"', '"store"', '"cells"'}
    restored = after
    for old, new in ((str(real / "fov.ome.zarr"), str(real / "images" / "fov.ome.zarr")),
                     (str(real / "sbs" / "fov.ome.zarr"), str(real / "images" / "sbs.ome.zarr")),
                     (str(real / "A1" / "phenotype_cells"),
                      str(real / "measurements" / "wells" / "A1" / "phenotype_cells"))):
        restored = restored.replace(json.dumps(new)[1:-1], json.dumps(old)[1:-1])
    assert restored == before


def test_json_style_falls_back_to_the_spacr_writer_style():
    style = pl._json_style('{"b":1,  "a":2}', {"b": 1, "a": 2})
    assert style["indent"] == 1 and style["sort_keys"] is False
    assert style["ensure_ascii"] is True and style["newline"] is False
    assert pl._json_style('{\n  "a": 2\n}\n', {"a": 2})["indent"] == 2
