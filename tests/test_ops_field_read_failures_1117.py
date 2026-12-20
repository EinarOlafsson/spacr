"""A field whose image cannot be read is left out, not the well (item 1117).

A production run lost a whole well to one phenotype TIFF ("TiffFrame ...
missing required tags", then tifffile's "incompatible keyframe"). Every
per-field reader now reads through ``ops_engine._guarded_field_read``: one
retry, then a failed record; the phase goes on, ``ops_report.json`` lists the
field under ``failed_fields`` with its path and reason, and
``ops_max_failed_field_share`` fails the well when too many were lost.
"""
from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("pyarrow")
tifffile = pytest.importorskip("tifffile")

from spacr import ops_engine                                         # noqa: E402
from tests.test_ops_phenotype_run_v2 import (                        # noqa: E402,F401
    PLATE, SETTINGS, _placed, _write_tiles, models)

SITES = (0, 1, 2, 3)
PHASES = ("ph_segment", "ph_measure")


def _prepared(root):
    """Tiles for four fields and their placement, under ``root``."""
    _write_tiles(root / "tiles", sites=SITES)
    (root / "run").mkdir(parents=True)
    _placed(str(root / "run" / "measurements.db"), sites=SITES)
    return root


def _run(root, **extra):
    settings = {**SETTINGS, "dst_root": str(root / "run"),
                "phenotype_source": str(root / "tiles"), **extra}
    return ops_engine.run_ops(settings, phases=PHASES)


def _tiles(root):
    return sorted(str(p) for p in (root / "tiles").rglob("*.tif*"))


def _truncate(path):
    """Cut a valid TIFF in half."""
    with open(path, "rb") as handle:
        data = handle.read()
    with open(path, "wb") as handle:
        handle.write(data[:len(data) // 2])


def test_a_truncated_tiff_leaves_one_field_out_and_is_listed(tmp_path, models):
    root = _prepared(tmp_path / "one")
    bad = _tiles(root)[0]
    _truncate(bad)
    out = _run(root, ops_max_failed_field_share=1.0)
    report = out["wells"]["A1"]
    assert report["ph_fields"]["ph_segment"]["segmented"] == 3
    failed = report["failed_fields"]
    assert failed and all(r["path"] == bad for r in failed)
    assert {r["phase"] for r in failed} == {"ph_segment"}
    assert failed[0]["reason"] and failed[0]["site"] in SITES
    counts = report["failed_field_counts"]
    assert counts["ph_segment"] == {"attempted": 4, "failed": 1, "declared": 0,
                                    "total": 4,
                                    "total_from": "the fields of the well in the tile index",
                                    "share": 0.25}
    assert counts["ph_measure"]["failed"] == 0
    with open(os.path.join(root, "run", "A1", "ops_report.json"), encoding="utf-8") as h:
        assert json.load(h)["failed_fields"][0]["path"] == bad


def test_a_share_above_the_limit_fails_the_well_with_the_count_and_paths(
        tmp_path, models):
    root = _prepared(tmp_path / "many")
    bad = _tiles(root)[0]
    _truncate(bad)
    with pytest.raises(ValueError) as caught:
        _run(root)  # default 0.01; 1 of 4 fields is 25 %
    message = str(caught.value)
    assert "1 of 4" in message and "ops_max_failed_field_share 0.01" in message
    assert bad in message
    # the report with the list was written before the well failed
    with open(os.path.join(root, "run", "A1", "ops_report.json"), encoding="utf-8") as h:
        assert json.load(h)["failed_fields"]


def test_a_limit_of_zero_allows_none_and_a_limit_above_the_share_passes(
        tmp_path, models):
    root = _prepared(tmp_path / "limits")
    _truncate(_tiles(root)[0])
    with pytest.raises(ValueError):
        _run(root, ops_max_failed_field_share=0)
    out = _run(_prepared_again(tmp_path), ops_max_failed_field_share=0.3)
    assert out["wells"]["A1"]["failed_field_counts"]["ph_segment"]["failed"] == 1


def _prepared_again(tmp_path):
    root = _prepared(tmp_path / "limits2")
    _truncate(_tiles(root)[0])
    return root


def test_a_reader_that_fails_once_and_then_succeeds_is_not_failed():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("incompatible keyframe")
        return "pixels"

    value, record = ops_engine._guarded_field_read(flaky, path="x.tif")
    assert (value, record) == ("pixels", None) and len(calls) == 2


def test_a_reader_that_always_fails_gives_a_record_after_one_retry():
    calls = []

    def broken():
        calls.append(1)
        raise RuntimeError("TiffFrame missing required tags")

    value, record = ops_engine._guarded_field_read(
        broken, path="x.tif", phase="decode", field=7)
    assert value is None and len(calls) == 2
    assert record == {"phase": "decode", "site": 7, "path": "x.tif",
                      "reason": "RuntimeError: TiffFrame missing required tags"}


def test_read_plane_survives_a_runtime_error_from_tifffile(tmp_path, monkeypatch):
    path = tmp_path / "a.tif"
    tifffile.imwrite(path, __import__("numpy").zeros((8, 8), "uint16"))

    def boom(_path):
        raise RuntimeError("incompatible keyframe")

    monkeypatch.setattr(ops_engine, "_load_tiff", boom)
    lost = []
    assert ops_engine._read_plane((str(path), None), lost) is None
    assert lost == [(str(path), "RuntimeError: incompatible keyframe")]


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
