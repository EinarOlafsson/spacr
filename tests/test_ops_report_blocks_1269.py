"""Item 1269: a run keeps the report blocks and the image rows an earlier run of the well wrote."""
from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("tifffile")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("zarr")
pytest.importorskip("cellpose.models")

from spacr import ops_engine
import tests.test_ops_engine_phenotype_coverage as cover
from tests.test_cpg_full_1058 import SPACERS, _HalfMaxModel, _settings, _tree, library_table
from tests.test_ops_ph_store_1077 import SITES, _run, _settings as _store_settings, _tiles
from tests.test_ops_provenance_975 import weights  # noqa: F401

PHASES = ["objects", "ph_segment", "ph_measure", "prefix_decode", "ph_masks", "ph_ownership", "merge"]
TIMES = ("seconds", "total_seconds", "peak_rss_gb", "seconds_per_well", "field_seconds")


def _plain(value, root):
    """A report value without its times and with the run folder written as ROOT."""
    if isinstance(value, dict):
        return {key: _plain(held, root) for key, held in value.items() if key not in TIMES}
    if isinstance(value, list):
        return [_plain(held, root) for held in value]
    return value.replace(str(root), "ROOT") if isinstance(value, str) else value


def test_phases_run_one_at_a_time_leave_the_report_of_one_run(tmp_path, weights, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ops_engine, "_cellpose_model", lambda s, gpu, key=None: _HalfMaxModel())
    top = tmp_path / "top"
    _tree(top, (1, 2))
    library = tmp_path / "library.csv"
    library_table(SPACERS).to_csv(library, index=False)
    reports = {}
    for name, runs in (("once", [PHASES]), ("single", [[phase] for phase in PHASES[:3]] + [PHASES[3:5]] + [[phase] for phase in PHASES[5:]])):
        root = tmp_path / name
        for phases in runs:
            ops_engine.run_ops({**_settings(top, library), "dst_root": str(root)}, phases=phases)
        reports[name] = json.loads(
            open(os.path.join(ops_engine._well_dir(str(root), "W1"), "ops_report.json"), encoding="utf-8").read())
    blocks = {name: {key for key in ops_engine._REPORT_PHASE_BLOCKS if key in report}
              for name, report in reports.items()}
    assert blocks["once"] == blocks["single"] >= {
        "stitch", "phenotype", "objects", "ph_fields", "prefix_decode", "ph_masks",
        "ph_ownership", "merge"}
    for key in ("stitch", "objects", "prefix_decode", "ph_masks", "ph_ownership", "merge"):
        assert _plain(reports["once"][key], tmp_path / "once") == _plain(
            reports["single"][key], tmp_path / "single"), key
    assert (reports["once"]["provenance"]["cellpose_models"]
            == reports["single"]["provenance"]["cellpose_models"])
    for name, report in reports.items():
        records = report[ops_engine.BLOCK_RECORDS]
        assert set(records) == blocks[name]
        assert all(record["time"] and record["spacr"] for record in records.values())


def test_a_kept_block_keeps_its_record_and_a_new_one_replaces_it(tmp_path, monkeypatch):
    path = str(tmp_path / "A1" / "ops_report.json")

    def write(version, report, **how):
        monkeypatch.setattr(ops_engine, "code_stamp", lambda: {"spacr": version, "git": None})
        ops_engine._write_well_report(path, report, **how)
        return json.loads(open(path, encoding="utf-8").read())

    write("1", {"decode": {"fields": 2}, "ph_masks": {"fields": 2}, "seconds": 1}, merge=False)
    after = write("2", {"decode": {"fields": 3}}, merge=False)
    assert after["ph_masks"] == {"fields": 2} and "seconds" not in after
    assert {key: record["spacr"] for key, record in after["block_records"].items()} == {
        "decode": "2", "ph_masks": "1"}
    again = write("3", {**after, "merge": {"links": 4}}, merge=True, base=after)
    assert {key: record["spacr"] for key, record in again["block_records"].items()} == {
        "decode": "2", "ph_masks": "1", "merge": "3"}


def test_a_resumed_merged_export_keeps_the_image_rows(tmp_path, monkeypatch):
    index = _tiles(tmp_path)
    settings = dict(_store_settings("plate"), ops_ph_merged_export=True)
    root = tmp_path / "run"
    db = os.path.join(root, "measurements.db")
    _run(str(root), index, settings, monkeypatch, wells=("A1",))

    def merged():
        report = ops_engine._ph_merged(db, cover.PLATE, "A1", index["A1"], settings, str(root))
        return report, ops_engine._ph_read_image_rows(db, cover.PLATE, "A1")

    _, first = merged()
    assert sorted(first) == list(SITES)
    resumed, rows = merged()
    assert resumed["resumed"] == len(SITES) and rows == first
    ops_engine._ph_write_image_rows(db, cover.PLATE, "A1", {SITES[0]: first[SITES[0]]})
    assert merged()[1] == first
