"""Item 1228: a plate-level phase keeps the provenance of a finished well.

ph_flatfield runs with the whole plate's well list and writes every well's
``ops_report.json``. On Home (Funk plate A) the report of A2 lost its
``provenance.cellpose_models`` and ``ph_fields.provenance`` when B2's
flat-field phase finished: the plate phase had read A2's report before A2's
own run wrote its finished report, then wrote its stale copy over it. The
well report is now merged under its lock, and the weights records also go to
an append-only ``provenance_log.jsonl`` that no later phase rewrites.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from spacr.ops_store import write_table

PLATE = "P1"
SIZE = 48
WELLS = ("A1", "A2")
SETTINGS = {"ops_ph_channels": "DAPI,AF750", "ops_flatfield": "none", "n_workers": 1,
            "ops_flatfield_fields": 4, "ops_gpu": False}
ROLES = ("sbs_nuclei", "sbs_cells", "ph_nuclei", "ph_cells")


def _record(role):
    return {"setting": f"ops_{role}_model", "model": "cpsam", "weights": "cpsam_v2",
            "md5": "5d43876c953f7ad4a685acc05c959f16",
            "mask_settings": {"ops_cellpose_model": "cpsam_v2"},
            "settings_digest": f"digest-{role}"}


def _finished(well):
    """A well report as a finished segment and measure run leaves it."""
    models = {role: _record(role) for role in ROLES}
    return {"well": well, "phenotype": {"expected_scale": 0.25},
            "ph_fields": {"fields_attempted": {"ph_segment": 2},
                          "provenance": {"cellpose_models": {
                              k: models[k] for k in ("ph_nuclei", "ph_cells")},
                              "segment_flatfield_md5": None}},
            "provenance": {"cellpose_models": models, "segment_flatfield_md5": None,
                           "software": {"spacr": "test"}}}


def _prepare(root):
    import pandas as pd

    tiles = root / "pheno"
    tiles.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for well in WELLS:
        for site in (0, 1):
            for channel in ("DAPI", "AF750"):
                image = (200 + rng.integers(0, 50, (SIZE, SIZE))).astype(np.uint16)
                tifffile.imwrite(tiles / f"20X_DAPI-AF750_{well}_{channel}_Site-{site}.tif", image)
            rows.append({"plate": PLATE, "well": well, "site": site,
                         "centre_y": 1000.0 + 100 * site, "centre_x": 1000.0,
                         "sbs_site": 0, "is_anchor": int(site == 0)})
        (root / well).mkdir(exist_ok=True)
        (root / well / "ops_report.json").write_text(
            json.dumps({"phenotype": {"expected_scale": 0.25}, "well": well}))
    frame = ops_engine._ph_transform_columns(pd.DataFrame(rows), 0.25, 0.0, (SIZE, SIZE))
    write_table(str(root / "measurements.db"), "ops_phenotype", frame)
    return tiles


def _flatfield(root, tiles):
    ops_engine.run_ops({**SETTINGS, "dst_root": str(root), "plate": PLATE,
                        "phenotype_source": str(tiles)},
                       wells=list(WELLS), phases=["ph_flatfield"])


def _report(root, well):
    return json.loads((root / well / "ops_report.json").read_text())


def _assert_kept(report):
    assert set(report["provenance"]["cellpose_models"]) == set(ROLES)
    assert report["provenance"]["cellpose_models"]["ph_cells"]["md5"] \
        == "5d43876c953f7ad4a685acc05c959f16"
    assert set(report["ph_fields"]["provenance"]["cellpose_models"]) == {"ph_nuclei", "ph_cells"}
    assert "ph_flatfield" in report


def test_the_flatfield_phase_of_both_wells_keeps_a_finished_well_provenance(tmp_path):
    tiles = _prepare(tmp_path)
    (tmp_path / "A1" / "ops_report.json").write_text(json.dumps(_finished("A1")))
    _flatfield(tmp_path, tiles)
    _assert_kept(_report(tmp_path, "A1"))
    assert "ph_flatfield" in _report(tmp_path, "A2")


def test_a_well_that_finishes_while_the_plate_phase_runs_keeps_its_provenance(
        tmp_path, monkeypatch):
    """The Home case: the plate phase read A1 before A1's own run wrote its finished report."""
    tiles = _prepare(tmp_path)
    check = ops_engine._check_objects_weights

    def finish_meanwhile(settings, db, plate, destination, well, phases):
        if well == "A1":
            ops_engine._write_well_report(str(tmp_path / "A1" / "ops_report.json"),
                                          _finished("A1"), merge=True)
        return check(settings, db, plate, destination, well, phases)

    monkeypatch.setattr(ops_engine, "_check_objects_weights", finish_meanwhile)
    _flatfield(tmp_path, tiles)
    _assert_kept(_report(tmp_path, "A1"))


def test_the_writer_keeps_disk_provenance_a_stale_writer_did_not_produce(tmp_path):
    path = tmp_path / "A1" / "ops_report.json"
    path.parent.mkdir()
    stale = {"well": "A1", "phenotype": {"expected_scale": 0.25}}
    ops_engine._write_well_report(str(path), _finished("A1"), merge=True)
    produced = {**stale, "ph_flatfield": {"md5": {"DAPI": "x"}},
                "provenance": {"cellpose_models": {}, "software": {"spacr": "new"}}}
    ops_engine._write_well_report(str(path), produced, merge=True, base=stale)
    written = json.loads(path.read_text())
    _assert_kept(written)
    assert written["provenance"]["software"] == {"spacr": "new"}


def test_a_phase_that_makes_a_role_again_replaces_its_record(tmp_path):
    path = tmp_path / "A1" / "ops_report.json"
    path.parent.mkdir()
    ops_engine._write_well_report(str(path), _finished("A1"), merge=True)
    base = json.loads(path.read_text())
    again = json.loads(path.read_text())
    again["provenance"]["cellpose_models"]["ph_cells"] = {**_record("ph_cells"), "md5": "new"}
    ops_engine._write_well_report(str(path), again, merge=True, base=base)
    models = json.loads(path.read_text())["provenance"]["cellpose_models"]
    assert models["ph_cells"]["md5"] == "new"
    assert models["ph_nuclei"]["md5"] == "5d43876c953f7ad4a685acc05c959f16"
    logged = ops_engine.recorded_well_provenance(str(tmp_path), "A1")
    assert logged["cellpose_models"]["ph_cells"]["md5"] == "new"


def test_the_append_only_log_is_written_and_read_when_the_report_lacks_provenance(tmp_path):
    path = tmp_path / "A1" / "ops_report.json"
    path.parent.mkdir()
    ops_engine._write_well_report(str(path), _finished("A1"), merge=True)
    log = tmp_path / "A1" / ops_engine.PROVENANCE_LOG
    lines = [json.loads(text) for text in log.read_text().splitlines()]
    assert len(lines) == 1
    assert set(lines[0]["cellpose_models"]) == set(ROLES)
    assert lines[0]["cellpose_models"]["ph_cells"]["settings_digest"] == "digest-ph_cells"
    ops_engine._write_well_report(str(path), _finished("A1"), merge=True)
    assert len(log.read_text().splitlines()) == 1
    path.write_text(json.dumps({"well": "A1", "provenance": {"cellpose_models": {}}}))
    for role in ROLES:
        record, source = ops_engine._recorded_mask_provenance(
            str(tmp_path / "measurements.db"), PLATE, str(tmp_path), "A1", role)
        assert record["md5"] == "5d43876c953f7ad4a685acc05c959f16"
        assert record["settings_digest"] == f"digest-{role}"
        assert source == str(log)
    assert ops_engine.recorded_well_provenance(str(tmp_path), "A1")["segment_flatfield_md5"] is None


def test_a_well_without_a_log_still_reads_its_report(tmp_path):
    path = tmp_path / "A1" / "ops_report.json"
    path.parent.mkdir()
    path.write_text(json.dumps(_finished("A1")))
    record, source = ops_engine._recorded_mask_provenance(
        str(tmp_path / "measurements.db"), PLATE, str(tmp_path), "A1", "ph_nuclei")
    assert record["settings_digest"] == "digest-ph_nuclei"
    assert source == str(path)


def test_a_role_a_writer_drops_from_what_it_read_leaves_the_log_too(tmp_path):
    path = tmp_path / "A1" / "ops_report.json"
    path.parent.mkdir()
    ops_engine._write_well_report(str(path), _finished("A1"), merge=False)
    base = json.loads(path.read_text())
    fresh = json.loads(path.read_text())
    del fresh["provenance"]["cellpose_models"]["sbs_cells"]
    ops_engine._write_well_report(str(path), fresh, merge=False, base=base)
    assert "sbs_cells" not in json.loads(path.read_text())["provenance"]["cellpose_models"]
    logged = ops_engine.recorded_well_provenance(str(tmp_path), "A1")["cellpose_models"]
    assert set(logged) == set(ROLES) - {"sbs_cells"}


SPACR_TEST_LAYOUT = "v1"
