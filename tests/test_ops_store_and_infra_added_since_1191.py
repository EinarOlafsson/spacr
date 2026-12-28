"""Paths of ops_store and ops_run_infra added since item 1191, each checked by its values."""
from __future__ import annotations

import json
import logging
import os
import sqlite3

import numpy as np
import pandas as pd
import pytest

from spacr import ops_engine, ops_store
from spacr import ops_run_infra as infra
from spacr.ops_store import StoreError
from spacr.settings import SETTINGS_VERSION_KEY

PLATE = "P1"


def _db(tmp_path):
    return str(tmp_path / "measurements.db")


def _objects(plate, well, ids):
    return pd.DataFrame({"plate": plate, "well": well, "object_id": ids, "x": [float(i) for i in ids]})


def _old_database(tmp_path, tables):
    """A run from before the store: its tables are in the SQLite file."""
    path = _db(tmp_path)
    with sqlite3.connect(path) as conn:
        for name, frame in tables.items():
            frame.to_sql(name, conn, index=False)
    conn.close()
    return path


def test_whole_numbers_refuses_missing_and_fractional_values():
    assert ops_store._whole_numbers(pd.Series([1, None], dtype="Int64")) is None
    assert ops_store._whole_numbers(pd.Series([1.0, 2.5])) is None
    assert ops_store._whole_numbers(pd.Series([1.0, np.nan])) is None
    assert ops_store._whole_numbers(pd.Series([1.0, 3.0])).tolist() == [1, 3]
    assert ops_store._whole_numbers(pd.Series([4, 5], dtype="Int64")).dtype == np.int64


def test_object_keys_are_left_off_with_a_warning_for_a_fractional_label(caplog):
    frame = pd.DataFrame({"site": [0, 1], "label": [1.0, 2.5]})
    with caplog.at_level(logging.WARNING, logger="spacr.ops_store"):
        out = ops_store._object_keys(frame, "ops_merge", "A1")
    assert "object_key" not in out.columns
    assert "ops_merge, well A1: object_key is not written" in caplog.text
    whole = ops_store._object_keys(frame.assign(label=[1, 2]), "ops_merge", "A1")
    assert whole["object_key"].is_unique and len(whole) == 2


def test_object_keys_pass_a_frame_whose_well_is_no_well():
    frame = pd.DataFrame({"site": [0], "label": [1]})
    assert ops_store._object_keys(frame, "ops_merge", "not a well") is frame


def test_an_unknown_if_exists_is_refused_before_anything_is_written(tmp_path):
    with pytest.raises(StoreError, match="if_exists must be 'replace' or 'append'; got 'merge'"):
        ops_store.write_table(_db(tmp_path), "ops_objects", _objects(PLATE, "A1", [1]),
                              if_exists="merge")
    assert not os.path.exists(str(tmp_path / "measurements"))


def test_an_empty_well_frame_keeps_the_stored_schema_and_empties_the_well(tmp_path):
    db = _db(tmp_path)
    ops_store.write_table(db, "ops_objects", pd.concat([_objects(PLATE, "A1", [1, 2]),
                                                       _objects(PLATE, "A2", [1])]))
    assert ops_store._write_well(db, "ops_objects", pd.DataFrame(), PLATE, "A1") == 1
    assert ops_store._stored_wells(db, "ops_objects", PLATE) == ["A2"]
    left = ops_store.read_table(db, "ops_objects")
    assert left["well"].tolist() == ["A2"] and left["x"].tolist() == [1.0]
    ops_store.write_table(db, "ops_objects", _objects(PLATE, "A1", [7]), if_exists="append")
    assert sorted(ops_store.read_table(db, "ops_objects")["object_id"]) == [1, 7]


def test_an_empty_well_frame_without_a_stored_table_writes_nothing(tmp_path):
    db = _db(tmp_path)
    assert ops_store._write_well(db, "ops_objects", pd.DataFrame(), PLATE, "A1") == 0
    assert ops_store.row_count(db, "ops_objects") is None
    ops_store.write_table(db, "ops_reads", pd.DataFrame({"plate": PLATE, "well": "A1",
                                                         "object_id": [1], "q": [2]}))
    assert ops_store._empty_schema(ops_store._store_project(db), "objects") is None
    assert ops_store._empty_schema(str(tmp_path / "nowhere"), "objects") is None
    assert ops_store._write_well(db, "ops_objects", pd.DataFrame(), PLATE, "A1") == 0


def test_appending_to_a_well_that_holds_no_rows_adds_them(tmp_path):
    db = _db(tmp_path)
    ops_store.write_table(db, "ops_objects", _objects(PLATE, "A1", [1]))
    ops_store._write_well(db, "ops_objects", pd.DataFrame(), PLATE, "A1")
    assert ops_store.row_count(db, "ops_objects") == 0
    assert ops_store.write_table(db, "ops_objects", _objects(PLATE, "A1", [1]),
                                 if_exists="append") == 1
    with pytest.raises(StoreError, match="already holds 1 of the 1 object"):
        ops_store.write_table(db, "ops_objects", _objects(PLATE, "A1", [1]), if_exists="append")


def test_a_part_without_a_well_is_read_back_without_the_partition_columns(tmp_path):
    db = _db(tmp_path)
    mixed = pd.DataFrame({"plate": [PLATE, PLATE], "well": ["_all_", "A1"], "y": [1, 2]})
    ops_store.write_table(db, "ops_phenotype", mixed)
    only = ops_store._read_rows(db, "ops_phenotype", PLATE, ["_all_"])
    assert only.columns.tolist() == ["plate", "y"] and only["y"].tolist() == [1]
    assert ops_store._stored_wells(db, "ops_phenotype", PLATE) == ["A1", "_all_"]


def test_tables_outside_the_contract_have_no_wells_and_no_rows(tmp_path):
    db = _db(tmp_path)
    assert ops_store._stored_wells(db, "ops_nonsense", PLATE) == []
    assert ops_store.row_count(db, "ops_nonsense") is None


def test_an_older_run_is_read_by_plate_and_counted_from_its_sqlite_file(tmp_path):
    db = _old_database(tmp_path, {
        "ops_objects": _objects(PLATE, "A1", [1, 2]),
        "ops_reads": pd.DataFrame({"plate": [PLATE, "P2"], "object_id": [1, 2]}),
        "ops_merge": pd.DataFrame({"object_id": [1, 2, 3]}),
        "ops_geometry": pd.DataFrame({"plate": [PLATE], "well": ["A1"], "site": [0]}),
    })
    assert ops_store.row_count(db, "ops_objects") == 2
    assert ops_store.row_count(db, "ops_cell_cycle") is None
    assert ops_store._stored_wells(db, "ops_objects", PLATE) == ["A1"]
    assert ops_store._stored_wells(db, "ops_merge", PLATE) == []
    by_plate = ops_store._read_rows(db, "ops_reads", "P2")
    assert by_plate["object_id"].tolist() == [2]
    whole = ops_store._read_rows(db, "ops_merge", "P2")
    assert whole["object_id"].tolist() == [1, 2, 3]
    assert ops_store._read_rows(db, "ops_barcodes") is None
    with pytest.raises(StoreError, match="ops_barcodes is not in"):
        ops_store.read_table(db, "ops_barcodes")


def test_the_first_write_of_an_older_table_without_a_key_copies_its_rows(tmp_path):
    db = _old_database(tmp_path, {"ops_geometry": pd.DataFrame(
        {"plate": [PLATE, PLATE], "well": ["A1", "A2"], "site": [0, 1], "cycle": [1, 1]})})
    ops_store.write_table(db, "ops_geometry", pd.DataFrame(
        {"plate": [PLATE], "well": ["A3"], "site": [2], "cycle": [1]}), if_exists="append")
    out = ops_store.read_table(db, "ops_geometry")
    assert sorted(out["well"]) == ["A1", "A2", "A3"]
    assert ops_store._stored_wells(db, "ops_geometry", PLATE) == ["A1", "A2", "A3"]


# ---------------------------------------------------------------- ops_run_infra

def _journal(home, name, settings, manifest=None):
    folder = home / "runs" / name
    folder.mkdir(parents=True)
    if settings is not None:
        text = settings if isinstance(settings, str) else json.dumps(settings)
        (folder / "settings.json").write_text(text, encoding="utf-8")
    if manifest is not None:
        text = manifest if isinstance(manifest, str) else json.dumps(manifest)
        (folder / "manifest.json").write_text(text, encoding="utf-8")
    return folder


@pytest.fixture
def home(tmp_path, monkeypatch):
    from spacr import run_journal

    path = tmp_path / "home"
    (path / "runs").mkdir(parents=True)
    monkeypatch.setattr(run_journal, "runs_root", lambda: path / "runs")
    return path


def test_the_journal_entry_is_the_newest_ops_run_that_wrote_to_the_folder(tmp_path, home):
    dest = str(tmp_path / "run")
    _journal(home, "20260101__ops", {"dst_root": dest, "plate": "old"})
    _journal(home, "20260102__ops", "{not json")
    _journal(home, "20260103__ops", [1, 2])
    _journal(home, "20260104__ops", {"dst_root": str(tmp_path / "other")})
    _journal(home, "20260105__ops", {"plate": "no destination"})
    _journal(home, "20260106__phenotype", {"dst_root": dest, "plate": "not ops"})
    _journal(home, "20260107__ops", None)
    newest = _journal(home, "20260103a__ops", {"dst_root": dest, "plate": "new"},
                      manifest="{broken")
    found = infra._journal_entry(dest)
    assert found == {"settings": {"dst_root": dest, "plate": "new"}, "code_stamp": None,
                     "folder": str(newest)}


def test_the_journal_entry_carries_the_code_the_manifest_recorded(tmp_path, home):
    dest = str(tmp_path / "run")
    manifest = {"env": {"spacr": "1.2.3", "spacr_git": "abc123",
                        "spacr_code": {"unknown_files": 0}}}
    folder = _journal(home, "20260101__ops", {"dst_root": dest}, manifest=manifest)
    found = infra._journal_entry(dest)
    assert found["code_stamp"] == {"spacr": "1.2.3", "git": "abc123"}
    assert found["code_state"] == {"unknown_files": 0}
    assert found["folder"] == str(folder)
    (folder / "manifest.json").write_text("[1]", encoding="utf-8")
    assert infra._journal_entry(dest)["code_stamp"] is None


def test_a_reconstructed_record_takes_the_code_state_of_the_journal(tmp_path, home):
    dest = str(tmp_path / "run")
    manifest = {"env": {"spacr": "1.2.3", "spacr_git": "abc123", "spacr_code": {"files": 2}}}
    _journal(home, "20260101__ops", {"dst_root": dest, "ops_library": "lib.csv",
                                    SETTINGS_VERSION_KEY: 99999}, manifest=manifest)
    entry, provenance = infra.reconstruct_run_entry(dest, "A1")
    assert entry["code_state"] == {"files": 2}
    assert entry["library"] == "lib.csv"
    assert entry["settings"][SETTINGS_VERSION_KEY] == 99999
    assert provenance["library"].startswith("ops_library of run journal ")


def test_a_reconstructed_record_reads_the_version_from_the_well_report(tmp_path, home):
    from spacr.project_layout import well_dir

    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"plate": "P1"}), encoding="utf-8")
    dest = str(tmp_path / "run")
    entry, provenance = infra.reconstruct_run_entry(dest, "A1", settings_path=str(settings))
    assert entry["code_stamp"] is None and provenance["code_stamp"] == "none recorded"
    assert provenance["library"] == "none"
    folder = well_dir(dest, "A1")
    os.makedirs(folder)
    report = os.path.join(folder, "ops_report.json")
    with open(report, "w", encoding="utf-8") as handle:
        json.dump({"provenance": {"software": {}}}, handle)
    assert infra.reconstruct_run_entry(dest, "A1", settings_path=str(settings))[0][
        "code_stamp"] is None
    with open(report, "w", encoding="utf-8") as handle:
        json.dump({"provenance": {"software": {"spacr": "7.8"}}}, handle)
    entry, provenance = infra.reconstruct_run_entry(dest, "A1", settings_path=str(settings))
    assert entry["code_stamp"] == {"spacr": "7.8"}
    assert provenance["code_stamp"] == "A1/ops_report.json provenance.software.spacr"


def test_a_settings_file_with_a_version_is_not_folded_again(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({SETTINGS_VERSION_KEY: 99999, "ops_scoring_workers": 3}),
                    encoding="utf-8")
    entry, _ = infra.reconstruct_run_entry(str(tmp_path), "A1", settings_path=str(path))
    assert entry["settings"] == {SETTINGS_VERSION_KEY: 99999, "ops_scoring_workers": 3}


def _run_record(dest, refills):
    with open(os.path.join(dest, ops_engine.RUN_RECORD), "w", encoding="utf-8") as handle:
        json.dump({"runs": [], "refills": refills}, handle)


def _report(dest, well, refills):
    folder = os.path.dirname(infra._paths(dest, well)["report"])
    os.makedirs(folder, exist_ok=True)
    with open(infra._paths(dest, well)["report"], "w", encoding="utf-8") as handle:
        json.dump({"refills": refills}, handle)


def test_the_mitotic_block_goes_into_the_last_refill_of_the_well(tmp_path):
    dest = str(tmp_path)
    _run_record(dest, [{"well": "A1", "n": 1}, {"well": "B1", "n": 2}, {"well": "A1", "n": 3}])
    _report(dest, "A1", [{"well": "A1", "n": 1}, {"well": "A1", "n": 3}])
    note = {"writeback": {"scale": "read", "added": 4}, "carried_rows": 9,
            "rewritten_fields": [1, 2], "scale_digest": "abc", "ignored": True}
    infra.record_refill_mitotic(dest, "A1", note)
    block = {"scale": "read", "added": 4, "carried_rows": 9, "rewritten_fields": [1, 2],
             "scale_digest": "abc"}
    record = json.load(open(os.path.join(dest, ops_engine.RUN_RECORD), encoding="utf-8"))
    assert [r.get("mitotic") for r in record["refills"]] == [None, None, block]
    report = json.load(open(infra._paths(dest, "A1")["report"], encoding="utf-8"))
    assert [r.get("mitotic") for r in report["refills"]] == [None, block]


def test_a_well_without_a_refill_is_left_alone_by_the_mitotic_block(tmp_path):
    dest = str(tmp_path)
    _run_record(dest, [{"well": "B1"}])
    before = open(os.path.join(dest, ops_engine.RUN_RECORD), encoding="utf-8").read()
    infra.record_refill_mitotic(dest, "A1", {"writeback": {"scale": "fresh"}})
    assert open(os.path.join(dest, ops_engine.RUN_RECORD), encoding="utf-8").read() == before
    assert not os.path.exists(infra._paths(dest, "A1")["report"])


def test_the_mitotic_block_keeps_a_report_that_lists_no_refill_of_the_well(tmp_path):
    dest = str(tmp_path)
    _run_record(dest, [{"well": "A1"}])
    _report(dest, "A1", [{"well": "B1"}])
    before = open(infra._paths(dest, "A1")["report"], encoding="utf-8").read()
    infra.record_refill_mitotic(dest, "A1", {"writeback": {"scale": "fresh"}})
    record = json.load(open(os.path.join(dest, ops_engine.RUN_RECORD), encoding="utf-8"))
    assert record["refills"][0]["mitotic"] == {"scale": "fresh"}
    assert open(infra._paths(dest, "A1")["report"], encoding="utf-8").read() == before


def test_a_well_with_a_frozen_mitotic_scale_says_so(tmp_path):
    dest = str(tmp_path)
    path = ops_engine._ph_mitotic_scale_path(dest, "A1")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame({"group": ["g"], "term": ["dna"], "feature": ["f"], "centre": [1.0],
                  "spread": [2.0], "threshold": [3.0]}).to_parquet(path)
    assert infra._refill_mitotic_scale(dest, "P1", "A1") == "frozen"
    assert infra._refill_mitotic_scale(dest, "P1", "B1") == "none"


def test_same_rows_names_the_first_difference():
    stored = pd.DataFrame({"object_id": [1, 2], "gene": ["a", "b"], "q": [1.0, np.nan],
                           "two_genes": [0, 0]})
    made = stored.copy()
    assert infra._same_rows(stored, made, "object_id") is None
    assert infra._same_rows(stored, made.drop(columns=["q"]), "object_id") == "columns q"
    assert infra._same_rows(stored, made.iloc[:1], "object_id") == "2 stored rows, 1 voted rows"
    assert infra._same_rows(stored, made.assign(gene=["a", "z"]), "object_id") == (
        "column gene in 1 of 2 rows")
    assert infra._same_rows(stored, made.assign(q=[1.0, 5.0]), "object_id") == (
        "column q in 1 of 2 rows")


def test_a_project_without_a_catalog_has_no_stored_genotypes(tmp_path):
    assert infra._stored_genotypes(str(tmp_path / "measurements"), "P1", "A1") == {}


def test_a_revote_of_a_run_without_a_store_is_refused(tmp_path):
    with pytest.raises(infra.GenotypeRevoteError, match="holds no spaCR store"):
        infra.revote_genotypes(str(tmp_path), plate="P1", wells=["A1"], rule="top_share")
    with pytest.raises(infra.GenotypeRevoteError, match="needs the plate and the wells"):
        infra.revote_genotypes(str(tmp_path), plate="", wells=["A1"], rule="top_share")


def test_a_backup_keeps_the_files_a_revote_rewrites_and_notes_the_absent_ones(tmp_path):
    dest = str(tmp_path / "run")
    db = os.path.join(dest, "measurements.db")
    report = infra._paths(dest, "A1")["report"]
    os.makedirs(os.path.dirname(report))
    with open(report, "w", encoding="utf-8") as handle:
        handle.write("{}")
    plan = {"barcodes": pd.DataFrame({"object_id": [1, 2]}),
            "stored": {"cell": pd.DataFrame({"object_id": [1], "gene": ["g"]})}}
    folder, saved = infra._revote_backup(dest, db, PLATE, "A1", plan, "20260101T000000Z")
    assert saved[report] == os.path.join(folder, "ops_report.json")
    assert open(saved[report], encoding="utf-8").read() == "{}"
    assert sum(v is None for v in saved.values()) == len(saved) - 1
    assert pd.read_parquet(os.path.join(folder, "ops_barcodes.parquet"))["object_id"].tolist() == [1, 2]
    assert pd.read_parquet(os.path.join(folder, "cell_genotype.parquet"))["gene"].tolist() == ["g"]


def test_a_failed_refill_is_put_back(tmp_path):
    kept = tmp_path / "kept.txt"
    kept.write_text("now", encoding="utf-8")
    old = tmp_path / "old.txt"
    old.write_text("before", encoding="utf-8")
    made_file = tmp_path / "made.txt"
    made_file.write_text("x", encoding="utf-8")
    made_dir = tmp_path / "made_dir"
    (made_dir / "inner").mkdir(parents=True)
    saved = {str(kept): str(old), str(made_file): None, str(tmp_path / "never.txt"): None}
    infra._restore(saved, str(tmp_path / "measurements.db"), PLATE, "A1", {},
                   [str(made_dir), str(tmp_path / "gone"), str(kept)])
    assert not made_file.exists() and not made_dir.exists() and not kept.exists()
    assert old.read_text(encoding="utf-8") == "before"


def test_folder_size_counts_only_the_files(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"12345")
    (tmp_path / "d").mkdir()
    assert infra._folder_size([str(tmp_path / "a.bin"), str(tmp_path / "d"),
                               str(tmp_path / "none")]) == (5, 1)


def test_row_changes_of_tables_that_share_no_key_count_adds_and_removals():
    before = pd.DataFrame({"object_id": [1], "x": [1.0]})
    after = pd.DataFrame({"object_id": [2], "x": [1.0]})
    assert infra._row_changes(before, after, "ops_objects") == {
        "added": 1, "replaced": 0, "removed": 1}
    assert infra._row_changes(before, None, "ops_objects") == {
        "added": 0, "replaced": 0, "removed": 0}


def test_a_stress_run_on_an_empty_store_folder_has_no_store_to_query(tmp_path):
    os.makedirs(tmp_path / "measurements")
    rows = infra.stress_rows(str(tmp_path), PLATE, [], {})
    assert isinstance(rows, list)
    assert all(row.get("measure_rows") in (None, "") for row in rows)


COUNTS = {"rows_before": 10, "rows_after": 12, "gained": 3, "lost": 1, "renamed": 2}


def test_the_revote_report_names_each_well_and_what_a_write_leaves_out():
    well = {**COUNTS, "recorded_rule": "top_share", "two_genes": 2, "dropped_columns": ["extra", "more"],
            "tables": [{"table": "cell", "rows_before": 5, "rows_after": 6, "changed": {"gene": 4}}],
            "backup": "/run/genotype_backup"}
    lines = infra.revote_lines({"rule": "more_reads", "applied": True, "wells": {"A1": well}})
    assert lines[0] == (
        "A1: rule 'top_share' reproduces the stored genotypes; rule 'more_reads': 10 called "
        "nuclei before, 12 after (3 gained, 1 lost, 2 renamed); 2 called nuclei with reads of "
        "two or more genes")
    assert lines[1:4] == [
        "  ops_barcodes columns that the vote does not make and a write leaves out: extra, more",
        "  cell: 5 rows before, 6 after; gene changed in 4",
        "  backup: /run/genotype_backup"]
    assert lines[4].startswith("genotypes replaced;") and len(lines) == 5
    dry = infra.revote_lines({"rule": "more_reads", "applied": False, "wells": {
        "A1": {**well, "dropped_columns": [], "tables": [], "backup": None}}})
    assert len(dry) == 2 and dry[1] == "dry run: nothing was written (--apply writes)"


def test_the_error_lines_say_when_the_run_had_no_decoys():
    errors = {"new": {"why_none": "no decoys"},
              "added_by": [{"rule": "more_reads", "calls": 7, "lost": 1}]}
    assert infra._error_lines(errors) == [
        "  the run was decoded without decoys, so the false-call rate of its calls cannot be "
        "estimated", "  added by more_reads: 7 calls, 1 lost"]


def test_the_error_lines_give_a_rate_or_the_reason_for_none():
    rate = {"why_none": None, "per_100": 0.5, "ci95": [0.25, 0.75]}
    few = {"why_none": "too few decoys", "decoys": 3}
    errors = {"new": {"why_none": None}, "decoys": {"before": 12, "after": 29, "gained": 18,
                                                      "lost": 1},
              "stored": {"why_none": "no calls"}, "added": few,
              "added_by": [{"rule": "r1", "calls": 5, "lost": 0, "decoys": 3, **rate},
                           {"rule": "r2", "calls": 0, "lost": 0, "decoys": 0, "why_none": "no calls"}],
              "thresholds": {"read_threshold": [1, 2]}}
    errors["new"].update(rate)
    lines = infra._error_lines(errors)
    assert lines[0] == "  decoy calls: 12 before, 29 after (18 gained, 1 lost)"
    assert lines[1] == "  stored calls: no calls"
    assert lines[2] == "  new calls: 0.500 false calls per 100 (95 % interval 0.250 to 0.750)"
    assert lines[3].startswith("  added calls alone: too few decoy calls for a rate (3; ")
    assert lines[4].endswith("0.500 false calls per 100 (95 % interval 0.250 to 0.750)")
    assert lines[4].startswith("  added by r1: 5 calls, 0 lost, 3 decoy calls added; ")
    assert lines[5].endswith("; no calls")
    assert lines[6] == ("  the new decode chose other thresholds (read_threshold 1 -> 2); each "
                        "rule alone was called with the stored ones")
    del errors["added_by"][0]
    errors["thresholds"] = {}
    assert len(infra._error_lines(errors)) == 5


def _times():
    return {"file_listing": 1.0, "tile_check": None, "total": 9.5,
            "fields": {"reading": 1.0, "registration": 2.0, "spots": 3.0, "calls": 4.0,
                       "check": 5.0, "by_rule": 6.0}}


def test_the_time_lines_skip_the_parts_that_were_not_timed():
    lines = infra._time_lines(_times())
    assert lines[0] == "  seconds: file listing 1.0, total 9.5"
    assert lines[1] == ("  of the fields, summed over them: reading 1.0, registration 2.0, "
                        "spots 3.0, calls 4.0, check of the stored calls 5.0, each rule alone 6.0")
    assert len(lines) == 3


def _tile_well(**more):
    sample = {"fields": list(range(14)), "recorded": COUNTS, "new": COUNTS,
              "check": {"differ": [], "cached": 3},
              "errors": {"new": {"why_none": "no decoys"}, "added_by": []},
              "times": _times(), "work": {"folder": "/work", "bytes": 2.5e6, "resumed": 4}}
    well = {"fields": 14, "called_nuclei": 100, "changed_settings": {"ops_read_threshold": [1, 2]},
            "store_rows": {"cell": 50},
            "tiles": {"used": "/new", "recorded": "/old", "cycles_not_used": [9, 10],
                      "same": {"cycles": [1, 2], "fields": 14, "files": 56, "names": False}},
            "backends": {"stored": "gpu", "now": "cpu", "precision": "float32", "recorded": False},
            "sample": sample}
    well.update(more)
    return well


def test_a_dry_run_from_the_tiles_says_what_would_change_and_what_was_compared():
    result = {"from_tiles": True, "applied": False, "wells": {"A1": _tile_well()},
              "plate_tables": {"waiting_for": ["B1", "C1"]}}
    lines = infra.revote_lines(result)
    text = "\n".join(lines)
    assert lines[0] == ("A1: 14 fields would be decoded again and 100 called nuclei replaced; "
                        "ops_read_threshold 1 -> 2; rows: cell 50")
    assert "  tiles: /new instead of the recorded /old" in lines
    assert "  same as the stored decode: 2 cycles, 14 fields and their channels, 56 files; " \
        "the run keeps no file names to compare" in lines
    assert "  cycles 9, 10 are in the folder and not in the stored decode; they are not used" in lines
    assert ("  registration: the stored decode ran on the gpu in float32, this one runs on the "
            "cpu; the run stored only what was asked for, which is taken as used") in lines
    assert "fields 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 and 2 more" in text
    assert "COMPARED ACROSS BACKENDS, gpu stored and cpu now" in text
    assert "  every stored value of these fields is equal, and the stored reads of 3 of them" in lines
    assert "  temporary files: 2.5 MB in /work, removed; 4 fields were there from an earlier call" in lines
    assert "the plate tables are made with the last well; still to do: B1, C1" in lines
    assert lines[-1] == "dry run: nothing was written (--apply writes)"


def test_a_dry_run_from_the_tiles_lists_the_fields_that_differ():
    well = _tile_well(store_rows={}, tiles={"used": "/t", "recorded": "/t", "cycles_not_used": [],
                                            "same": None},
                      backends={"stored": "cpu", "now": "cpu", "precision": "float32",
                                "recorded": True})
    well["sample"]["fields"] = [3]
    well["sample"]["check"] = {"differ": [{"field": 3, "what": "column x"}], "cached": 0}
    lines = infra.revote_lines({"from_tiles": True, "applied": False, "wells": {"A1": well}})
    assert lines[0].endswith("rows: 0")
    assert "  field 3 differs: column x" in lines
    assert not any("every stored value" in line or "tiles:" in line for line in lines)
    assert "  fields 3, recorded settings against the stored calls: 10 called nuclei before, " \
        "12 after (3 gained, 1 lost, 2 renamed)" in lines
    assert not any("COMPARED ACROSS" in line for line in lines)


def test_a_write_from_the_tiles_names_the_backup_and_the_plate_tables():
    wells = {"A1": {"already": True},
             "B1": {**COUNTS, "backup": "/b", "check": {"fields": 14, "cached": 12, "now": "cpu",
                                                         "precision": "float32"},
                    "times": _times()},
             "C1": {**COUNTS, "backup": "/c"}}
    tables = {"made": ["cell", "nucleus"], "backup": "/plate_backup", "outdated": ["guides"],
              "mitotic": {"A1": None, "B1": {"changed": 3, "cells": 40, "mitotic_before": 5,
                                              "mitotic_after": 6}}}
    lines = infra.revote_lines({"from_tiles": True, "applied": True, "wells": wells,
                                "plate_tables": tables})
    assert lines[0] == "A1: decoded with these settings already"
    assert lines[1] == ("B1: 10 called nuclei before, 12 after (3 gained, 1 lost, 2 renamed); "
                        "backup: /b")
    assert lines[2] == ("  the recorded settings gave the stored calls in all 14 fields (12 with "
                        "stored reads), registered on the cpu in float32")
    assert lines[3].startswith("  seconds: ")
    assert any(line.startswith("C1: 10 called nuclei before") for line in lines)
    assert lines[-3:] == [
        "plate tables made again: cell, nucleus; backup: /plate_backup",
        "  B1: 3 of 40 mitotic calls changed (5 mitotic cells before, 6 after)",
        "made from the earlier genotypes and not made again: guides"]


def test_a_refill_without_any_field_is_refused_with_the_way_to_name_one(tmp_path):
    with pytest.raises(ValueError, match="no field to refill for well A1: name --fields or "
                       "--sbs-fields, or use --from-missing"):
        infra.refill_fields(str(tmp_path), "a1")
