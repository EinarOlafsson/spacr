"""A raw tile that is cut short leaves its field out, not the run (item 1214).

The image archive holds raw TIFFs that are truncated and cannot be fetched
again. The item 1140 preflight refused a whole run for one of them. Since
item 1214 the preflight lists them instead: a read of a listed file raises
``RawExcludedError`` without opening it, so the field is left out of that
phase through the item 1117 failed-field path, the well continues, and
``ops_max_failed_field_share`` fails the well only when too many fields are
left out. Each exclusion is recorded with its file, kind, reason and source
in ``ops_report.json`` and in the ``ops_field_exclusions`` store table.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

pytest.importorskip("pyarrow")
tifffile = pytest.importorskip("tifffile")
pd = pytest.importorskip("pandas")

from spacr import ops_engine, raw_integrity                          # noqa: E402
from spacr.project_layout import well_dir                             # noqa: E402
from spacr.ops_store import StoreError, read_table                   # noqa: E402
from tests.test_ops_phenotype_run_v2 import (                        # noqa: E402,F401
    SETTINGS, _placed, _write_tiles, models)

SITES = (0, 1, 2, 3, 4, 5)
PHASES = ("ph_segment", "ph_measure")


def _prepared(root, sites=SITES):
    """Phenotype tiles for six fields and their placement, under ``root``."""
    _write_tiles(root / "tiles", sites=sites)
    (root / "run").mkdir(parents=True)
    _placed(str(root / "run" / "measurements.db"), sites=sites)
    return root


def _run(root, **extra):
    settings = {**SETTINGS, "dst_root": str(root / "run"),
                "phenotype_source": str(root / "tiles"), **extra}
    return ops_engine.run_ops(settings, phases=PHASES)


def _well(root, *parts):
    """A path in the run's per-well folder of well A1, in the run's layout."""
    return os.path.join(well_dir(str(root / "run"), "A1"), *parts)


def _tile(root, site, channel="GFP"):
    return str(root / "tiles" / f"20X_DAPI-GFP-AF750_A1_{channel}_Site-{site}.tif")


def _truncate(path, keep=3):
    """Keep the first ``1/keep`` of a file, as an interrupted copy leaves it."""
    with open(path, "rb") as handle:
        data = handle.read()
    with open(path, "wb") as handle:
        handle.write(data[:len(data) // keep])


@pytest.fixture
def opened(monkeypatch):
    """Every path whose pixels the OPS reader returned during the test.

    ``_load_tiff`` hands each array it read to ``refuse_zero_tail`` before
    returning it; the preflight reads headers only and does not call it.
    """
    seen = []
    real = raw_integrity.refuse_zero_tail

    def spy(path, array, axes=""):
        seen.append(str(path))
        return real(path, array, axes)

    monkeypatch.setattr(raw_integrity, "refuse_zero_tail", spy)
    return seen


def _exclusions(root):
    frame = read_table(str(root / "run" / "measurements.db"), "ops_field_exclusions")
    return frame.to_dict("records")


def test_one_truncated_plane_leaves_out_one_field_and_the_well_is_done(
        tmp_path, models, opened):
    root = _prepared(tmp_path / "one")
    bad = _tile(root, 2)
    _truncate(bad)
    out = _run(root, ops_max_failed_field_share=0.2)
    report = out["wells"]["A1"]

    assert report["ph_fields"]["ph_segment"]["segmented"] == len(SITES) - 1
    assert bad not in opened
    failed = report["failed_fields"]
    assert [(r["phase"], r["site"], r["path"], r["source"], r["kind"])
            for r in failed] == [("ph_segment", 2, bad, "preflight", "size_outlier")]
    assert failed[0]["reason"].startswith("raw_excluded: ")
    assert report["failed_field_counts"]["ph_segment"] == {
        "attempted": 6, "failed": 1, "declared": 0,
        "total": 6, "total_from": "the fields of the well in the tile index",
        "share": round(1 / 6, 6)}
    assert report["field_coverage"]["ph_segment"] == {
        "total": 6, "analysed": 5, "declared": 0, "undeclared": 1,
        "share": round(5 / 6, 6)}
    [preflight] = report["raw_exclusions"]
    assert (preflight["acquisition"], preflight["site"], preflight["path"],
            preflight["kind"], preflight["source"]) == (
        "phenotype", 2, bad, "size_outlier", "preflight")
    assert "phenotype_source: " in preflight["reason"]
    with open(_well(root, "ops_report.json"), encoding="utf-8") as h:
        written = json.load(h)
    assert written["raw_exclusions"][0]["path"] == bad
    assert written["failed_fields"][0]["source"] == "preflight"
    rows = _exclusions(root)
    assert [(r["plate"], r["well"], r["phase"], r["site"], r["path"], r["kind"],
             r["source"]) for r in rows] == [
        (SETTINGS["plate"], "A1", "ph_segment", 2, bad, "size_outlier", "preflight")]
    assert "bytes where the median" in rows[0]["reason"]


def test_truncated_planes_above_the_share_fail_the_well_with_count_share_limit_paths(
        tmp_path, models):
    root = _prepared(tmp_path / "many")
    bad = [_tile(root, 1), _tile(root, 4)]
    for path in bad:
        _truncate(path)
    with pytest.raises(ValueError) as caught:
        _run(root)
    message = str(caught.value)
    assert "well A1 ph_segment: 2 of 6 fields" in message
    assert "(33.33%)" in message and "ops_max_failed_field_share 0.01" in message
    assert all(path in message for path in bad)
    assert sorted(r["path"] for r in _exclusions(root)) == sorted(bad)


def test_a_truncated_plane_is_never_handed_to_the_reader_or_segmented(
        tmp_path, models, opened):
    root = _prepared(tmp_path / "never")
    bad = _tile(root, 3, "DAPI")
    _truncate(bad)
    out = _run(root, ops_max_failed_field_share=0.5)
    assert bad not in opened
    assert any(path.endswith("DAPI_Site-0.tif") for path in opened)
    fields = out["wells"]["A1"]["ph_fields"]
    assert fields["ph_segment"]["segmented"] == 5
    assert not os.path.exists(_well(root, "phenotype_masks", "site-3.npz"))
    assert os.path.exists(_well(root, "phenotype_masks", "site-2.npz"))


def test_a_well_whose_every_tile_is_excluded_fails_clearly(tmp_path, models):
    root = _prepared(tmp_path / "all")
    for site in SITES:
        for channel in ("DAPI", "GFP", "AF750"):
            open(_tile(root, site, channel) + ".part", "w").close()
    with pytest.raises(ValueError) as caught:
        _run(root, ops_max_failed_field_share=1.0)
    message = str(caught.value)
    assert "well A1: all 18 phenotype raw tiles of its 6 fields are excluded" in message
    rows = _exclusions(root)
    assert len(rows) == 18 and {r["kind"] for r in rows} == {"partial_marker"}
    assert {r["phase"] for r in rows} == {"phenotype"}


def test_a_well_with_no_analysed_field_fails_whatever_the_limit(tmp_path, models):
    root = _prepared(tmp_path / "none")
    for site in SITES:
        open(_tile(root, site) + ".part", "w").close()
    with pytest.raises(ValueError) as caught:
        _run(root, ops_max_failed_field_share=1.0)
    message = str(caught.value)
    assert "well A1 ph_segment: none of its 6 fields could be analysed" in message
    assert any(_tile(root, site) in message for site in SITES)
    assert len(_exclusions(root)) == 6


def test_a_field_failed_by_the_preflight_and_at_run_time_counts_once():
    excluded = {os.path.normpath("/raw/GFP_Site-2.tif"): {
        "acquisition": "phenotype", "well": "A1", "cycle": 1, "site": 2,
        "channel": "GFP", "path": "/raw/GFP_Site-2.tif", "kind": "size_outlier",
        "reason": "phenotype_source: 10 bytes where the median of 6 like files is 99"}}
    records = [
        {"phase": "ph_segment", "site": 2, "path": "/raw/GFP_Site-2.tif",
         "reason": "raw_excluded: /raw/GFP_Site-2.tif excluded by the raw preflight"},
        {"phase": "ph_segment", "site": 2, "path": "/raw/DAPI_Site-2.tif",
         "reason": "raw_read_error: /raw/DAPI_Site-2.tif is truncated or damaged"}]
    report = {"ph_fields": {"failed_fields": records,
                            "fields_attempted": {"ph_segment": 6}}}
    failed, counts = ops_engine._failed_field_summary(report, ("ph_segment",))
    marked, rows, preflight = ops_engine._field_exclusions("P", "A1", failed, excluded)
    counts, coverage = ops_engine._exclusion_counts(marked, counts)
    assert counts["ph_segment"] == {"attempted": 6, "failed": 1, "declared": 0,
                                    "share": round(1 / 6, 6)}
    assert coverage["ph_segment"]["analysed"] == 5
    assert [r["source"] for r in marked] == ["preflight", "runtime"]
    assert [r["kind"] for r in marked] == ["size_outlier", "unreadable"]
    assert len(rows) == 2 and len(preflight) == 1
    ops_engine._check_failed_field_share({"ops_max_failed_field_share": 0.2}, "A1",
                                         marked, counts)
    with pytest.raises(ValueError, match="1 of 6 fields"):
        ops_engine._check_failed_field_share({"ops_max_failed_field_share": 0.1}, "A1",
                                             marked, counts)


def test_the_preflight_maps_each_bad_sequencing_file_to_its_field(tmp_path):
    index = {"A1": {}}
    for cycle in (1, 2):
        for site in range(6):
            path = tmp_path / f"10X_c{cycle}_A1_CY3_Site-{site}.tif"
            tifffile.imwrite(path, np.full((64, 64), 7, np.uint16))
            index["A1"].setdefault(cycle, {})[site] = {"CY3": str(path)}
    cut = index["A1"][2][4]["CY3"]
    _truncate(cut)
    marked = index["A1"][1][0]["CY3"]
    open(marked + ".part", "w").close()
    found = ops_engine._raw_exclusions(index, ["A1"], "genotype_source")
    assert {(r["acquisition"], r["cycle"], r["site"], r["kind"])
            for r in found.values()} == {("sbs", 2, 4, "size_outlier"),
                                         ("sbs", 1, 0, "partial_marker")}


def test_a_size_outlier_with_a_complete_layout_is_read_in_full(tmp_path):
    paths = []
    for site in range(6):
        path = tmp_path / f"GFP_Site-{site}.tif"
        tifffile.imwrite(path, np.random.default_rng(site).integers(
            0, 4000, (64, 64), dtype=np.uint16), compression="zlib")
        paths.append(str(path))
    small = paths[5]
    tifffile.imwrite(small, np.zeros((64, 64), np.uint16), compression="zlib")
    assert raw_integrity.check_raw_files(paths, group_key=lambda p: "GFP") == []
    assert raw_integrity.check_raw_files(
        paths, group_key=lambda p: "GFP", deep="outliers") == []


def test_a_decode_field_never_reads_an_excluded_cycle_file(tmp_path, opened):
    from tests.test_the_ops_engine_decodes_what_a_field_can_give import (
        AREA, CENTRES, SIZE, _field, _objects, _rings, _well)

    _field(tmp_path / "raw", 0, 4, _rings())
    _field(tmp_path / "raw", 1, 4, _rings())
    settings, db = _well(tmp_path, {0: (0, 0), 1: (0, SIZE)}, SIZE)
    _objects(db, CENTRES, AREA)
    bad = str(tmp_path / "raw" / "c3" / "10X_c3_A1_A594_Site-0.tif")
    open(bad + ".part", "w").close()
    out = ops_engine.run_ops({**settings, "ops_max_failed_field_share": 1.0},
                             phases=("decode",))["wells"]["A1"]
    assert bad not in opened
    assert [(r["phase"], r["path"], r["source"], r["kind"])
            for r in out["failed_fields"]] == [("decode", bad, "preflight",
                                                "partial_marker")]
    assert out["decode"]["cycles_missing"] == {"0": [3]}
    assert out["failed_field_counts"]["decode"]["failed"] == 1
    rows = _exclusions_db(db)
    assert [(r["phase"], r["site"], r["path"]) for r in rows] == [("decode", 0, bad)]
    with pytest.raises(ValueError, match="1 of 2 fields"):
        ops_engine.run_ops(settings, phases=("decode",))


def _exclusions_db(db):
    return read_table(db, "ops_field_exclusions").to_dict("records")


def test_a_run_without_exclusions_leaves_no_state_behind(tmp_path, models):
    root = _prepared(tmp_path / "clean", sites=(0, 1))
    _run(root)
    assert ops_engine._RAW_EXCLUDED.get() is None
    assert ops_engine._RAW_EXCLUDED_ENV not in os.environ
    db = str(root / "run" / "measurements.db")
    for table in ("ops_field_exclusions", "ops_field_coverage"):
        with pytest.raises(StoreError):
            read_table(db, table)
    with open(_well(root, "ops_report.json"), encoding="utf-8") as handle:
        report = json.load(handle)
    assert not {"raw_exclusions", "field_coverage"} & set(report)
    assert report["failed_field_counts"]["ph_segment"] == {
        "attempted": 2, "failed": 0, "share": 0.0}


def test_a_rerun_after_the_tile_is_replaced_clears_the_record(tmp_path, models):
    root = _prepared(tmp_path / "repaired")
    bad = _tile(root, 2)
    with open(bad, "rb") as handle:
        whole = handle.read()
    _truncate(bad)
    _run(root, ops_max_failed_field_share=0.2)
    assert len(_exclusions(root)) == 1
    with open(bad, "wb") as handle:
        handle.write(whole)
    report = _run(root)["wells"]["A1"]
    assert report["raw_exclusions"] == [] and report["failed_fields"] == []
    assert report["field_coverage"]["ph_segment"]["analysed"] == 6
    assert _exclusions(root) == []
    coverage = read_table(str(root / "run" / "measurements.db"), "ops_field_coverage")
    assert set(coverage.loc[coverage["phase"] == "ph_segment", "fields_analysed"]) == {6}
    assert report["ph_fields"]["ph_segment"]["segmented"] == 1
    assert report["ph_fields"]["ph_measure"]["measured"] == 1
    assert os.path.isfile(_well(root, "phenotype_cells", "site-2.parquet"))


def test_a_resumed_run_keeps_the_left_out_field_in_the_record_and_the_coverage(tmp_path, models):
    """A rerun skips the field an earlier run left out; its row and the coverage stay."""
    root = _prepared(tmp_path / "resumed")
    _truncate(_tile(root, 2))
    first = _run(root, ops_max_failed_field_share=0.2)["wells"]["A1"]
    again = _run(root, ops_max_failed_field_share=0.2)["wells"]["A1"]
    assert again["ph_fields"]["ph_segment"]["missing_skipped"] == [2]
    assert again["field_coverage"]["ph_segment"] == first["field_coverage"]["ph_segment"]
    assert again["field_coverage"]["ph_segment"] == {
        "total": 6, "analysed": 5, "declared": 0, "undeclared": 1, "share": round(5 / 6, 6)}
    [row] = _exclusions(root)
    assert (row["phase"], row["site"], row["source"]) == ("ph_segment", 2, "preflight")


REJECTED = "registration rejected, no accepted neighbour within k"


def _rejected(site):
    """A registration failure as a phase block reports it: a site and no file."""
    return {"phase": "phenotype", "site": site, "path": None, "reason": REJECTED}


def test_a_rejected_registration_is_recorded_and_counted_by_the_gate():
    """Item 1212c: the ``phenotype`` block's failed fields reach the record and the gate."""
    report = {"phenotype": {"failed_fields": [_rejected(4), _rejected(9)],
                            "fields_attempted": 100}}
    failed, counts = ops_engine._failed_field_summary(report, ("phenotype",))
    failed, rows, _preflight = ops_engine._field_exclusions("P", "A1", failed, {})
    counts, coverage = ops_engine._exclusion_counts(failed, counts)
    assert [(r["phase"], r["site"], r["kind"], r["reason"], r["source"]) for r in rows] == [
        ("phenotype", s, "registration_rejected", REJECTED, "runtime") for s in (4, 9)]
    assert counts["phenotype"]["failed"] == 2 and coverage["phenotype"]["analysed"] == 98
    with pytest.raises(ValueError, match="site 4") as caught:
        ops_engine._check_failed_field_share({}, "A1", failed, counts)
    assert REJECTED in str(caught.value)
    ops_engine._check_failed_field_share(
        {"ops_max_failed_field_share": 0.02}, "A1", failed, counts)
    ledger = ops_engine._missing_rows_from_failed("P", "A1", failed, {})
    assert {(r["modality"], r["path"]) for r in ledger} == {("phenotype", None)}
    assert ops_engine._failed_field_summary({"phenotype": {"fields": 3}}, ("phenotype",)) == (
        [], {})


def test_a_later_phase_keeps_the_rows_of_an_earlier_one(tmp_path, models):
    """ph_segment and ph_measure leave the stored ``phenotype`` phase rows as they were."""
    root = _prepared(tmp_path / "later")
    db = str(root / "run" / "measurements.db")
    plate = SETTINGS["plate"]
    _m, rows, _p = ops_engine._field_exclusions(plate, "A1", [_rejected(5)], {})
    assert ops_engine._store_field_exclusions(db, plate, "A1", rows)
    _truncate(_tile(root, 2))
    _run(root, ops_max_failed_field_share=0.4)           # both losses count against the well: 2 of 6
    assert {(r["phase"], r["site"], r["source"]) for r in _exclusions(root)} == {
        ("phenotype", 5, "runtime"), ("ph_segment", 2, "preflight")}
    kept = ops_engine._stored_exclusions_kept(
        db, plate, "A1", ("phenotype",), ("phenotype",), {}, {})
    assert [r["phase"] for r in kept] == ["ph_segment"]


def test_a_single_well_rerun_replaces_only_its_own_rows(tmp_path):
    db = str(tmp_path / "measurements.db")
    for well, site in (("A1", 1), ("B2", 2)):
        _m, rows, _p = ops_engine._field_exclusions("P", well, [_rejected(site)], {})
        ops_engine._store_field_exclusions(db, "P", well, rows)
    before = read_table(db, "ops_field_exclusions").query("well == 'B2'").to_dict("records")
    kept = ops_engine._stored_exclusions_kept(
        db, "P", "A1", ("phenotype",), ("phenotype",), {}, {})
    _m, rows, _p = ops_engine._field_exclusions("P", "A1", [_rejected(7)], {})
    ops_engine._store_field_exclusions(db, "P", "A1", rows, kept)
    table = read_table(db, "ops_field_exclusions")
    assert list(table.query("well == 'A1'")["site"]) == [7]
    assert table.query("well == 'B2'").to_dict("records") == before


def test_a_subset_run_keeps_the_rows_of_the_other_fields(tmp_path):
    db = str(tmp_path / "measurements.db")
    failed = [{"phase": "ph_segment", "site": s, "path": f"/t/{s}.tif", "reason": "not a file"}
              for s in (1, 2)]
    _m, rows, _p = ops_engine._field_exclusions("P", "A1", failed, {})
    ops_engine._store_field_exclusions(db, "P", "A1", rows)

    def kept(settings):
        return [r["site"] for r in ops_engine._stored_exclusions_kept(
            db, "P", "A1", ("ph_segment",), ("phenotype",), {}, settings)]

    assert kept({}) == [] and kept({"ops_ph_sites": "1"}) == [2]
    token = ops_engine._REFILL_SITES.set({"phenotype": {2}})
    try:
        assert kept({}) == [1]
    finally:
        ops_engine._REFILL_SITES.reset(token)


def test_the_header_check_and_the_pixels_share_one_open(tmp_path, monkeypatch):
    path = str(tmp_path / "a.tif")
    plane = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64)
    tifffile.imwrite(path, np.stack([plane, plane + 1]), photometric="minisblack")
    count = []
    real = tifffile.TiffFile

    def spy(*args, **kwargs):
        count.append(args[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(tifffile, "TiffFile", spy)
    array, _axes = ops_engine._load_tiff(path)
    assert count == [path]
    assert np.array_equal(array, np.stack([plane, plane + 1]))


def test_decode_worker_processes_see_the_exclusions(tmp_path):
    from tests.test_the_ops_engine_decodes_what_a_field_can_give import (
        AREA, CENTRES, SIZE, _field, _objects, _rings, _well)

    for site in (0, 1):
        _field(tmp_path / "raw", site, 4, _rings())
    settings, db = _well(tmp_path, {0: (0, 0), 1: (0, SIZE)}, SIZE)
    _objects(db, CENTRES, AREA)
    bad = str(tmp_path / "raw" / "c2" / "10X_c2_A1_CY3_Site-1.tif")
    open(bad + ".part", "w").close()
    out = ops_engine.run_ops({**settings, "n_workers": 2, "ops_max_failed_field_share": 1.0},
                             phases=("decode",))["wells"]["A1"]
    assert out["decode"]["workers"] == 2
    [record] = out["failed_fields"]
    assert (record["path"], record["source"]) == (bad, "preflight")
    assert record["reason"].startswith("raw_excluded: ")
    assert ops_engine._RAW_EXCLUDED_ENV not in os.environ


def _declare(root, rows, name="damaged.csv"):
    """Write an ops_raw_exclusions_file and return its path."""
    path = root / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _row(site, channel="GFP", **extra):
    return {"plate": SETTINGS["plate"], "well": "A1", "phase": "phenotype",
            "cycle": "", "site": site, "channel": channel,
            "reason": "truncated in the archive", **extra}


EIGHT = tuple(range(8))


def test_a_declared_quarter_of_the_fields_passes_the_well_with_its_coverage(
        tmp_path, models, opened):
    root = _prepared(tmp_path / "declared", sites=EIGHT)
    listed = _declare(root, [_row(1), _row(6, "DAPI")])
    out = _run(root, ops_raw_exclusions_file=listed)
    report = out["wells"]["A1"]
    assert report["ph_fields"]["ph_segment"]["segmented"] == 6
    assert _tile(root, 1) not in opened and _tile(root, 6, "DAPI") not in opened
    assert report["failed_field_counts"]["ph_segment"] == {
        "attempted": 8, "failed": 0, "declared": 2,
        "total": 8, "total_from": "the fields of the well in the tile index",
        "share": 0.0}
    assert report["field_coverage"]["ph_segment"] == {
        "total": 8, "analysed": 6, "declared": 2, "undeclared": 0, "share": 0.75}
    assert {(r["site"], r["kind"], r["source"]) for r in report["failed_fields"]} == {
        (1, "declared_source_damage", "declared"), (6, "declared_source_damage", "declared")}
    rows = _exclusions(root)
    assert {(r["phase"], r["site"], r["kind"], r["source"]) for r in rows} == {
        ("ph_segment", 1, "declared_source_damage", "declared"),
        ("ph_segment", 6, "declared_source_damage", "declared")}
    assert all("truncated in the archive" in r["reason"] for r in rows)
    coverage = read_table(str(root / "run" / "measurements.db"), "ops_field_coverage")
    segment = coverage[coverage["phase"] == "ph_segment"].iloc[0]
    assert (segment["fields_total"], segment["fields_analysed"],
            segment["fields_declared"], segment["coverage"]) == (8, 6, 2, 0.75)


def test_an_undeclared_two_percent_fails_the_well():
    failed = [{"phase": "decode", "site": 7, "path": "/raw/c3_Site-7.tif",
               "reason": "raw_read_error: cut", "source": "runtime", "kind": "unreadable"}]
    counts, coverage = ops_engine._exclusion_counts(failed, {"decode": {"attempted": 50}})
    assert counts["decode"] == {"attempted": 50, "failed": 1, "declared": 0, "share": 0.02}
    assert coverage["decode"]["analysed"] == 49
    with pytest.raises(ValueError) as caught:
        ops_engine._check_failed_field_share({"ops_max_failed_field_share": 0.01}, "A1",
                                             failed, counts)
    message = str(caught.value)
    assert "1 of 50 fields" in message and "(2.00%)" in message
    assert "ops_max_failed_field_share 0.01" in message and "/raw/c3_Site-7.tif" in message


def test_two_undeclared_fields_beside_declared_ones_are_a_share_of_the_rest():
    failed = ([{"phase": "decode", "site": s, "path": f"/d{s}", "source": "declared"}
               for s in range(10)]
              + [{"phase": "decode", "site": s, "path": f"/u{s}", "source": "preflight",
                  "reason": "raw_excluded: cut"}
                 for s in (20, 21)])
    counts, _coverage = ops_engine._exclusion_counts(failed, {"decode": {"attempted": 100}})
    assert counts["decode"] == {"attempted": 100, "failed": 2, "declared": 10,
                                "share": round(2 / 90, 6)}
    with pytest.raises(ValueError, match="2 of 90 fields.*10 declared"):
        ops_engine._check_failed_field_share({}, "A1", failed, counts)


def test_declared_and_undeclared_hits_on_one_field_count_once_as_declared(
        tmp_path, models):
    root = _prepared(tmp_path / "both", sites=EIGHT)
    _truncate(_tile(root, 3))
    _truncate(_tile(root, 5))
    listed = _declare(root, [_row(3, "DAPI"), _row(5)])
    out = _run(root, ops_raw_exclusions_file=listed)
    report = out["wells"]["A1"]
    assert report["failed_field_counts"]["ph_segment"] == {
        "attempted": 8, "failed": 0, "declared": 2,
        "total": 8, "total_from": "the fields of the well in the tile index",
        "share": 0.0}
    assert report["field_coverage"]["ph_segment"]["analysed"] == 6
    rows = {(r["site"], os.path.basename(r["path"]), r["source"], r["kind"])
            for r in _exclusions(root)}
    assert (5, os.path.basename(_tile(root, 5)), "declared", "declared_source_damage") in rows
    assert (3, os.path.basename(_tile(root, 3, "DAPI")), "declared",
            "declared_source_damage") in rows
    assert (3, os.path.basename(_tile(root, 3)), "preflight", "size_outlier") in rows


def test_the_declared_list_is_checked(tmp_path):
    root = tmp_path
    tiles = {"A1": {1: {0: {"GFP": str(root / "GFP_Site-0.tif")}}}}
    (root / "GFP_Site-0.tif").write_bytes(b"x")
    settings = {"ops_raw_exclusions_file": _declare(root, [_row(0)], "ok.csv")}
    found = ops_engine._declared_exclusions(settings, SETTINGS["plate"],
                                            {"phenotype": tiles})
    [(key, hit)] = found.items()
    assert hit["kind"] == "declared_source_damage" and hit["site"] == 0
    other = _declare(root, [_row(0, plate="OTHER")], "other.csv")
    assert ops_engine._declared_exclusions(
        {"ops_raw_exclusions_file": other}, SETTINGS["plate"], {"phenotype": tiles}) == {}
    cases = {
        "unknown.csv": ([{**_row(0), "colour": "red"}], "unknown column"),
        "phase.csv": ([_row(0, phase="decode")], "row 1: phase 'decode'"),
        "nomatch.csv": ([_row(0), _row(9)], r"1 row\(s\) of plate P_1 match no raw tile: row 2 "),
    }
    for name, (rows, expected) in cases.items():
        with pytest.raises(ValueError, match=expected):
            ops_engine._declared_exclusions(
                {"ops_raw_exclusions_file": _declare(root, rows, name)},
                SETTINGS["plate"], {"phenotype": tiles})
    listed = root / "list.json"
    listed.write_text(json.dumps([_row(0)]))
    assert ops_engine._declared_exclusions(
        {"ops_raw_exclusions_file": str(listed)}, SETTINGS["plate"], {"phenotype": tiles})


def test_an_old_settings_stamp_gets_no_declared_list():
    from spacr import settings as S

    assert S.DEFAULT_CHANGES[1174] == {"ops_raw_exclusions_file": ""}
    from spacr.ops_settings import OPS_DEFAULTS

    assert OPS_DEFAULTS["ops_raw_exclusions_file"] == ""


def _stack(path, seed=0, **options):
    tifffile.imwrite(path, np.random.default_rng(seed).integers(
        200, 4000, (64, 64), dtype=np.uint16), **options)
    return str(path)


def _zero_strip_offset(path):
    """Set StripOffsets of the first page to 0, as on Funk plate D B1 c6 CY3."""
    with tifffile.TiffFile(path, mode="r+") as handle:
        handle.pages[0].tags["StripOffsets"].overwrite(0)


def test_a_zero_strip_offset_is_refused_by_the_preflight_and_at_run_time(tmp_path):
    paths = [_stack(tmp_path / f"CY3_Site-{site}.tif", site) for site in range(6)]
    _zero_strip_offset(paths[2])
    assert os.path.getsize(paths[2]) == os.path.getsize(paths[0])
    problems = raw_integrity.check_raw_files(paths, group_key=lambda p: "CY3")
    assert [(p.path, p.kind) for p in problems] == [(paths[2], "bad_header")]
    assert "data offset 0 lies inside the 8-byte header" in problems[0].detail
    with pytest.raises(raw_integrity.RawIntegrityError, match="damaged TIFF header"):
        ops_engine._load_tiff(paths[2])
    lost = []
    assert ops_engine._read_plane((paths[2], None), lost) is None
    assert ops_engine._runtime_kind(lost[0][1]) == "bad_header"
    array, _axes = ops_engine._load_tiff(paths[0])
    assert array.shape == (64, 64)


def test_valid_plain_and_compressed_files_pass_the_header_check(tmp_path):
    plain = [_stack(tmp_path / f"A_Site-{s}.tif", s) for s in range(5)]
    packed = [_stack(tmp_path / f"B_Site-{s}.tif", s, compression="zlib") for s in range(5)]
    tiled = _stack(tmp_path / "C_Site-0.tif", 9, tile=(32, 32))
    for path in plain + packed + [tiled]:
        assert raw_integrity.tiff_header(path)[0] == [], path
    assert raw_integrity.check_raw_files(plain + packed + [tiled]) == []


def test_a_byte_count_that_does_not_fit_the_page_is_refused(tmp_path):
    path = _stack(tmp_path / "GFP_Site-0.tif")
    with tifffile.TiffFile(path, mode="r+") as handle:
        handle.pages[0].tags["StripByteCounts"].overwrite(100)
    problems, _fingerprint = raw_integrity.tiff_header(path)
    assert problems and "byte counts sum to 100" in problems[0]


def test_a_layout_in_the_minority_is_read_in_full_and_kept(tmp_path, monkeypatch):
    """Another strip layout chooses the file for a full read; it is no defect by itself."""
    read = []
    real = raw_integrity.deep_problems
    monkeypatch.setattr(raw_integrity, "deep_problems",
                        lambda path: read.append(path) or real(path))
    paths = [_stack(tmp_path / f"CY5_Site-{site}.tif", site) for site in range(4)]
    odd = str(tmp_path / "CY5_Site-4.tif")
    tifffile.imwrite(odd, np.full((64, 64), 300, np.uint16), rowsperstrip=16)
    assert raw_integrity.check_raw_files(
        paths + [odd], group_key=lambda p: "CY5", deep="outliers") == []
    assert read == [odd]
    tail = np.full((64, 64), 300, np.uint16)
    tail[32:] = 0
    tifffile.imwrite(odd, tail, rowsperstrip=16)
    [problem] = raw_integrity.check_raw_files(
        paths + [odd], group_key=lambda p: "CY5", deep="outliers")
    assert (problem.path, problem.kind) == (odd, "zero_tail")


def test_a_bad_header_tile_is_excluded_from_its_field_and_counted(tmp_path, models, opened):
    root = _prepared(tmp_path / "header")
    bad = _tile(root, 4)
    _zero_strip_offset(bad)
    out = _run(root, ops_max_failed_field_share=0.2)
    report = out["wells"]["A1"]
    assert bad not in opened
    assert [(r["site"], r["kind"], r["source"]) for r in report["failed_fields"]] == [
        (4, "bad_header", "preflight")]
    assert report["failed_field_counts"]["ph_segment"]["failed"] == 1
    other = _prepared(tmp_path / "header2")
    _zero_strip_offset(_tile(other, 4))
    with pytest.raises(ValueError, match="1 of 6 fields"):
        _run(other, ops_max_failed_field_share=0.1)
