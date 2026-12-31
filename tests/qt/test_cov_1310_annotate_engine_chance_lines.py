"""The annotate engine lines that only a lucky test run used to reach.

Coverage of ``spacr/qt/annotate_engine.py`` moved from 11 uncovered
statements to 14 between two hosted runs of an unchanged file (item 1310).
Lines reached only as a side effect of other tests drift like that, so each
one named in that report gets a test here that states what the line is FOR,
not merely a call that walks over it.

Every test asserts behaviour: the value returned, the state left behind, or
the work that was deliberately not done. None of them assert that a line ran.
"""
from __future__ import annotations

import logging
import queue
import sqlite3
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from spacr.qt import annotate_engine as AE
from spacr.qt.annotate_engine import SaveWorker


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project whose png_list has real metadata and a measurement table."""
    src = tmp_path / "expt"
    (src / "measurements").mkdir(parents=True)
    (src / "data").mkdir(parents=True)

    rng = np.random.default_rng(0)
    rows, cells = [], []
    for i in range(8):
        path = src / "data" / f"cell_{i:02d}.png"
        Image.fromarray(
            rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)).save(path)
        well = "c1" if i < 4 else "c2"
        prcfo = f"plate1_r1_{well}_f1_o{i}"
        rows.append((str(path), "plate1", f"r1{well}", "r1", well, "f1",
                     i, None, prcfo, i))
        cells.append((prcfo, "plate1", "r1", well, "f1", i,
                      float(100 + i * 100), float(10 + i)))

    db = src / "measurements" / "measurements.db"
    con = sqlite3.connect(db)
    try:
        con.execute(
            'CREATE TABLE "png_list" (png_path TEXT PRIMARY KEY, plateID TEXT,'
            ' wellID TEXT, rowID TEXT, columnID TEXT, fieldID TEXT,'
            ' label INTEGER, annotate INTEGER, prcfo TEXT, cell_id INTEGER)')
        con.executemany(
            'INSERT INTO "png_list" VALUES (?,?,?,?,?,?,?,?,?,?)', rows)
        con.execute(
            'CREATE TABLE "cell" (prcfo TEXT PRIMARY KEY, plateID TEXT,'
            ' rowID TEXT, columnID TEXT, fieldID TEXT, object_label INTEGER,'
            ' cell_area REAL, nucleus_area REAL)')
        con.executemany('INSERT INTO "cell" VALUES (?,?,?,?,?,?,?,?)', cells)
        con.commit()
    finally:
        con.close()
    return src


def _db(project: Path) -> str:
    return str(project / "measurements" / "measurements.db")


class TestTheCropTableThatCarriesItsOwnObjects:
    """``_measured_crops`` on ``ssCell_Crops`` (statements 1224-1226)."""

    def test_the_single_object_table_is_read_whole_and_not_joined(
            self, project, monkeypatch):
        """ssCell_Crops already holds its objects, so there is nothing to join.

        It is keyed by ``object_id`` and has no ``prcfo``, so the measurement
        join below would raise on it. The early return is what keeps a
        generated single-cell set openable at all.
        """
        db = _db(project)
        con = sqlite3.connect(db)
        try:
            con.execute(
                'CREATE TABLE "ssCell_Crops" (object_id TEXT PRIMARY KEY,'
                ' png_path TEXT, annotate INTEGER)')
            con.executemany(
                'INSERT INTO "ssCell_Crops" VALUES (?,?,?)',
                [(f"o{i}", f"/crops/o{i}.png", None) for i in range(5)])
            con.commit()
        finally:
            con.close()

        def _never(*args, **kwargs):
            raise AssertionError("the join was attempted on ssCell_Crops")

        import spacr.io
        monkeypatch.setattr(spacr.io, "_read_and_join_tables", _never)

        frame = AE._measured_crops(db, "ssCell_Crops", "annotate")

        assert list(frame["object_id"]) == [f"o{i}" for i in range(5)]
        assert "prcfo" not in frame.columns

    def test_the_table_is_read_without_migrating_the_file(
            self, project, monkeypatch):
        """Annotating must not rewrite the project it is only reading.

        A migration or a canonicalisation here would change a plate under a
        user who opened it to put labels on, so the read asks for none.
        """
        seen = {}

        def _fake(db, tables, **kwargs):
            seen.update(kwargs)
            seen["tables"] = tables
            return [pd.DataFrame({"object_id": ["o0"]})]

        import spacr.tabular
        monkeypatch.setattr(spacr.tabular, "read_database", _fake)

        AE._measured_crops(_db(project), "ssCell_Crops", "annotate")

        assert seen["tables"] == "ssCell_Crops"
        assert seen["canonicalise"] is False
        assert seen["migrate"] is False
        assert seen["read_only"] is True
        assert seen["report"] is None


class TestCropsThatCannotBeMatchedToMeasurements:
    """``_measured_crops`` without ``prcfo`` (statement 1242)."""

    def test_a_generated_set_without_prcfo_says_so_instead_of_merging(
            self, project, monkeypatch):
        """Silence here would hand back measurements of the wrong objects.

        Without ``prcfo`` on both sides there is no key, and pandas would
        happily cross-join or drop every row. The error names the table so
        the user knows which set cannot be annotated by measurement.
        """
        import spacr.io
        monkeypatch.setattr(
            spacr.io, "_read_and_join_tables",
            lambda db, **kw: pd.DataFrame({"cell_area": [1.0, 2.0]}))
        monkeypatch.setattr(
            spacr.io, "_read_db",
            lambda db, tables=None, **kw: [pd.DataFrame(
                {"png_path": ["/a.png", "/b.png"]})])

        with pytest.raises(ValueError) as caught:
            AE._measured_crops(_db(project), "png_list_2", "annotate")

        assert "png_list_2" in str(caught.value)
        assert "prcfo" in str(caught.value)

    def test_the_one_sided_case_is_refused_as_well(self, project, monkeypatch):
        """A key on the crops alone is still no key: half a join is worse."""
        import spacr.io
        monkeypatch.setattr(
            spacr.io, "_read_and_join_tables",
            lambda db, **kw: pd.DataFrame({"cell_area": [1.0]}))
        monkeypatch.setattr(
            spacr.io, "_read_db",
            lambda db, tables=None, **kw: [pd.DataFrame(
                {"png_path": ["/a.png"], "prcfo": ["plate1_r1_c1_f1_o0"]})])

        with pytest.raises(ValueError):
            AE._measured_crops(_db(project), "png_list_2", "annotate")


class TestAnnotatingByMeasurementWithoutMeasurements:
    """``_crops_by_measurements`` early returns (statements 1440, 1451)."""

    RULE = {"column": "cell_area", "threshold": 100.0, "direction": "higher"}

    def test_a_project_with_no_measurements_selects_nothing_and_reads_nothing(
            self, project, monkeypatch):
        """Measure has not run yet: an empty selection, not an error.

        The rules are validated first, so a typed threshold is still
        refused in a project that cannot answer it; only the lookup is
        skipped. Nothing opens the database, which is the point -- the file
        may not exist at all.
        """
        monkeypatch.setattr(AE, "_measurements_exist", lambda db: False)
        monkeypatch.setattr(
            AE, "_measured_crops",
            lambda *a, **k: pytest.fail("the database was opened anyway"))

        assert AE._crops_by_measurements(
            _db(project), "annotate", [self.RULE]) == []

    def test_a_bad_rule_is_still_refused_in_such_a_project(
            self, project, monkeypatch):
        """The gate on the rules comes BEFORE the gate on the measurements."""
        monkeypatch.setattr(AE, "_measurements_exist", lambda db: False)

        with pytest.raises(ValueError):
            AE._crops_by_measurements(
                _db(project), "annotate",
                [{"column": "cell_area", "threshold": 1.0,
                  "direction": "sideways"}])

    def test_a_frame_without_the_identity_column_selects_nothing(
            self, project, monkeypatch):
        """The measurements matched, but there is nothing to name.

        A frame that answers the thresholds yet carries no ``png_path``
        cannot say WHICH crops matched. Returning the matching rows' index,
        or raising, would both be wrong: the user asked for crops.
        """
        monkeypatch.setattr(AE, "_measurements_exist", lambda db: True)
        monkeypatch.setattr(
            AE, "_measured_crops",
            lambda *a, **k: pd.DataFrame({"cell_area": [50.0, 500.0]}))

        assert AE._crops_by_measurements(
            _db(project), "annotate", [self.RULE]) == []

    def test_the_same_frame_with_the_identity_column_selects_the_crops(
            self, project, monkeypatch):
        """The negative above is the missing column, not a broken threshold."""
        monkeypatch.setattr(AE, "_measurements_exist", lambda db: True)
        monkeypatch.setattr(
            AE, "_measured_crops",
            lambda *a, **k: pd.DataFrame({"cell_area": [50.0, 500.0],
                                          "png_path": ["/small.png",
                                                       "/big.png"]}))

        assert AE._crops_by_measurements(
            _db(project), "annotate", [self.RULE]) == ["/big.png"]


class TestWhatTheDiagnosticsSayAboutSqlite:
    """``_annotation_database_diagnostics`` (statement 1593)."""

    def test_a_real_sqlite_error_code_is_carried_into_the_facts(self):
        """The code is what tells a locked file from a read-only one.

        The report goes to a user who cannot save their labels, and
        ``SQLITE_READONLY`` (8) and ``SQLITE_BUSY`` (5) need different
        answers from them.
        """
        error = sqlite3.OperationalError("attempt to write a readonly database")
        error.sqlite_errorcode = 8

        facts = AE._annotation_database_diagnostics("/tmp/x.db", error, 3)

        assert facts["code"] == 8
        assert facts["queued"] == 3

    @pytest.mark.parametrize("code", [None, "8", 8.0, True, -1, 65536])
    def test_anything_that_is_not_a_plain_code_is_left_out(self, code):
        """A string or a stray float in the report would be noise.

        ``True`` is an int to Python but not an error code, so the check is
        on the exact type.
        """
        error = sqlite3.OperationalError("boom")
        if code is not None:
            error.sqlite_errorcode = code

        assert AE._annotation_database_diagnostics(
            "/tmp/x.db", error, 0)["code"] is None


class TestWhatAStoppedWriterHandsOver:
    """``SaveWorker._take_unsaved`` (statements 1737, 1744)."""

    def test_a_running_writer_hands_over_nothing_and_keeps_its_queue(
            self, project):
        """Taking batches off a live writer would save them twice.

        The caller asks a writer that is still draining; the right answer is
        "nothing yet", with the queue untouched so the thread still writes it.
        """
        worker = SaveWorker(_db(project), "annotate")
        stop = threading.Event()
        worker._thread = threading.Thread(target=stop.wait, daemon=True)
        worker._thread.start()
        try:
            worker._q.put({"/a.png": 1})
            worker._failed_batch = {"/b.png": 2}

            assert worker._take_unsaved() == {}
            assert worker._q.qsize() == 1
            assert worker._failed_batch == {"/b.png": 2}
        finally:
            stop.set()
            worker._thread.join(timeout=5)

    def test_a_stopped_writer_hands_over_the_other_columns_it_failed_on(
            self, project):
        """A failed verdict batch is unsaved work and must reach the user.

        ``_failed_extra`` holds the columns that are not the annotation
        column. They were dropped from the hand-over once, which lost a
        reviewer's verdicts silently when the database went away.
        """
        worker = SaveWorker(_db(project), "annotate")
        worker._failed_batch = {"/a.png": 1}
        worker._failed_extra = {"verdict": {"/a.png": 3, "/b.png": 4}}
        worker._pending_batches = 2

        unsaved = worker._take_unsaved()

        assert unsaved == {None: {"/a.png": 1},
                           "verdict": {"/a.png": 3, "/b.png": 4}}
        assert worker._failed_batch is None
        assert worker._failed_extra == {}
        assert worker.pending_batches == 0

    def test_a_queued_batch_and_a_failed_one_of_the_same_column_are_merged(
            self, project):
        """Both are unsaved; the failed one is the later word on a path."""
        worker = SaveWorker(_db(project), "annotate")
        worker._q.put(("verdict", {"/a.png": 1}))
        worker._failed_extra = {"verdict": {"/a.png": 9}}

        assert worker._take_unsaved() == {"verdict": {"/a.png": 9}}

    def test_a_writer_with_nothing_unsaved_hands_over_an_empty_map(
            self, project):
        """Empty batches are dropped, so a clean stop reports nothing."""
        worker = SaveWorker(_db(project), "annotate")
        worker._failed_extra = {"verdict": {}}

        assert worker._take_unsaved() == {}


class TestWhenTheCropTableCannotBeRead:
    """``_without_missing`` and ``_count_replaced`` failures (1803-1805,
    1841-1843)."""

    def test_labels_are_kept_when_the_crop_table_cannot_be_compared(
            self, project, caplog):
        """Unreadable is not the same as absent.

        The comparison drops labels whose crop has gone from the table. If
        the query itself fails, dropping them all would throw away a user's
        work on the strength of a failed read, so nothing is dropped and the
        count is 0.
        """
        worker = SaveWorker(_db(project), "annotate", table="png_list_gone")
        columns = {"annotate": {"/a.png": 1, "/b.png": 2}}

        with caplog.at_level(logging.DEBUG, logger=AE.LOG.name):
            dropped = worker._without_missing(columns, "png_path")

        assert dropped == 0
        assert columns == {"annotate": {"/a.png": 1, "/b.png": 2}}
        assert "could not be compared" in caplog.text

    def test_the_same_comparison_does_drop_a_crop_that_is_really_gone(
            self, project):
        """The 0 above is the failed read, not a comparison that never drops."""
        db = _db(project)
        con = sqlite3.connect(db)
        try:
            kept = [row[0] for row in con.execute(
                'SELECT png_path FROM "png_list" LIMIT 1')]
        finally:
            con.close()
        worker = SaveWorker(db, "annotate")
        columns = {"annotate": {kept[0]: 1, "/not_in_the_table.png": 2}}

        assert worker._without_missing(columns, "png_path") == 1
        assert columns == {"annotate": {kept[0]: 1}}

    def test_no_overwrite_is_counted_when_the_stored_labels_are_unreadable(
            self, project, caplog):
        """The count feeds a report, so a failed read must not inflate it.

        Reporting every pending label as an overwrite of somebody else's
        work would tell the user their colleague's labels were replaced when
        nothing is known either way.
        """
        worker = SaveWorker(_db(project), "annotate", table="png_list_gone")
        worker._seen = {"/a.png": 1}

        with caplog.at_level(logging.DEBUG, logger=AE.LOG.name):
            count = worker._count_replaced({"/a.png": 2}, "png_path")

        assert count == 0
        assert "could not be compared" in caplog.text

    def test_nothing_is_read_at_all_when_no_label_was_shown(self, project):
        """Without a seen label there is nothing that could be overwritten."""
        worker = SaveWorker("/no/such/database.db", "annotate")

        assert worker._count_replaced({"/a.png": 2}, "png_path") == 0


class TestTheWriterLoopsOddCases:
    """Branches 1957->1956 and 1987->1990 of ``SaveWorker._run``."""

    def test_an_empty_batch_for_another_column_writes_no_column(
            self, project):
        """An empty verdict batch must not create an empty write.

        ``submit`` refuses an empty batch, but a coalesced pair can still
        arrive empty when another window cleared one. The loop skips it, and
        the annotation column queued beside it is still saved.
        """
        db = _db(project)
        rows = AE.fetch_page(db, "annotate", 0, 100)
        paths = [row[0] for row in rows][:2]

        worker = SaveWorker(db, "annotate")
        worker.start()
        try:
            worker._q.put(("verdict", {}))
            worker._pending_batches += 1
            worker.submit({paths[0]: 1, paths[1]: 2})
        finally:
            worker.stop()

        assert worker.last_error is None
        assert AE.class_counts(db, "annotate") == [(1, 1), (2, 1)]
        con = sqlite3.connect(db)
        try:
            columns = [row[1] for row in con.execute(
                'PRAGMA table_info("png_list")')]
        finally:
            con.close()
        assert "verdict" not in columns

    def test_a_failure_after_the_journal_opened_carries_no_file_diagnostics(
            self, project, monkeypatch):
        """The file is demonstrably fine: it was opened a moment ago.

        The diagnostics walk the path, its parent and their permissions, to
        explain a database that could not be opened at all. Attaching them
        to a failure that happened with an open journal would point the user
        at the file system for a fault that is not there.
        """
        worker = SaveWorker(_db(project), "annotate")
        mine = RuntimeError("the batch could not be folded in")

        def _raise(*args, **kwargs):
            raise mine

        monkeypatch.setattr(worker, "_absorb", _raise)
        worker.start()
        try:
            worker.submit({"/a.png": 1})
            for _ in range(100):
                if worker.last_error:
                    break
                threading.Event().wait(0.05)
        finally:
            worker.stop()

        assert worker.last_error is not None
        assert "RuntimeError" in worker.last_error
        assert not hasattr(mine, "_spacr_annotation_database")

    def test_a_failure_before_the_journal_opened_does_carry_them(
            self, project, monkeypatch):
        """The pair of the test above: here the file IS the open question."""
        from spacr import store

        worker = SaveWorker(_db(project), "annotate")
        mine = RuntimeError("the journal could not be opened")

        def _raise(*args, **kwargs):
            raise mine

        monkeypatch.setattr(store, "journal", _raise)
        worker.start()
        try:
            for _ in range(100):
                if worker.last_error:
                    break
                threading.Event().wait(0.05)
        finally:
            worker.stop()

        assert worker.last_error is not None
        facts = getattr(mine, "_spacr_annotation_database", None)
        assert facts is not None
        assert facts["path"] == "absolute"
