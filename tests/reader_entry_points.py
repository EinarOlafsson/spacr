"""The entry points through which spaCR's modules read a project's measurement store.

:func:`failures` runs every one on a project and returns those that raise.
:data:`NOT_FROM_SEALING` names the failures of an OPS project that a sealed
and an unsealed store share; a test compares with it exactly, so a repaired
one turns up and its line is removed.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import threading

import numpy as np

#: ``{entry point: text of its error}`` on an OPS project: these readers ask
#: for the keys of a classic project (planned for 1.6.0.3).
NOT_FROM_SEALING = {
    "ops": {
        "Classify ML: merge object tables": "prcf",
        "Image UMAP: merge cells": "prcf",
        "Recruitment: field density": "plateID",
        "Active learning: build_queue": "has no prediction column",
    },
    "classic": {
        "Active learning: build_queue": "has no prediction column",
    },
}

#: The entry points that store a table on first use (Gates: ``relationships``),
#: so they unseal a sealed store; every other one leaves it sealed.
WRITES_ON_FIRST_USE = ("Gates",)


def forget():
    """Drop every shared store and SQL session, as a new process has none."""
    from spacr import measurement_store, store

    measurement_store.forget_sessions()
    store.release_shared()


def _call(module, name, *args, **kwargs):
    return getattr(importlib.import_module(f"spacr.{module}"), name)(*args, **kwargs)


def crop_table(project):
    """The crop table Annotate opens for ``project``."""
    from spacr import store

    with store.open(os.path.join(project, "measurements")) as opened:
        return "png_list" if "png_list" in opened.tables() else "ssCell_Crops"


def label(project, column="annotate"):
    """Open ``project`` in Annotate's order, label two crops and close; returns the crops."""
    from spacr.qt.screens import annotate

    db = os.path.join(project, "measurements", "measurements.db")
    table = crop_table(project)
    annotate.ensure_annotation_column(db, column, table=table)
    forget()
    writer = annotate.SaveWorker(db, column, table=table)
    writer.start()
    rows = annotate.fetch_page(db, column, 0, 4, table=table)
    writer.submit({rows[0][0]: 1, rows[1][0]: 2})
    writer.stop()
    assert writer.last_error is None
    forget()
    return annotate.count_rows(db, table=table)


def crop_digest(project):
    """MD5 of the pixels and masks of every crop of ``project``, in table order."""
    from spacr import store
    from spacr.crop_store import read_crops

    with store.open(os.path.join(project, "measurements")) as opened:
        rows = opened.query(table="ssCell_Crops").to_dict("records")
    digest = hashlib.md5()
    for pixels, mask in read_crops(project, rows):
        digest.update(np.ascontiguousarray(pixels).tobytes())
        digest.update(np.ascontiguousarray(mask).tobytes())
    return len(rows), digest.hexdigest()


def _forks(root):
    """Six threads that read the shared store at once, as the Qt screens do."""
    from spacr import store

    shared = store.shared(root)
    start = threading.Barrier(6)
    errors = []

    def read():
        try:
            twin = store.fork(shared)
            start.wait()
            for _ in range(10):
                twin.sql("SELECT * FROM cell")
            twin.close()
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=read) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]


def entry_points(project, scratch, labelled):
    """``{name: callable}`` of every reader of the project."""
    from spacr import measurement_store, store
    from spacr.store_browse import StoreDb

    root = os.path.join(project, "measurements")
    db = os.path.join(root, "measurements.db")
    crops = crop_table(project)
    key = "object_id" if crops == "ssCell_Crops" else "png_path"

    def opened(read):
        def run():
            with store.open(root) as handle:
                return read(handle)
        return run

    def every_table(handle):
        for table in handle.tables():
            handle.sql(f'SELECT * FROM "{table}"')
            handle.count(table)
            handle.columns(table)

    def queries(handle):
        whole = len(handle.query(table="cell"))
        assert whole == handle.count("cell", "object_key >= 0") > 0
        handle.query({"well": "A1"}, table="cell", features=["cell_area"])
        handle.page("cell")
        handle.page("cell", order_by="object_key")
        for shuffle in (False, True):
            read = handle.batches(table="cell", as_="pandas", shuffle=shuffle)
            assert sum(len(batch) for batch in read) == whole

    def labels(handle):
        assert len(handle.query(table=f"{crops}_labeled")) == handle.count(crops)
        assert len(handle.edits()) == 2
        assert sorted(handle.training(crops, "annotate")["annotate"]) == [1, 2]

    def exports():
        for fmt in ("csv", "parquet", "sqlite"):
            store.export(root, os.path.join(scratch, f"x.{fmt}"), fmt=fmt,
                         tables=None if fmt == "sqlite" else "cell")

    def transaction():
        with store.transaction(root) as tx:
            assert "object_key" in tx.columns("cell")
            assert tx.rows("cell", ["well", "object_key"])

    def browser():
        base = StoreDb(root)
        base.chunk("cell")
        base.validate_where("cell", "object_key >= 0")
        assert base.count("cell", "object_key >= 0") > 0
        assert base.distinct("cell", "well")
        base.export(os.path.join(scratch, "b.csv"), "cell")

    def session():
        connection = measurement_store.connect(db, readonly=True)
        try:
            for table in ("cell", crops):
                assert connection.execute(f'SELECT * FROM "{table}"').fetchall()
        finally:
            connection.close()

    def plate_view():
        assert _call("plate_qc", "tables", db)
        value = _call("plate_qc", "numeric_columns", db, "cell")[0]
        assert len(_call("plate_qc", "load_plate_frame", db, "cell", value))

    def gates():
        assert "cell" in _call("filters", "object_tables", db)
        _call("filters", "read_identity", db, "cell")
        _call("filters", "build_filters_frame", db)

    def picker():
        reader, error = _call("qt.widgets.column_picker", "open_reader", root)
        assert reader is not None, error
        assert reader.tables() and reader.column_info("cell")

    points = {
        "store.open": opened(lambda handle: handle.tables()),
        "store: every table": opened(every_table),
        "store: query, page, batches": opened(queries),
        "store.distinct": opened(lambda handle: store.distinct(handle, "cell", "cell_area")),
        "store: selected rows": opened(
            lambda handle: store._select_frame(handle, "cell", ["well", "object_key"])),
        "store.read_frame": lambda: store.read_frame(root, table="cell"),
        "store.export": exports,
        "store.fork: six threads": lambda: _forks(root),
        "store.transaction": transaction,
        "Database Browser": browser,
        "SQL session": session,
        "measurement_store.read": lambda: measurement_store.read(db, "cell"),
        "Classify ML: read table": lambda: _call("io", "_read_db", db, ["cell"]),
        "Classify ML: merge object tables": lambda: _call(
            "io", "_read_and_merge_data", [db], ["cell", "nucleus"]),
        "Classify CV: crop loader": lambda: _call("crop_loader", "plates", db, crops),
        "Classify CV: labelled crops": lambda: _call(
            "training_basis", "labeled_crop_rows", db),
        "Image UMAP: merge cells": lambda: _call("io", "_read_and_merge_data", [db], ["cell"]),
        "Active learning: build_queue": lambda: _call(
            "active_learning", "build_queue", db, table=crops, key=key),
        "Agreement": lambda: _call("agreement", "annotation_columns", db, crops),
        "Plate View": plate_view,
        "Gates": gates,
        "Graph Builder": lambda: _call("qt.screens.graph_builder", "read_table", root, "cell"),
        "Image scatter": lambda: _call(
            "qt.screens.image_scatter", "load_scatter_frame", root, "cell"),
        "Column picker": picker,
        "Home card": lambda: _call("qt.widgets.home", "_easy_database_evidence", root),
        "Merge tables": lambda: _call("merge_tables", "mergeable_tables", db),
        "Derived tables": lambda: _call("derived_tables", "schemas", root),
        "Assay report": lambda: _call("assay_report", "db_object_tables", root),
        "Recruitment: field density": lambda: _call(
            "recruitment_confounders", "field_density", db),
        "Report": lambda: _call("report", "collect_report", project, search_journal=False),
        "Run comparison": lambda: _call("run_compare", "count_database", db),
        "Resume: finished fields": lambda: _call("resume", "completed_fields_in_db", db),
        "Lineage": lambda: _call("lineage", "read_object_tables", db),
        "Multi-database merge": lambda: _call("multi_database", "column_kinds", root, "cell"),
    }
    if crops == "ssCell_Crops":
        points["Crop images"] = lambda: crop_digest(project)
    if labelled:
        points["store: labels and training"] = opened(labels)
        points["Active learning: coverage"] = lambda: _call(
            "active_learning", "annotation_coverage", db, table=crops, key=key)
    return points


def failures(project, scratch, labelled):
    """``{entry point: error text}`` of the readers that raise on ``project``.

    A reader that unseals a sealed store is an error too, unless it is one of
    :data:`WRITES_ON_FIRST_USE`; the store is then sealed again for the next.
    """
    from spacr import store_seal

    project = str(project)
    root = os.path.join(project, "measurements")
    sealed = store_seal.is_sealed(root)
    found = {}
    for name, read in entry_points(project, str(scratch), labelled).items():
        forget()
        try:
            read()
        except Exception as error:
            found[name] = f"{type(error).__name__}: {error}"
        forget()
        if sealed and not store_seal.is_sealed(root):
            if name not in WRITES_ON_FIRST_USE:
                found[name] = "unsealed the store"
            store_seal.seal(root)
    return found
