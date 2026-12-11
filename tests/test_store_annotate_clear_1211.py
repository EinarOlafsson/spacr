"""Item 1211: Annotate in a store project withdraws the last label of a well through the edit log.

The engine save worker writes labels as edits (:func:`spacr.store.journal`),
not as replaced table parts, so the no-silent-null guard of
:func:`spacr.store.register` does not apply to it. A withdrawn label (``None``)
is stored as null, also when it was the only label of its well, and survives
:func:`spacr.store.compact`.
"""
from __future__ import annotations

import pytest

pytest.importorskip("zarr")
pytest.importorskip("duckdb")

from spacr import store  # noqa: E402
from tests.test_crop_index_no_mirror_1084 import store_project  # noqa: E402,F401


def _save(db, batch):
    from spacr.qt import annotate_engine as engine

    worker = engine.SaveWorker(db, "annotation", table="ssCell_Crops")
    worker.start()
    worker.submit(batch)
    worker.stop(wait=True)
    assert worker.last_error is None, worker.last_error


def _labels(project):
    with store.open(str(project / "measurements")) as opened:
        found = opened.query(table="ssCell_Crops_labeled")
    return found.set_index("object_id")["annotation"].dropna().to_dict()


def test_withdrawing_the_only_label_of_a_well_is_stored_as_null(store_project):
    from spacr.qt import annotate_engine as engine

    project, rows = store_project
    db = str(project / "measurements" / "measurements.db")
    engine.ensure_annotation_column(db, "annotation", table="ssCell_Crops")
    key = sorted(rows["crop_key"])[0]
    _save(db, {key: 1})
    assert _labels(project) == {key: 1}
    _save(db, {key: None})
    assert _labels(project) == {}
    store.compact(str(project / "measurements"))
    assert _labels(project) == {}
    assert dict(engine.class_counts(db, "annotation", table="ssCell_Crops")) == {}
