"""Every later write to a sealed project gives what it gives an unsealed one (item 1259).

Two copies of one Make Masks and Measure project, one sealed, get the same
writes in the same order: labels added, changed and cleared, a second label
column, relationships, a gate, predictions, embeddings and a second Measure
run. After each write both open and hold the same tables. An OPS project is
run a second time over its sealed store.
"""
from __future__ import annotations

import os
import re
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("zarr")
pytest.importorskip("duckdb")

from spacr import store, store_seal
from tests import reader_entry_points as readers
from tests import test_embedder_1204 as embed
from tests import test_ops_ome_zarr_defaults_986 as ops_defaults
from tests import test_ops_phenotype_run_v2 as ops_run
from tests import test_project_layout_v2_ops as ops_layout
from tests import test_v2_classic_mask_measure_writes_no_npy as classic_run
from tests.layout_equivalence import store_tables, text_column
from tests.test_every_reader_opens_a_sealed_project_1259 import SMALL, _store

yokogawa = classic_run.plate
fake_cellpose = classic_run.fake_cellpose
models = ops_run.models


def _labels(project, values, column="annotate"):
    from spacr.qt.screens import annotate

    db = os.path.join(project, "measurements", "measurements.db")
    table = readers.crop_table(project)
    annotate.ensure_annotation_column(db, column, table=table)
    rows = sorted(r[0] for r in annotate.fetch_page(db, column, 0, 8, table=table))
    writer = annotate.SaveWorker(db, column, table=table)
    writer.start()
    writer.submit(dict(zip(rows, values)))
    writer.stop()
    assert writer.last_error is None


def _clear(project):
    from spacr.qt.screens import annotate

    annotate.clear_column(os.path.join(project, "measurements", "measurements.db"),
                          "annotate", table=readers.crop_table(project))


def _relationships(project):
    from spacr import filters

    filters.write_relationships(os.path.join(project, "measurements", "measurements.db"))


def _gate(project):
    from spacr import filters

    db = os.path.join(project, "measurements", "measurements.db")
    frame = filters.read_identity(db, "cell")
    filters.export_gate(db, frame, np.arange(len(frame)) % 2 == 0, "bright",
                        object_type="cell")


def _predictions(project):
    from spacr.predictions import merge_prediction_results

    db = os.path.join(project, "measurements", "measurements.db")
    with store.open(_store(project)) as opened:
        crops = opened.query(table="png_list")
    results = pd.DataFrame({"png_path": crops["png_path"], "pred": np.arange(len(crops)) / 8})
    report = merge_prediction_results(results, db, {"cv_pred": ("pred", "REAL")},
                                      key="png_path", verbose=False)
    assert report is not None


def _embeddings(project):
    choice = embed.E.EmbedderChoice(
        "dinov3", channels=(0, 1), channel_scale=(300.0, 300.0), stains=("DNA", "GFP"))
    embed.E.write_embedding_table(_store(project), choice, embed._result(choice), embed._keys())


def _measure_again(project):
    classic_run._measure(project, crop_image_format="png", **SMALL)


WRITES = [("labels", lambda p: _labels(p, [1, 2, 1, 2])),
          ("edit", lambda p: _labels(p, [2, 1])),
          ("second column", lambda p: _labels(p, [1, 1, 2], "other")),
          ("clear", _clear), ("labels again", lambda p: _labels(p, [2])),
          ("relationships", _relationships), ("gate", _gate),
          ("predictions", _predictions), ("embeddings", _embeddings),
          ("second Measure run", _measure_again)]


def _content(project):
    """Every table and labelled view, without the time stamps of the writes."""
    readers.forget()
    tables = store_tables(project)
    with store.open(_store(project)) as opened:
        for name in ("png_list_labeled",):
            if name in opened.tables():
                tables[name] = opened.query(table=name).sort_values(
                    "png_path", ignore_index=True)
    found = {}
    for name, frame in tables.items():
        if name in RUN_TABLES:
            continue
        frame = frame.drop(columns=[c for c in frame if c in STAMPS])
        for column in frame:
            if text_column(frame[column]):
                frame[column] = [
                    re.sub(r"measure_run_[0-9a-f]{32}", "measure_run",
                           value.replace(str(project), "<project>"))
                    if isinstance(value, str) else value for value in frame[column]]
        found[name] = frame
    return found


STAMPS = ("created_utc", "run_id", "recorded_utc", "time", "timestamp", "saved_at")
RUN_TABLES = ("settings_history", "settings", "png_list_labeled__rows")


def test_every_later_write_gives_the_tables_of_an_unsealed_project(
        tmp_path, yokogawa, fake_cellpose):
    first = tmp_path / "first" / "p"
    first.parent.mkdir()
    shutil.copytree(yokogawa, first)
    classic_run._mask(first, "v2")
    classic_run._measure(first, crop_image_format="png", **SMALL)
    projects = {}
    for name in ("plain", "sealed"):
        projects[name] = str(tmp_path / name / "p")
        shutil.copytree(first, projects[name])
    store_seal.seal(_store(projects["sealed"]))
    for step, write in WRITES:
        for name, project in projects.items():
            readers.forget()
            write(project)
        plain, sealed = (_content(projects[n]) for n in ("plain", "sealed"))
        assert sorted(plain) == sorted(sealed), step
        for table in plain:
            pd.testing.assert_frame_equal(plain[table], sealed[table], obj=f"{step}: {table}")
        store_seal.seal(_store(projects["sealed"]))
        readers.forget()
    found = readers.failures(projects["sealed"], tmp_path, False)
    assert sorted(found) == sorted(readers.NOT_FROM_SEALING["classic"]), found


def test_a_second_ops_run_over_a_sealed_project_gives_the_same_project(tmp_path, models):
    """All phases again, then the aggregate alone: same tables, same crops, still readable.

    ``image_rows`` is left out: a resumed run empties it, sealed or not.
    """
    from spacr import ops_engine

    root = tmp_path / "ops"
    run = ops_layout._run(root, "v2", save_png=False)
    store_seal.seal(_store(run))
    before, crops = _content(run), readers.crop_digest(str(run))
    settings = {**ops_defaults._settings(root, False, True), "save_png": False,
                "output_layout": "v2"}
    settings.pop("ops_merged_root")
    for phases in (ops_run.FULL, ("aggregate", "ph_tables")):
        readers.forget()
        ops_engine.run_ops(settings, phases=phases)
        after = _content(run)
        assert sorted(before) == sorted(after)
        for table in sorted(set(before) - {"image_rows"}):
            pd.testing.assert_frame_equal(before[table], after[table], obj=f"{phases}: {table}")
        assert readers.crop_digest(str(run)) == crops
        store_seal.seal(_store(run))
