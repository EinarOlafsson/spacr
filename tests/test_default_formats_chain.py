"""The analysis chain on the default formats, from one measured project to the last reader.

spaCR 1.6.0.2 standard layout: fields and masks in ``fov.ome.zarr``,
measurements in the spacr store (Parquet + ``measurements/spacr.duckdb``),
object crops in ``crop.ome.zarr``. No ``.npy``, ``.npz``, PNG crop or
``measurements.db`` file is written.

The project is the golden fixture of :mod:`tests.test_golden_pipeline`
(twelve wells, 36 drawn cells), imported with its label images and measured
through :func:`spacr.external_masks.run_external_masks`. Every later step
reads what the step before wrote:

Measure -> Annotate (the Annotate screen's :class:`SaveWorker`, through the
store edit log) -> Classify ML (annotations and controls) -> Classify CV
(training set cut from the OME-Zarr crops, trained, applied, merged) ->
UMAP (with crop thumbnails) -> Graph builder.

Segmentation with Cellpose needs a GPU and is covered by
:mod:`tests.test_full_pipeline_e2e`, which runs Make Masks -> Measure ->
Annotate -> Classify CV on the same defaults.
"""
from __future__ import annotations

import os

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("torch")

from tests.test_golden_pipeline import CELLS_PER_WELL, WELLS, _import

N_CELLS = sum(CELLS_PER_WELL)
ANNOTATION = "annotate"


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    """The golden fixture imported and measured with the default settings."""
    root = tmp_path_factory.mktemp("default_chain")
    project = os.path.join(str(root), "project")
    result, _truth, _plan = _import(
        str(root), project, wells=WELLS, cells_per_well=CELLS_PER_WELL,
        extra={"crop_mode": ["cell"],
               "summarize_organelles_by": ["cell", "nucleus", "pathogen",
                                           "organelle"]})
    written = sorted(os.path.relpath(os.path.join(folder, name), project)
                     for folder, _dirs, files in os.walk(project)
                     for name in files
                     if name.endswith((".npy", ".npz", ".png", ".db", ".sqlite")))
    return {"project": project, "db": result.db_path, "written": written}


def _store_tables(db):
    """The table names of the project store."""
    from spacr import store

    with store.open(os.path.dirname(db)) as opened:
        return set(opened.tables())


def _score_table(db, column):
    """The one score table holding ``column``, as a DataFrame."""
    from spacr import store

    found = []
    with store.open(os.path.dirname(db)) as opened:
        for name in sorted(opened.tables()):
            if name.startswith("score__"):
                frame = opened.query(table=name)
                if column in frame.columns:
                    found.append(frame)
    assert len(found) == 1, f"{len(found)} score tables hold {column!r}"
    return found[0]


@pytest.fixture(scope="module")
def annotated(measured):
    """Half the crops labelled 1 and half 2 through the Annotate screen's writer."""
    from spacr.qt.annotate_engine import SaveWorker, ensure_annotation_column
    from spacr.tabular import read_table

    db = measured["db"]
    crops = read_table(db, table="ssCell_Crops")
    ensure_annotation_column(db, ANNOTATION, table="ssCell_Crops")
    worker = SaveWorker(db, ANNOTATION, table="ssCell_Crops")
    worker.start()
    worker.submit({key: (1 if index % 2 else 2)
                   for index, key in enumerate(crops["objectID"])})
    worker.stop(wait=True)
    assert worker.last_error is None, worker.last_error
    return measured


def test_measure_writes_only_the_default_formats(measured):
    """fov.ome.zarr, crop.ome.zarr and the store; no npy, npz, png or SQLite measurement file."""
    project = measured["project"]
    for name in ("fov.ome.zarr", "crop.ome.zarr"):
        assert os.path.isdir(os.path.join(project, name)), name
    assert os.path.isfile(os.path.join(project, "measurements", "spacr.duckdb"))
    for legacy in ("merged", "stack", "masks"):
        assert not os.path.exists(os.path.join(project, legacy)), legacy
    assert measured["written"] == ["artifacts.db"]
    from spacr.crop_store import _read_crop_index

    index = _read_crop_index(project)
    assert len(index[index["object_type"] == "cell"]) == N_CELLS


def test_annotate_labels_reach_the_labeled_crop_view(annotated):
    """The edit log carries all 36 labels onto ``ssCell_Crops_labeled``."""
    from spacr.training_basis import labeled_crop_rows

    rows = labeled_crop_rows(annotated["db"], "cell")
    assert len(rows) == N_CELLS
    counts = rows[ANNOTATION].value_counts().to_dict()
    assert counts == {1: N_CELLS // 2, 2: N_CELLS // 2}


def test_ml_on_annotations_scores_every_crop(annotated):
    """Classify ML trains on the crop labels and its scores join all 36 cells."""
    from spacr.classify import classify

    classify({"classifier_family": "ml", "src": annotated["project"],
              "tables": ["cell"], "annotation_column": ANNOTATION,
              "dataset_mode": "annotation", "channel_of_interest": 1,
              "positive_control_id": None, "negative_control_id": None,
              "model_type_ml": "logistic_regression", "n_repeats": 2,
              "heatmap_feature": "predictions", "n_jobs": 1,
              "verbose": False, "cross_validation_enabled": False, "plot": False})
    scores = _score_table(annotated["db"], "predictions")
    assert len(scores) == N_CELLS
    assert scores["predictions"].notna().all()


def test_cv_trains_on_ome_zarr_crops_and_scores_every_crop(annotated):
    """Classify CV cuts its training set from crop.ome.zarr and merges 36 scores."""
    from spacr.classify import classify

    project = annotated["project"]
    classify({"classifier_family": "cv", "src": project,
              "annotation_column": ANNOTATION, "epochs": 1,
              "model_type": "custom", "image_size": 32, "batch_size": 8,
              "train": True, "test": False, "apply_model_to_dataset": True,
              "n_jobs": 0, "gradient_accumulation": False,
              "custom_model": False, "train_DL_model": True,
              "generate_training_dataset": True, "verbose": False})
    scores = _score_table(annotated["db"], "cv_predictions")
    assert len(scores) == N_CELLS
    assert scores["pred"].between(0, 1).all()
    tars = [name for _folder, _dirs, files in os.walk(
        os.path.join(project, "datasets")) for name in files
        if name.endswith(".tar")]
    assert tars


def test_umap_reads_the_measurements_and_the_crops(annotated):
    """generate_image_umap embeds all 36 cells and draws their OME-Zarr crops."""
    from spacr.core import generate_image_umap

    embedded = generate_image_umap({
        "src": annotated["project"], "tables": ["cell"], "row_limit": 1000,
        "n_neighbors": 5, "plot_images": True, "save_figure": False,
        "verbose": False, "n_jobs": 1, "smoothing": 1, "filter_by": None,
        "reduction_method": "pca", "clustering": "kmeans", "n_clusters": 2,
        "min_samples": 2})
    assert len(embedded) == N_CELLS


def test_graph_builder_reads_every_table(annotated):
    """The Graph builder lists the store tables and reads all 36 cells."""
    from spacr.qt.screens.graph_builder import read_table, table_names

    names = table_names(annotated["db"])
    assert {"cell", "ssCell_Crops"} <= set(names)
    assert len(read_table(annotated["db"], "cell")) == N_CELLS
    assert "png_list" not in _store_tables(annotated["db"])
