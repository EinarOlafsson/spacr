"""The classic analysis modules on an OPS project (train 1673).

The project is written by the OPS engine itself (:mod:`tests.ops_project`):
the store's ``cell``, ``nucleus`` and ``cytoplasm`` tables, keyed by plate,
well, field and an integer ``object_key``, and the crop index. The modules
were written for Measure's tables. Each test runs one module on a copy of
that project and checks what it gives against the store.
"""
from __future__ import annotations

import os
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("torch")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  # noqa: E402

from spacr import measurement_store as ms  # noqa: E402
from spacr import store  # noqa: E402
from tests.ops_project import write_ops_project  # noqa: E402

TABLES = ["cell", "nucleus", "cytoplasm"]
FACTS = {"ops_object_id", "object_id", "objectID", "mitotic", "owned", "rescue_source_field",
         "rescue_source_label", "rescue_clipped_fraction", "object_key", "parent_cell_key"}
N = 64
UMAP = {"n_neighbors": 5, "n_jobs": 1, "reduction_method": "pca", "clustering": "kmeans",
        "min_samples": 2, "save_figure": False, "verbose": False}
ML = {"classifier_family": "ml", "dataset_mode": "metadata", "location_column": "gene",
      "positive_control_id": "GENE2", "channel_of_interest": None, "tables": TABLES,
      "model_type_ml": "logistic_regression", "n_repeats": 2, "n_jobs": 1, "verbose": False,
      "cross_validation_enabled": False, "heatmap_feature": "predictions", "min_cells_per_well": 1}


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    """The project once, never changed by a test."""
    with pytest.MonkeyPatch.context() as patch:
        return write_ops_project(tmp_path_factory.mktemp("ops"), patch)


@pytest.fixture
def project(written, tmp_path):
    """A copy of the project for one test."""
    target = tmp_path / "project"
    shutil.copytree(written, target)
    ms.forget_sessions()
    store.release_shared()
    yield str(target)
    plt.close("all")


def _db(project):
    return os.path.join(project, "measurements", "measurements.db")


def _stored(project, table):
    with store.open(os.path.join(project, "measurements")) as opened:
        return opened.query(table=table).set_index("prcfo").sort_index()


def _label(project):
    """Labels 1 for the two non-targeting cells of a field and 2 for the others."""
    from spacr.qt.annotate_engine import SaveWorker, ensure_annotation_column
    from spacr.tabular import read_table

    crops = read_table(_db(project), table="ssCell_Crops", report=None)
    keys = crops["objectID" if "objectID" in crops else "object_id"].astype(str)
    labels = {key: 1 if int(key.rsplit("_o", 1)[1]) < 3 else 2 for key in keys}
    ensure_annotation_column(_db(project), "annotate", table="ssCell_Crops")
    worker = SaveWorker(_db(project), "annotate", table="ssCell_Crops")
    worker.start()
    worker.submit(labels)
    worker.stop(wait=True)
    assert worker.last_error is None, worker.last_error
    return labels


def _ml(project, **settings):
    from spacr.classify import classify

    out = classify({**ML, "src": project, **settings})[0]
    out = out if isinstance(out[0], pd.DataFrame) else out[0]
    return out[0], out[9]


# ------------------------------------------------------------- the tables

def test_every_shared_reader_gives_the_cells_their_own_values(project, capsys):
    from spacr.io import _read_and_join_tables, _read_and_merge_data

    merged, _ = _read_and_merge_data([_db(project)], TABLES)
    joined = _read_and_join_tables(_db(project), TABLES).set_index("prcfo").sort_index()
    said = capsys.readouterr().out
    assert said.count("4 of 64 cells have no genotype") == 2
    merged = merged.sort_index()
    for table in TABLES:
        stored = _stored(project, table)
        assert list(merged.index) == list(joined.index) == list(stored.index)
        for frame in (merged, joined):
            assert np.allclose(frame[f"{table}_area"], stored[f"{table}_area"])
    cell = _stored(project, "cell")
    for frame in (merged, joined):
        assert frame["gene"].equals(cell["gene"]) and frame["sgRNA"].equals(cell["sgRNA"])
        assert (frame["plateID"] == "P_1").all()
        assert (frame["prcf"] + "_o" + cell["object_label"].astype(str) == frame.index).all()
        assert not {"object_key", "parent_cell_key"} & set(frame.columns)
        assert not [c for c in frame.columns if c.endswith(("_x", "_y"))
                    and not c.endswith(("centroid_x", "centroid_y"))]


def test_sql_readers_see_the_same_columns(project):
    connection = ms.connect(_db(project), readonly=True)
    frame = pd.read_sql_query("SELECT * FROM nucleus", connection).set_index("prcfo").sort_index()
    read = ms.read(_db(project), "nucleus").set_index("prcfo").sort_index()
    assert set(frame.columns) == set(read.columns)
    for name in ("plateID", "prc", "prcf", "cell_id"):
        assert list(frame[name]) == list(read[name])


def test_large_object_keys_are_chosen_exactly(tmp_path, monkeypatch):
    """From well E12 on an object_key does not fit in a float64."""
    from spacr.core import _umap_rows_to_read
    from spacr.io import _read_and_join_tables

    project = write_ops_project(tmp_path / "far", monkeypatch, wells=("P23", "P24"), sites=(0, 1))
    keys = _stored(project, "cell")["object_key"]
    assert (keys > 2 ** 53).all()
    rows = _umap_rows_to_read([_db(project)], {"row_limit": 5})
    joined = _read_and_join_tables(_db(project), TABLES, **rows[_db(project)])
    assert len(joined) == 5 and joined["nucleus_area"].notna().all()
    assert all(str(key) in rows[_db(project)]["where"] for key in keys[joined["prcfo"]])


# ------------------------------------------------------------- Image UMAP

def test_image_umap_with_its_default_tables_and_channel(project):
    from spacr.core import generate_image_umap

    embedded = generate_image_umap({**UMAP, "src": project})
    assert len(embedded) == N
    assert embedded["gene"].isna().sum() == 4


def test_image_umap_colours_by_gene_and_excludes_genes(project):
    from spacr.core import generate_image_umap

    embedded = generate_image_umap({**UMAP, "src": project, "tables": TABLES, "filter_by": None,
                                    "color_by": "gene", "row_limit": 20,
                                    "exclude_rows": {"gene": ["GENE1"]}})
    assert len(embedded) == 20
    assert "GENE1" not in set(embedded["gene"])


def test_a_row_limit_reads_only_the_chosen_cells(project, monkeypatch):
    from spacr import core, io

    read = []
    real = io._read_and_join_tables

    def counted(*args, **kwargs):
        frame = real(*args, **kwargs)
        read.append(len(frame))
        return frame

    monkeypatch.setattr(io, "_read_and_join_tables", counted)
    core.generate_image_umap({**UMAP, "src": project, "tables": TABLES, "plot_images": False,
                              "row_limit": 12})
    assert read == [12]


def test_cells_without_a_crop_stay_in_the_embedding_and_are_counted(tmp_path, monkeypatch, capsys):
    from spacr.core import generate_image_umap
    from spacr.io import _ome_crop_rows

    project = write_ops_project(tmp_path / "few", monkeypatch, wells=("A1", "A2"), sites=(0, 1),
                                ops_crop_per_guide=1, ops_crop_all_nt=False)
    crops = len(_stored(project, "crop_index"))
    assert 0 < crops < 16
    capsys.readouterr()
    embedded = generate_image_umap({**UMAP, "src": project, "tables": TABLES, "plot_images": True,
                                    "plot_cluster_grids": True})
    assert len(embedded) == 16
    assert f"{16 - crops} of 16 cells have no crop" in capsys.readouterr().out
    assert len(_ome_crop_rows(_db(project), "cell")) == crops
    assert f"{16 - crops} of 16 cells have no crop" in capsys.readouterr().out


# ------------------------------------------------------------- Classify

def test_genes_are_classes_and_non_targeting_is_the_default_control(project, capsys):
    scored, features = _ml(project)
    said = capsys.readouterr().out
    assert "non-targeting value(s) are the negative class: nontargeting" in said
    assert "4 of 64 cells have no genotype" in said
    assert len(scored) == N and scored["predictions"].notna().all()
    assert features and not FACTS & set(features)
    used = scored[scored["data_usage"] != "not_used"]
    assert set(used["gene"]) == {"nontargeting", "GENE2"}
    sides = used.groupby(["rowID", "columnID"])["data_usage"].nunique()
    assert (sides == 1).all()
    with store.open(os.path.join(project, "measurements")) as opened:
        crops = opened.query(table="ssCell_Crops_labeled").set_index("prcfo")
    assert (crops["predictions"].reindex(scored.index).to_numpy() == scored["predictions"]).all()


def test_guides_are_classes_and_a_guide_stays_on_one_side(project):
    scored, _ = _ml(project, location_column="sgRNA", positive_control_id="TTTTTTTT",
                    negative_control_id=["AAAATTTT", "CCCCTTTT"])
    assert set(scored.loc[scored["data_usage"] != "not_used", "sgRNA"]) == {
        "AAAATTTT", "CCCCTTTT", "TTTTTTTT"}
    scored, _ = _ml(project, positive_control_id=["GENE1", "GENE2"], cv_group_column="sgRNA")
    guides = _stored(project, "cell")["sgRNA"].reindex(scored.index)
    used = scored["data_usage"] != "not_used"
    assert (scored[used].groupby(guides[used])["data_usage"].nunique() == 1).all()
    assert set(scored["data_usage_group_by"]) == {"sgRNA"}


@pytest.mark.parametrize("channel, name", [(0, "dapi"), ("channel_1", "gfp"), (2, "af750")])
def test_a_channel_number_selects_the_named_channel(project, channel, name):
    _, features = _ml(project, channel_of_interest=channel)
    assert features and all(f"_{name}_" in feature for feature in features)


def test_a_channel_the_project_lacks_names_the_ones_it_has(project):
    with pytest.raises(ValueError, match=r"channel_0 \(dapi\), channel_1 \(gfp\), channel_2"):
        _ml(project, channel_of_interest=3)


def test_a_screen_that_does_not_fit_in_memory_trains_on_the_classes_first(project, monkeypatch, capsys):
    from spacr import resource_log

    width = sum(len(_stored(project, table).columns) + 1 for table in TABLES)
    monkeypatch.setattr(resource_log, "_ram_snapshot", lambda *_: (int(50.5 * width * 64), 1 << 40))
    scored, _ = _ml(project)
    said = capsys.readouterr().out
    assert "64 cells do not fit in the free memory" in said
    assert (scored["data_usage"] != "not_used").sum() == 44
    assert 44 <= len(scored) < N


def test_annotated_crops_train_the_tabular_classifier(project):
    _label(project)
    scored, _ = _ml(project, dataset_mode="annotation", annotation_column="annotate",
                    positive_control_id=None, negative_control_id=None)
    assert len(scored) == N and (scored["data_usage"] != "not_used").all()


def test_image_classes_by_gene_keep_the_guide_of_every_crop(project):
    from spacr.classifier_evaluation import _crop_metadata_values
    from spacr.io import generate_training_dataset

    train, test = generate_training_dataset({
        "src": project, "dataset_mode": "metadata", "metadata_type_by": "gene",
        "class_metadata": ["nontargeting", "GENE2"], "tables": ["cell"], "test_split": 0.25,
        "balance_to_smallest": False})
    index = pd.read_csv(os.path.join(os.path.dirname(train), "crop_index.csv"))
    assert index.groupby("class").size().to_dict() == {"GENE2": 16, "nontargeting": 28}
    assert (index["gene"] == index["class"]).all()
    assert index.groupby("well")["split"].nunique().eq(1).all()
    guides = _crop_metadata_values(
        [os.path.join(train, name) for name in index["crop_name"]], "sgRNA")
    assert list(guides) == list(index["sgRNA"])


def test_image_scores_reach_the_cells_of_a_plate_with_an_underscore(project):
    from spacr.io import _ome_crop_rows, crop_refs_for_rows, open_crop_source
    from spacr.predictions import merge_cv_predictions

    rows = _ome_crop_rows(_db(project), "cell")
    source = open_crop_source({"crop_source": "ome-zarr"}, project)
    names = [ref.name for ref in crop_refs_for_rows(source, rows, "cell")]
    score = np.linspace(0, 1, N)
    report = merge_cv_predictions(pd.DataFrame({
        "path": names, "pred": score, "cv_predictions": (score > 0.5).astype(int)}), _db(project))
    assert report.matched_rows == N
    with store.open(os.path.join(project, "measurements")) as opened:
        got = opened.query(table="ssCell_Crops_labeled").set_index("prcfo")["pred"]
    assert np.allclose(got.reindex(rows["prcfo"]), score)


def test_scores_that_match_no_crop_are_reported_not_raised(project):
    from spacr.predictions import merge_cv_predictions

    report = merge_cv_predictions(pd.DataFrame({
        "path": ["other_A1_1_1.png"], "pred": [0.5], "cv_predictions": [1]}), _db(project))
    assert report.matched_rows == 0


# ------------------------------------------------------------- Annotate

def test_retrain_scores_every_crop(project):
    from spacr.active_learning import learning_curve, retrain_round

    _label(project)
    result = retrain_round(_db(project), "annotate", table="ssCell_Crops", key="object_id",
                           image_type="cell")
    assert result.n_labels == N and result.scored == N
    assert any("split_by=well" in note for note in result.notes)
    assert len(learning_curve(_db(project), "annotate")) == 1


def test_retrain_keeps_the_labelled_crops_when_memory_is_short(project, monkeypatch):
    from spacr import active_learning, resource_log

    labels = _label(project)
    keep = [key for key in labels if "_f0_" in key]
    width = sum(len(_stored(project, table).columns) + 1 for table in TABLES)
    monkeypatch.setattr(resource_log, "_ram_snapshot", lambda *_: (int(30.5 * width * 64), 1 << 40))
    features = active_learning._round_features(_db(project), "ssCell_Crops", "object_id", keep=keep)
    assert set(keep) <= set(features.index) and len(features) < N


@pytest.mark.parametrize("unlabelled", [False, True])
def test_like_this_finds_crops(project, unlabelled):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from spacr.qt.screens.annotate import _SimilarityWorker

    app = QApplication.instance() or QApplication([])
    labels = _label(project)
    query = list(labels)[3]
    worker = _SimilarityWorker(_db(project), "cell", query, k=8, annotation_column="annotate",
                               png_table="ssCell_Crops", unlabelled_only=unlabelled)
    done, failed = [], []
    worker.done.connect(done.append)
    worker.failed.connect(failed.append)
    worker.run()
    app.processEvents()
    assert not failed, failed
    hits = done[0]["hits"]
    assert len(hits) == (0 if unlabelled else 8)
    assert query not in set(hits["key"]) and set(hits["key"]) <= set(labels)


# ------------------------------------------------------------- the others

@pytest.mark.parametrize("module, name", [
    ("spacr.submodules", "analyze_recruitment"), ("spacr.submodules", "analyze_invasion"),
    ("spacr.submodules", "analyze_replication"), ("spacr.host_pathogen", "analyze_host_pathogen")])
def test_parasite_modules_say_why_they_do_not_apply(project, module, name):
    import importlib

    with pytest.raises(ValueError, match="is an OPS project without a pathogen table"):
        getattr(importlib.import_module(module), name)({"src": project})


def test_regression_says_that_the_guide_of_every_cell_is_known(project):
    from spacr.ml import perform_regression

    with pytest.raises(ValueError, match="the guide of every cell is known"):
        perform_regression({"score_data": _db(project), "count_data": _db(project),
                            "dependent_variable": "cell_area"})


def test_the_anndata_export_keeps_the_genotype_beside_the_measurements(project):
    from spacr.anndata_export import build_anndata

    pytest.importorskip("anndata")
    adata, _report = build_anndata(_db(project))
    assert adata.n_obs == N and {"gene", "sgRNA"} <= set(adata.obs.columns)
    assert not FACTS & set(adata.var_names)


def test_graph_builder_gets_the_plate_and_keeps_the_store_keys(project):
    from spacr.qt.screens.graph_builder import read_table

    frame = read_table(_db(project), "nucleus")
    assert len(frame) == N and {"plateID", "prcf", "cell_id", "object_key"} <= set(frame.columns)


def test_the_settings_check_finds_the_store(project):
    from spacr.validate import _inventory

    assert _inventory(project, {}, "umap").db_exists


# ------------------------------------------------------------- other projects

def test_a_table_measure_wrote_is_returned_untouched():
    from spacr.utils import _named_channels, feature_columns

    frame = pd.DataFrame({"prcfo": ["p_r1_c1_f1_o1"], "plateID": ["p"], "rowID": ["r1"],
                          "columnID": ["c1"], "fieldID": ["f1"], "object_label": [1],
                          "gene": ["a"], "sgRNA": ["b"], "owned": [1]})
    assert ms._ops_shape(frame) is frame
    columns = ["cell_channel_0_mean_intensity", "cell_channel_1_mean_intensity", "cell_area"]
    assert _named_channels(columns) == []
    assert feature_columns(columns, 1) == [columns[1]]
