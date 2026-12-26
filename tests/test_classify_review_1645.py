"""Classification: class order, held-out data and crop identity survive every run pattern.

Each test builds a small synthetic project and checks a result that an
ordinary run gave wrongly without an error: a class order that is not
alphabetical, a model trained on some of the colour planes, plates with
different annotated classes, a held-out plate with cross-validation on, and
repeated or partial runs into one folder.
"""
from __future__ import annotations

import os
import random
import sqlite3
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  # noqa: E402

from spacr import deep_spacr as D  # noqa: E402
from spacr import embedding_profiles as EP  # noqa: E402
from spacr import io as IO  # noqa: E402
from spacr import ml as ML  # noqa: E402
from tests.test_embedding_profiles_896 import _cells, _encoder, _plate  # noqa: E402
from tests.test_io_dataset_builders import _col, _counts, _gtd, _png_src  # noqa: E402
from tests.test_multiclass_ml_scores import COMMON, FEATURES  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    """Keep every test on the CPU and close its figures."""
    import spacr.accelerator as accelerator

    monkeypatch.setattr(accelerator, "_CACHED", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    yield
    plt.close("all")


def _png(path, rgb):
    """One 8 x 8 crop of a single colour."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((8, 8, 3), rgb, np.uint8)).save(path)
    return str(path)


class _RedMinusBlue(torch.nn.Module):
    """A single-logit model that reads the blue plane, so an unmasked one shows."""

    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return (x[:, 0].mean(dim=(1, 2)) - 3 * x[:, 2].mean(dim=(1, 2)) + self.bias)[:, None]


def _train(src, dst, classes, monkeypatch, *, epochs=1, seen=None, loss_type="ce"):
    """Train a two-class linear head on ``src/train`` for ``epochs`` epochs."""
    import spacr.utils as U

    def choose(*args, num_classes=2, **kwargs):
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(192, num_classes))
        model.num_classes = num_classes
        return model

    real = U.build_loss

    def build(**kwargs):
        if seen is not None:
            seen.append(kwargs.get("class_counts"))
        return real(**kwargs)

    monkeypatch.setattr(U, "choose_model", choose)
    monkeypatch.setattr(U, "build_loss", build)
    train, _, _ = IO.generate_loaders(str(src), mode="train", image_size=8, batch_size=4,
                                      classes=classes, n_jobs=0)
    return D.train_model(str(src), str(dst), "tiny", train, epochs=epochs, num_classes=len(classes),
                         image_size=8, tensorboard=False, classes=classes, loss_type=loss_type,
                         label_smoothing=0.0, write_card=False)


def test_a_class_order_that_is_not_alphabetical_reaches_the_model_file(tmp_path, monkeypatch):
    for i in range(6):
        _png(tmp_path / "train" / "wt" / f"plate1_A0{i + 1}_1_1.png", (200, 0, 0))
    for i in range(2):
        _png(tmp_path / "train" / "ko" / f"plate1_B0{i + 1}_1_1.png", (0, 200, 0))
    counts = []
    _, path = _train(tmp_path, tmp_path / "out", ["wt", "ko"], monkeypatch, seen=counts,
                     loss_type="ce_weighted")
    assert counts[0].tolist() == [6, 2]
    assert torch.load(path, weights_only=False)["classes"] == ["wt", "ko"]
    history = pd.read_csv(tmp_path / "out" / "train.csv")
    assert history["n_wt"].tolist() == [6] and history["n_ko"].tolist() == [2]


def test_class_counts_of_an_indexed_dataset_come_from_its_index(tmp_path):
    from spacr.utils import estimate_class_counts

    for name in ("a", "b"):
        (tmp_path / "train" / name).mkdir(parents=True)
    pd.DataFrame([{"source_kind": "png", "source": ".", "class": label, "split": split,
                   "crop_name": f"plate1_A01_1_{i}.png", "legacy_path": "x.png"}
                  for i, (label, split) in enumerate([("a", "train")] * 5 + [("b", "train")] * 2
                                                     + [("b", "test")] * 3)]).to_csv(
        tmp_path / "crop_index.csv", index=False)
    counts = estimate_class_counts(None, 2, src=str(tmp_path / "train"), classes=["b", "a"])
    assert counts.tolist() == [2, 5]


def test_a_fresh_training_run_does_not_append_to_the_last_runs_curves(tmp_path, monkeypatch):
    for name in ("a", "b"):
        for i in range(2):
            _png(tmp_path / "train" / name / f"plate1_{name.upper()}0{i + 1}_1_1.png", (200, 0, 0))
    for _ in range(2):
        _train(tmp_path, tmp_path / "out", ["a", "b"], monkeypatch, epochs=2)
    assert pd.read_csv(tmp_path / "out" / "train.csv")["epoch"].tolist() == [1, 2]


def _red_model(path):
    """A saved :class:`_RedMinusBlue`."""
    torch.save(_RedMinusBlue(), str(path))
    return str(path)


@pytest.mark.parametrize("route", ["folder", "tar"])
def test_planes_the_model_was_not_trained_on_are_zero_at_inference(tmp_path, monkeypatch, route):
    crop = _png(tmp_path / "crops" / "plate1_A01_1_1.png", (200, 100, 250))
    model_path = _red_model(tmp_path / "m.pth")
    metadata = {"preprocessing": {"crop_loading_policy": "declared_uint8_v1", "image_size": 8,
                                  "contract_version": 1, "selected_channels": [1],
                                  "mean": None, "std": None}}
    monkeypatch.setattr(D, "_load_inference_model",
                        lambda path, device: (_RedMinusBlue().eval(), metadata))
    if route == "folder":
        out = D.apply_model(str(tmp_path / "crops"), model_path, image_size=8, normalize=False,
                            n_jobs=0)
    else:
        tar_path = tmp_path / "crops.tar"
        with tarfile.open(tar_path, "w") as tar:
            tar.add(crop, arcname=os.path.basename(crop))
        out = D.apply_model_to_tar({"tar_path": str(tar_path), "model_path": model_path,
                                    "image_size": 8, "batch_size": 1, "normalize": False,
                                    "n_jobs": 0, "verbose": False, "score_threshold": 0.5})
    assert out["pred"].iloc[0] == pytest.approx(1 / (1 + np.exp(-200 / 255)), abs=1e-5)


def test_activation_maps_zero_a_plane_before_normalising_it(tmp_path, monkeypatch):
    crop = _png(tmp_path / "plate1_A01_1_1.png", (200, 100, 250))
    seen = {}

    class Stop(Exception):
        """Ends the run once the transform is known."""

    def dataset(path, transform=None, **kwargs):
        seen["planes"] = transform(Image.open(crop))[:, 0, 0].tolist()
        raise Stop

    monkeypatch.setattr(IO, "TarImageDataset", dataset)
    monkeypatch.setattr(D, "_load_inference_model", lambda path, device: (_RedMinusBlue(), {}))
    tar_path = tmp_path / "datasets" / "x.tar"
    tar_path.parent.mkdir()
    tarfile.open(tar_path, "w").close()
    with pytest.raises(Stop):
        D.generate_activation_map({"dataset": str(tar_path), "model_type": "maxvit",
                                   "model_path": _red_model(tmp_path / "m.pth"), "image_size": 8,
                                   "channels": [1], "normalize_input": True, "cam_type": "saliency_image"})
    assert seen["planes"] == pytest.approx([2 * 200 / 255 - 1, -1, -1], abs=1e-6)


def test_scoring_a_second_folder_keeps_the_first_folders_results(tmp_path):
    model_path = _red_model(tmp_path / "m.pth")
    for name in ("one", "two"):
        _png(tmp_path / name / f"plate1_A01_1_{len(name)}.png", (200, 100, 250))
        D.apply_model(str(tmp_path / name), model_path, image_size=8, n_jobs=0)
    paths = pd.concat(pd.read_csv(p) for p in tmp_path.glob("*_test_result.csv"))["path"]
    assert {Path(p).parent.name for p in paths} == {"one", "two"}


def test_plates_with_different_annotated_classes_keep_their_labels(tmp_path):
    first = _png_src(tmp_path / "A", n=20, prefix="a", extra_cols={"call": [1] * 10 + [2] * 10})
    second = _png_src(tmp_path / "B", n=20, prefix="b", extra_cols={"call": [2] * 10 + [np.nan] * 10})
    train, test = IO.generate_training_dataset(_gtd(
        [first, second], dataset_mode="annotation", annotation_columns=["call"],
        balance_to_smallest=False))
    assert {k: sum(v) for k, v in _counts(train, test).items()} == {"call_1": 10, "call_2": 20}


@pytest.mark.parametrize("settings", [
    dict(dataset_mode="metadata", classes={"pos": {"column": "columnID", "value": "c2"},
                                           "neg": {"column": "columnID", "value": "c1"}}),
    dict(dataset_mode="annotation", classes={"pos": {"column": "call", "value": 2},
                                             "neg": {"column": "call", "value": 1}}),
    dict(dataset_mode="annotation", classes={"pos": {"column": "call", "value": 2},
                                             "neg": {"column": "other", "value": 1}}),
    dict(dataset_mode="annotation", classes={"pos": {"column": "single", "value": 2},
                                             "neg": {"random_complement": True}}),
], ids=["metadata", "annotation", "two-columns", "random-rest"])
def test_classes_named_in_the_editor_train_on_the_folders_that_were_generated(tmp_path, settings):
    from spacr.settings import deep_spacr_defaults

    call = [1] * 10 + [2] * 10 + [3] * 10
    src = _png_src(tmp_path / "A", n=30, extra_cols={
        "call": call, "other": [1 if v == 1 else None for v in call],
        "single": [2 if v == 2 else None for v in call]})
    settings = deep_spacr_defaults({"src": src, "test_split": 0.2, "path_string": "cell_png",
                                    "crop_source": "png", **settings})
    train, _ = IO.generate_training_dataset(settings)
    classes = D._class_folder_names(settings)
    assert classes == ["pos", "neg"]
    loader, _, _ = IO.generate_loaders(os.path.dirname(train), classes=classes, image_size=8)
    positive = {i for i in range(30) if (_col(i) == 2 if settings["dataset_mode"] == "metadata"
                                         else 10 <= i < 20)}
    for name, label in zip(loader.dataset.filenames, loader.dataset.labels):
        number = int(Path(name).stem.rsplit("_o", 1)[1]) - 1
        assert (label == 0) == (number in positive), name


def test_two_plates_of_one_name_keep_all_their_crops(tmp_path):
    sources = [_png_src(tmp_path / name, n=20) for name in ("A", "B")]
    train, test = IO.generate_training_dataset(_gtd(sources, class_metadata=[["c1"], ["c2"]],
                                                    metadata_type_by="columnID"))
    assert {k: sum(v) for k, v in _counts(train, test).items()} == {"c1": 20, "c2": 20}


def test_a_crop_listed_twice_is_written_once(tmp_path):
    items = [_png(tmp_path / "s" / f"plate1_{w}_1_1.png", (9, 9, 9))
             for w in ("A01", "A02", "B01", "B02")]
    train, test = IO.generate_dataset_from_lists(
        str(tmp_path / "d"), [items[:2] + items[:1], items[2:]], ["a", "b"], test_split=0.5)
    assert {k: sum(v) for k, v in _counts(train, test).items()} == {"a": 2, "b": 2}


def test_a_repeated_crop_name_in_a_tar_never_names_another_object(tmp_path):
    from spacr.predictions import crop_name_metadata

    items = [_png(tmp_path / plate / "plate1_A01_1_7.png", (9, 9, 9)) for plate in ("x", "y")]
    IO._write_crop_tar(items, str(tmp_path / "t.tar"))
    names = [m for m in tarfile.open(tmp_path / "t.tar").getnames() if m.endswith(".png")]
    assert len(names) == 2
    assert set(crop_name_metadata(names)["prcfo"]) == {"plate1_r1_c1_f1_o7"}


def test_a_third_dataset_tar_of_one_day_does_not_replace_the_second(tmp_path):
    src = _png_src(tmp_path / "A", n=4)
    made = []
    for _ in range(3):
        random.seed(42)
        made.append(IO.generate_dataset({"src": src, "experiment": "e", "file_metadata": "cell_png",
                                         "crop_source": "png", "n_jobs": 1}))
    assert len(set(made)) == 3


def test_training_crops_of_any_class_are_removed_from_the_screen_scores(tmp_path):
    datasets = tmp_path / "datasets"
    names = [f"plate1_A0{i}_1_1.png" for i in range(1, 5)]
    for name, label in zip(names[:2], ("c1", "c2")):
        _png(datasets / "training" / "train" / label / name, (1, 1, 1))
    pd.DataFrame({"path": names, "pred": [.1, .2, .3, .4], "plateID": "plate1", "rowID": "r1",
                  "columnID": ["c1", "c2", "c1", "c2"], "fieldID": "f1"}).to_csv(
        datasets / "scores.csv", index=False)
    D.annotate_filter_vision({"src": str(datasets / "scores.csv"), "cells": ["HeLa"],
                              "cell_loc": None, "pathogens": None, "pathogen_loc": None,
                              "treatments": None, "treatment_loc": None, "filter_column": None,
                              "upper_threshold": 1, "lower_threshold": 0, "remove_train": True})
    left = pd.read_csv(datasets / "scores_annotated_filtered.csv")
    assert left["path"].tolist() == names[2:]


def _objects(plates=("plate1",), rows=4, per_well=10, seed=0, features=FEATURES, centres=(0, 0)):
    """Objects of control columns c1 and c2 in ``rows`` wells each per plate."""
    rng = np.random.default_rng(seed)
    out, index = [], []
    for plate in plates:
        for column, centre in zip(("c1", "c2"), centres):
            for row in range(1, rows + 1):
                for k in range(per_well):
                    out.append({"columnID": column, "plateID": plate,
                                **{f: float(rng.normal(centre)) for f in features}})
                    index.append(f"{plate}_r{row}_{column}_f1_o{k + 1}")
    return pd.DataFrame(out, index=index)


def test_a_held_out_plate_is_not_trained_on_with_cross_validation_on():
    frame = _objects(("plate1", "plate2"), centres=(0, 2))
    settings = {**COMMON, "cross_validation": True, "split_by": "well"}
    output, _ = ML.ml_analysis(frame, positive_control="c2", negative_control="c1",
                               model_type="random_forest", n_estimators=10, top_features=3,
                               holdout_plate="plate2", **settings)
    assert {i.split("_")[0] for i in output[4].index} == {"plate1"}
    assert {i.split("_")[0] for i in output[5].index} == {"plate2"}
    assert int(output[3].estimators_samples_[0].size) == len(output[4])


@pytest.mark.parametrize("controls", [("2", "1"), (2.0, 1.0), (["2"], ["1"])])
def test_similarity_finds_controls_stored_as_numbers(controls):
    frame = _objects(rows=2, centres=(0, 5))
    frame["call"] = np.where(frame["columnID"] == "c2", 2.0, 1.0)
    out = ML._calculate_similarity(frame.copy(), FEATURES, "call", *controls)
    named = ML._calculate_similarity(frame.copy(), FEATURES, "columnID", "c2", "c1")
    column = "similarity_to_pos_euclidean"
    assert out[column].tolist() == pytest.approx(named[column].tolist())


@pytest.mark.parametrize("cross_validation", [False, True])
def test_pruning_features_does_not_read_the_held_out_labels(cross_validation):
    names = [f"{role}_channel_3_{stat}_{i}" for role in ("cell", "nucleus", "pathogen", "cytoplasm")
             for stat in ("percentile", "homogeneity_distance") for i in range(120)]
    scores = []
    for seed in range(4):
        frame = _objects(rows=5, per_well=6, seed=seed, features=names)
        settings = {**COMMON, "cross_validation": cross_validation}
        output, _ = ML.ml_analysis(frame, positive_control="c2", negative_control="c1",
                                   model_type="logistic_regression", prune_features=True,
                                   top_features=20, **settings)
        scores.append(output[8].loc["accuracy", "precision"])
    assert np.mean(scores) < 0.65


def _embed_settings(tmp_path, merged, cells, **over):
    """Settings of a small embedding run."""
    return {"embedding_src": str(merged.parent), "embedding_cells": cells, "crop_window": 16,
            "crop_cap_per_well": 0, "embedding_out": str(tmp_path / "out"), **over}


@pytest.fixture
def _fake_backbone(monkeypatch):
    """A two-value encoder in place of a downloaded backbone."""
    import spacr.embeddings as E

    monkeypatch.setattr(E, "_loaded_encoder", lambda spec: _encoder)


def test_a_run_on_fewer_wells_gives_what_a_fresh_run_gives(tmp_path, _fake_backbone):
    merged = _plate(tmp_path)
    cells = _cells()
    EP.run_embedding_profiles(_embed_settings(tmp_path, merged, cells))
    fewer = cells[cells["well"] == "C03"].reset_index(drop=True)
    EP.run_embedding_profiles(_embed_settings(tmp_path, merged, fewer))
    EP.run_embedding_profiles(_embed_settings(tmp_path, merged, fewer,
                                              embedding_out=str(tmp_path / "fresh")))
    again, fresh = (pd.read_parquet(tmp_path / name / "tables" / "wells_mean.parquet")
                    for name in ("out", "fresh"))
    pd.testing.assert_frame_equal(again, fresh)


def test_a_cell_table_of_two_plates_is_refused(tmp_path, _fake_backbone):
    merged = _plate(tmp_path)
    cells = pd.concat([_cells(), _cells("Wk_2")], ignore_index=True)
    with pytest.raises(ValueError, match="Wk_2"):
        EP.run_embedding_profiles(_embed_settings(tmp_path, merged, cells))


def test_every_compound_of_a_large_class_is_held_out_once():
    from spacr.well_set_training import moa_folds

    wells = pd.DataFrame({"compound": [f"d{i}" for i in range(6)] + ["e0", "e1"],
                          "moa": ["x"] * 6 + ["y"] * 2, "week": "Week1", "concentration": 1.0})
    tested = sum(test.astype(int) for _, _, test in moa_folds(wells, "NSC"))
    assert tested.tolist() == [1] * 8


def _model_file(folder, classes, *, mark, name="tiny_best_channels_rgb.pth", settings=None):
    """A model file of two linear outputs, with or without the class-order mark."""
    from spacr.torch_artifacts import make_model_artifact
    from spacr.utils import TorchModel

    folder.mkdir(parents=True, exist_ok=True)
    if settings is not None:
        pd.DataFrame(list(settings.items()), columns=["Key", "Value"]).to_csv(
            folder / "settings.csv", index=False)
    payload = make_model_artifact(TorchModel("resnet18", pretrained=False, num_classes=len(classes)),
                                  classes=classes, artifact_role="best", metrics={"accuracy": 0.9})
    if not mark:
        del payload["class_order"]
    torch.save(payload, folder / name)
    return str(folder / name)


@pytest.mark.parametrize("order, loss, counts, said", [
    (["wt", "ko"], "cross_entropy", {"wt": 6, "ko": 2}, "Retrain"),
    (["wt", "ko"], "cross_entropy", {"wt": 4, "ko": 4}, "It was trained with the order"),
    (["wt", "ko"], "focal_loss", {"wt": 6, "ko": 2}, "It was trained with the order"),
    (["ko", "wt"], "cross_entropy", {"wt": 6, "ko": 2}, ""),
])
def test_an_older_model_file_is_read_in_its_training_order(tmp_path, capsys, order, loss, counts, said):
    import json

    from spacr.torch_artifacts import load_model_artifact

    path = _model_file(tmp_path / "m", ["ko", "wt"], mark=False, settings={
        "train": True, "classes": {}, "class_folder_names": order, "loss_type": loss})
    Path(path).with_suffix(".card.json").write_text(json.dumps(
        {"training_set": {"class_balance": {"train": counts}}}))
    capsys.readouterr()
    _, metadata = load_model_artifact(path)
    out = capsys.readouterr().out
    assert metadata["classes"] == order
    assert (said in out) if said else "WARNING" not in out
    assert ("Retrain" in out) == (said == "Retrain")


def test_an_older_model_file_without_a_record_is_not_guessed_at(tmp_path, capsys):
    from spacr.torch_artifacts import load_model_artifact

    path = _model_file(tmp_path / "m", ["ko", "wt"], mark=False)
    _, metadata = load_model_artifact(path)
    assert metadata["classes"] == ["ko", "wt"] and D._model_class_names(metadata) is None
    marked = _model_file(tmp_path / "n", ["wt", "ko"], mark=True)
    assert D._model_class_names(load_model_artifact(marked)[1]) == ["wt", "ko"]
    assert "WARNING" not in capsys.readouterr().out


def _two_class_dataset(root):
    """``test/`` crops of the classes wt and ko."""
    for label, well in (("wt", "A01"), ("ko", "B01")):
        _png(root / "test" / label / f"plate1_{well}_1_1.png", (9, 9, 9))
    return str(root)


def _test_only(src, classes):
    """Settings that score ``src/test`` with the best model below ``src/model``."""
    return {"src": src, "train": False, "test": True, "class_folder_names": classes,
            "image_size": 32, "batch_size": 2, "n_jobs": 0, "pin_memory": False, "plot": False,
            "model_type": "resnet18", "epochs": 1, "leakage_audit_train_test": False}


@pytest.mark.parametrize("trained", [["ko", "wt"], ["a", "b"], ["ko", "wt", "x"]])
def test_a_test_set_is_not_scored_by_a_model_of_other_classes(tmp_path, trained):
    src = _two_class_dataset(tmp_path)
    _model_file(tmp_path / "model" / "old", trained, mark=True)
    with pytest.raises(ValueError, match="was trained on the classes"):
        D.train_test_model(_test_only(src, ["wt", "ko"]))


def test_a_test_set_is_scored_by_a_model_of_its_classes(tmp_path):
    src = _two_class_dataset(tmp_path)
    _model_file(tmp_path / "model" / "old", ["wt", "ko"], mark=True)
    D.train_test_model(_test_only(src, ["wt", "ko"]))
    table = pd.read_csv(next(tmp_path.rglob("*_test_acc.csv")))
    assert set(table["true_label"]) == {0, 1}


def test_well_scores_are_named_after_the_classes_of_the_model(tmp_path):
    model_path = _model_file(tmp_path / "m", ["wt", "ko"], mark=True)
    crop = _png(tmp_path / "plate1_A01_1_1.png", (9, 9, 9))
    with tarfile.open(tmp_path / "t.tar", "w") as tar:
        tar.add(crop, arcname=os.path.basename(crop))
    out = D.apply_model_to_tar({
        "tar_path": str(tmp_path / "t.tar"), "model_path": model_path, "image_size": 32,
        "batch_size": 1, "normalize": True, "n_jobs": 0, "verbose": False,
        "score_threshold": 0.5, "class_folder_names": ["nc", "pc"], "classes": {}})
    wells = pd.read_csv(next(tmp_path.glob("*_per_well.csv")))
    assert {"mean_prob_wt", "mean_prob_ko"} <= set(wells.columns)
    assert out.attrs["class_names"] == ["wt", "ko"]


def test_the_image_classifier_keeps_a_held_out_plate_out_of_training(tmp_path):
    src = Path(_png_src(tmp_path / "A", n=40))
    with sqlite3.connect(src / "measurements" / "measurements.db") as con:
        rows = pd.read_sql("SELECT * FROM png_list", con)
        moved = []
        for i, path in enumerate(rows["png_path"]):
            if i % 20 < 10:
                moved.append(path)
                continue
            new = path.replace("plate1_", "plate2_")
            os.rename(path, new)
            moved.append(new)
        rows["png_path"] = moved
        rows.to_sql("png_list", con, index=False, if_exists="replace")
    settings = _gtd(str(src), class_metadata=[["c1"], ["c2"]], metadata_type_by="columnID",
                    crop_source="png")
    train, test = IO.generate_training_dataset({**settings, "holdout_plate": "plate2"})
    plates = [{p.name.split("_")[0] for p in Path(d).rglob("*.png")} for d in (train, test)]
    assert plates == [{"plate1"}, {"plate2"}]
    mixed, _ = IO.generate_training_dataset(settings)
    with pytest.raises(ValueError, match="holdout_plate names"):
        D.train_test_model({"src": os.path.dirname(mixed), "holdout_plate": "plate2",
                            "class_folder_names": ["c1", "c2"], "leakage_audit_train_test": False})


def test_rows_marked_test_were_not_trained_on_with_cross_validation():
    frame = _objects(rows=5, per_well=20)
    output, _ = ML.ml_analysis(frame, positive_control="c2", negative_control="c1",
                               model_type="random_forest", n_estimators=50, top_features=3,
                               **{**COMMON, "cross_validation": True, "split_by": "well"})
    rows = output[0][output[0]["data_usage"] == "test"]
    accuracy = ((rows["columnID"] == "c2").astype(int) == rows["predictions"]).mean()
    assert len(rows) == len(frame)
    assert accuracy == pytest.approx(output[8].loc["accuracy", "precision"], abs=0.02)


def test_mahalanobis_similarity_does_not_depend_on_feature_units():
    frame = _objects(rows=2, centres=(0, 1))
    other = frame.assign(**{FEATURES[0]: frame[FEATURES[0]] * 1000})
    column = "similarity_to_pos_mahalanobis"
    first, second = (ML._calculate_similarity(f.copy(), FEATURES, "columnID", "c2", "c1")[column]
                     for f in (frame, other))
    assert first.tolist() == pytest.approx(second.tolist(), rel=1e-3)


@pytest.mark.parametrize("labels, positive, negative", [
    ([1, 2], "2", "1"), (["infected", "control"], "infected", "control"), ([9, 10, 2], "10", "2")])
def test_the_positive_class_does_not_depend_on_row_order(monkeypatch, capsys, labels, positive, negative):
    """Without control names the highest label is positive, however the rows are ordered."""
    from spacr import training_basis as TB

    class Stop(Exception):
        pass

    seen = []

    def analysis(df, channel, column, pos, neg, *args, **kwargs):
        seen.append((pos, neg))
        raise Stop

    names = [f"plate1_r1_c1_f1_o{i}" for i in range(12)]
    crops = pd.DataFrame({"prcfo": names, "annotate": (labels * 6)[:12]})
    monkeypatch.setattr(IO, "_read_and_merge_data",
                        lambda *a, **k: (pd.DataFrame({"area": range(12)}, index=names), None))
    monkeypatch.setattr(TB, "_annotation_column_absent", lambda *a: "")
    monkeypatch.setattr("spacr.utils.save_settings", lambda *a, **k: None)
    monkeypatch.setattr("spacr.utils._measurement_store_for", lambda *a: "store")
    monkeypatch.setattr(ML, "ml_analysis", analysis)
    for seed in range(6):
        rows = crops.sample(frac=1, random_state=seed)
        monkeypatch.setattr(TB, "crop_annotations", lambda *a, rows=rows: rows)
        with pytest.raises(Stop):
            ML.generate_ml_scores({"src": "p", "tables": ["cell"], "dataset_mode": "annotation",
                                   "annotation_column": "annotate", "positive_control_id": None,
                                   "negative_control_id": None, "verbose": False})
        assert f"the positive class is {positive} " in capsys.readouterr().out
    assert set(seen) == {(positive, negative)}


@pytest.mark.parametrize("given, combined, features", [
    ({}, False, True),
    ({"cross_validation": False}, False, False),
    ({"cross_validation": True}, True, True),
    ({"cross_validation": True, "cross_validation_enabled": False}, False, False),
    ({"cross_validation": False, "cross_validation_enabled": True}, True, True)])
def test_an_old_cross_validation_value_is_read_by_the_one_setting(given, combined, features):
    from spacr.settings import set_default_analyze_screen, set_default_classify

    for fill, expected in ((set_default_classify, combined), (set_default_analyze_screen, features)):
        filled = fill(dict(given))
        assert filled["cross_validation_enabled"] is expected
        assert "cross_validation" not in filled


def test_two_cross_validation_values_that_differ_are_logged(monkeypatch, caplog):
    """An old combined file recorded both defaults; it ran without cross-validation and still does."""
    from spacr.classify import classify
    from spacr.qt.screens.app_screen import _surviving_name_of

    seen = []
    monkeypatch.setattr(ML, "generate_ml_scores", seen.append)
    with caplog.at_level("WARNING"):
        classify({"classifier_family": "ml", "cross_validation": True,
                  "cross_validation_enabled": False})
    assert seen[0]["cross_validation_enabled"] is False
    assert "names both 'cross_validation' and 'cross_validation_enabled'" in caplog.text
    assert _surviving_name_of("cross_validation") == "cross_validation_enabled"
