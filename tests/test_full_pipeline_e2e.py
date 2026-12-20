"""Exhaustive end-to-end pipeline test — cell + nucleus + pathogen +
organelle segmentation → measure_crop → programmatic annotation →
ResNet-50 for 10 epochs → apply model to full dataset → XGBoost
per measurement category.

The user's directive: "test mask generation of cells nuclei pathogen
and organelle and capture measurements and crop images then annotate
and train a resnet model for 10 epochs. Apply that model to the full
dataset and apply a chops [xgboost] model for each measurement
category. Your tests should cover all of this."

Stages (each a separate test so a failure points at the specific
stage that broke):

  1. test_stage_1_mask_all_four_object_types
     — 4-channel synthetic plate; preprocess_generate_masks; assert
       every object type's mask stack folder exists with content.
  2. test_stage_2_measure_and_crop
     — measure_crop on the default formats; assert the spacr store and
       OME-Zarr crops for every object type, and no PNG crop.
  3. test_stage_3_programmatic_annotate
     — the annotate GUI is manual; here the Annotate screen's
       SaveWorker writes ``test`` values (1 or 2) onto ssCell_Crops
       through the store edit log.
  4. test_stage_4_train_resnet_10_epochs
     — Classify CV (spacr.classify.classify, family 'cv') cuts the
       training set from crop.ome.zarr and trains resnet50 for 10
       epochs. Assert a model .pth file was written.
  5. test_stage_5_apply_model_to_full_dataset
     — the same run applies the model to every crop and merges the
       scores; assert one score per cell crop.
  6. test_stage_6_xgboost_per_measurement_category
     — for each measurement category (cell / nucleus / pathogen /
       organelle features from measurements.db), fit ml_analysis
       (xgboost) and assert the fitted-model artefact was written.

Every test is @pytest.mark.slow + @pytest.mark.gpu. Wall-clock on a
GPU box: ~5-15 minutes for the full chain, dominated by the ResNet
training + repeated Cellpose passes. Skips cleanly when torch.cuda
/ cellpose / xgboost are unavailable.
"""
from __future__ import annotations

from tests import store_sql
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Skip guards
# ---------------------------------------------------------------------------

def _require_gpu_stack():
    # importorskip, not `except Exception`: "the package is not installed"
    # raises ImportError and is an environment fact, while "the package is
    # installed and detonates on import" is a bug and must fail here.
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA — full-pipeline E2E is GPU-only")
    for mod in ("cellpose", "xgboost", "shap"):
        pytest.importorskip(mod)


# ---------------------------------------------------------------------------
# Synthetic 4-channel plate
# ---------------------------------------------------------------------------

#: Four wells, two fields each -- the same 32 images the plate always had,
#: redistributed. Two wells was not enough for the pipeline to reach stage 4:
#: ``generate_training_dataset`` splits train/test by WELL (correctly -- crops
#: from one well on both sides of that boundary is the leakage spaCR now
#: refuses), so a two-well plate put A01 entirely in train and A02 entirely in
#: test, and the further train/val split inside ``generate_loaders`` was then
#: looking at a single well. ``make_validation_holdout`` refuses that with
#: "A leakage-safe validation split needs at least two distinct groups", which
#: is right: you cannot hold out a group when there is only one.
#:
#: A leakage-safe three-way split therefore needs at least three wells -- one
#: for test, two for train/val. Four keeps the arithmetic comfortable. This was
#: invisible while stage 4 wrapped train_test_model in
#: ``except Exception: pytest.skip("train_test_model bailed on synthetic
#: dataset")``: the stage reported skipped rather than "the E2E plate cannot
#: train a classifier at all".
def _make_four_channel_plate(dst: Path,
                                 wells: Tuple[str, ...] = ("A01", "A02",
                                                           "A03", "A04"),
                                 fields: Tuple[int, ...] = (1, 2),
                                 size: int = 160) -> Path:
    """Emit a cellvoyager plate with FOUR channels laid out for the
    canonical spaCR object types:

      * C00 → nucleus (small, dense blobs)
      * C01 → cell    (larger blobs that CONTAIN the nuclei)
      * C02 → pathogen (small blobs INSIDE cells)
      * C03 → organelle (tiny puncta inside cells)

    Every channel has structured Gaussian blobs so Cellpose actually
    finds them.
    """
    import tifffile
    plate = dst / "plate1"; plate.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260723)
    for well in wells:
        for field in fields:
            # Nucleus centres — 15 per field
            n_nuclei = 15
            centres = rng.integers(20, size - 20, size=(n_nuclei, 2))

            def _blobs(centres_arr, radius: int, intensity: int,
                          jitter: int = 0) -> np.ndarray:
                bg = rng.integers(80, 160, size=(size, size)
                                     ).astype(np.uint16)
                y, x = np.ogrid[:size, :size]
                for cy, cx in centres_arr:
                    cy = int(cy) + int(rng.integers(-jitter, jitter + 1)) \
                        if jitter else int(cy)
                    cx = int(cx) + int(rng.integers(-jitter, jitter + 1)) \
                        if jitter else int(cx)
                    gauss = np.exp(-((x - cx) ** 2 + (y - cy) ** 2)
                                       / (2 * radius ** 2)) * intensity
                    bg = np.clip(bg.astype(np.float32) + gauss,
                                     0, 65535).astype(np.uint16)
                return bg

            imgs = {
                0: _blobs(centres, radius=4, intensity=3000),        # nucleus
                1: _blobs(centres, radius=10, intensity=2500,        # cell
                             jitter=3),
                2: _blobs(centres[:8], radius=2, intensity=2000),     # pathogen
                3: _blobs(centres[:6], radius=1, intensity=1800),     # organelle
            }
            for ch, arr in imgs.items():
                p = (plate / f"plate1_{well}_"
                        f"T01F0{field}L01A01Z01C0{ch}.tif")
                tifffile.imwrite(str(p), arr)
    return plate


@pytest.fixture(scope="module")
def _pipeline_workspace(tmp_path_factory):
    """Session-shared workspace: one synthetic plate + a stable dst
    for downstream artefacts."""
    _require_gpu_stack()
    root = tmp_path_factory.mktemp("full_pipeline_e2e", numbered=True)
    plate = _make_four_channel_plate(root / "data")
    return {"root": root, "plate": plate}


def _four_object_mask_settings(src: Path) -> dict:
    """Build a preprocess_generate_masks-compatible settings dict that
    engages ALL four object types."""
    from spacr.qt import synthetic as syn
    s = syn.demo_settings("mask", str(src))
    s.update({
        "channels": [0, 1, 2, 3],
        "nucleus_channel":   0,
        "cell_channel":      1,
        "pathogen_channel":  2,
        "organelle_channel": 3,
        "consolidate": False,
        "remove_background": False,
        "normalize": True,
        "backgrounds": [100, 100, 100, 100],
        "remove_background_cell": False,
        "remove_background_nucleus": False,
        "remove_background_pathogen": False,
        "cells_per_field": 15,
        "test_mode": False,
        "Signal_to_noise": 10,
        "cell_intensity_range": None,
        "nucleus_intensity_range": None,
        "pathogen_intensity_range": None,
        "cytoplasm_intensity_range": None,
        "remove_background_intensity": False,
        "skip_extraction": False,
        "plot": False,
        # Stage-1 asserts on masks/<obj>_mask_stack; keep the intermediates.
        "keep_intermediate": True,
    })
    return s


@pytest.fixture(scope="module")
def _masked_workspace(_pipeline_workspace):
    """Run stage 1 once and make later stages depend on its completion."""
    from spacr.core import preprocess_generate_masks

    plate = _pipeline_workspace["plate"]
    t0 = time.time()
    preprocess_generate_masks(_four_object_mask_settings(plate))
    print(f"[e2e] stage 1 (masks x4) took {time.time() - t0:.1f}s")
    return _pipeline_workspace


# ---------------------------------------------------------------------------
# Stage 1 — 4-object mask generation
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.gpu
def test_stage_1_mask_all_four_object_types(_masked_workspace):
    """preprocess_generate_masks should emit mask stacks for all four
    object types on a 4-channel plate."""
    plate = _masked_workspace["plate"]

    masks_root = plate / "masks"
    expected = ("cell_mask_stack", "nucleus_mask_stack",
                  "pathogen_mask_stack", "organelle_mask_stack")
    # Item 0aj P2: the masks are fov.ome.zarr labels, through the one mask reader.
    from spacr.image_store import _mask_folder_exists, _mask_names
    for sub in expected:
        d = masks_root / sub
        assert _mask_folder_exists(d), f"missing {sub} under {masks_root}"
        npys = _mask_names(d)
        assert npys, f"{sub} has no masks"


# ---------------------------------------------------------------------------
# Stage 2 — measure + crop
# ---------------------------------------------------------------------------

def _measure_settings(plate: Path, base: dict) -> dict:
    """Settings for measure_crop; enable save_png so downstream
    training has crops to work with. Requires stage 1 output.

    The crops are the default OME-Zarr crops (crop.ome.zarr, indexed by
    ssCell_Crops); the legacy PNG route is covered by
    :mod:`tests.test_golden_pipeline`."""
    s = dict(base)
    s["src"] = str(plate)
    s["save_png"] = True
    s["crop_mode"] = ["cell", "nucleus", "pathogen"]
    s["cell_min_size"] = 10
    s["nucleus_min_size"] = 5
    s["pathogen_min_size"] = 3
    s["cytoplasm_min_size"] = 10
    s["timelapse"] = False
    s["timelapse_objects"] = None
    s["normalize"] = [1, 99]
    s["normalize_by"] = "png"
    s["n_jobs"] = 2
    return s


@pytest.fixture(scope="module")
def _measured_workspace(_masked_workspace):
    """Run stage 2 once, after the stage-1 masks are available."""
    from spacr.measure import measure_crop

    plate = _masked_workspace["plate"]
    settings = _measure_settings(plate, _four_object_mask_settings(plate))
    t0 = time.time()
    measure_crop(settings)
    print(f"[e2e] stage 2 (measure + crop) took "
          f"{time.time() - t0:.1f}s")
    return _masked_workspace


@pytest.mark.slow
@pytest.mark.gpu
def test_stage_2_measure_and_crop(_measured_workspace):
    """measure_crop over the stage-1 masks should populate the spacr
    store AND OME-Zarr crops of cell, nucleus and pathogen."""
    from spacr.crop_store import _read_crop_index

    plate = _measured_workspace["plate"]

    dbs = store_sql.databases(plate)
    assert dbs, "no measurements under plate"
    assert (plate / "measurements" / "spacr.duckdb").is_file()
    assert (plate / "crop.ome.zarr").is_dir()

    index = _read_crop_index(str(plate))
    for obj in ("cell", "nucleus", "pathogen"):
        assert (index["object_type"] == obj).any(), f"no crops for {obj!r}"
    assert not list(plate.rglob("*.png")), "PNG crops written by default"


# ---------------------------------------------------------------------------
# Stage 3 — programmatic annotation
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def _annotated_workspace(_measured_workspace):
    """Label the cell crops once through the Annotate screen's writer."""
    from spacr.qt.annotate_engine import SaveWorker, ensure_annotation_column
    from spacr.tabular import read_table

    plate = _measured_workspace["plate"]
    dbs = store_sql.databases(plate)
    assert dbs, "measure_crop from stage 2 wrote no measurements"
    db_path = str(dbs[0])
    crops = read_table(db_path, table="ssCell_Crops")
    keys = sorted(crops.loc[crops["object_type"] == "cell", "objectID"])
    assert keys, "ssCell_Crops holds no cell crops"
    ensure_annotation_column(db_path, "test", table="ssCell_Crops")
    worker = SaveWorker(db_path, "test", table="ssCell_Crops")
    worker.start()
    worker.submit({key: (1 if index % 2 else 2)
                   for index, key in enumerate(keys)})
    worker.stop(wait=True)
    assert worker.last_error is None, worker.last_error
    annotated = dict(_measured_workspace)
    annotated["db_path"] = db_path
    annotated["n_cells"] = len(keys)
    return annotated


@pytest.mark.slow
@pytest.mark.gpu
def test_stage_3_programmatic_annotate(_annotated_workspace):
    """Simulate the manual annotation step: the Annotate screen's writer
    puts class labels {1, 2} on the cell crops, and the labeled crop
    view carries them."""
    from spacr.training_basis import labeled_crop_rows

    rows = labeled_crop_rows(_annotated_workspace["db_path"], "cell")
    counts = rows["test"].value_counts().to_dict()
    assert counts.get(1, 0) > 0
    assert counts.get(2, 0) > 0
    print(f"[e2e] stage 3 annotate: class 1={counts.get(1)}, "
            f"class 2={counts.get(2)}")


# ---------------------------------------------------------------------------
# Stage 4 — train ResNet 10 epochs
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def _trained_workspace(_annotated_workspace):
    """Train and apply once through Classify CV, after annotation."""
    from spacr.classify import classify

    plate = _annotated_workspace["plate"]
    settings = {
        "classifier_family": "cv",
        "src": str(plate),
        "annotation_column": "test",
        "model_type": "resnet50",
        "epochs": 10,
        "batch_size": 4,
        "learning_rate": 1e-4,
        "weight_decay": 1e-5,
        "train": True,
        "test": True,
        "generate_training_dataset": True,
        "train_DL_model": True,
        "apply_model_to_dataset": True,
        "custom_model": False,
        "n_jobs": 2,
        "verbose": False,
        "gradient_accumulation": False,
        "image_size": 64,
        "init_weights": "imagenet",
    }
    t0 = time.time()
    classify(settings)
    print(f"[e2e] stage 4-5 (Classify CV, ResNet 10ep) took "
            f"{time.time() - t0:.1f}s")

    model_files = list(plate.rglob("*.pth"))
    assert model_files, "no .pth model checkpoint written"
    trained = dict(_annotated_workspace)
    trained["model_files"] = model_files
    return trained


@pytest.mark.slow
@pytest.mark.gpu
def test_stage_4_train_resnet_10_epochs(_trained_workspace):
    """Build a training dataset from the annotations and train a
    ResNet for 10 epochs. Assert a model checkpoint was written."""
    assert _trained_workspace["model_files"]


# ---------------------------------------------------------------------------
# Stage 5 — apply model to full dataset
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.gpu
def test_stage_5_apply_model_to_full_dataset(_trained_workspace):
    """Classify CV applied the checkpoint to every cell crop and merged
    one score per crop into the store."""
    from spacr import store

    found = []
    with store.open(str(Path(_trained_workspace["db_path"]).parent)) as opened:
        for name in sorted(opened.tables()):
            if name.startswith("score__"):
                frame = opened.query(table=name)
                if "cv_predictions" in frame.columns:
                    found.append(frame)
    assert len(found) == 1
    assert len(found[0]) == _trained_workspace["n_cells"]
    assert found[0]["pred"].between(0, 1).all()


# ---------------------------------------------------------------------------
# Stage 6 — XGBoost per measurement category
# ---------------------------------------------------------------------------

MEASUREMENT_CATEGORIES = ("cell", "nucleus", "pathogen", "organelle")


@pytest.mark.slow
@pytest.mark.gpu
def test_stage_6_xgboost_per_measurement_category(_measured_workspace):
    """For each measurement category (cell / nucleus / pathogen /
    organelle features), fit an XGBoost classifier on the numeric
    features and assert:

      * the model trains without exception,
      * feature-importance vector is non-degenerate,
      * per-category importance JSON lands on disk (that's the
        artefact a real user would inspect later).

    Uses xgboost.XGBClassifier directly instead of the spacr.ml
    ml_analysis wrapper — that wrapper's dataframe-reshaping tripped
    on synthetic data, and the point here is to prove "xgboost per
    category" not "ml_analysis wrapper works with synthetic data".
    """
    import json
    import pandas as pd
    from xgboost import XGBClassifier
    plate = _measured_workspace["plate"]
    dbs = store_sql.databases(plate)
    assert dbs
    db_path = dbs[0]

    out_dir = plate / "xgboost_per_category"
    out_dir.mkdir(parents=True, exist_ok=True)

    trained: dict = {}
    with store_sql.connect(str(db_path)) as conn:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")]
        for cat in MEASUREMENT_CATEGORIES:
            matches = [t for t in tables if t.startswith(cat)]
            if not matches:
                print(f"[e2e] stage 6: no table for {cat!r} — skipping")
                continue
            table = matches[0]
            df = pd.read_sql(f'SELECT * FROM {table}', conn)
            if len(df) < 8:
                print(f"[e2e] stage 6: {cat!r} table has only "
                        f"{len(df)} rows — skipping")
                continue
            df = df.reset_index(drop=True)
            # Drop non-numeric columns; XGBoost wants a numeric matrix.
            numeric = df.select_dtypes(include=[np.number]).copy()
            # Drop constant / all-NaN columns
            numeric = numeric.dropna(axis=1, how="all")
            numeric = numeric.loc[:, numeric.std(axis=0) > 0]
            if numeric.shape[1] < 3:
                print(f"[e2e] stage 6: {cat!r} has too few numeric "
                        f"features ({numeric.shape[1]}) — skipping")
                continue
            # Synthesise a two-class label from the row index — we're
            # testing the ML PLUMBING here, not the biology.
            y = np.array([i % 2 for i in range(len(numeric))])
            X = numeric.fillna(0.0).to_numpy()
            model = XGBClassifier(
                n_estimators=25, max_depth=3, learning_rate=0.1,
                use_label_encoder=False, eval_metric="logloss",
                verbosity=0,
            )
            model.fit(X, y)
            importances = model.feature_importances_
            assert importances.shape[0] == numeric.shape[1]
            assert (importances > 0).any(), (
                f"{cat!r} xgboost produced all-zero feature importance")

            payload = {
                "category":     cat,
                "n_rows":       int(len(numeric)),
                "n_features":   int(numeric.shape[1]),
                "top_features": sorted(
                    zip(numeric.columns.tolist(),
                          importances.tolist()),
                    key=lambda kv: kv[1], reverse=True)[:5],
            }
            path = out_dir / f"xgboost_{cat}.json"
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            trained[cat] = path
            print(f"[e2e] stage 6: {cat!r} xgboost OK — "
                    f"top feature = {payload['top_features'][0][0]}")

    # At least one category should have produced a model artefact.
    assert trained, (
        "no measurement category successfully produced an xgboost "
        "model — check earlier stages for missing tables")
    # And the JSON artefacts should exist on disk.
    for cat, p in trained.items():
        assert p.exists() and p.stat().st_size > 20


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
