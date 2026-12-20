"""Exhaustive real-data integration tests for spaCR's image-based modules.

The user's directive: "make sure that each module is tested on real data.
start with the image based modules."

Modules covered here (all image-based, in dependency order):

  * :func:`spacr.io._rename_and_organize_image_files` — the ingest step
    that reads raw Yokogawa TIFFs and lays them out.
  * :func:`spacr.io._normalize_stack` — percentile-based per-channel
    normalisation of the ingest output.
  * :func:`spacr.core.preprocess_generate_masks` — the full v1 mask
    pipeline (ingest → normalise → Cellpose per object type).
  * :func:`spacr.pipeline_v2.run_v2` — the v2 streaming mask pipeline.
  * :func:`spacr.object.generate_cellpose_masks_sam` — the Cellpose-SAM
    object worker (called via preprocess_generate_masks in modern
    settings).
  * :func:`spacr.measure.measure_crop` — the per-object feature
    extractor.

Every test uses the same tiny synthetic Yokogawa-format dataset that
tests/test_hf_e2e_integration.py's ``SPACR_HF_E2E_STUB=1`` mode
generates — 2 wells × 2 fields × 3 channels of 64×64 uint16 tiles.
Cellpose runs on GPU when available and skips cleanly when not.

Every test asserts on WRITTEN OUTPUT (file paths, shapes,
non-empty), so any silent regression that "runs to completion but
produces nothing useful" is caught. Log messages captured with
caplog let us surface which pipeline function emitted which line —
mirrors what the user sees in ~/.spacr/logs/.

Marked ``@pytest.mark.slow`` + ``@pytest.mark.gpu`` so they only run
when the user asks for them via ``pytest -m "slow and gpu"``.

CPU VERSIONS, 2026-09-25 (item 237, "GPU-only e2e tests get CPU versions?
-- build CPU versions where cheap"). The two ingest tests never touched
Cellpose -- only the fixture demanded a card -- so they are no longer
gpu-marked. The v1 mask test runs on one 128 px field without a card
(four with one) -- about 80 s on the CPU, measured on a loaded machine --
so it now runs wherever
Cellpose is installed and uses the card when there is one; its gpu mark is
gone and it keeps ``slow``. The organelle, v2 and measure tests stay
GPU-only: they repeat the mask stage with more object types or a second
pipeline, and on the CPU they cost minutes for no new coverage.
"""
from __future__ import annotations

from tests import store_sql
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Skip guards
# ---------------------------------------------------------------------------

def _require_cellpose():
    """Skip when Cellpose is not installed; the device does not matter."""
    pytest.importorskip("torch")
    pytest.importorskip("cellpose")


def _require_gpu_cellpose():
    # importorskip, not `except Exception`: "the package is not installed"
    # raises ImportError and is an environment fact, while "the package is
    # installed and detonates on import" is a bug and must fail here.
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA — image-module tests are GPU-only")
    pytest.importorskip("cellpose")


# ---------------------------------------------------------------------------
# Synthetic dataset (mirrors test_hf_e2e_integration.py's stub mode)
# ---------------------------------------------------------------------------

def _make_stub_dataset(dst: Path,
                          wells=("A01", "A02"),
                          fields=(1, 2),
                          channels=3,
                          size: int = 128) -> Path:
    """Emit a cellvoyager-format plate at ``dst/plate1`` — bigger and
    more variable than the HF-E2E stub so Cellpose actually finds
    objects.

    Each channel gets synthetic Gaussian blobs offset by channel
    index so the segmentation call has something structured to
    latch onto. Returns the plate root."""
    import tifffile
    plate = dst / "plate1"; plate.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    for well in wells:
        for field in fields:
            for ch in range(channels):
                # Background noise + a handful of Gaussian blobs
                bg = rng.integers(50, 200, size=(size, size)
                                     ).astype(np.uint16)
                for _ in range(20):
                    cx = int(rng.integers(8, size - 8))
                    cy = int(rng.integers(8, size - 8))
                    r  = int(rng.integers(3, 8))
                    y, x = np.ogrid[:size, :size]
                    gauss = np.exp(-((x - cx) ** 2 + (y - cy) ** 2)
                                       / (2 * r ** 2)) * 2000
                    bg = np.clip(
                        bg.astype(np.float32) + gauss, 0, 65535,
                    ).astype(np.uint16)
                p = (plate / f"plate1_{well}_"
                        f"T01F0{field}L01A01Z01C0{ch}.tif")
                tifffile.imwrite(str(p), bg)
    return plate


@pytest.fixture(scope="module")
def _stub_plate(tmp_path_factory):
    root = tmp_path_factory.mktemp("real_module_tests", numbered=True)
    return _make_stub_dataset(root / "data")


def _mask_settings_for(src: Path) -> dict:
    """Build a preprocess_generate_masks-compatible settings dict."""
    from spacr.qt import synthetic as syn
    s = syn.demo_settings("mask", str(src))
    # Extras that preprocess_generate_masks reads on the first defaults
    # pass but that aren't in the demo settings.
    s.update({
        "consolidate": False,
        "remove_background": False,
        "normalize": True,
        "backgrounds": [100, 100, 100],
        "remove_background_cell": False,
        "remove_background_nucleus": False,
        "remove_background_pathogen": False,
        "cells_per_field": 10,
        "test_mode": False,
        "Signal_to_noise": 10,
        "cell_intensity_range": None,
        "nucleus_intensity_range": None,
        "pathogen_intensity_range": None,
        "cytoplasm_intensity_range": None,
        "remove_background_intensity": False,
        "skip_extraction": False,
        "channels": [0, 1, 2],
        "plot": False,
        # These tests assert on the intermediate stack/ and masks/ folders,
        # which are cleaned up once merged/ is built unless we opt in.
        "keep_intermediate": True,
        "keep_original_images": True,
        # Stub dataset has 3 channels; organelle would index 3 → OOB.
        "organelle_channel": None,
        "pathogen_channel":  None,
    })
    return s


# ---------------------------------------------------------------------------
# Ingest layer
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_module_ingest_organizes_channels(_stub_plate, caplog):
    """_rename_and_organize_image_files builds the merged stack/ arrays
    directly from an in-memory channel dict — NO per-channel sub-folders are
    created, and the raw tiles are backed up under orig/."""
    from spacr.io import _rename_and_organize_image_files
    from spacr.utils import _get_regex

    src = str(_stub_plate)
    regex = _get_regex("cellvoyager", ".tif", None)
    caplog.set_level(logging.INFO, logger="spacr")
    n_channels = _rename_and_organize_image_files(
        src, regex, batch_size=100, metadata_type="cellvoyager",
        img_format=[".tif"], save_original_images=True)
    # No intermediate per-channel folders should be left behind.
    channel_dirs = [p for p in _stub_plate.iterdir()
                      if p.is_dir() and p.name in ("0", "1", "2")]
    assert not channel_dirs, (
        f"per-channel sub-folders should NOT be created; found {channel_dirs}")
    # The stack/ arrays were produced directly, and raws are backed up.
    stack = _stub_plate / "stack"
    assert stack.is_dir() and any(stack.glob("*.npy"))
    assert (_stub_plate / "orig").is_dir()
    assert n_channels >= 1


# ---------------------------------------------------------------------------
# Full v1 mask pipeline
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_module_preprocess_generate_masks_writes_cell_masks(
        tmp_path, caplog):
    """End-to-end v1 mask pipeline — assert cell masks land on disk
    and the run journal records the pipeline function's entry.

    Runs on the CPU when there is no card (see the module docstring), on
    one field instead of four: the assertions are per field, and the CPU
    cost is the Cellpose inference per field."""
    _require_cellpose()
    import torch

    from spacr.core import preprocess_generate_masks
    from spacr.run_journal import open_run

    on_card = torch.cuda.is_available()
    plate = _make_stub_dataset(
        tmp_path / "v1_full",
        wells=("A01", "A02") if on_card else ("A01",),
        fields=(1, 2) if on_card else (1,))
    settings = _mask_settings_for(plate)

    caplog.set_level(logging.INFO, logger="spacr")
    t0 = time.time()
    with open_run("mask", settings) as run:
        preprocess_generate_masks(settings)
    elapsed = time.time() - t0
    print(f"[real-data] v1 mask stage: {elapsed:.1f}s -> {run.dir}")

    # Run journal artefact
    assert (run.dir / "manifest.json").exists()

    # Item 0aj P2: the cell masks are fov.ome.zarr labels (masks/cell_mask_stack
    # for an 'npy' run), listed and read through the one mask reader.
    from spacr.image_store import _mask_folder_exists, _mask_names, _read_mask
    stack_dir = plate / "masks" / "cell_mask_stack"
    assert _mask_folder_exists(stack_dir), (
        f"no cell masks at {stack_dir}")
    npy_files = [stack_dir / name for name in _mask_names(stack_dir)]
    assert npy_files, "no cell masks were written"
    # Each mask should have some labelled objects
    for p in npy_files:
        arr = _read_mask(p)
        assert arr.ndim in (2, 3), (
            f"unexpected mask shape at {p}: {arr.shape}")
        if arr.ndim == 3:
            arr = arr[0]
        # We don't demand a specific count — synthetic data is noisy —
        # just that segmentation returned SOMETHING.
        # >= 1, NOT >= 0. A label array's max is never negative, so `>= 0`
        # is true of an ALL-ZERO mask -- a segmentation that found nothing
        # passed this. At least one object must have been labelled.
        assert int(arr.max()) >= 1


@pytest.mark.slow
@pytest.mark.gpu
def test_module_masks_with_organelle_adjust_and_plot(tmp_path):
    """Exercise the remaining mask-stage branches of
    preprocess_generate_masks: a 4th (organelle) channel, pathogen masks,
    adjust_cells=True (cell/nucleus/pathogen reconciliation) and plot=True.

    Uses a 4-channel stub so organelle_channel=3 is in range.
    """
    from spacr.core import preprocess_generate_masks

    plate = _make_stub_dataset(tmp_path / "organelle_full", channels=4)
    settings = _mask_settings_for(plate)
    settings.update({
        "channels": [0, 1, 2, 3],
        "nucleus_channel": 0,
        "cell_channel": 1,
        "pathogen_channel": 2,
        "organelle_channel": 3,
        "adjust_cells": True,
        "plot": True,
        "examples_to_plot": 1,
    })
    preprocess_generate_masks(settings)

    # Every requested object type produced its masks (fov.ome.zarr labels or
    # an older run's .npy), and each merged field (in fov.ome.zarr since item
    # 0aj) carries the image channels plus one slice per mask.
    from spacr.image_store import _mask_names
    for obj in ("cell", "nucleus", "pathogen", "organelle"):
        d = plate / "masks" / f"{obj}_mask_stack"
        assert _mask_names(d), f"no {obj} masks at {d}"  # item 0aj P2: labels or .npy

    from spacr.image_store import _list_fields, _read_field

    store = plate / "fov.ome.zarr"
    merged = _list_fields(store)
    assert merged, "no merged arrays written"
    arr = _read_field(store / merged[0])
    assert arr.ndim == 3 and arr.shape[2] >= 8, (
        f"expected 4 channels + 4 mask slices, got {arr.shape}")


# ---------------------------------------------------------------------------
# v2 streaming pipeline
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.gpu
def test_module_run_v2_writes_merged_stacks(tmp_path):
    """Streaming v2 pipeline should write one .npy per field under
    merged/ with the mask appended as an extra channel."""
    from spacr.pipeline_v2 import run_v2
    plate = _make_stub_dataset(tmp_path / "v2_full")
    run_v2(
        src=plate,
        channels=(0, 1, 2),
        model_name="cyto",
        channels_for_cellpose=(0, 1),
        diameter=None,
        batch_fields=4,
        metadata_type="cellvoyager",
    )
    merged = plate / "merged"
    assert merged.is_dir(), (
        f"v2 did not create merged/ under {plate}")
    stacks = sorted(merged.glob("stack_*.npy"))
    assert stacks, "v2 merged/ contains no stack_*.npy"
    # Each stack should have (H, W, channels+1) shape
    for p in stacks:
        arr = np.load(p)
        assert arr.ndim == 3 and arr.shape[-1] >= 2, (
            f"unexpected v2 stack shape at {p}: {arr.shape}")


# ---------------------------------------------------------------------------
# measure_crop
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.gpu
def test_module_measure_crop_writes_measurements_db(tmp_path):
    """Run v1 mask + measure — the measurements sqlite DB must exist."""
    from spacr.core import preprocess_generate_masks
    from spacr.measure import measure_crop
    plate = _make_stub_dataset(tmp_path / "measure_full")
    mask_settings = _mask_settings_for(plate)
    preprocess_generate_masks(mask_settings)
    # Measure uses many of the same layout settings, so borrow the dict, but
    # not ``normalize``: Mask uses that name for a boolean preprocessing
    # switch, whereas Measure accepts False or a [low, high] crop-percentile
    # pair.  Removing the Mask-only value selects Measure's shipped False
    # default without inventing crop-normalization semantics.
    measure_settings = dict(mask_settings)
    measure_settings.pop("normalize", None)
    measure_settings["src"] = str(plate)
    # Unguarded: preprocess_generate_masks has just run over this same plate,
    # so measure_crop is being handed the layout it was designed to consume.
    # Failing here is the finding.
    measure_crop(measure_settings)
    dbs = store_sql.databases(plate)
    assert dbs, "measure_crop wrote no measurements.db under plate"
    # AND IT HAS OBJECTS IN IT. A database file on disk is not evidence:
    # `_measure_crop_core` runs its whole body inside `except Exception`, so
    # a measurement that raised still leaves the file, with no measurement
    # table in it at all, and a file-exists assertion cannot tell the two
    # apart.
    import sqlite3

    con = store_sql.connect(str(dbs[0]))
    try:
        tables = {r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        assert "cell" in tables, (
            f"measurements.db has no cell table; it holds {sorted(tables)}")
        cells = con.execute("SELECT COUNT(*) FROM cell").fetchone()[0]
    finally:
        con.close()
    assert cells >= 1, "the cell table is empty, so nothing was measured"


# ---------------------------------------------------------------------------
# Log file inspection — proves the persistent log picks these up
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_module_ingest_writes_to_persistent_log(_stub_plate, tmp_path,
                                                    monkeypatch):
    """When a module runs, records should end up in ~/.spacr/logs/
    (redirected here to tmp) so users can inspect after the fact."""
    monkeypatch.setenv("SPACR_LOG_DIR", str(tmp_path))
    # Reset + re-attach the file handler at the tmp path
    from spacr.qt import verbose_logger as vl
    if vl._file_handler is not None:
        for name in vl._ATTACHED_LOGGERS:
            logging.getLogger(name).removeHandler(vl._file_handler)
        vl._file_handler.close()
        vl._file_handler = None
    vl._ensure_file_handler()

    logging.getLogger("spacr").info("real-data test breadcrumb")
    if vl._file_handler is not None:
        vl._file_handler.flush()
    log = vl.current_log_file()
    assert log.exists()
    assert "real-data test breadcrumb" in log.read_text(encoding="utf-8")


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
