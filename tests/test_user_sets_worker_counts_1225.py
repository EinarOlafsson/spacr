"""Item 1225: where spaCR runs in parallel, the user sets the number.

One test per place that used to pick its own count: the setting of its module
reaches the pool. The RAM guard may lower the count, never raise it.
"""
from __future__ import annotations

import inspect
import os

import numpy as np
import pandas as pd
import pytest

from spacr import resource_log


def test_user_workers_uses_the_setting_and_falls_back_to_automatic():
    assert resource_log._user_workers(7, 3) == 7
    for automatic_value in (None, 0, -1, "x"):
        assert resource_log._user_workers(automatic_value, 5) == 5
        assert resource_log._user_workers(automatic_value, lambda: 4) == 4
    assert resource_log._user_workers(None, 0) == 1


def test_workers_line_is_said_once_with_the_reason(capsys):
    resource_log._WORKERS_SAID.clear()
    resource_log._say_workers("stage", 8, 3, "free RAM")
    resource_log._say_workers("stage", 8, 3, "free RAM")
    out = capsys.readouterr().out.strip().splitlines()
    assert out == ["stage: using 3 workers (8 asked for; free RAM)"]
    resource_log._say_workers("other", 4, 4)
    assert capsys.readouterr().out.strip() == "other: using 4 workers"


def test_augment_images_pool_takes_n_jobs(tmp_path, monkeypatch):
    from spacr import utils

    seen = {}

    class FakePool:
        def __init__(self, workers, context=None):
            seen["workers"] = workers

        def map(self, fn, args):
            return []

        def close(self):
            pass

        def join(self):
            pass

    monkeypatch.setattr(utils, "Pool", FakePool)
    monkeypatch.setattr(utils, "_augment_pool_context", lambda: None)
    files = []
    for i in range(6):
        path = tmp_path / f"{i}.npy"
        np.save(path, np.zeros((4, 4), np.uint8))
        files.append(str(path))
    utils.augment_images(files, str(tmp_path / "out"), n_jobs=2)
    assert seen["workers"] == 2


def test_active_learning_forests_take_n_jobs():
    from spacr.active_learning import _build_round_model

    for name in ("random_forest", "extra_trees"):
        assert _build_round_model(name, 0, 2, n_jobs=3).n_jobs == 3
        assert _build_round_model(name, 0, 2).n_jobs == (os.cpu_count() or 1)


def test_ops_outlier_filter_takes_n_workers(tmp_path, monkeypatch):
    import sklearn.neighbors as neighbors

    from spacr import ops_tvn

    seen = []

    class FakeLOF:
        def __init__(self, contamination=0.1, n_jobs=None):
            seen.append(n_jobs)

        def fit_predict(self, x):
            return np.ones(len(x), int)

    monkeypatch.setattr(neighbors, "LocalOutlierFactor", FakeLOF)
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "well": "A1", "sgRNA": "g1", "gene": "G", "mitotic": False,
        "f_dapi_mean_intensity": rng.normal(size=20)})
    path = tmp_path / "cells.parquet"
    frame.to_parquet(path)
    recipe = {"impute": "median", "lof": True}
    for settings, expected in (({"n_workers": 9}, 9), (None, 2)):
        ops_tvn._profile_well(str(path), "P", "A1", ["f_dapi_mean_intensity"], recipe,
                              None, "NT", state="all", settings=settings)
        assert seen[-1] == expected


def test_cpg_cropped_workers_are_not_capped_at_four(tmp_path, monkeypatch):
    from spacr import cpg_cropped

    seen = {}
    index = pd.DataFrame({"plate": ["P"], "well": ["A1"], "well_id": ["A1"], "site": [1]})
    monkeypatch.setattr(cpg_cropped, "cpg_site_index", lambda s: {
        "index": index, "pinned": {}, "skipped": [], "skipped_wells": [],
        "missing": index.iloc[0:0], "channels": []})
    monkeypatch.setattr(cpg_cropped, "_plate_layout", lambda s: True)
    monkeypatch.setattr(cpg_cropped, "_write_sites_to_store",
                        lambda dst, idx, pinned, workers, version:
                        seen.setdefault("workers", workers) and {"written": 0})
    cpg_cropped.run_cpg_phases({"dst_root": str(tmp_path), "n_workers": 11}, phases=("cpg_merged",))
    assert seen["workers"] == 11


def test_cpg_cropped_merged_threads_follow_n_workers(tmp_path, monkeypatch):
    from spacr import cpg_cropped

    seen = []
    index = pd.DataFrame({"plate": ["P"] * 8, "well": ["A1"] * 8, "well_id": ["A1"] * 8,
                          "site": list(range(8))})
    monkeypatch.setattr(cpg_cropped, "cpg_site_index", lambda s: {
        "index": index, "pinned": {"cpg_phenotype_channels": []}, "skipped": [],
        "skipped_wells": [], "missing": index.iloc[0:0], "channels": []})
    monkeypatch.setattr(cpg_cropped, "_plate_layout", lambda s: False)
    monkeypatch.setattr(cpg_cropped, "_merge_site", lambda task: {"site": task["site"]})
    import concurrent.futures as futures

    real = futures.ThreadPoolExecutor

    def spy(workers, *a, **k):
        seen.append(workers)
        return real(workers, *a, **k)

    monkeypatch.setattr(futures, "ThreadPoolExecutor", spy)
    cpg_cropped.run_cpg_phases({"dst_root": str(tmp_path), "n_workers": 7}, phases=("cpg_merged",))
    assert seen == [7]


def test_tar_dataset_and_btrack_read_n_jobs():
    """The tar pool and both btrack calls take the module's n_jobs, not the core count."""
    from spacr import io, object as objects

    tar = inspect.getsource(io.generate_dataset)
    assert "_user_workers(settings.get('n_jobs')" in tar
    assert "num_procs = max(1, min(max(2, cpu_count() - 2)" not in tar
    for function in (objects.generate_cellpose_masks, objects.generate_cellpose_masks_sam):
        source = inspect.getsource(function)
        assert "_user_workers(settings.get('n_jobs')" in source
        assert "os.cpu_count()-2" not in source


def test_ops_n_workers_help_names_the_real_default():
    from spacr import ops_settings

    text = ops_settings.OPS_HELP["n_workers"] if hasattr(ops_settings, "OPS_HELP") else None
    if text is None:
        for value in vars(ops_settings).values():
            if isinstance(value, dict) and "n_workers" in value and isinstance(value["n_workers"], str):
                text = value["n_workers"]
    assert text and "core count" not in text and "26" in text
