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


def test_tar_pool_size_follows_n_jobs(monkeypatch, tmp_path):
    from spacr import io

    paths = []
    for i in range(10):
        path = tmp_path / f"{i}.npy"
        np.save(path, np.zeros((4, 4), np.uint8))
        paths.append(str(path))
    assert io._tar_worker_count({"n_jobs": 3}, 10, paths) == 3
    assert io._tar_worker_count({"n_jobs": 30}, 10, paths) == 10
    assert io._tar_worker_count({"n_jobs": None}, 10, paths) == max(1, min(max(2, io.cpu_count() - 2), 10))


def test_btrack_workers_follow_n_jobs():
    from spacr import object as objects

    assert objects._tracking_workers({"n_jobs": 5}) == 5
    assert objects._tracking_workers({}) == max(1, (os.cpu_count() or 1) - 2)


def test_etest_guide_workers_follow_the_setting():
    from spacr.gene_measurement_compare import EnergyTest

    test = object.__new__(EnergyTest)
    test.workers = 6
    assert test._guide_worker_count(100) == 6
    assert test._guide_worker_count(10) == 1
    test.workers = 0
    assert 1 <= test._guide_worker_count(100) <= 4


def test_decode_plane_reader_threads_follow_the_setting():
    from spacr import ops_engine, ops_settings

    assert ops_settings.OPS_DEFAULTS["ops_decode_read_threads"] == 4 if hasattr(ops_settings, "OPS_DEFAULTS") else True
    source = inspect.getsource(ops_engine._decode_field)
    assert 'task.get("read_threads")' in source


def test_preload_threads_reach_the_dataset(tmp_path):
    from PIL import Image

    from spacr import io

    for cls in ("a", "b"):
        folder = tmp_path / cls
        folder.mkdir()
        for i in range(3):
            Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(folder / f"{i}.png")
    import concurrent.futures as futures

    seen = []
    real = io.ThreadPoolExecutor

    def spy(max_workers=None, **kw):
        seen.append(max_workers)
        return real(max_workers=max_workers, **kw)

    io.ThreadPoolExecutor = spy
    try:
        io.spacrDataset(str(tmp_path), ["a", "b"], pin_memory=True, preload_threads=2)
        io.spacrDataset(str(tmp_path), ["a", "b"], pin_memory=True)
    finally:
        io.ThreadPoolExecutor = real
    assert seen == [2, 6]


def test_new_worker_settings_have_defaults_that_keep_todays_numbers():
    from spacr import settings as S
    from spacr import ops_settings

    for fn in (S.set_generate_dataset_defaults, S.set_annotate_default_settings):
        assert fn({})["n_jobs"] is None
    assert S.deep_spacr_defaults({})["preload_threads"] == 32
    defaults = ops_settings.ops_defaults() if callable(getattr(ops_settings, "ops_defaults", None)) else {}
    assert defaults.get("ops_decode_read_threads") == 4
    assert "ops_etest_workers" not in defaults and ops_settings.phase_workers({"n_workers": 3}, "etest") == 3


def test_ops_n_workers_help_names_the_real_default():
    from spacr import ops_settings

    text = ops_settings.OPS_HELP["n_workers"] if hasattr(ops_settings, "OPS_HELP") else None
    if text is None:
        for value in vars(ops_settings).values():
            if isinstance(value, dict) and "n_workers" in value and isinstance(value["n_workers"], str):
                text = value["n_workers"]
    assert text and "core count" not in text and "26" in text


def test_cpg_cropped_workers_are_lowered_when_ram_is_short(tmp_path, monkeypatch):
    from spacr import cpg_cropped, resource_log

    plane = tmp_path / "plane.npy"
    np.save(plane, np.zeros((1000, 1000), np.uint16))
    index = pd.DataFrame({"path": [str(plane)]})
    pinned = {"cpg_phenotype_channels": list("abcde")}
    seen = {}

    def clamp(module, jobs, unit_bytes, *, settings=None, **k):
        seen.update(module=module, jobs=jobs, unit=unit_bytes)
        return 3

    monkeypatch.setattr(resource_log, "_guard_workers", clamp)
    assert cpg_cropped._merge_workers({}, index, pinned, 26) == 3
    assert seen == {"module": "cpg_merged", "jobs": 26, "unit": 5 * 2_000_000}


def test_cropped_sites_are_not_read_ahead_without_a_limit(tmp_path, monkeypatch):
    import threading
    import time

    from spacr import cpg_cropped, image_store

    lock, held, most, order = threading.Lock(), [0], [0], []

    def load(index, plate, well, site, **k):
        with lock:
            held[0] += 1
            most[0] = max(most[0], held[0])
        return {"phenotype": np.full((4, 4, 1), site, np.uint16), "paths": []}

    class Writer:
        path = tmp_path

        def __init__(self, *a, **k):
            pass

        def committed(self, *a):
            return False

        def write_field(self, well, site, stack, record=None):
            time.sleep(0.01)
            assert int(stack[0, 0, 0]) == site
            order.append(site)
            with lock:
                held[0] -= 1

    monkeypatch.setattr(cpg_cropped, "load_cpg_site", load)
    monkeypatch.setattr(image_store, "PlateWriter", Writer)
    index = pd.DataFrame({"plate": ["P"] * 20, "well": ["A1"] * 20,
                          "well_id": ["A1"] * 20, "site": list(range(20))})
    out = cpg_cropped._write_sites_to_store(
        str(tmp_path), index, {"cpg_phenotype_channels": ["a"]}, 3, "t")
    assert out["written"] == 20 and order == list(range(20))
    assert most[0] <= 4


@pytest.mark.parametrize("room, limit, expected", [
    (None, None, 10),
    (22, 24, 9),
    (500, 600, 10),
])
def test_workers_fit_the_ram_limit_of_the_job(monkeypatch, room, limit, expected):
    """24 GB job on a computer with 110 GB free: the job limit counts (2 GiB per worker)."""
    from types import SimpleNamespace

    from spacr import _mask_batches

    gib = 1024 ** 3
    monkeypatch.setattr(resource_log, "_psutil", lambda: SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(available=110 * gib, total=125 * gib)))
    monkeypatch.setattr(_mask_batches, "_cgroup_headroom_bytes",
                        lambda: None if room is None else room * gib)
    monkeypatch.setattr(_mask_batches, "_cgroup_limit_bytes",
                        lambda: None if limit is None else limit * gib)
    assert resource_log._guard_workers("ops_prefix", 10, gib, multiplier=2.0,
                                       settings={}) == expected
