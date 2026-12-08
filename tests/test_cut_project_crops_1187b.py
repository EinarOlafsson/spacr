"""Item 1187b: the ``ph_crops`` RAM guard uses 1.5 x the measured per-worker peak.

Home measured ``spacr crops`` of plate B A2: 6 workers, total maxrss 7.36 GB,
so 1.23 GB per worker; the guard reserves 1.5 x that (1.84 GB) per worker,
or more for a field larger than the measured run's.
"""
from __future__ import annotations

import numpy as np
import pytest

from spacr import crops as crops_module
from spacr import resource_log
from tests import test_cut_project_crops_1187 as _base

models = _base.models


def test_the_per_worker_estimate_is_one_and_a_half_times_the_measured_peak():
    """1.5 x (7.36 GB / 6 workers)."""
    assert crops_module.PH_CROPS_WORKER_PEAK_BYTES == pytest.approx(1.2267e9, rel=1e-3)
    assert crops_module.PH_CROPS_WORKER_BYTES == pytest.approx(1.5 * 7.36e9 / 6, rel=1e-6)


def test_a_small_field_gets_the_measured_estimate_and_a_large_one_more(tmp_path, monkeypatch):
    """The measured floor holds for small masks; a field-based estimate above it wins."""
    small = tmp_path / "small.npy"
    np.save(small, np.zeros((64, 64), np.uint32))
    assert crops_module._ph_crops_worker_bytes(small, 4) == crops_module.PH_CROPS_WORKER_BYTES
    monkeypatch.setattr(resource_log, "_array_file_nbytes", lambda _path: 12000 * 12000 * 4)
    assert crops_module._ph_crops_worker_bytes(small, 4) == 12000 * 12000 * 4 * 5 * 4


def test_the_cutter_guards_its_workers_with_the_measured_estimate(tmp_path, monkeypatch, models):
    """cut_project_crops hands the guard the per-worker bytes with multiplier 1 (no second factor).

    The modules are looked up in ``sys.modules`` at call time, so a suite test
    that reloaded them earlier cannot leave the spy on a stale module.
    """
    pytest.importorskip("scipy")
    pytest.importorskip("zarr")
    from tests import test_cut_project_crops_1187 as base

    root = tmp_path / "p"
    settings, _report = base._build(root, False)
    base._forget(root)
    seen = []

    def guard(module, n_jobs, unit_bytes, **kwargs):
        """Record the call and keep one worker."""
        seen.append((module, n_jobs, unit_bytes, kwargs.get("multiplier")))
        return 1

    import importlib

    live_log = importlib.import_module("spacr.resource_log")
    live_crops = importlib.import_module("spacr.crops")
    monkeypatch.setattr(live_log, "_guard_workers", guard)
    out = live_crops.cut_project_crops(root / "run", settings={**settings, "n_workers": 2})
    assert out["wells"]["A1"]["crops"] == 8
    assert seen == [("ph_crops", 2, live_crops.PH_CROPS_WORKER_BYTES, 1.0)]
    plan = resource_log._ram_plan(crops_module.PH_CROPS_WORKER_BYTES, 6, module="ph_crops", multiplier=1.0)
    if plan is not None:
        assert plan["per_worker"] == crops_module.PH_CROPS_WORKER_BYTES
