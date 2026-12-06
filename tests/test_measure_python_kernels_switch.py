"""SPACR_PYTHON_KERNELS=1 keeps Measure's numba kernels in plain Python.

The coverage job sets it (tools/run_coverage_batches.py): compiled kernels
run outside the Python tracer, so run 47674228639 reported about 580
tested kernel lines of spacr/measure.py as untested. These tests pin both
sides of the switch, so the compile path stays measured while the job runs
every kernel as Python.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

import spacr.measure as M


@pytest.fixture
def fresh_kernels(monkeypatch):
    monkeypatch.setattr(M, "_COMPILED", {})
    monkeypatch.setattr(M, "_DILATION_KERNEL", None)
    return monkeypatch


def test_the_switch_keeps_every_kernel_in_python(fresh_kernels):
    fresh_kernels.setenv(M.PYTHON_KERNELS_ENV_VAR, "1")
    assert M._python_kernels_requested()
    assert M._compiled(M._joint_bins_kernel) is M._joint_bins_kernel
    assert M._dilation_reconstruction_kernel() is M._dilation_reconstruction
    assert M._dilation_reconstruction_kernel() is M._dilation_reconstruction


@pytest.mark.parametrize("value", ["", "0", "yes"])
def test_anything_but_one_compiles(fresh_kernels, value):
    pytest.importorskip("numba")
    fresh_kernels.setenv(M.PYTHON_KERNELS_ENV_VAR, value)
    assert not M._python_kernels_requested()
    kernel = M._compiled(M._joint_bins_kernel)
    assert kernel is not M._joint_bins_kernel
    assert kernel.py_func is M._joint_bins_kernel
    assert M._compiled(M._joint_bins_kernel) is kernel
    assert M._dilation_reconstruction_kernel().py_func is M._dilation_reconstruction


def test_without_numba_the_kernels_stay_python(fresh_kernels):
    fresh_kernels.delenv(M.PYTHON_KERNELS_ENV_VAR, raising=False)
    fresh_kernels.setitem(sys.modules, "numba", None)
    assert M._compiled(M._joint_bins_kernel) is M._joint_bins_kernel
    assert M._dilation_reconstruction_kernel() is None
    assert M._dilation_reconstruction_kernel() is None


def test_python_dilation_reconstruction_matches_skimage(fresh_kernels):
    np = pytest.importorskip("numpy")
    from skimage.morphology import reconstruction

    fresh_kernels.setenv(M.PYTHON_KERNELS_ENV_VAR, "1")
    rng = np.random.default_rng(7)
    mask = rng.random((9, 11))
    seed = np.minimum(mask, rng.random((9, 11)) * 0.5)
    got = M._reconstruct_by_dilation(seed, mask)
    assert np.allclose(got, reconstruction(seed, mask, method="dilation"))


def test_the_coverage_runner_sets_the_switch_measure_reads():
    path = Path(__file__).resolve().parents[1] / "tools" / "run_coverage_batches.py"
    spec = importlib.util.spec_from_file_location("_run_coverage_batches", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    assert runner.PYTHON_KERNELS_ENV == M.PYTHON_KERNELS_ENV_VAR
    assert path.read_text(encoding="utf-8").count(
        "environment[PYTHON_KERNELS_ENV] = \"1\"") == 2
