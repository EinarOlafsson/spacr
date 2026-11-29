"""Item 1065: spaCR worker processes run with numpy huge pages off.

numpy huge-page requests made each large-array fault compact memory; the
stall showed as memory pressure and systemd-oomd killed a ph_measure scope
that never reached its memory limit. Every process pool spaCR starts goes
through one worker start (:func:`spacr.resource_log._worker_start`).
"""
import multiprocessing

import pytest

from spacr import resource_log


def _hugepage_state(_=None):
    """Turn huge pages off and return whether they were on before (numpy returns the old flag)."""
    from numpy._core.multiarray import _set_madvise_hugepage

    return bool(_set_madvise_hugepage(False))


def _mark(path):
    with open(path, "w") as handle:
        handle.write("ran")


@pytest.fixture(autouse=True)
def _no_numpy_env(monkeypatch):
    monkeypatch.delenv("NUMPY_MADVISE_HUGEPAGE", raising=False)


def test_the_executor_workers_run_with_huge_pages_off():
    context = multiprocessing.get_context("spawn")
    with resource_log._parallel_process_executor(max_workers=1, mp_context=context) as pool:
        assert pool.submit(_hugepage_state).result(timeout=120) is False


def test_the_pool_workers_run_with_huge_pages_off():
    context = multiprocessing.get_context("spawn")
    pool = resource_log._parallel_pool(1, context=context)
    try:
        assert pool.map(_hugepage_state, [0])[0] is False
    finally:
        pool.close()
        pool.join()


def test_the_caller_initializer_still_runs(tmp_path):
    flag = tmp_path / "init.txt"
    context = multiprocessing.get_context("spawn")
    with resource_log._parallel_process_executor(
            max_workers=1, mp_context=context, initializer=_mark,
            initargs=(str(flag),)) as pool:
        assert pool.submit(_hugepage_state).result(timeout=120) is False
    assert flag.read_text() == "ran"


def test_an_explicit_environment_choice_wins(monkeypatch):
    monkeypatch.setenv("NUMPY_MADVISE_HUGEPAGE", "1")
    assert resource_log._numpy_hugepages_off() is False


def test_the_helper_turns_huge_pages_off_in_this_process():
    from numpy._core.multiarray import _set_madvise_hugepage

    before = _set_madvise_hugepage(True)
    try:
        assert resource_log._numpy_hugepages_off() is True
        assert _set_madvise_hugepage(False) is False
    finally:
        _set_madvise_hugepage(before)
