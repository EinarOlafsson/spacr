"""A Measure worker computes on one thread, not on every core (1.5.1.5).

On a real Mac, Measure's six default workers each sized numpy/BLAS, numba,
torch and OpenCV to all eight cores; the load reached 75 and the machine
froze. The pool now starts its workers with the thread variables set to one
and each worker's initializer holds the already-imported libraries to one.
"""
from __future__ import annotations

import multiprocessing
import os

from spacr import measure


def _what_the_worker_sees(_):
    """Report the thread settings inside a pool worker."""
    import numpy  # noqa: F401
    from threadpoolctl import threadpool_info
    import sys

    qt_widgets = sys.modules.get("PySide6.QtWidgets")
    assert qt_widgets is None or qt_widgets.QApplication.instance() is None
    env = {name: os.environ.get(name)
           for name in measure._WORKER_THREAD_VARIABLES}
    pools = sorted({int(p["num_threads"]) for p in threadpool_info()})
    return env, pools


def test_a_spawned_measure_worker_sees_one_thread_everywhere():
    """Every variable is 1 and every native pool runs one thread."""
    before = {name: os.environ.get(name)
              for name in measure._WORKER_THREAD_VARIABLES}
    ctx = multiprocessing.get_context("spawn")
    with measure._single_threaded_children():
        with ctx.Pool(2, initializer=measure._initialize_measure_worker,
                      initargs=()) as pool:
            workers = tuple(pool._pool)
            seen = pool.map(_what_the_worker_sees, range(2))
            pool.close()
            pool.join()
    assert len(workers) == 2 and len({worker.pid for worker in workers}) == 2
    assert all(worker.exitcode == 0 and not worker.is_alive() for worker in workers)
    for env, pools in seen:
        assert env == {name: "1" for name in measure._WORKER_THREAD_VARIABLES}
        assert all(n == 1 for n in pools), pools
    after = {name: os.environ.get(name)
             for name in measure._WORKER_THREAD_VARIABLES}
    assert after == before, "the parent's own environment was not restored"


def test_the_initializer_still_hands_over_the_writer_endpoint(monkeypatch):
    """The queued-SQLite path keeps its producer handle."""
    monkeypatch.setattr(measure, "_MEASURE_WRITE_ENDPOINT", None)
    for name in measure._WORKER_THREAD_VARIABLES:
        monkeypatch.setenv(name, os.environ.get(name, "8"))
    marker = object()
    measure._initialize_measure_worker(marker)
    assert measure._MEASURE_WRITE_ENDPOINT is marker
    assert all(os.environ[n] == "1" for n in measure._thread_variables())


def test_optional_thread_library_refusals_preserve_the_writer_endpoint_and_worker_budget(monkeypatch):
    import importlib

    threadpoolctl = importlib.import_module('threadpoolctl')
    torch = importlib.import_module('torch')
    cv2 = importlib.import_module('cv2')
    calls = []

    def refuse(name):
        def fail(*args, **kwargs):
            calls.append(name)
            raise RuntimeError('optional thread controller unavailable')
        return fail

    for name in measure._WORKER_THREAD_VARIABLES:
        monkeypatch.setenv(name, os.environ.get(name, '8'))
    monkeypatch.setattr(threadpoolctl, 'threadpool_limits', refuse('blas'))
    monkeypatch.setattr(torch, 'set_num_threads', refuse('torch'))
    monkeypatch.setattr(cv2, 'setNumThreads', refuse('cv2'))
    monkeypatch.setattr(measure, '_MEASURE_WRITE_ENDPOINT', None)
    endpoint = object()
    measure._initialize_measure_worker(endpoint)
    assert measure._MEASURE_WRITE_ENDPOINT is endpoint
    assert calls == ['blas', 'torch', 'cv2']
    assert all(os.environ[name] == '1' for name in measure._thread_variables())


_NUMBA_AFTER_AN_IN_PROCESS_WORKER = """
import os
os.environ.pop("NUMBA_NUM_THREADS", None)
import numba
import numpy as np
from spacr import measure

@numba.njit(parallel=True)
def total(values):
    out = 0.0
    for i in numba.prange(values.size):
        out += values[i]
    return out

total(np.ones(8))
measure._limit_worker_threads()
with measure._single_threaded_children():
    pass
numba.njit(lambda x: x + 1)(1)
with measure._single_threaded_children():
    numba.njit(lambda x: x + 2)(1)
print("ok")
"""


def test_a_worker_run_in_this_process_leaves_numba_compiling():
    """CI run 47189693566: a Measure worker run in the test process (a thread
    pool) set NUMBA_NUM_THREADS=1 after numba's pool had started with the
    core count, and every numba compile after it in that process raised
    "Cannot set NUMBA_NUM_THREADS to a different value"."""
    import subprocess
    import sys

    import pytest

    pytest.importorskip("numba")
    env = dict(os.environ)
    env.pop("NUMBA_NUM_THREADS", None)
    done = subprocess.run([sys.executable, "-c", _NUMBA_AFTER_AN_IN_PROCESS_WORKER],
                          capture_output=True, text=True, env=env, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().endswith("ok")
