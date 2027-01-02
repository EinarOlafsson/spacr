"""Item 1275: a direct call of cells_to_profiles gives the same profile whatever number of threads the process has."""
import os
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from spacr import ops_tvn as T

threadpoolctl = pytest.importorskip("threadpoolctl")


def _wells(cells=90, columns=160):
    rng = np.random.default_rng(3)
    genes = [f"g{i}" for i in range(12)] + ["nontargeting_a", "nontargeting_b"]
    values, metas = [], []
    for well in ("A1", "A2"):
        gene = np.repeat(genes, cells)
        base = rng.normal(size=(len(gene), 25)) @ rng.normal(size=(25, columns))
        values.append((base + 0.3 * rng.normal(size=base.shape)).astype(np.float32))
        metas.append(pd.DataFrame({"gene_symbol_0": gene, "batch_values": well,
                                   "cell_barcode_0": [f"{g}_s{i % 2}" for i, g in enumerate(gene)]}))
    return values, metas


def _profile(function=T.cells_to_profiles, **size):
    values, metas = _wells(**size)
    return function(values, metas, T.profile_recipe("cell_tvn_nt"), whiten_epsilon=0.0,
                               control_guides=["nontargeting_a_s0", "nontargeting_b_s1"])


def _used():
    return {pool["num_threads"] for pool in threadpoolctl.threadpool_info() if pool["user_api"] == "blas"}


def test_a_direct_call_is_equal_at_1_4_and_8_threads_and_records_the_number():
    made = []
    for threads in (1, 4, 8):
        with threadpoolctl.threadpool_limits(limits=threads):
            before = _used()
            made.append(_profile())
            assert _used() == before, "the caller's own limit is back afterwards"
    for genes, guides, info in made[1:]:
        pd.testing.assert_frame_equal(genes, made[0][0], check_exact=True)
        pd.testing.assert_frame_equal(guides, made[0][1], check_exact=True)
    assert [info["blas_threads"] for _g, _s, info in made] == [2, 2, 2]


def test_the_thread_count_changes_a_profile_that_does_not_hold_it():
    """The fault itself: at this size the unprotected function differs between 1 and 4 threads."""
    size, open_function = dict(cells=600, columns=600), T.cells_to_profiles.__wrapped__
    free, held = [], []
    for threads in (1, 4):
        with threadpoolctl.threadpool_limits(limits=threads):
            free.append(_profile(open_function, **size)[0])
            held.append(_profile(**size)[0])
    pd.testing.assert_frame_equal(held[0], held[1], check_exact=True)
    numbers = [f.select_dtypes("number").to_numpy() for f in free]
    if np.array_equal(*numbers):
        pytest.skip("this BLAS gives equal sums at 1 and 4 threads")


def test_a_run_that_chose_its_own_number_keeps_it(monkeypatch):
    seen, embed = [], T._profile_embedding

    def watched(*args, **kwargs):
        seen.append(_used())
        return embed(*args, **kwargs)

    monkeypatch.setattr(T, "_profile_embedding", watched)
    with T._pinned_blas(True, 1):
        assert _profile()[2]["blas_threads"] == 1
    assert seen == [{1}]
    with T._pinned_blas(False):
        assert _profile()[2]["blas_threads"] is None
    assert _profile()[2]["blas_threads"] == 2 and T._BLAS_CHOICE.get() is None


def _size_of_the_difference(one, eight) -> str:
    """How far apart two profiles are, column by column, or "" when they are equal.

    For each column that differs: the largest absolute difference, the largest
    relative one, how many values changed SIGN, and the magnitude of the values
    themselves - enough to tell rounding in the last digits from a difference
    that changes what the profile says. Near-equal components of a PCA can swap
    order or sign, so sign flips are worth counting on their own.
    """
    if list(one.columns) != list(eight.columns):
        return (f"the columns differ: {sorted(set(one.columns) ^ set(eight.columns))[:8]}")
    if len(one) != len(eight):
        return f"{len(one)} rows against {len(eight)}"
    worst = []
    for column in one.columns:
        first, second = one[column], eight[column]
        if first.dtype.kind not in "fiu":
            if not first.equals(second):
                worst.append((float("inf"), 0.0, column, 0, 0.0))
            continue
        a_values, b_values = first.to_numpy(float), second.to_numpy(float)
        apart = np.abs(a_values - b_values)
        if not np.nanmax(apart):
            continue
        scale = np.maximum(np.abs(a_values), np.abs(b_values))
        relative = np.nanmax(np.where(scale > 0, apart / np.where(scale == 0, np.nan, scale), 0.0))
        flips = int(np.sum(np.sign(a_values) != np.sign(b_values)))
        worst.append((float(np.nanmax(apart)), float(relative), column, flips,
                      float(np.nanmax(scale))))
    if not worst:
        return ""
    worst.sort(reverse=True)
    lines = [f"{len(worst)} of {len(one.columns)} column(s) differ between 1 and 8 threads"]
    for apart, relative, column, flips, magnitude in worst[:6]:
        lines.append(f"  {column}: max |difference| {apart:.3e}, relative {relative:.3e}, "
                     f"{flips} value(s) changed sign, |value| up to {magnitude:.3e}")
    return "; ".join(lines)


_RECIPE_RUN = """
import json, os, sys
import numpy as np
import threadpoolctl
from spacr import ops_tvn as T

# Record each BLAS-borne step of the profile as a small fixed summary, so a run that
# differs can say WHICH step differs first instead of only that the tables do.
steps, basis, rotate = {}, T._control_basis, T._Rotation.transform
cov = np.cov


def _keep(name, array):
    flat = np.asarray(array, np.float64).ravel()
    steps.setdefault(name, flat[:2000].tolist())


def watched_cov(*arguments, **keywords):
    out = cov(*arguments, **keywords)
    _keep("covariance", out)
    return out


def watched_basis(*arguments, **keywords):
    out = basis(*arguments, **keywords)
    _keep("control mean", out["mean"])
    _keep("rotation eigenvalues", out["eigvals"])
    _keep("rotation eigenvectors", out["eigvecs"])
    return out


def watched_rotate(self, x):
    out = rotate(self, x)
    _keep("projection", out)
    return out


np.cov = watched_cov
T._control_basis = watched_basis
T._Rotation.transform = watched_rotate

genes, guides, info = T.profile_cell_tables({"ops_profile_cells": sys.argv[1], "plate": "P1",
                                             "ops_profile_min_cells": 10, "ops_profile_recipe": sys.argv[3]})
genes.to_parquet(sys.argv[2] + "_genes.parquet")
guides.to_parquet(sys.argv[2] + "_guides.parquet")
pools = threadpoolctl.threadpool_info()
blas = [p["num_threads"] for p in pools if p["user_api"] == "blas"]
with open(sys.argv[2] + "_steps.json", "w") as handle:
    json.dump({"steps": steps, "pools": pools, "cpu_count": os.cpu_count(),
               "environment": {name: os.environ.get(name) for name in
                               ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_CORETYPE",
                                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}}, handle)
print("THREADS", max(blas), info["blas_threads"])
"""


@pytest.mark.parametrize("recipe", ["brieflow_aggregate", "cell_tvn_nt"])
def test_a_recipe_is_equal_in_processes_of_1_and_8_threads(tmp_path, recipe):
    """The whole of profile_cell_tables in two processes, to the stated tolerance.

    WHAT IS PROMISED, and what is not. A profile is reproduced EXACTLY on one
    machine at one thread count, which is what the rest of this file holds. It
    is NOT bitwise equal between thread counts: the covariance is summed by a
    threaded gemm, so its order changes with the count, and measurement on
    300,000 rows by 300 columns in pure float64 put 2 threads 1.3e-11 away from
    1 (relative 1.9e-05) with no sign flips. The float32 projection and the
    per-gene means after it amplify that, to about 1.0e-4 absolute and 8e-4
    relative on the hosted machines.

    So what is held here is the tolerance in the docstring of
    :func:`spacr.ops_tvn.profile_cell_tables`: every value within 2e-3
    relative, no value changing sign, and the order of the genes within each
    component unchanged to a rank correlation of 0.9999 - the last because a
    profile is read as a ranking, and a rounding that reordered the genes would
    not be rounding.

    Holding the count at ONE thread would make it bitwise equal between counts
    and costs nothing at plate scale (item 1275 in the feature list carries the
    measurement). It changes the last digits of every profile, so it waits for
    the release after the paper.

    On failure this names what the two processes actually had - the pools, the
    CPU count and the thread variables - and which step of the profile differs
    FIRST, so the cause does not have to be guessed from a table of numbers.
    """
    from tests.test_ops_brieflow_aggregate_1141c import _write_cells

    if (os.cpu_count() or 1) < 2:
        pytest.skip("this computer has one CPU")
    cells = _write_cells(tmp_path / "cells")
    process_threads = set()
    for threads in ("1", "8"):
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path),
               **{name: threads for name in T._BLAS_THREAD_VARIABLES}}
        if platform.machine().lower() in ("x86_64", "amd64"):
            env["OPENBLAS_CORETYPE"] = "Haswell"
        done = subprocess.run([sys.executable, "-c", _RECIPE_RUN, str(cells), str(tmp_path / threads), recipe],
                              env=env, capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stderr[-3000:]
        told = done.stdout.split("THREADS ")[1].split()
        process_threads.add(told[0])
        assert told[1] == "2"
    assert len(process_threads) == 2, "the two processes have different limits"
    for table in ("genes", "guides"):
        one, eight = (pd.read_parquet(tmp_path / f"{threads}_{table}.parquet") for threads in ("1", "8"))
        outside = _outside_the_tolerance(one, eight)
        assert not outside, (f"{recipe} {table}: " + "; ".join(outside) + ".\n"
                             + _size_of_the_difference(one, eight) + "\n"
                             + _what_the_processes_had(tmp_path))


#: The difference two thread counts may make to a profile: the relative size of
#: any one value, with no sign change and no reordering of the genes.
TOLERANCE = 2e-3
#: The least Spearman correlation of the genes within one component (item 1275).
RANK_AGREEMENT = 0.9999


def _outside_the_tolerance(one, eight):
    """What breaks the stated tolerance between two profiles, or an empty list.

    :param one: the profile of the first process.
    :param eight: the profile of the second.
    :returns: one line per column that is too far apart, changes a sign or
        reorders the genes.
    """
    if list(one.columns) != list(eight.columns) or len(one) != len(eight):
        return [f"the tables do not have the same shape: {one.shape} against {eight.shape}"]
    broken = []
    for column in one.columns:
        first, second = one[column], eight[column]
        if first.dtype.kind not in "fiu":
            if not first.equals(second):
                broken.append(f"{column} (not a number) differs")
            continue
        a_values, b_values = first.to_numpy(float), second.to_numpy(float)
        apart = np.abs(a_values - b_values)
        if not np.nanmax(apart):
            continue
        scale = np.maximum(np.abs(a_values), np.abs(b_values))
        relative = np.nanmax(np.where(scale > 0, apart / np.where(scale == 0, np.nan, scale), 0.0))
        flips = int(np.sum(np.sign(a_values) != np.sign(b_values)))
        if relative > TOLERANCE:
            broken.append(f"{column} differs by {relative:.3e} relative, over {TOLERANCE:.0e}")
        if flips:
            broken.append(f"{column} has {flips} value(s) that changed sign")
        agreement = _rank_agreement(a_values, b_values)
        if agreement < RANK_AGREEMENT:
            broken.append(f"{column} reorders the genes, rank correlation {agreement:.6f}")
    return broken


def _rank_agreement(a_values, b_values):
    """The Spearman correlation of two columns, 1.0 when one of them is constant."""
    usable = ~(np.isnan(a_values) | np.isnan(b_values))
    if usable.sum() < 3:
        return 1.0
    first = pd.Series(a_values[usable]).rank().to_numpy()
    second = pd.Series(b_values[usable]).rank().to_numpy()
    if not first.std() or not second.std():
        return 1.0
    return float(np.corrcoef(first, second)[0, 1])


def _what_the_processes_had(folder):
    """The pools, CPU count, thread variables and first differing step of both processes.

    A difference between thread counts is only worth chasing with the facts of
    the two processes in hand, and the machines this differs on are not the
    machines anyone reads it on.
    """
    import json

    said = []
    records = {}
    for threads in ("1", "8"):
        path = folder / f"{threads}_steps.json"
        if not path.exists():
            return f"no record of the processes at {path}"
        records[threads] = json.loads(path.read_text())
    for threads, record in records.items():
        pools = ", ".join(f"{pool.get('internal_api')} {pool.get('num_threads')} "
                          f"({pool.get('threading_layer')})" for pool in record["pools"])
        asked = ", ".join(f"{name}={value}" for name, value in record["environment"].items()
                          if value is not None)
        said.append(f"the {threads}-thread process: {record['cpu_count']} CPU(s), pools {pools}; {asked}")
    first, names = None, list(records["1"]["steps"])
    for name in names:
        a_values = np.asarray(records["1"]["steps"].get(name, []), float)
        b_values = np.asarray(records["8"]["steps"].get(name, []), float)
        if a_values.shape != b_values.shape:
            said.append(f"step {name}: {a_values.shape} against {b_values.shape}")
            first = first or name
            continue
        apart = float(np.nanmax(np.abs(a_values - b_values))) if a_values.size else 0.0
        said.append(f"step {name}: max |difference| {apart:.3e}")
        if apart and first is None:
            first = name
    said.append(f"the first step that differs: {first or 'none of them'}")
    return "\n".join(said)


def test_the_filter_and_the_impute_run_at_the_held_number(tmp_path, monkeypatch):
    from tests.test_ops_brieflow_aggregate_1141c import _write_cells

    seen, well = [], T._profile_well

    def watched(*args, **kwargs):
        seen.append(T._BLAS_CHOICE.get())
        return well(*args, **kwargs)

    monkeypatch.setattr(T, "_profile_well", watched)
    with threadpoolctl.threadpool_limits(limits=1):
        info = T.profile_cell_tables({"ops_profile_cells": str(_write_cells(tmp_path / "cells")), "plate": "P1",
                                      "ops_profile_min_cells": 10,
                                      "ops_profile_recipe": "brieflow_aggregate"})[2]
    assert seen == [(2,)] * 3 and info["blas_threads"] == 2
