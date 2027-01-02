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
import sys
import threadpoolctl
from spacr import ops_tvn as T
genes, guides, info = T.profile_cell_tables({"ops_profile_cells": sys.argv[1], "plate": "P1",
                                             "ops_profile_min_cells": 10, "ops_profile_recipe": sys.argv[3]})
genes.to_parquet(sys.argv[2] + "_genes.parquet")
guides.to_parquet(sys.argv[2] + "_guides.parquet")
blas = [p["num_threads"] for p in threadpoolctl.threadpool_info() if p["user_api"] == "blas"]
print("THREADS", max(blas), info["blas_threads"])
"""


@pytest.mark.parametrize("recipe", ["brieflow_aggregate", "cell_tvn_nt"])
def test_a_recipe_is_equal_in_processes_of_1_and_8_threads(tmp_path, recipe):
    """The whole of profile_cell_tables in two processes.

    With OpenBLAS's Haswell kernel, which the hosted machines use, the recipe brieflow_aggregate differs by
    0.007 between 1 and 8 threads when the number is not held; with the AVX-512 kernel it does not differ.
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
        # The promise is exact equality, so this still fails on any difference. What
        # it adds is the SIZE of it: a failure that only says "not equal" cannot tell
        # rounding in the last digits from a real difference, and the machines where
        # this fails are not the machines anyone can read it on.
        assert _size_of_the_difference(one, eight) == "", (
            f"{recipe} {table}: " + _size_of_the_difference(one, eight))
        pd.testing.assert_frame_equal(one, eight, check_exact=True)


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
