"""Item 1275: a direct call of cells_to_profiles gives the same profile whatever number of threads the process has."""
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
