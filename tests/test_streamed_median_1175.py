"""Item 1175: the median aggregations read the embedding directly out of core.

* every default output is byte-identical to ``spacr.ops_tvn`` at
  origin/nightly 284e03e8ba (loaded with ``git show``): gene and guide rows of
  the ``gene``, ``guide`` and ``gene_trim`` aggregations, in memory and out of
  core (with and without a scratch folder), at whitening epsilon 0 and above 0;
* :func:`spacr.ops_tvn._medians` with ``values`` equals the per-cell table's
  pandas median byte for byte, gaps and all-gap groups included;
* out of core no per-cell table is built: the medians get the embedding as
  ``values``.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from spacr import ops_tvn as T

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEFORE_1175 = "284e03e8ba"


def _module_at(commit):
    """``spacr.ops_tvn`` as it was at ``commit``, imported beside the package."""
    try:
        source = subprocess.run(["git", "-C", REPO, "show", f"{commit}:spacr/ops_tvn.py"], check=True,
                                capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git history with {commit} is not available (a shallow checkout, as on GitHub CI, holds no older commit; the byte-identity check runs locally)")
    import spacr

    name = f"_ops_tvn_at_{commit}_1175_{os.getpid()}"
    path = os.path.join(os.path.dirname(spacr.__file__), name + ".py")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(source)
    try:
        spec = importlib.util.spec_from_file_location(f"spacr.{name}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        os.remove(path)
    return module


@pytest.fixture(scope="module")
def before():
    """The module before item 1175."""
    return _module_at(BEFORE_1175)


def _data(seed=0, wells=3, n=700, features=30):
    """Three wells of correlated features, 12 targeting genes (three guides each) and 8 control guides."""
    rng = np.random.default_rng(seed)
    load = rng.normal(size=(6, features)) * np.geomspace(3, 0.05, 6)[:, None]
    genes = [f"G{i}" for i in range(12)]
    effect = {g: rng.normal(scale=0.5, size=6) for g in genes}
    controls = [f"nt{j}" for j in range(8)]
    values, metas = [], []
    for w in range(wells):
        is_control = rng.random(n) < 0.3
        gene = np.where(is_control, "", rng.choice(genes, n))
        guide = np.where(is_control, rng.choice(controls, n), "")
        latent = rng.normal(size=(n, 6)) + np.array([effect[g] if g else np.zeros(6) for g in gene])
        x = latent @ load + rng.normal(scale=0.05, size=(n, features)) + 0.2 * w
        values.append(x.astype(np.float32))
        metas.append(pd.DataFrame({"gene_symbol_0": np.where(is_control, np.char.add("nontargeting_", guide), gene),
                                   "cell_barcode_0": [f"{g}_{k % 3}" if g else "" for k, g in enumerate(gene)],
                                   "batch_values": f"W{w}"}))
    return values, metas, controls


def _md5(frame):
    """Content md5 of a profile table."""
    return hashlib.md5(pd.util.hash_pandas_object(frame, index=False).values.tobytes()).hexdigest()


def _run(module, agg, out_of_core, epsilon, scratch):
    """``cells_to_profiles`` of ``module`` with the given aggregation."""
    values, metas, controls = _data()
    recipe = module.profile_recipe({"pca": "brieflow", "agg": agg, "tvn": "brieflow"})
    return module.cells_to_profiles(values, metas, recipe, whiten_epsilon=epsilon, control_guides=controls,
                                    out_of_core=out_of_core, scratch_dir=scratch, min_cells=3)


def _same(new, old):
    """Byte-identical tables: columns, content md5 and the bytes of every numeric column."""
    assert list(new.columns) == list(old.columns)
    assert _md5(new) == _md5(old)
    for column in new.columns:
        if new[column].dtype.kind in "fiu":
            assert new[column].to_numpy().tobytes() == old[column].to_numpy().tobytes()
        else:
            assert new[column].tolist() == old[column].tolist()


@pytest.mark.parametrize("epsilon", [0.0, 0.1])
@pytest.mark.parametrize("mode", ["in_memory", "out_of_core", "out_of_core_on_disk"])
@pytest.mark.parametrize("agg", ["gene", "guide", "gene_trim"])
def test_every_aggregation_is_byte_identical_to_nightly_before_1175(before, agg, mode, epsilon, tmp_path):
    out_of_core = mode != "in_memory"
    scratch = str(tmp_path / "new") if mode == "out_of_core_on_disk" else None
    genes, guides, info = _run(T, agg, out_of_core, epsilon, scratch)
    old_scratch = str(tmp_path / "old") if mode == "out_of_core_on_disk" else None
    genes_old, guides_old, info_old = _run(before, agg, out_of_core, epsilon, old_scratch)
    _same(genes, genes_old)
    _same(guides, guides_old)
    for key in ("mode", "cells", "pcs", "tvn_dims", "embedding_on_disk"):
        assert info[key] == info_old[key]
    assert sorted(set(info) - {"pca", "blas_threads"}) == sorted(info_old)


@pytest.mark.parametrize("agg", ["gene", "guide"])
def test_out_of_core_equals_in_memory_for_the_medians(agg):
    genes_mem, guides_mem, _ = _run(T, agg, False, 0.0, None)
    genes_ooc, guides_ooc, info = _run(T, agg, True, 0.0, None)
    assert info["mode"] == "out_of_core"
    _same(genes_ooc, genes_mem)
    _same(guides_ooc, guides_mem)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_streamed_medians_equal_the_pandas_median_with_gaps(dtype):
    rng = np.random.default_rng(3)
    n, width = 5000, 12
    x = rng.standard_normal((n, width)).astype(dtype)
    x[rng.random((n, width)) < 0.02] = np.nan
    guide = rng.integers(0, 150, n).astype(str)
    gene = rng.integers(0, 20, n).astype(str)
    guide[guide == "7"] = "all_gap"
    x[guide == "all_gap"] = np.nan
    pcs = [f"PC_{j}" for j in range(width)]
    table = pd.DataFrame(x, columns=pcs)
    table["guide"], table["gene"] = guide, gene
    keep = rng.random(n) < 0.9
    cells = table[keep]
    for keys in (["guide", "gene"], "gene"):
        expected = T._medians(cells.groupby(keys), cells, pcs)
        labels = cells[["guide", "gene"]]
        streamed = T._medians(labels.groupby(keys), labels, pcs, values=x, rows=np.flatnonzero(keep))
        assert streamed.index.equals(expected.index)
        assert streamed.to_numpy().dtype == expected.to_numpy().dtype
        assert streamed.to_numpy().tobytes() == expected.to_numpy().tobytes()


def test_out_of_core_medians_read_the_embedding_not_a_cell_table(monkeypatch):
    seen = []
    real = T._medians

    def spy(grouped, cells, pcs, **kwargs):
        """Records whether the embedding came as ``values``."""
        seen.append(("values" in kwargs, list(cells.columns)))
        return real(grouped, cells, pcs, **kwargs)

    monkeypatch.setattr(T, "_medians", spy)
    _run(T, "gene", True, 0.0, None)
    assert seen and all(streamed for streamed, _columns in seen)
    assert all(not any(c.startswith("PC_") for c in columns) for _streamed, columns in seen)
    seen.clear()
    _run(T, "gene", False, 0.0, None)
    assert seen and not any(streamed for streamed, _columns in seen)
