"""Item 1174: the 0.99 PCA variance of the gene profiles is a setting, ``ops_profile_pca_variance``.

* default 0.99 in ``OPS_DEFAULTS``; the profiles at the default are
  byte-identical to those of origin/nightly 284e03e8ba (before 1174), in
  memory and out of core, for both PCA recipes;
* a custom value reaches every path of ``_profile_embedding`` (in memory and
  out of core, ``'c0'`` and ``'brieflow'``), ``cells_to_profiles``, the
  profile phase and the aggregate phase's TVN tables;
* the legacy TVN engine keeps 0.99 and refuses another value; values outside
  (0, 1) are refused.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from spacr import ops_tvn as T
from spacr.ops_settings import OPS_DEFAULTS, OPS_TOOLTIPS, ops_defaults

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEFORE_1174 = "284e03e8ba"
RECIPES = ("brieflow", "c0")


def _data(seed=0, wells=3, n=900, features=40):
    """Three wells of correlated features, 40 targeting genes and 8 control guides."""
    rng = np.random.default_rng(seed)
    load = rng.normal(size=(8, features)) * np.geomspace(3, 0.05, 8)[:, None]
    genes = [f"G{i}" for i in range(12)]
    effect = {g: rng.normal(scale=0.5, size=8) for g in genes}
    controls = [f"nt{j}" for j in range(8)]
    values, metas = [], []
    for w in range(wells):
        is_control = rng.random(n) < 0.3
        gene = np.where(is_control, "", rng.choice(genes, n))
        guide = np.where(is_control, rng.choice(controls, n), "")
        latent = rng.normal(size=(n, 8)) + np.array([effect[g] if g else np.zeros(8) for g in gene])
        x = latent @ load + rng.normal(scale=0.05, size=(n, features)) + 0.2 * w
        values.append(x.astype(np.float32))
        metas.append(pd.DataFrame({"gene_symbol_0": np.where(is_control, np.char.add("nontargeting_", guide), gene),
                                   "cell_barcode_0": [f"{g}_{k % 3}" if g else "" for k, g in enumerate(gene)],
                                   "batch_values": f"W{w}"}))
    return values, metas, controls


def _profiles(module, pca, out_of_core, **kwargs):
    """``cells_to_profiles`` of ``module`` on :func:`_data`."""
    values, metas, controls = _data()
    recipe = module.profile_recipe({"pca": pca, "agg": "gene_trim", "tvn": "brieflow"})
    return module.cells_to_profiles(values, metas, recipe, whiten_epsilon=0.0, control_guides=controls,
                                    out_of_core=out_of_core, **kwargs)


def _md5(frame):
    """Content md5 of a profile table."""
    return hashlib.md5(pd.util.hash_pandas_object(frame, index=False).values.tobytes()).hexdigest()


def _module_at(commit):
    """``spacr.ops_tvn`` as it was at ``commit``, imported beside the package."""
    try:
        source = subprocess.run(["git", "-C", REPO, "show", f"{commit}:spacr/ops_tvn.py"], check=True,
                                capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git history with {commit} is not available (a shallow checkout, as on GitHub CI, holds no older commit; the byte-identity check runs locally)")
    import spacr

    name = f"_ops_tvn_at_{commit}_1174_{os.getpid()}"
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


def test_the_default_is_099_with_a_tooltip_and_no_schema_row():
    from spacr import settings as S

    assert OPS_DEFAULTS["ops_profile_pca_variance"] == 0.99
    assert ops_defaults({})["ops_profile_pca_variance"] == 0.99
    assert "Default 0.99" in OPS_TOOLTIPS["ops_profile_pca_variance"]
    assert not any("ops_profile_pca_variance" in row for row in S.DEFAULT_CHANGES.values())
    assert T.profile_pca_variance({}) == 0.99
    assert T.profile_pca_variance({"ops_profile_pca_variance": None}) == 0.99
    assert T.profile_pca_variance({"ops_profile_pca_variance": "0.8"}) == 0.8


@pytest.mark.parametrize("value", [0, 1, 1.5, -0.2, "most"])
def test_a_share_outside_zero_one_is_refused(value):
    with pytest.raises(ValueError, match="ops_profile_pca_variance"):
        T.profile_pca_variance({"ops_profile_pca_variance": value})


@pytest.mark.parametrize("out_of_core", [False, True])
@pytest.mark.parametrize("pca", RECIPES)
def test_the_default_profiles_are_byte_identical_to_nightly_before_1174(pca, out_of_core):
    old = _module_at(BEFORE_1174)
    genes_old, guides_old, info_old = _profiles(old, pca, out_of_core)
    genes, guides, info = _profiles(T, pca, out_of_core)
    explicit, _, _ = _profiles(T, pca, out_of_core, pca_variance=0.99)
    for new in (genes, explicit):
        assert list(new.columns) == list(genes_old.columns)
        assert _md5(new) == _md5(genes_old)
        for column in new.columns:
            if new[column].dtype.kind in "fiu":
                assert new[column].to_numpy().tobytes() == genes_old[column].to_numpy().tobytes()
            else:
                assert new[column].tolist() == genes_old[column].tolist()
    assert _md5(guides) == _md5(guides_old)
    assert info["pcs"] == info_old["pcs"]


@pytest.mark.parametrize("out_of_core", [False, True])
@pytest.mark.parametrize("pca", RECIPES)
def test_a_custom_share_reaches_every_embedding_path(pca, out_of_core, monkeypatch):
    from sklearn import decomposition

    seen = []
    real = decomposition.PCA

    class Spy(real):
        """Records the n_components every profile PCA is built with."""

        def __init__(self, n_components=None, **kwargs):
            seen.append(n_components)
            super().__init__(n_components=n_components, **kwargs)

    monkeypatch.setattr(decomposition, "PCA", Spy)
    values, metas, _controls = _data()
    _embedding, low = T._profile_embedding(values, metas, {"pca": pca}, out_of_core=out_of_core,
                                           pca_variance=0.5)
    assert seen == [0.5]
    values, metas, _controls = _data()
    _embedding, default = T._profile_embedding(values, metas, {"pca": pca}, out_of_core=out_of_core)
    assert seen == [0.5, 0.99]
    assert low < default


def test_cells_to_profiles_and_both_phases_pass_the_setting():
    _genes, _guides, low = _profiles(T, "brieflow", False, pca_variance=0.5)
    _genes, _guides, default = _profiles(T, "brieflow", False)
    assert low["pcs"] < default["pcs"]
    for phase in (T.profile_cell_tables, T._aggregate_tvn_profiles):
        assert "pca_variance=profile_pca_variance(settings)" in inspect.getsource(phase)
    assert "ops_profile_pca_variance" in T.MEASURE_TVN_KEYS
    assert T.measure_tvn_settings({"ops_profile_pca_variance": 0.8})["ops_profile_pca_variance"] == 0.8


def test_the_profile_phase_uses_the_setting(tmp_path):
    from tests.test_ops_profile_pipeline_879 import _cell_tables

    cells = _cell_tables(tmp_path / "cells", cells=30)
    base = {"ops_profile_cells": str(cells), "plate": "P", "ops_tvn_whiten_epsilon": 0.0}
    _g, _u, default = T.profile_cell_tables(base)
    _g, _u, low = T.profile_cell_tables({**base, "ops_profile_pca_variance": 0.4})
    assert low["pcs"] < default["pcs"]


def test_the_legacy_engine_refuses_another_share():
    settings = {"ops_tvn_engine": "legacy", "ops_profile_pca_variance": 0.9}
    with pytest.raises(ValueError, match="legacy engine"):
        T._aggregate_tvn([], np.array([], int), pd.DataFrame(), np.array([], bool), np.array([], bool), [],
                         settings, None)
