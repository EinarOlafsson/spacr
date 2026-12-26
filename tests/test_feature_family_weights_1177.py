"""Item 1177: optional feature-family weights for profile building, for reproducibility only.

* default None: no weights, and the profiles are byte-identical to
  ``spacr.ops_tvn`` at origin/nightly 284e03e8ba (``git show``), through
  ``cells_to_profiles`` (both PCA recipes, in memory and out of core) and
  through the profile phase, with no new info key;
* a weight changes only the targeted columns of the matrix the PCA is
  fitted on (exactly multiplied by the weight), on every embedding path;
* longest prefix wins; bad values and prefixes that match nothing are refused.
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
from spacr.ops_settings import OPS_DEFAULTS, OPS_TOOLTIPS, ops_defaults

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEFORE_1177 = "284e03e8ba"
RECIPES = ("brieflow", "c0")


def _module_at(commit):
    """``spacr.ops_tvn`` as it was at ``commit``, imported beside the package."""
    try:
        source = subprocess.run(["git", "-C", REPO, "show", f"{commit}:spacr/ops_tvn.py"], check=True,
                                capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git history with {commit} is not available (a shallow checkout, as on GitHub CI, holds no older commit; the byte-identity check runs locally)")
    import spacr

    name = f"_ops_tvn_at_{commit}_1177_{os.getpid()}"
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
    """The module before item 1177."""
    return _module_at(BEFORE_1177)


def _data(seed=0, wells=3, n=600, features=24):
    """Three wells of correlated features, 12 targeting genes and 8 control guides."""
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


COLUMNS = [f"cell_a_{j}" for j in range(8)] + [f"cell_ab_{j}" for j in range(8)] + [f"nuc_{j}" for j in range(8)]


def _md5(frame):
    """Content md5 of a profile table."""
    return hashlib.md5(pd.util.hash_pandas_object(frame, index=False).values.tobytes()).hexdigest()


def _profiles(module, pca, out_of_core, **kwargs):
    """``cells_to_profiles`` of ``module`` on :func:`_data`."""
    values, metas, controls = _data()
    recipe = module.profile_recipe({"pca": pca, "agg": "gene_trim", "tvn": "brieflow"})
    return module.cells_to_profiles(values, metas, recipe, whiten_epsilon=0.0, control_guides=controls,
                                    out_of_core=out_of_core, min_cells=3, **kwargs)


def test_the_default_is_no_weights_with_a_tooltip_and_no_schema_row():
    from spacr import settings as S

    assert OPS_DEFAULTS["ops_profile_feature_weights"] is None
    assert ops_defaults({})["ops_profile_feature_weights"] is None
    assert "Default None" in OPS_TOOLTIPS["ops_profile_feature_weights"]
    assert not any("ops_profile_feature_weights" in row for row in S.DEFAULT_CHANGES.values())
    for off in (None, {}, "", "{}"):
        assert T.profile_feature_weights({"ops_profile_feature_weights": off}, COLUMNS) == (None, None)
    assert T.profile_feature_weights({}, COLUMNS) == (None, None)


@pytest.mark.parametrize("out_of_core", [False, True])
@pytest.mark.parametrize("pca", RECIPES)
def test_the_default_profiles_are_byte_identical_to_nightly_before_1177(before, pca, out_of_core):
    genes_old, guides_old, info_old = _profiles(before, pca, out_of_core)
    for kwargs in ({}, {"column_weights": None}):
        genes, guides, info = _profiles(T, pca, out_of_core, **kwargs)
        assert _md5(genes) == _md5(genes_old)
        assert _md5(guides) == _md5(guides_old)
        for column in genes.columns:
            if genes[column].dtype.kind in "fiu":
                assert genes[column].to_numpy().tobytes() == genes_old[column].to_numpy().tobytes()
        assert sorted(set(info) - {"pca", "blas_threads"}) == sorted(info_old)


def test_the_default_profile_phase_is_byte_identical_and_records_nothing(before, tmp_path):
    from tests.test_ops_profile_pipeline_879 import _cell_tables

    cells = _cell_tables(tmp_path / "cells", cells=30)
    base = {"ops_profile_cells": str(cells), "plate": "P", "ops_tvn_whiten_epsilon": 0.0}
    genes_old, guides_old, info_old = before.profile_cell_tables(dict(base))
    for settings in (base, {**base, "ops_profile_feature_weights": None}, {**base, "ops_profile_feature_weights": {}}):
        genes, guides, info = T.profile_cell_tables(dict(settings))
        assert _md5(genes) == _md5(genes_old)
        assert _md5(guides) == _md5(guides_old)
        assert "feature_weights" not in info
        assert sorted(set(info) - {"pca", "blas_threads"}) == sorted(info_old)


def test_longest_prefix_wins_and_unmatched_keep_one():
    weights, record = T.profile_feature_weights(
        {"ops_profile_feature_weights": '{"cell_a": 2, "cell_ab_": 0.5}'}, COLUMNS)
    assert weights[:8].tolist() == [2.0] * 8
    assert weights[8:16].tolist() == [0.5] * 8
    assert weights[16:].tolist() == [1.0] * 8
    assert record == {"weights": {"cell_a": 2.0, "cell_ab_": 0.5}, "columns": {"cell_a": 8, "cell_ab_": 8}}


@pytest.mark.parametrize("value", [{"nope_": 2}, {"nuc_": -1}, {"nuc_": float("nan")}, {"nuc_": "heavy"}, [1, 2]])
def test_bad_weights_are_refused(value):
    with pytest.raises(ValueError, match="ops_profile_feature_weights"):
        T.profile_feature_weights({"ops_profile_feature_weights": value}, COLUMNS)


@pytest.mark.parametrize("out_of_core", [False, True])
@pytest.mark.parametrize("pca", RECIPES)
def test_a_weight_changes_only_the_targeted_columns_before_the_pca(pca, out_of_core, monkeypatch):
    from sklearn import decomposition

    fitted = []
    real = decomposition.PCA

    class Spy(real):
        """Records the matrix every profile PCA is fitted on."""

        def fit(self, X, y=None):
            fitted.append(np.array(X, copy=True))
            return super().fit(X, y)

    monkeypatch.setattr(decomposition, "PCA", Spy)
    weights, _record = T.profile_feature_weights({"ops_profile_feature_weights": {"nuc_": 3.0}}, COLUMNS)
    values, metas, _controls = _data()
    T._profile_embedding(values, metas, {"pca": pca}, out_of_core=out_of_core)
    values, metas, _controls = _data()
    T._profile_embedding(values, metas, {"pca": pca}, out_of_core=out_of_core, column_weights=weights)
    plain, weighted = fitted
    targeted = np.array([c.startswith("nuc_") for c in COLUMNS])
    assert plain[:, ~targeted].tobytes() == weighted[:, ~targeted].tobytes()
    assert not np.array_equal(plain[:, targeted], weighted[:, targeted])
    np.testing.assert_allclose(weighted[:, targeted], plain[:, targeted] * np.float32(3.0), rtol=1e-6)


def test_the_profile_phase_applies_and_records_the_weights(tmp_path):
    from tests.test_ops_profile_pipeline_879 import _cell_tables

    cells = _cell_tables(tmp_path / "cells", cells=30)
    base = {"ops_profile_cells": str(cells), "plate": "P", "ops_tvn_whiten_epsilon": 0.0}
    genes, _guides, _info = T.profile_cell_tables(dict(base))
    probe = T.profile_cell_tables({**base, "ops_profile_feature_weights": {"": 1.0}})
    assert _md5(probe[0]) == _md5(genes)
    prefix = "nucleus_"
    weighted, _g, info = T.profile_cell_tables({**base, "ops_profile_feature_weights": {prefix: 0.0}})
    assert info["feature_weights"]["weights"] == {prefix: 0.0}
    assert info["feature_weights"]["columns"][prefix] >= 1
    assert _md5(weighted) != _md5(genes)



def test_the_plate_wide_clean_takes_the_weights_of_the_kept_columns(tmp_path):
    from tests.test_ops_profile_pipeline_879 import _cell_tables

    cells = _cell_tables(tmp_path / "cells", cells=30)
    base = {"ops_profile_cells": str(cells), "plate": "P", "ops_tvn_whiten_epsilon": 0.0,
            "ops_profile_clean_scope": "plate", "ops_profile_recipe": {"impute": "median", "lof": 0}}
    genes, _guides, info = T.profile_cell_tables(dict(base))
    assert "feature_weights" not in info
    weighted, _g, info = T.profile_cell_tables({**base, "ops_profile_feature_weights": {"nucleus_": 0.0}})
    assert info["feature_weights"]["columns"] == {"nucleus_": 2}
    assert _md5(weighted) != _md5(genes)
