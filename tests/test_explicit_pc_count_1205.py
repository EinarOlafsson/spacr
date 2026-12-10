"""Item 1205: an explicit principal-component count for the gene profiles (``ops_profile_pca_components``).

* the variance rule (the default, empty) gives profiles byte-identical to
  origin/nightly 306b6d318f (before 1205), in memory and out of core, both PCA
  recipes;
* a whole number K keeps exactly K components on every path; ``'up to K'``
  keeps the smaller of K and the variance rule's count; a grid profiles at
  each count and records its choice; ``info["pca"]`` holds the count, the
  variance it explains and the mode;
* the setting is read by the profile phase and the aggregate phase's TVN
  tables, has a tooltip and no schema row; the legacy engine refuses it;
* :func:`spacr.ops_embedding_profiles.profile_from_embedding` takes it, keeps
  at most ``EMBEDDING_PCA_COMPONENTS`` by default, and still gives the
  measured-feature profile when the embedding is the feature matrix.
"""
from __future__ import annotations

import contextlib
import inspect

import numpy as np
import pandas as pd
import pytest

from spacr import ops_tvn as T
from spacr.ops_settings import OPS_DEFAULTS, OPS_TOOLTIPS, ops_defaults
from tests.test_profile_pca_variance_1174 import RECIPES, _data, _md5, _module_at, _profiles
from tests.test_profiles_from_an_external_embedding_1200 import (FEATURES, content_md5, feature_embedding,
                                                                  plate, write_parquet_source)

BEFORE_1205 = "306b6d318f"


def test_the_setting_defaults_to_the_variance_rule_with_a_tooltip_and_no_schema_row():
    from spacr import settings as S

    assert OPS_DEFAULTS["ops_profile_pca_components"] is None
    assert ops_defaults({})["ops_profile_pca_components"] is None
    assert "Default None" in OPS_TOOLTIPS["ops_profile_pca_components"]
    assert not any("ops_profile_pca_components" in row for row in S.DEFAULT_CHANGES.values())
    assert "ops_profile_pca_components" in T.MEASURE_TVN_KEYS
    assert T.profile_pca_components({})["mode"] == "variance"


@pytest.mark.parametrize("value, mode, k, grid, share", [
    (None, "variance", None, None, 0.99), ("", "variance", None, None, 0.99),
    ("variance", "variance", None, None, 0.99), (0.9, "variance", None, None, 0.9),
    ("0.8", "variance", None, None, 0.8), (126, "fixed", 126, None, 0.99), ("126", "fixed", 126, None, 0.99),
    (126.0, "fixed", 126, None, 0.99), ("up to 128", "capped", 128, None, 0.99),
    ("<=64", "capped", 64, None, 0.99), ([256, 64, 128, 64], "grid", None, (64, 128, 256), 0.99),
    ("64, 128", "grid", None, (64, 128), 0.99),
    ("up to 32, 64, 128", "capped_grid", None, (32, 64, 128), 0.99),
    ("<= 64,32", "capped_grid", None, (32, 64), 0.99)])
def test_every_form_of_the_setting_is_read(value, mode, k, grid, share):
    choice = T.profile_pca_components({"ops_profile_pca_components": value})
    assert (choice["mode"], choice["k"], choice["grid"], choice["variance"]) == (mode, k, grid, share)
    assert T.profile_pca_components({"ops_profile_pca_components": choice}) == choice


@pytest.mark.parametrize("value", [0, -3, 2.5, "many", True, [64], "up to zero", [64, "x"]])
def test_a_value_no_form_reads_is_refused(value):
    with pytest.raises(ValueError, match="ops_profile_pca_components"):
        T.profile_pca_components({"ops_profile_pca_components": value})


@pytest.mark.parametrize("out_of_core", [False, True])
@pytest.mark.parametrize("pca", RECIPES)
def test_the_variance_rule_is_byte_identical_to_nightly_before_1205(pca, out_of_core):
    old = _module_at(BEFORE_1205)
    genes_old, guides_old, info_old = _profiles(old, pca, out_of_core)
    for spec in (None, "variance"):
        genes, guides, info = _profiles(T, pca, out_of_core, pca_components=spec)
        assert list(genes.columns) == list(genes_old.columns)
        assert _md5(genes) == _md5(genes_old) and _md5(guides) == _md5(guides_old)
        for column in genes.columns:
            if genes[column].dtype.kind in "fiu":
                assert genes[column].to_numpy().tobytes() == genes_old[column].to_numpy().tobytes()
        assert info["pcs"] == info_old["pcs"] == info["pca"]["k"]
        assert info["pca"]["mode"] == "variance" and info["pca"]["variance_explained"] >= 0.99


@pytest.mark.parametrize("out_of_core", [False, True])
@pytest.mark.parametrize("pca", RECIPES)
def test_a_fixed_count_keeps_exactly_that_many_components(pca, out_of_core):
    for k in (2, 7, 11):
        genes, guides, info = _profiles(T, pca, out_of_core, pca_components=k)
        assert sum(c.startswith("PC_") for c in genes.columns) == k
        assert sum(c.startswith("PC_") for c in guides.columns) == k
        assert info["pcs"] == info["pca"]["k"] == k
        assert info["pca"]["mode"] == "fixed" and info["pca"]["requested"] == k
        values, metas, _controls = _data()
        embedding, n = T._profile_embedding(values, metas, {"pca": pca}, out_of_core=out_of_core,
                                            pca_components=T.profile_pca_components(
                                                {"ops_profile_pca_components": k}))
        assert n == k and embedding.shape[1] == k


def test_a_count_above_the_available_components_keeps_them_all():
    _genes, _guides, info = _profiles(T, "brieflow", False, pca_components=500)
    assert info["pca"]["k"] == info["pca"]["components_available"] == 40


@pytest.mark.parametrize("pca", RECIPES)
def test_the_fixed_count_of_the_variance_rule_is_the_same_decomposition(pca):
    genes_v, _guides, info_v = _profiles(T, pca, False)
    genes_k, _guides, info_k = _profiles(T, pca, False, pca_components=info_v["pcs"])
    pcs = [c for c in genes_v.columns if c.startswith("PC_")]
    assert info_k["pca"]["variance_rule_k"] == info_v["pcs"]
    assert info_k["pca"]["variance_explained"] == pytest.approx(info_v["pca"]["variance_explained"], abs=1e-6)
    np.testing.assert_allclose(genes_k[pcs].to_numpy(), genes_v[pcs].to_numpy(), rtol=1e-3, atol=1e-3)


def test_up_to_k_keeps_the_smaller_of_k_and_the_variance_rule():
    _g, _u, rule = _profiles(T, "brieflow", False)
    _g, _u, low = _profiles(T, "brieflow", False, pca_components=f"up to {rule['pcs'] - 2}")
    _g, _u, high = _profiles(T, "brieflow", False, pca_components=f"up to {rule['pcs'] + 10}")
    assert low["pca"]["k"] == rule["pcs"] - 2 and low["pca"]["mode"] == "capped"
    assert high["pca"]["k"] == rule["pcs"] == high["pca"]["variance_rule_k"]
    assert low["pca"]["variance_explained"] < high["pca"]["variance_explained"]


@pytest.mark.parametrize("out_of_core", [False, True])
def test_the_grid_records_every_count_and_its_choice(out_of_core, tmp_path):
    genes, guides, info = _profiles(T, "brieflow", out_of_core, pca_components=[9, 3, 6],
                                    scratch_dir=str(tmp_path) if out_of_core else None)
    record = info["pca"]
    assert record["mode"] == "grid" and record["criterion"] == "guide_agreement"
    assert [step["k"] for step in record["grid"]] == [3, 6, 9]
    best = max(record["grid"], key=lambda step: step["score"])
    assert record["k"] == best["k"] == info["pcs"] == sum(c.startswith("PC_") for c in genes.columns)
    assert all(0 < step["variance_explained"] <= 1 for step in record["grid"])
    pcs = [c for c in guides.columns if c.startswith("PC_")]
    assert round(T.guide_agreement(guides, pcs), 6) == best["score"]
    if out_of_core:
        assert not any(name.startswith("grid") for _root, _dirs, files in __import__("os").walk(tmp_path)
                       for name in files)


@pytest.mark.parametrize("out_of_core", [False, True])
def test_the_capped_grid_is_the_variance_rule_below_its_cap_and_a_grid_above(out_of_core):
    genes_v, guides_v, rule = _profiles(T, "brieflow", out_of_core)
    k = rule["pcs"]
    genes_b, guides_b, below = _profiles(T, "brieflow", out_of_core, pca_components=f"up to {k - 1}, {k}")
    assert below["pca"]["mode"] == "capped_grid" and below["pcs"] == k and "grid" not in below["pca"]
    assert _md5(genes_b) == _md5(genes_v) and _md5(guides_b) == _md5(guides_v)
    _g, _u, above = _profiles(T, "brieflow", out_of_core, pca_components=f"up to 2, {k - 1}")
    assert [step["k"] for step in above["pca"]["grid"]] == [2, k - 1] and above["pcs"] in (2, k - 1)


def test_the_grid_takes_a_custom_criterion_and_the_smaller_count_on_a_tie():
    def fewest(genes, guides):
        """Prefers fewer components."""
        return -sum(c.startswith("PC_") for c in guides.columns)

    _g, _u, info = _profiles(T, "c0", False, pca_components=[4, 8], pca_grid_score=fewest)
    assert info["pca"]["k"] == 4 and info["pca"]["criterion"] == "fewest"
    _g, _u, tie = _profiles(T, "c0", False, pca_components=[4, 8], pca_grid_score=lambda g, u: 1.0)
    assert tie["pca"]["k"] == 4


def test_guide_agreement_is_one_for_identical_siblings_and_near_chance_for_noise():
    rng = np.random.default_rng(0)
    genes = np.repeat([f"G{i}" for i in range(40)], 3)
    centre = rng.normal(size=(40, 6))
    planted = pd.DataFrame(np.repeat(centre, 3, axis=0), columns=[f"PC_{j}" for j in range(6)])
    planted["gene"] = genes
    assert T.guide_agreement(planted, [f"PC_{j}" for j in range(6)]) == 1.0
    noise = planted.copy()
    noise[[f"PC_{j}" for j in range(6)]] = rng.normal(size=(120, 6))
    assert abs(T.guide_agreement(noise, [f"PC_{j}" for j in range(6)]) - 0.5) < 0.1
    controls = planted.assign(gene="nontargeting_1")
    assert np.isnan(T.guide_agreement(controls, [f"PC_{j}" for j in range(6)]))


def _pandas_copy_on_write():
    """pandas 3 copy-on-write on pandas 2, where it is the opt-in ``mode.copy_on_write``.

    Under it ``Series.to_numpy()`` is a read-only view; CI (pandas 3.1.2)
    failed the grid tests on an in-place ``&=`` into one while the
    workstation (pandas 2.3.3) passed them.
    """
    if int(pd.__version__.split(".")[0]) >= 3:
        return contextlib.nullcontext()
    return pd.option_context("mode.copy_on_write", True)


def test_guide_agreement_does_not_write_into_a_read_only_pandas_view():
    rng = np.random.default_rng(1)
    pcs = [f"PC_{j}" for j in range(4)]
    guides = pd.DataFrame(np.repeat(rng.normal(size=(10, 4)), 2, axis=0), columns=pcs)
    guides["gene"] = np.repeat([f"G{i}" for i in range(10)], 2)
    with _pandas_copy_on_write():
        assert not guides["gene"].str.startswith("x").to_numpy().flags.writeable
        assert T.guide_agreement(guides, pcs) == 1.0


@pytest.mark.parametrize("pca", RECIPES)
@pytest.mark.parametrize("out_of_core", [False, True])
def test_the_grid_leaves_read_only_cell_values_untouched(pca, out_of_core, tmp_path):
    values, metas, controls = _data()
    for x in values:
        x.setflags(write=False)
    before = [x.copy() for x in values]
    recipe = T.profile_recipe({"pca": pca, "agg": "gene_trim", "tvn": "brieflow"})
    with _pandas_copy_on_write():
        _genes, _guides, info = T.cells_to_profiles(
            values, metas, recipe, whiten_epsilon=0.0, control_guides=controls, out_of_core=out_of_core,
            pca_components=[3, 6], scratch_dir=str(tmp_path) if out_of_core else None)
    assert info["pca"]["mode"] == "grid"
    for x, old in zip(values, before):
        np.testing.assert_array_equal(x, old)


def test_both_phases_pass_the_setting_and_the_legacy_engine_refuses_it(tmp_path):
    for phase in (T.profile_cell_tables, T._aggregate_tvn_profiles):
        assert "pca_components=profile_pca_components(settings)" in inspect.getsource(phase)
    assert T.measure_tvn_settings({"ops_profile_pca_components": 5})["ops_profile_pca_components"] == 5
    with pytest.raises(ValueError, match="legacy engine"):
        T._aggregate_tvn([], np.array([], int), pd.DataFrame(), np.array([], bool), np.array([], bool), [],
                         {"ops_tvn_engine": "legacy", "ops_profile_pca_components": 5}, None)


def test_the_profile_phase_records_the_count(tmp_path):
    from tests.test_ops_profile_pipeline_879 import _cell_tables

    cells = _cell_tables(tmp_path / "cells", cells=30)
    base = {"ops_profile_cells": str(cells), "plate": "P", "ops_tvn_whiten_epsilon": 0.0}
    _g, _u, default = T.profile_cell_tables(base)
    genes, _u, fixed = T.profile_cell_tables({**base, "ops_profile_pca_components": 3})
    assert default["pca"]["mode"] == "variance" and default["pca"]["k"] == default["pcs"]
    assert fixed["pca"]["mode"] == "fixed" and fixed["pcs"] == 3
    assert sum(c.startswith("PC_") for c in genes.columns) == 3


def test_the_embedding_entry_caps_the_count_and_takes_the_setting(plate, tmp_path):
    from spacr import ops_embedding_profiles as oep

    fixture = plate
    keys, values = feature_embedding(fixture["frames"])
    source = write_parquet_source(tmp_path / "emb.parquet", keys, values)
    genes_d, _u, info_d = oep.profile_from_embedding(fixture["store"], source, scratch_dir=str(tmp_path / "d"))
    assert info_d["pca"]["mode"] == "capped_grid" and info_d["pca"]["requested"] == oep.EMBEDDING_PCA_COMPONENTS
    assert info_d["pca"]["k"] == info_d["pca"]["variance_rule_k"] <= len(FEATURES) and "grid" not in info_d["pca"]
    genes_v, _u, info_v = oep.profile_from_embedding(fixture["store"], source, scratch_dir=str(tmp_path / "v"),
                                                     pca_components="variance")
    assert info_v["pca"]["mode"] == "variance" and content_md5(genes_v) == content_md5(genes_d)
    _g, _u, info_s = oep.profile_from_embedding(fixture["store"], source, scratch_dir=str(tmp_path / "s"),
                                                settings={"ops_profile_pca_components": 4})
    assert info_s["pca"]["mode"] == "fixed" and info_s["pcs"] == 4
    _g, _u, info_a = oep.profile_from_embedding(fixture["store"], source, scratch_dir=str(tmp_path / "a"),
                                                settings={"ops_profile_pca_components": 4}, pca_components=6)
    assert info_a["pcs"] == 6
