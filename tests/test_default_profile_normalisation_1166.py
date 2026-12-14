"""Item 1166: cell-level PCA + TVN on the non-targeting cells is the default gene-profile recipe.

The default named recipe (``ops_profile_recipe`` ``'cell_tvn_nt'``) fits the cell PCA on 100,000
pooled cells and whitens every cell on the non-targeting cells of its own well with no epsilon, on
spaCR's full feature set and the interphase cells. The recipe before it is kept by name
(``'legacy_median'``) and gives the pre-1166 profiles value for value; files stamped before settings
schema 1156 replay it. The OPS aggregate phase's TVN tables (the measured gene tables) resolve the
recipe through the same function as the profile phase.

The golden ``data/default_profile_1166/legacy_genes.npz`` is the pre-1166 default's gene table on
:func:`_write_cells` (seed 5), made with the code of nightly cf8d930a59
(evidence/default_1166/golden_pre1166.py); its md5 matched ``legacy_median`` byte for byte there.
"""
import ast
import importlib.util
import inspect
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spacr import ops_tvn as T

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "data" / "default_profile_1166" / "legacy_genes.npz"
PRE_1166 = "cf8d930a59"
WELLS = ("A1", "A2", "B1")
CHANNELS = ("dapi", "gfp", "a594", "af750")
LEGACY_ROWS = {"ops_profile_impute": "median", "ops_profile_outlier_filter": "off",
               "ops_profile_pca_sample": "per_well", "ops_profile_nt_grouping": "pooled",
               "ops_profile_aggregation": "guide_then_gene", "ops_tvn_whiten_epsilon": 3.0,
               "ops_well_statistics": "two_pass", "ops_tvn_engine": "legacy"}


def _write_cells(folder, seed=5):
    """Stored cell tables: ten genes of three guides with a shared low-rank shift, eight control
    guides, sparse gaps and a few mitotic cells (the same generator as item 1141c's test)."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    names = [f"cell_{ch}_mean_intensity" for ch in CHANNELS]
    names += [f"{('nucleus', 'cell', 'cytoplasm')[k % 3]}_f{k:03d}" for k in range(120 - len(names))]
    loadings = rng.standard_normal((6, len(names)))
    effect = {g: rng.standard_normal(6) * 1.5 for g in range(10)}
    for w in WELLS:
        rows = []
        for g in range(10):
            for k in range(3):
                rows += [(f"G{g}", f"g{g}_{k}", effect[g])] * int(rng.integers(5, 9))
        for k in range(8):
            rows += [("nontargeting", f"nt{k}", np.zeros(6))] * 30
        latent = np.array([r[2] for r in rows]) + rng.standard_normal((len(rows), 6))
        x = latent @ loadings + rng.standard_normal((len(rows), len(names))) * 0.7 + rng.standard_normal(len(names))
        frame = pd.DataFrame(x.astype(np.float32), columns=names)
        frame = frame.mask(rng.random(frame.shape) < 0.002)
        frame.insert(0, "well", w)
        frame.insert(1, "sgRNA", [r[1] for r in rows])
        frame.insert(2, "gene", [r[0] for r in rows])
        frame.insert(3, "mitotic", False)
        frame.to_parquet(folder / f"raw_{w}.parquet", index=False)
    return folder


def _base(tmp_path):
    return {"ops_profile_cells": str(_write_cells(tmp_path / "cells")), "plate": "P1",
            "ops_profile_min_cells": 10}


# --- the default resolves to the new recipe -------------------------------------------------------

def test_the_default_is_cell_level_pca_and_tvn_on_nt():
    from spacr.ops_settings import OPS_DEFAULTS

    assert T.DEFAULT_PROFILE_RECIPE == "cell_tvn_nt" and T.LEGACY_PROFILE_RECIPE == "legacy_median"
    assert OPS_DEFAULTS["ops_profile_recipe"] == "cell_tvn_nt"
    assert OPS_DEFAULTS["ops_profile_pca_sample"] == "pooled_seed0"
    assert OPS_DEFAULTS["ops_profile_cell_state"] is None
    assert T.cell_states(OPS_DEFAULTS["ops_profile_cell_state"]) == ["interphase_rule"]
    want = {"lof": 0, "impute": "median", "pca": "brieflow", "agg": "gene_trim", "nt": "pseudo", "tvn": "brieflow"}
    for value in (None, "", "cell_tvn_nt", " Cell_TVN_NT "):
        assert T.profile_recipe(value) == want
    recipe, settings = T.resolve_profile_settings({})
    assert recipe == want and settings["ops_tvn_whiten_epsilon"] == 0.0
    from spacr.ops_settings import ops_defaults

    recipe, settings = T.resolve_profile_settings(ops_defaults({"plate": "P1"}))
    assert recipe == want and settings["ops_tvn_whiten_epsilon"] == 0.0
    # aggregation is its own row (the measured recipe's 10 % trimmed mean), so item 1167 can flip it
    assert OPS_DEFAULTS["ops_profile_aggregation"] == "cell_to_gene_trim"
    assert next(iter(T.PROFILE_ROWS["ops_profile_aggregation"][1])) == "cell_to_gene_trim"
    # a value the user set wins over the default recipe
    mine = T.resolve_profile_settings({"ops_tvn_whiten_epsilon": 3.0, "ops_profile_pca_sample": "per_well"})
    assert mine[0]["pca"] == "c0" and mine[1]["ops_tvn_whiten_epsilon"] == 3.0


#: The recipe Paper measured at parity with Brieflow (the bfrecipe of the 1167 first arm, epsilon 0).
MEASURED = {"pca": "brieflow", "tvn": "brieflow", "agg": "gene_trim", "nt": "pseudo"}


def test_the_default_is_exactly_the_measured_recipe(tmp_path):
    measured = T.profile_recipe(MEASURED)
    for value in (None, "cell_tvn_nt"):
        recipe, settings = T.resolve_profile_settings({"ops_profile_recipe": value})
        assert recipe == measured
        assert {k: recipe[k] for k in recipe} == {k: measured[k] for k in measured}
        assert settings["ops_tvn_whiten_epsilon"] == 0.0
    # every row setting gives the measured choice
    _recipe, settings = T.resolve_profile_settings({"ops_profile_recipe": "cell_tvn_nt"})
    for setting, (key, choices) in T.PROFILE_ROWS.items():
        assert choices[settings.get(setting) or next(iter(choices))] == measured[key], setting
    # the profiles are those of the measured recipe given as a mapping with epsilon 0
    base = _base(tmp_path)
    default, guides, info = T.profile_cell_tables(base)
    mapped, mapped_guides, _ = T.profile_cell_tables({**base, "ops_profile_recipe": MEASURED,
                                                      "ops_tvn_whiten_epsilon": 0.0})
    assert info["recipe"] == measured and default.equals(mapped) and guides.equals(mapped_guides)


def test_the_default_profiles_whiten_on_nt_with_the_full_feature_set(tmp_path):
    base = _base(tmp_path)
    genes, guides, info = T.profile_cell_tables(base)
    assert info["recipe"] == T.profile_recipe("cell_tvn_nt") and info["tvn_whiten_epsilon"] == 0.0
    assert info["features"] == 120
    named, _, _ = T.profile_cell_tables({**base, "ops_profile_recipe": "cell_tvn_nt"})
    assert genes.equals(named)
    legacy, _, _ = T.profile_cell_tables({**base, "ops_profile_recipe": "legacy_median"})
    assert not np.array_equal(genes.filter(like="PC_").to_numpy()[:, :5], legacy.filter(like="PC_").to_numpy()[:, :5])
    # the cell-level TVN: the control pseudo-genes sit near the origin, the planted genes away from it
    pcs = [c for c in genes.columns if c.startswith("PC_")]
    norm = np.linalg.norm(genes[pcs].to_numpy(), axis=1)
    control = genes.gene.str.lower().str.startswith("ntpseudo").to_numpy()
    assert control.any() and norm[control].mean() < norm[~control].mean()


def test_all_cells_is_an_option_and_interphase_the_default(tmp_path):
    folder = _write_cells(tmp_path / "cells")
    for w in WELLS:
        frame = pd.read_parquet(folder / f"raw_{w}.parquet")
        frame.loc[frame.index[::25], "mitotic"] = True
        frame.to_parquet(folder / f"raw_{w}.parquet", index=False)
    base = {"ops_profile_cells": str(folder), "plate": "P1", "ops_profile_min_cells": 10}
    from spacr.ops_settings import OPS_DEFAULTS

    (state,) = T.cell_states(OPS_DEFAULTS["ops_profile_cell_state"])
    default = T.profile_cell_tables(base, state=state)[0]
    interphase = T.profile_cell_tables(base, state="interphase_rule")[0]
    every = T.profile_cell_tables(base, state="all")[0]
    assert T.profile_cell_tables(base)[0].equals(interphase)
    assert default.equals(interphase)
    assert every.n_cells.sum() > default.n_cells.sum()


# --- the legacy recipe, by name, is the pre-1166 default ------------------------------------------

def test_legacy_median_names_the_pre_1166_rows():
    assert T.PROFILE_PRESETS["legacy_median"] == LEGACY_ROWS
    assert T.profile_recipe("legacy_median") == {"lof": 0, "impute": "median", "pca": "c0", "agg": "guide",
                                                 "nt": "pseudo", "tvn": "spacr"}


def test_legacy_median_equals_the_golden_of_the_pre_1166_default(tmp_path):
    genes, _guides, info = T.profile_cell_tables({**_base(tmp_path), "ops_profile_recipe": "legacy_median"})
    assert info["tvn_whiten_epsilon"] == 3.0
    golden = np.load(GOLDEN, allow_pickle=False)
    assert genes.gene.tolist() == golden["gene"].tolist()
    assert genes.n_cells.tolist() == golden["n_cells"].tolist()
    pcs = [c for c in genes.columns if c.startswith("PC_")]
    got = genes[pcs].to_numpy(np.float32)
    assert got.shape == golden["pcs"].shape
    np.testing.assert_allclose(got, golden["pcs"], rtol=0, atol=1e-4)


def _pre_1166_module():
    """``spacr/ops_tvn.py`` as nightly cf8d930a59 had it, loaded inside the spacr package, or None."""
    try:
        source = subprocess.run(["git", "show", f"{PRE_1166}:spacr/ops_tvn.py"], cwd=HERE.parent,
                                capture_output=True, text=True, check=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    name = "spacr._ops_tvn_pre1166"
    spec = importlib.util.spec_from_loader(name, loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "spacr"
    sys.modules[name] = module
    try:
        exec(compile(source, f"{PRE_1166}:spacr/ops_tvn.py", "exec"), module.__dict__)
    finally:
        sys.modules.pop(name, None)
    return module


def test_legacy_median_is_byte_identical_to_the_pre_1166_default(tmp_path):
    old = _pre_1166_module()
    if old is None:
        pytest.skip(f"git history with {PRE_1166} is not available")
    base = _base(tmp_path)
    before_g, before_d, before = old.profile_cell_tables({**base, "ops_tvn_whiten_epsilon": 3.0})
    after_g, after_d, after = T.profile_cell_tables({**base, "ops_profile_recipe": "legacy_median"})
    assert before["recipe"] == after["recipe"] and before["tvn_whiten_epsilon"] == after["tvn_whiten_epsilon"]
    assert before_g.equals(after_g) and before_d.equals(after_d)
    for a, b in ((before_g, after_g), (before_d, after_d)):
        assert a.select_dtypes("number").to_numpy().tobytes() == b.select_dtypes("number").to_numpy().tobytes()


# --- files stamped before 1166 replay the legacy recipe -------------------------------------------

def test_the_schema_row_replays_the_legacy_recipe():
    from spacr import settings as S

    assert S.SETTINGS_SCHEMA_VERSION >= 1156
    assert S.DEFAULT_CHANGES[1156] == {"ops_profile_recipe": "legacy_median", "ops_profile_pca_sample": "per_well",
                                       "ops_profile_aggregation": "guide_then_gene"}
    assert max(k for k in S.DEFAULT_CHANGES if k not in (1156, 1157, 1158, 1159, 1160, 1161, 1162, 1163, 1164, 1165, 1166, 1168, 1169, 1170, 1171, 1172, 1173, 1174, 1175, 1176, 1177, 1179, 1181, 1182, 1183)) < 1156  # 1163: bbox crops; 1162: 1197b; 1157: 1166b; 1158: 1181; 1159: 1182; 1161: 1173
    missing = {"plate": "P1"}
    applied = S._fold_older_defaults(missing, 1155)
    assert missing["ops_profile_recipe"] == "legacy_median" and missing["ops_profile_pca_sample"] == "per_well"
    assert missing["ops_profile_aggregation"] == "guide_then_gene"
    assert applied["ops_profile_recipe"] == ("legacy_median", 1156)
    assert T.resolve_profile_settings(missing)[0] == T.profile_recipe("legacy_median")
    for empty in (None, ""):
        stamped = {"ops_profile_recipe": empty, "ops_profile_pca_sample": "per_well"}
        S._fold_older_defaults(stamped, 1155)
        assert stamped["ops_profile_recipe"] == "legacy_median"
    named = {"ops_profile_recipe": "brieflow_aggregate"}
    S._fold_older_defaults(named, 1155)
    assert named["ops_profile_recipe"] == "brieflow_aggregate"
    current = {"plate": "P1"}
    assert "ops_profile_recipe" not in S._fold_older_defaults(current, 1156)


def test_a_settings_file_stamped_before_1166_replays_legacy_profiles(tmp_path):
    import json

    from spacr import settings as S

    base = _base(tmp_path)
    old_file = tmp_path / "old.json"
    old_file.write_text(json.dumps({**base, S.SETTINGS_VERSION_KEY: 1155}))
    loaded = json.loads(old_file.read_text())
    version = int(loaded.pop(S.SETTINGS_VERSION_KEY))
    S._fold_older_defaults(loaded, version)
    replayed, _, info = T.profile_cell_tables(loaded)
    legacy, _, _ = T.profile_cell_tables({**base, "ops_profile_recipe": "legacy_median"})
    assert info["recipe"] == T.profile_recipe("legacy_median") and info["tvn_whiten_epsilon"] == 3.0
    assert replayed.equals(legacy)


# --- Measure and OPS resolve the one recipe function ----------------------------------------------

def _calls(function):
    tree = ast.parse(inspect.getsource(function).lstrip())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            target = node.func
            names.add(target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", None))
    return names


def test_measure_and_ops_resolve_the_same_recipe_function(monkeypatch):
    from spacr import ops_engine

    assert "resolve_profile_settings" in _calls(T.profile_cell_tables)
    assert "resolve_profile_settings" in _calls(T.measure_tvn_settings)
    assert "measure_tvn_settings" in _calls(ops_engine._ph_aggregate)
    seen = []
    real = T.resolve_profile_settings

    def spy(settings):
        seen.append(dict(settings))
        return real(settings)

    monkeypatch.setattr(T, "resolve_profile_settings", spy)
    measured = T.measure_tvn_settings({"ops_tvn_mode": "streamed"})
    assert seen and measured["ops_profile_recipe"] == "cell_tvn_nt"
    assert measured["ops_tvn_whiten_epsilon"] == 0.0 and measured["ops_tvn_mode"] == "streamed"
    legacy = T.measure_tvn_settings({"ops_profile_recipe": "legacy_median"})
    assert legacy["ops_profile_recipe"] == "legacy_median" and legacy["ops_tvn_whiten_epsilon"] == 3.0
    mine = T.measure_tvn_settings({"ops_tvn_whiten_epsilon": 1.5})
    assert mine["ops_tvn_whiten_epsilon"] == 1.5
    assert set(T.MEASURE_TVN_KEYS) <= set(measured)
