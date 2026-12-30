"""Item 1296: granularity steps 11 to 16 stay in the per-cell tables and are left out of every profile.

``spacr.ops_tvn._without_left_out`` is the one rule. The tests compare each
profile builder on a plate with the steps against the same plate without
them: the results are equal value for value, and with an empty list (settings
before schema 1296) every step is used.
"""
import inspect
import json

import numpy as np
import pandas as pd
import pytest

from spacr import ops_embedding_profiles as oep
from spacr import ops_engine, ops_tvn, sp_stats
from spacr import settings as spacr_settings
from spacr.ops_settings import OPS_DEFAULTS, PROFILE_LEFT_OUT_FEATURES
from tests.test_ops_aggregate_blockwise import PLATE, _plate, _settings, _tables

KEY = "ops_profile_left_out_features"
STEPS = [f"{part}_{channel}_granularity_{k}" for part in ("nucleus", "cell", "cytoplasm")
         for channel in ("dapi", "gfp") for k in range(1, 17)]
COARSE = [c for c in STEPS if int(c.rsplit("_", 1)[1]) > 10]


def _add_steps(folder, wells, steps, pattern="ops_phenotype_cells_{}.parquet", dtype=np.float32):
    """Put the granularity columns between the measured ones of every well."""
    for w, well in enumerate(wells):
        path = folder / pattern.format(well)
        cells = pd.read_parquet(path)
        cells = cells.astype({c: np.float32 for c in cells.select_dtypes("float64").columns})
        rng = np.random.default_rng(100 + w)
        values = {c: rng.normal(5, 1, len(cells)).astype(dtype if c in COARSE else np.float32) for c in STEPS}
        at = list(cells.columns).index("cell_area")
        both = pd.concat([cells.iloc[:, :at], pd.DataFrame(values)[steps], cells.iloc[:, at:]], axis=1)
        both.to_parquet(path)


def _aggregate(folder, steps, dtype=np.float32, **extra):
    folder.mkdir()
    db, wells, _ = _plate(folder)
    _add_steps(folder, wells, steps, dtype=dtype)
    report = ops_engine._ph_aggregate(db, PLATE, wells, _settings(folder, **extra), str(folder))
    return report, _tables(report)


def test_the_rule_names_steps_11_to_16_of_every_channel_and_compartment_and_keeps_the_order():
    columns = ["cell_area", *STEPS, "cell_dapi_granularity_1", "nucleus_channel_0_granularity_16",
               "cell_dapi_lbp_r1_11", "cell_dapi_granularity_110"]
    used, left_out = ops_tvn._without_left_out(columns, {})
    assert left_out == [*COARSE, "nucleus_channel_0_granularity_16"]
    assert used == [c for c in columns if c not in left_out]
    for nothing in ([], None, "", " "):
        assert ops_tvn._without_left_out(columns, {KEY: nothing}) == (columns, [])
    assert ops_tvn._without_left_out(columns, {KEY: "cell_area, *_lbp_*"})[1] == ["cell_area", "cell_dapi_lbp_r1_11"]
    with pytest.raises(ValueError, match=KEY):
        ops_tvn._without_left_out(columns, {KEY: ["*"]})


@pytest.mark.parametrize("extra", [{}, {"ops_drop_nonfinite_rows": True, "ops_feature_qc": True},
                                   {"ops_profile_normalisation": "tvn", "ops_profile_min_cells": 0}])
def test_the_aggregate_tables_are_those_of_a_plate_without_the_steps(tmp_path, extra):
    report, tables = _aggregate(tmp_path / "with", STEPS, **extra)
    fine = [c for c in STEPS if c not in COARSE]
    plain, expected = _aggregate(tmp_path / "without", fine, **extra)
    for table, wanted in zip(tables, expected):
        pd.testing.assert_frame_equal(table, wanted, check_exact=True)
    assert report["left_out_features"] == COARSE and "left_out_features" not in plain
    assert report["features"] == plain["features"]
    if "ops_profile_normalisation" in extra:
        for name in ("guides_tvn_parquet", "genes_tvn_parquet"):
            pd.testing.assert_frame_equal(pd.read_parquet(report["outputs"][name]),
                                          pd.read_parquet(plain["outputs"][name]), check_exact=True)
    stored = pd.read_parquet(tmp_path / "with" / "ops_phenotype_cells_A1.parquet")
    assert set(COARSE) <= set(stored.columns)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_an_empty_list_uses_every_step_and_the_other_columns_do_not_change(tmp_path, dtype):
    new, tables = _aggregate(tmp_path / "new", STEPS, dtype=dtype)
    old, old_tables = _aggregate(tmp_path / "old", STEPS, dtype=dtype, **{KEY: []})
    assert old["features"] == new["features"] + len(COARSE)
    assert "left_out_features" not in old
    for table, before in zip(tables, old_tables):
        assert set(COARSE) <= set(before.columns)
        pd.testing.assert_frame_equal(table, before.drop(columns=COARSE), check_exact=True)


def test_a_test_feature_that_is_left_out_is_refused_by_name(tmp_path):
    with pytest.raises(ValueError, match=f"cell_gfp_granularity_12.*{KEY}"):
        _aggregate(tmp_path / "a", STEPS, ops_test_features="cell_gfp_granularity_12")
    report, _ = _aggregate(tmp_path / "b", STEPS, ops_test_features="cell_gfp_granularity_12", **{KEY: []})
    assert report["bootstrap_features"] == ["cell_gfp_granularity_12"]


def _cell_tables(folder, coarse):
    """Two wells of ``raw_<well>.parquet`` tables, as the profile phase reads them."""
    folder.mkdir()
    genes = ["nontargeting"] * 8 + [f"GENE{i}" for i in range(6) for _ in range(2)]
    for w, well in enumerate(("A1", "A2")):
        rng, other = np.random.default_rng(w), np.random.default_rng(50 + w)
        n = 1200
        guide = rng.integers(0, len(genes), n)
        frame = pd.DataFrame({"well": well, "site": np.arange(n) % 4, "label": np.arange(n) + 1,
                              "sgRNA": [f"g{g:02d}" for g in guide],
                              "gene": [genes[g] for g in guide], "mitotic": False})
        for j, name in enumerate(["cell_area", "nucleus_area", "cell_dapi_mean", "cell_dapi_granularity_1"]):
            frame[name] = (rng.normal(size=n) + 0.3 * j * (guide % 5)).astype(np.float32)
            if coarse:
                frame[f"cell_dapi_granularity_{11 + j}"] = other.normal(size=n).astype(np.float32)
        frame.to_parquet(folder / f"raw_{well}.parquet")
    return {"ops_profile_cells": str(folder), "plate": "P1", "ops_profile_min_cells": 5}


@pytest.mark.parametrize("scope", ["well", "plate"])
def test_the_profile_phase_gives_the_profiles_of_tables_without_the_steps(tmp_path, scope):
    given = {**_cell_tables(tmp_path / "with", True), "ops_profile_clean_scope": scope}
    genes, guides, info = ops_tvn.profile_cell_tables(given)
    wanted = ops_tvn.profile_cell_tables({**_cell_tables(tmp_path / "without", False),
                                          "ops_profile_clean_scope": scope})
    pd.testing.assert_frame_equal(genes, wanted[0], check_exact=True)
    pd.testing.assert_frame_equal(guides, wanted[1], check_exact=True)
    assert info["left_out_features"] == [f"cell_dapi_granularity_{k}" for k in (11, 12, 13, 14)]
    assert "left_out_features" not in wanted[2]
    every = ops_tvn.profile_cell_tables({**given, KEY: []})
    assert every[2]["pcs"] == info["pcs"] + 4


def test_the_fusion_leaves_the_steps_out_unless_the_caller_names_its_features(tmp_path):
    _cell_tables(tmp_path / "with", True)
    parts = {("P1", w): [str(tmp_path / "with" / f"raw_{w}.parquet")] for w in ("A1", "A2")}
    keys = pd.concat([pd.read_parquet(p[0], columns=["well", "site", "label"]) for p in parts.values()])
    keys.insert(0, "plate", "P1")
    rng = np.random.default_rng(9)
    for j in range(3):
        keys[f"e_{j}"] = rng.normal(size=len(keys)).astype(np.float32)
    source = tmp_path / "embedding.parquet"
    keys.to_parquet(source)
    run = lambda **kw: oep.profile_from_embedding(
        parts, str(source), fuse_with_features=True, memory_gb=2, scratch_dir=str(tmp_path / "scratch"),
        embedding_columns=["e_0", "e_1", "e_2"], **kw)
    settings = {"ops_profile_min_cells": 5}
    _genes, _guides, info = run(settings=settings)
    assert info["features"] == 4 and len(info["left_out_features"]) == 4
    assert run(settings={**settings, KEY: []})[2]["features"] == 8
    own = ops_tvn.store_feature_columns(parts)
    assert len(own) == 8
    assert run(settings=settings, features=own)[2]["features"] == 8


def test_measures_first_selection_step_is_the_same_rule():
    rng = np.random.default_rng(0)
    names = ["cell_area", "cell_channel_0_granularity_2", "cell_channel_0_granularity_11",
             "nucleus_channel_1_granularity_16", "cell_channel_0_mean_intensity"]
    frame = pd.DataFrame(rng.normal(size=(40, len(names))), columns=names)
    chosen = spacr_settings.get_measure_crop_settings({})["profiling_feature_selection"]
    assert chosen == ["coarse_granularity", *sp_stats._PROFILE_DEFAULT_SELECTIONS]
    kept, excluded = sp_stats._select_profile_features(frame, names, chosen)
    assert excluded["coarse_granularity"] == names[2:4]
    assert kept == [names[0], names[1], names[4]]
    assert sp_stats._select_profile_features(frame, names, chosen[1:])[0] == names


def test_older_settings_files_use_every_step():
    old_steps = list(sp_stats._PROFILE_DEFAULT_SELECTIONS)
    assert spacr_settings.DEFAULT_CHANGES[1296] == {KEY: [], "profiling_feature_selection": old_steps}
    assert spacr_settings.SETTINGS_SCHEMA_VERSION >= 1296
    assert OPS_DEFAULTS[KEY] == list(PROFILE_LEFT_OUT_FEATURES)
    folded = {"ops_design": "x", "profiling_treatment_column": "columnID"}
    spacr_settings._fold_older_defaults(folded, 1295)
    assert folded[KEY] == []
    current = {"ops_design": "x"}
    spacr_settings._fold_older_defaults(current, 1296)
    assert KEY not in current
    assert json.loads(json.dumps(OPS_DEFAULTS[KEY])) == ["*_granularity_1[1-6]"]


def test_every_builder_that_chooses_measured_columns_asks_the_one_rule():
    from spacr import embedder, embedder_bench, ops_live

    for builder in (ops_engine._ph_aggregate, ops_tvn.profile_cell_tables, oep.profile_from_embedding,
                    embedder.evaluate_s_plus_e, embedder_bench.build_eval_cache, ops_live._profile_genes,
                    sp_stats._select_profile_features):
        assert "_without_left_out(" in inspect.getsource(builder), builder.__name__
