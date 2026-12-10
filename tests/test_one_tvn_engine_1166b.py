"""Item 1166b: one TVN engine. The OPS aggregate phase's TVN tables run spacr.ops_tvn.cells_to_profiles.

Before, the aggregate phase (``spacr.ops_engine._ph_aggregate`` -> ``ops_tvn._aggregate_tvn``) had its
own TVN engine: a streamed fit (``fit_tvn_streamed``, its own control stage and eigh axes) or
``tvn_in_memory``, each with its own column screen, median fill and PCA sample. Now the default
(``ops_tvn_engine`` ``'profiles'``) streams the cells with ``stream_store_wells`` and calls
``cells_to_profiles`` (the cell PCA and ``tvn_on_controls``, the 'brieflow' and 'spacr' axes,
row-blocked and out of core with a scratch folder) with the run's profile recipe: the tables are what
``cells_to_profiles`` gives for the same cells and settings (md5 below).

The old numbers cannot be reproduced through the one engine (different column screen and fill, PCA
sample, per-well statistics and precision of the control stage; shown below), so the old engine is kept
by name as LEGACY (``ops_tvn_engine`` ``'legacy'``): the legacy_median recipe and every file stamped
before settings schema 1157 run it and get the old tables byte for byte (old module loaded from git
nightly cf8d930a59, and the golden ``data/one_tvn_engine_1166b/legacy_tables.npz`` made with it).
"""
import ast
import hashlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from spacr import ops_tvn as T

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "data" / "one_tvn_engine_1166b" / "legacy_tables.npz"
PRE_1166 = "cf8d930a59"
WELLS = ("A1", "A2", "B1")


def _write_parts(folder, n=500, features=24, seed=11):
    """Three wells' cell tables (Parquet, with site and label) and the design cells of the aggregate phase."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    loadings = rng.standard_normal((5, features))
    genes = [f"G{g}" for g in range(6)]
    effect = {g: rng.standard_normal(5) * 1.5 for g in genes}
    sources, cells = [], []
    for w, well in enumerate(WELLS):
        gene = np.where(rng.random(n) < 0.3, "nontargeting", rng.choice(genes, n))
        guide = np.where(gene == "nontargeting", np.char.add("nt", rng.integers(0, 6, n).astype(str)),
                         np.char.add(np.char.add(gene.astype(str), "_"), rng.integers(0, 2, n).astype(str)))
        latent = np.array([effect.get(g, np.zeros(5)) for g in gene]) + rng.standard_normal((n, 5))
        x = (latent @ loadings + rng.standard_normal((n, features)) * 0.6 + 0.3 * w).astype(np.float32)
        x[rng.random(x.shape) < 0.002] = np.nan
        frame = pd.DataFrame(x, columns=[f"cell_f{j:03d}" for j in range(features)])
        frame.insert(0, "well", well)
        frame.insert(1, "site", rng.integers(1, 5, n))
        frame.insert(2, "label", np.arange(n) + 1)
        path = folder / f"cells_{well}.parquet"
        frame.to_parquet(path, index=False)
        sources.append((str(path), set(frame.columns), n))
        cells.append(pd.DataFrame({"well": well, "site": frame.site, "label": frame.label, "sgRNA": guide,
                                   "gene": gene, "mitotic": rng.random(n) < 0.08}))
    cells = pd.concat(cells, ignore_index=True)
    features = [f"cell_f{j:03d}" for j in range(features)]
    return sources, cells, features


def _read_columns(sources, columns):
    from spacr.ops_engine import _ph_read_columns

    return _ph_read_columns(sources, columns)


def _aggregate(sources, cells, features, settings, use=None, fit=None, module=T):
    rows = np.arange(len(cells))
    use = np.ones(len(cells), bool) if use is None else use
    control = cells["gene"].str.startswith("nontargeting").to_numpy()
    return module._aggregate_tvn(sources, rows, cells, use, control, features, settings, _read_columns, fit=fit)


def _md5(frame):
    digest = hashlib.md5(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    digest.update(json.dumps([str(c) for c in frame.columns]).encode())
    return digest.hexdigest()


def _direct_profiles(sources, cells, features, recipe, epsilon, *, fit=None, keep_cells=False):
    """cells_to_profiles on the same cells, loaded independently (whole Parquet reads, no streaming)."""
    values, metas = [], []
    control = cells["gene"].str.startswith("nontargeting").to_numpy()
    for (path, _names, _n), well in zip(sources, WELLS):
        table = pd.read_parquet(path)
        here = (cells["well"] == well).to_numpy()
        chosen = cells[here].reset_index(drop=True)
        index = table.reset_index().set_index(["site", "label"]).loc[
            list(zip(chosen.site, chosen.label)), "index"].to_numpy()
        x = table[features].to_numpy(np.float32)[index]
        x[~np.isfinite(x)] = np.nan
        values.append(x)
        gene = np.where(control[here], "nontargeting", chosen.gene.astype(str))
        meta = pd.DataFrame({"plate": "plate", "well": well, "gene_symbol_0": gene,
                             "cell_barcode_0": chosen.sgRNA.astype(str).to_numpy()})
        if fit is not None:
            meta["_fit"] = fit[here]
        metas.append(T._label_controls(meta, "nontargeting"))
    return T.cells_to_profiles(values, metas, recipe, whiten_epsilon=epsilon, control_prefix="nontargeting",
                               control_guides=sorted(set(cells.sgRNA[control])), min_cells=10,
                               keep_cells=keep_cells, clean=True, pseudo_prefix="nontargeting_pseudo_",
                               tvn_fit_column=None if fit is None else "_fit")


# --- the default: the aggregate phase's TVN tables ARE cells_to_profiles ---------------------------

@pytest.mark.parametrize("mode", ["streamed", "in_memory"])
def test_the_default_aggregate_tvn_equals_cells_to_profiles_md5(tmp_path, mode):
    sources, cells, features = _write_parts(tmp_path / "parts")
    settings = T.measure_tvn_settings({"ops_tvn_mode": mode, "ops_profile_scratch_dir": str(tmp_path / "scratch")})
    assert settings["ops_tvn_engine"] == "profiles" and settings["ops_profile_recipe"] == "cell_tvn_nt"
    guides, genes, info = _aggregate(sources, cells, features, settings)
    assert info["engine"] == "profiles" and info["mode"] == mode and info["whiten_epsilon"] == 0.0
    direct_genes, direct_guides, _made = _direct_profiles(sources, cells, features, T.profile_recipe(None), 0.0)
    assert _md5(genes) == _md5(direct_genes) and _md5(guides) == _md5(direct_guides)
    scratch = tmp_path / "scratch"
    assert genes.gene.str.startswith("nontargeting_pseudo_").any() and (not scratch.exists() or not os.listdir(scratch))


def test_streamed_and_in_memory_give_the_same_tables_for_other_recipes(tmp_path):
    sources, cells, features = _write_parts(tmp_path / "parts")
    for recipe in ({"ops_profile_pca_sample": "per_well", "ops_tvn_whiten_epsilon": 3.0},
                   {"ops_profile_aggregation": "guide_then_gene", "ops_nt_rows": "barcode"}):
        tables = []
        for mode in ("streamed", "in_memory"):
            settings = T.measure_tvn_settings({**recipe, "ops_tvn_mode": mode})
            guides, genes, _info = _aggregate(sources, cells, features, settings)
            tables.append((_md5(guides), _md5(genes)))
        assert tables[0] == tables[1]
    eps = T.measure_tvn_settings({"ops_profile_pca_sample": "per_well", "ops_tvn_whiten_epsilon": 3.0})
    rows = T.resolve_profile_settings({"ops_profile_pca_sample": "per_well"})[0]
    guides, genes, _info = _aggregate(sources, cells, features, eps)
    direct_genes, direct_guides, _ = _direct_profiles(sources, cells, features, rows, 3.0)
    assert _md5(genes) == _md5(direct_genes) and _md5(guides) == _md5(direct_guides)
    barcode = T.measure_tvn_settings({"ops_nt_rows": "barcode"})
    _g, genes, _info = _aggregate(sources, cells, features, barcode)
    assert genes.gene.str.startswith("nontargeting_nt").sum() == 6


def test_the_embedding_and_an_interphase_fit_go_through_the_one_engine(tmp_path):
    sources, cells, features = _write_parts(tmp_path / "parts")
    fit = ~cells["mitotic"].to_numpy()
    settings = {**T.measure_tvn_settings({}), "_keep_embedding": True}
    guides, genes, info = _aggregate(sources, cells, features, settings, fit=fit)
    assert info["fitted_cells"] == int(fit.sum()) and info["cells"] == len(cells)
    assert list(info["_cells"][["well", "site", "label"]].itertuples(index=False)) == \
        list(cells[["well", "site", "label"]].itertuples(index=False))
    direct_genes, direct_guides, made = _direct_profiles(sources, cells, features, T.profile_recipe(None), 0.0,
                                                         fit=fit, keep_cells=True)
    assert _md5(genes) == _md5(direct_genes) and _md5(guides) == _md5(direct_guides)
    assert info["_embedding"].tobytes() == made["kept_cells"][0].tobytes()
    _g, pooled, _i = _aggregate(sources, cells, features, T.measure_tvn_settings({}))
    assert _md5(pooled) != _md5(genes)


def test_the_one_engine_refuses_what_it_cannot_follow(tmp_path):
    sources, cells, features = _write_parts(tmp_path / "parts", n=200)
    for extra in ({"ops_tvn_components": 3}, {"ops_tvn_seed": 2}, {"ops_tvn_pca_sample": 500}):
        with pytest.raises(ValueError, match="ops_tvn_engine='legacy'"):
            _aggregate(sources, cells, features, T.measure_tvn_settings(extra))
    with pytest.raises(ValueError, match="knn impute"):
        _aggregate(sources, cells, features, T.measure_tvn_settings({"ops_profile_recipe": "brieflow_aggregate",
                                                                     "ops_tvn_engine": "profiles"}))
    with pytest.raises(ValueError, match="ops_tvn_engine must be"):
        T.tvn_engine({"ops_tvn_engine": "fast"})


# --- legacy: the old numbers, by name ----------------------------------------------------------------

def _pre_1166_module():
    """``spacr/ops_tvn.py`` as nightly cf8d930a59 had it (the aggregate engine before 1166b), or None."""
    try:
        source = subprocess.run(["git", "show", f"{PRE_1166}:spacr/ops_tvn.py"], cwd=HERE.parent,
                                capture_output=True, text=True, check=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    name = "spacr._ops_tvn_pre1166b"
    spec = importlib.util.spec_from_loader(name, loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "spacr"
    sys.modules[name] = module
    try:
        exec(compile(source, f"{PRE_1166}:spacr/ops_tvn.py", "exec"), module.__dict__)
    finally:
        sys.modules.pop(name, None)
    return module


def _assert_golden(actual, desired, case="streamed_eps3"):
    """``actual`` equals a stored golden up to the BLAS kernel's last digits.

    The goldens were written with OpenBLAS's SkylakeX (AVX-512) kernels. The
    Haswell and Zen kernels the GitHub runners pick (reproduced here with
    OPENBLAS_CORETYPE=Haswell or Zen) round the float32 covariance and
    whitening products differently. Measured across the Haswell, Zen,
    Sandybridge and Prescott kernels (cired8), the largest difference as a
    fraction of the table's largest value is 1.3e-5 at whitening epsilon 3,
    and 1.4e-4 at epsilon 0, where the smallest eigenvalues are divided by
    unshrunk. The tolerance is absolute and about four times those figures:
    5e-5 and 5e-4 of the table's largest value. The exact claim (legacy
    engine == old module, ``DataFrame.equals``) is the in-process comparison.
    It runs on the same kernel and held exactly on all five kernels.
    """
    desired = np.asarray(desired)
    scale = 5e-4 if case.endswith("eps0") else 5e-5
    np.testing.assert_allclose(actual, desired, rtol=0,
                               atol=scale * float(np.abs(desired).max()))


#: The old engine's settings: the pre-1166 default (epsilon 3) and the 1166 default's epsilon 0, both modes.
LEGACY_CASES = {"streamed_eps3": {"ops_tvn_mode": "streamed", "ops_tvn_whiten_epsilon": 3.0},
                "in_memory_eps3": {"ops_tvn_mode": "in_memory", "ops_tvn_whiten_epsilon": 3.0},
                "streamed_eps0": {"ops_tvn_mode": "streamed", "ops_tvn_whiten_epsilon": 0.0}}


def test_the_legacy_engine_is_the_old_engine_byte_for_byte(tmp_path):
    """The legacy engine reproduces the stored goldens of the old engine.

    The goldens were written on one machine; the last digits of a BLAS matrix
    product differ between BLAS kernels and CPUs, so the stored arrays are
    compared by :func:`_assert_golden`. The comparison with the old module run
    in the same process stays exact.
    """
    sources, cells, features = _write_parts(tmp_path / "parts")
    golden = np.load(GOLDEN)
    old = _pre_1166_module()
    for name, case in LEGACY_CASES.items():
        guides, genes, info = _aggregate(sources, cells, features, {**case, "ops_tvn_engine": "legacy"})
        assert info["engine"] == "legacy"
        pcs = [c for c in genes.columns if c.startswith("PC_")]
        _assert_golden(genes[pcs].to_numpy(np.float32), golden[f"{name}_genes"], name)
        _assert_golden(guides[pcs].to_numpy(np.float32), golden[f"{name}_guides"], name)
        if old is not None:
            before_guides, before_genes, _ = _aggregate(sources, cells, features, case, module=old)
            assert before_genes.equals(genes) and before_guides.equals(guides)


def test_legacy_median_and_older_files_run_the_legacy_engine(tmp_path):
    from spacr import settings as S

    sources, cells, features = _write_parts(tmp_path / "parts")
    named = T.measure_tvn_settings({"ops_profile_recipe": "legacy_median"})
    assert named["ops_tvn_engine"] == "legacy" and named["ops_tvn_whiten_epsilon"] == 3.0
    _g, genes, info = _aggregate(sources, cells, features, named)
    pcs = [c for c in genes.columns if c.startswith("PC_")]
    assert info["engine"] == "legacy"
    _assert_golden(genes[pcs].to_numpy(np.float32), np.load(GOLDEN)["streamed_eps3_genes"])
    assert T.measure_tvn_settings({"ops_profile_recipe": "legacy_median",
                                   "ops_tvn_engine": "profiles"})["ops_tvn_engine"] == "profiles"
    assert S.DEFAULT_CHANGES[1157] == {"ops_tvn_engine": "legacy"} and S.SETTINGS_SCHEMA_VERSION >= 1157
    for stamped in (1155, 1156):
        loaded = {"plate": "P1"}
        S._fold_older_defaults(loaded, stamped)
        assert T.measure_tvn_settings(loaded)["ops_tvn_engine"] == "legacy"
    current = {"plate": "P1"}
    S._fold_older_defaults(current, 1157)
    assert T.measure_tvn_settings(current)["ops_tvn_engine"] == "profiles"


def test_the_old_numbers_cannot_be_reproduced_through_the_one_engine(tmp_path):
    """The honest answer: the closest one-engine recipe (per-well PCA, spaCR axes, epsilon 3, guide then
    gene medians, NT pooled as the old tables did not) differs from the legacy tables by more than
    rounding, so the legacy engine stays by name rather than old results changing silently."""
    sources, cells, features = _write_parts(tmp_path / "parts")
    legacy_guides, _g, _ = _aggregate(sources, cells, features,
                                      {**LEGACY_CASES["streamed_eps3"], "ops_tvn_engine": "legacy"})
    closest = T.measure_tvn_settings({"ops_profile_recipe": "legacy_median", "ops_tvn_engine": "profiles"})
    one_guides, _g, _ = _aggregate(sources, cells, features, closest)
    both = legacy_guides.merge(one_guides, on=["guide", "gene"], suffixes=("_old", "_new"))
    assert len(both) > 5
    old = both[[c for c in both.columns if c.endswith("_old") and c.startswith("PC_")]].to_numpy()
    new = both[[c for c in both.columns if c.endswith("_new") and c.startswith("PC_")]].to_numpy()
    width = min(old.shape[1], new.shape[1])
    assert old.shape[1] != new.shape[1] or not np.allclose(np.abs(old[:, :width]), np.abs(new[:, :width]),
                                                           rtol=1e-3, atol=1e-3)


# --- one implementation ----------------------------------------------------------------------------

def _calls(function):
    tree = ast.parse(inspect.getsource(function).lstrip())
    return {(n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None))
            for n in ast.walk(tree) if isinstance(n, ast.Call)}


def test_the_default_path_reaches_only_the_one_engine():
    from spacr import ops_engine

    used = _calls(T._aggregate_tvn_profiles)
    assert {"cells_to_profiles", "stream_store_wells", "resolve_profile_settings"} <= used
    assert not used & {"fit_tvn_streamed", "tvn_in_memory", "_fit_control_stage", "_aggregate_tvn_legacy",
                       "tvn_profiles", "_matrix_power"}
    assert "_profiles_from_components" in _calls(T._cells_to_profiles_body)
    assert "tvn_on_controls" in _calls(T._profiles_from_components)
    assert "_aggregate_tvn" in _calls(ops_engine._ph_aggregate)
    assert T.TVN_ENGINES[0] == "profiles"
    from spacr.ops_settings import OPS_DEFAULTS

    assert OPS_DEFAULTS["ops_tvn_engine"] == "profiles"


def test_the_ratchet_counts_only_the_legacy_sites():
    sys.path.insert(0, str(HERE))
    import test_one_implementation_per_operation as R

    counts, lines = R.count_sites(with_lines=True)
    assert set(counts["tvn_whitening"]) == {"spacr/ops_tvn.py"}
    tree = ast.parse((HERE.parent / "spacr" / "ops_tvn.py").read_text(encoding="utf-8"))
    spans = {n.name: (n.lineno, n.end_lineno) for n in tree.body if isinstance(n, ast.FunctionDef)}
    legacy = ("_aggregate_tvn", "_aggregate_tvn_legacy", "_fit_control_stage", "fit_tvn_streamed")
    for line in lines["tvn_whitening"]["spacr/ops_tvn.py"]:
        owner = [name for name, (a, b) in spans.items() if a <= line <= b]
        assert owner and owner[0] in legacy, (line, owner)


# --- memory: the aggregate phase does not regress -------------------------------------------------

_PROBE = """
import json, resource, sys, numpy as np, pandas as pd
sys.path.insert(0, {tests!r})
from test_one_tvn_engine_1166b import _write_parts, _aggregate
from pathlib import Path
from spacr import ops_tvn as T
sources, cells, features = _write_parts(Path({folder!r}), n={n}, features={features})
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
_aggregate(sources, cells, features, T.measure_tvn_settings({settings!r}))
print(json.dumps({{"before": before, "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}))
"""


def _peak_kb(tmp_path, settings, n=6000, features=150):
    folder = tmp_path / ("parts_" + str(abs(hash(json.dumps(settings, sort_keys=True)))))
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    code = _PROBE.format(tests=str(HERE), folder=str(folder), n=n, features=features, settings=settings)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env,
                         cwd=str(HERE.parent), timeout=900).stdout
    return json.loads(out.strip().splitlines()[-1])


def test_the_one_engine_needs_no_more_memory_than_the_legacy_engine(tmp_path):
    legacy = _peak_kb(tmp_path, {"ops_tvn_engine": "legacy", "ops_tvn_mode": "streamed"})
    one = _peak_kb(tmp_path, {"ops_tvn_engine": "profiles", "ops_tvn_mode": "streamed"})
    assert one["peak"] - one["before"] <= 1.05 * (legacy["peak"] - legacy["before"]) + 20 * 1024, (one, legacy)


# --- follow-ups: a bounded clean budget, refusals that name the way out ----------------------------

def test_the_clean_budget_is_bounded_by_default_and_never_changes_the_tables(tmp_path, monkeypatch):
    from spacr.ops_settings import OPS_DEFAULTS

    assert OPS_DEFAULTS["ops_profile_clean_memory_gb"] == T.CLEAN_MEMORY_DEFAULT_GB == 8.0
    assert T.clean_memory_budget({}) == 8.0 and T.clean_memory_budget({"ops_profile_clean_memory_gb": None}) is None
    assert T.clean_memory_budget({"ops_profile_clean_memory_gb": 2}) == 2.0
    with pytest.raises(ValueError, match="positive"):
        T.clean_memory_budget({"ops_profile_clean_memory_gb": 0})
    sources, cells, features = _write_parts(tmp_path / "parts")
    seen = []
    real = T.clean_cell_features

    def spy(*args, **kwargs):
        seen.append(kwargs.get("memory_gb"))
        return real(*args, **kwargs)

    monkeypatch.setattr(T, "clean_cell_features", spy)
    md5s = set()
    for extra in ({}, {"ops_profile_clean_memory_gb": 1e-5}, {"ops_profile_clean_memory_gb": None}):
        guides, genes, _info = _aggregate(sources, cells, features, T.measure_tvn_settings(extra))
        md5s.add((_md5(guides), _md5(genes)))
    assert seen == [8.0, 1e-5, None] and len(md5s) == 1
    assert "clean_memory_budget" in _calls(T.profile_cell_tables)


def test_every_refusal_names_the_way_out(tmp_path):
    sources, cells, features = _write_parts(tmp_path / "parts", n=200)
    cases = [{"ops_tvn_pca_sample": 500}, {"ops_tvn_seed": 2}, {"ops_tvn_components": 3},
             {"ops_profile_recipe": "brieflow_aggregate", "ops_tvn_engine": "profiles"},
             {"ops_profile_impute": "knn"}, {"ops_profile_outlier_filter": "lof_1pct"}]
    for extra in cases:
        with pytest.raises(ValueError) as caught:
            _aggregate(sources, cells, features, T.measure_tvn_settings(extra))
        assert "set ops_tvn_engine='legacy'" in str(caught.value), (extra, str(caught.value))
        if "ops_tvn_pca_sample" not in extra and "ops_tvn_seed" not in extra and "ops_tvn_components" not in extra:
            assert "choose a recipe without knn/lof" in str(caught.value)
