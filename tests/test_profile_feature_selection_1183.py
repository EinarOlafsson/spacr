"""Item 1183: an optional label-free feature selection in the profile recipe.

* off by default (no schema row): the profiles are byte-identical to
  ``spacr.ops_tvn`` at origin/nightly 284e03e8ba (``git show``), through
  ``cells_to_profiles`` and the profile phase, with no new info key;
* label-free: no reference, known-pair or hit-list loader is called (spies
  raise if one is);
* planted behaviour: gene-level features are kept, a near copy of one is
  dropped as redundant, guide-level noise features are dropped as
  unreproducible; the run records the kept features by name (well and plate
  scope) and the dropped columns leave the PCA.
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
BEFORE_1183 = "284e03e8ba"
GENE = [f"cell_gene_{j}" for j in range(4)]
COPY = ["cell_copy_0"]
NOISE = [f"cell_guide_{j}" for j in range(3)]
FEATURES = GENE + COPY + NOISE


def _module_at(commit):
    """``spacr.ops_tvn`` as it was at ``commit``, imported beside the package."""
    try:
        source = subprocess.run(["git", "-C", REPO, "show", f"{commit}:spacr/ops_tvn.py"], check=True,
                                capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git history with {commit} is not available")
    import spacr

    name = f"_ops_tvn_at_{commit}_1183_{os.getpid()}"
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
    """The module before item 1183."""
    return _module_at(BEFORE_1183)


def _cells(seed=0, wells=("A1", "A2"), genes=20, guides=4, cells=25, controls=8):
    """Per-well cell tables: gene-level features, a near copy of one, guide-level noise features."""
    rng = np.random.default_rng(seed)
    gene_effect = {g: rng.normal(scale=1.0, size=len(GENE)) for g in range(genes)}
    guide_effect = {(g, k): rng.normal(scale=1.0, size=len(NOISE)) for g in range(genes) for k in range(guides)}
    tables = {}
    for w in wells:
        rows = []
        for g in range(genes):
            for k in range(guides):
                for _ in range(cells):
                    base = gene_effect[g] + 0.3 * rng.standard_normal(len(GENE))
                    copy = base[:1] + 0.01 * rng.standard_normal(1)
                    noise = guide_effect[(g, k)] + 0.3 * rng.standard_normal(len(NOISE))
                    rows.append((f"G{g}", f"g{g}_{k}", np.concatenate([base, copy, noise])))
        for k in range(controls):
            for _ in range(cells):
                rows.append(("nontargeting", f"nt{k}", rng.standard_normal(len(FEATURES))))
        frame = pd.DataFrame(np.array([r[2] for r in rows]), columns=FEATURES)
        frame.insert(0, "well", w)
        frame.insert(1, "sgRNA", [r[1] for r in rows])
        frame.insert(2, "gene", [r[0] for r in rows])
        frame.insert(3, "mitotic", False)
        tables[w] = frame
    return tables


def _store(folder, tables):
    """Write the cell tables as ``raw_<well>.parquet``."""
    folder.mkdir(parents=True, exist_ok=True)
    for well, frame in tables.items():
        frame.to_parquet(folder / f"raw_{well}.parquet", index=False)
    return folder


def _arrays(tables, prefix="nontargeting"):
    """``cells_to_profiles`` inputs from the cell tables."""
    values, metas = [], []
    for well, frame in tables.items():
        values.append(frame[FEATURES].to_numpy(np.float32))
        control = frame.gene.str.startswith(prefix)
        metas.append(pd.DataFrame({
            "gene_symbol_0": np.where(control, prefix + "_" + frame.sgRNA, frame.gene),
            "cell_barcode_0": frame.sgRNA.to_numpy(), "batch_values": f"P_{well}"}))
    return values, metas, sorted({s for s in tables["A1"].sgRNA if s.startswith("nt")})


def _md5(frame):
    """Content md5 of a profile table."""
    return hashlib.md5(pd.util.hash_pandas_object(frame, index=False).values.tobytes()).hexdigest()


def test_off_by_default_with_tooltips_and_no_schema_row():
    from spacr import settings as S

    assert OPS_DEFAULTS["ops_profile_feature_selection"] is False
    assert ops_defaults({})["ops_profile_feature_selection"] is False
    for key in ("ops_profile_feature_selection", "ops_profile_feature_selection_min_agreement",
                "ops_profile_feature_selection_max_correlation"):
        assert "Default" in OPS_TOOLTIPS[key]
        assert not any(key in row for row in S.DEFAULT_CHANGES.values())
    assert T.profile_feature_selection(ops_defaults({})) is None
    assert T.profile_feature_selection({"ops_profile_feature_selection": True}) == {"min_agreement": 0.2,
                                                                                   "max_correlation": 0.9}


@pytest.mark.parametrize("key,value", [("ops_profile_feature_selection_min_agreement", 2),
                                       ("ops_profile_feature_selection_max_correlation", 0),
                                       ("ops_profile_feature_selection_max_correlation", "high")])
def test_bad_thresholds_are_refused(key, value):
    with pytest.raises(ValueError, match=key):
        T.profile_feature_selection({"ops_profile_feature_selection": True, key: value})


@pytest.mark.parametrize("out_of_core", [False, True])
@pytest.mark.parametrize("pca", ["brieflow", "c0"])
def test_the_default_profiles_are_byte_identical_to_nightly_before_1183(before, pca, out_of_core):
    results = []
    for module, extra in ((before, {}), (T, {}), (T, {"feature_selection": None})):
        values, metas, controls = _arrays(_cells())
        recipe = module.profile_recipe({"pca": pca, "agg": "gene_trim", "tvn": "brieflow"})
        results.append(module.cells_to_profiles(values, metas, recipe, whiten_epsilon=0.0, control_guides=controls,
                                                out_of_core=out_of_core, min_cells=3, **extra))
    old = results[0]
    for genes, guides, info in results[1:]:
        assert _md5(genes) == _md5(old[0]) and _md5(guides) == _md5(old[1])
        assert sorted(set(info) - {"pca", "blas_threads"}) == sorted(old[2])


def test_the_default_profile_phase_is_byte_identical_and_records_nothing(before, tmp_path):
    folder = _store(tmp_path / "cells", _cells())
    base = {"ops_profile_cells": str(folder), "plate": "P", "ops_tvn_whiten_epsilon": 0.0}
    old = before.profile_cell_tables(dict(base))
    for settings in (base, {**base, "ops_profile_feature_selection": False}):
        genes, guides, info = T.profile_cell_tables(dict(settings))
        assert _md5(genes) == _md5(old[0]) and _md5(guides) == _md5(old[1])
        assert "feature_selection" not in info and sorted(set(info) - {"pca", "blas_threads"}) == sorted(old[2])


def test_the_planted_features_are_kept_and_dropped():
    values, metas, _controls = _arrays(_cells())
    keep, record = T.select_profile_features(values, metas, min_agreement=0.2, max_correlation=0.9)
    kept = [FEATURES[j] for j in np.flatnonzero(keep)]
    assert kept == GENE
    assert {FEATURES[j] for j in record["unreproducible"]} == set(NOISE)
    assert {FEATURES[a]: FEATURES[b] for a, b in record["redundant"].items()} == {"cell_copy_0": "cell_gene_0"}
    assert record["genes"] == 20 and record["guides"] == 80
    assert all(record["agreement"][j] > 0.8 for j in range(5))
    assert all(record["agreement"][j] < 0.2 for j in range(5, 8))


def test_a_loose_redundancy_threshold_keeps_the_copy():
    values, metas, _controls = _arrays(_cells())
    keep, _record = T.select_profile_features(values, metas, min_agreement=0.2, max_correlation=1.0)
    assert [FEATURES[j] for j in np.flatnonzero(keep)] == GENE + COPY


def test_the_selection_reads_no_reference_labels(monkeypatch, tmp_path):
    from spacr import ops_cluster_search, ops_clusters, ops_reference

    def forbidden(*args, **kwargs):
        """A reference loader must not be called by a label-free selection."""
        raise AssertionError("the feature selection read reference labels")

    for module, names in ((ops_reference, ("reference_groups", "reference_pairs", "reference_file",
                                           "group_halves", "evaluate_gene_profiles")),
                          (ops_clusters, ("sweep_references", "read_benchmark", "reference_clusters")),
                          (ops_cluster_search, ("build_known_biology",))):
        for name in names:
            if hasattr(module, name):
                monkeypatch.setattr(module, name, forbidden)
    folder = _store(tmp_path / "cells", _cells())
    _genes, _guides, info = T.profile_cell_tables({"ops_profile_cells": str(folder), "plate": "P",
                                                   "ops_tvn_whiten_epsilon": 0.0,
                                                   "ops_profile_feature_selection": True})
    assert info["feature_selection"]["kept_features"] == GENE


@pytest.mark.parametrize("scope", ["well", "plate"])
def test_the_profile_phase_records_the_kept_features_and_leaves_the_rest_out(scope, tmp_path, monkeypatch):
    from sklearn import decomposition

    fitted = []
    real = decomposition.PCA

    class Spy(real):
        """Records the matrix every profile PCA is fitted on."""

        def fit(self, X, y=None):
            fitted.append(np.array(X, copy=True))
            return super().fit(X, y)

    monkeypatch.setattr(decomposition, "PCA", Spy)
    folder = _store(tmp_path / "cells", _cells())
    base = {"ops_profile_cells": str(folder), "plate": "P", "ops_tvn_whiten_epsilon": 0.0,
            "ops_profile_clean_scope": scope}
    if scope == "plate":
        base["ops_profile_recipe"] = {"impute": "median", "lof": 0}
    plain, _g, _i = T.profile_cell_tables(dict(base))
    first = len(fitted)
    chosen, _g, info = T.profile_cell_tables({**base, "ops_profile_feature_selection": True})
    record = info["feature_selection"]
    assert record["kept_features"] == GENE
    assert set(record["dropped_unreproducible"]) == set(NOISE)
    assert record["dropped_redundant"] == {"cell_copy_0": "cell_gene_0"}
    dropped = [FEATURES.index(c) for c in COPY + NOISE]
    assert fitted[first].shape == fitted[0].shape
    assert not fitted[first][:, dropped].any()
    assert fitted[0][:, dropped].any()
    assert _md5(chosen) != _md5(plain)
