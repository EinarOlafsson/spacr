"""Item 1144b: the evaluate phase scores the weighted space the clustering phases use.

Weighted profile columns (``w_*``, ``ops_profile_weighting``) are already
standardised, embedded and weighted; the evaluate phase now keeps them as
they are (:func:`spacr.ops_reference.gene_space_rows`) instead of
standardising them again, and profiles without weighting are embedded
exactly as before.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from spacr import ops_reference
from spacr import ops_tvn as T
from spacr.gene_measurement_compare import contrastive_weighting

from tests.test_s02_native_matches_harness_1144 import _profile


def _evaluated(monkeypatch, tmp_path, genes, guides):
    """The rows the evaluate phase scores for these gene and guide tables."""
    genes.to_parquet(tmp_path / "genes.parquet", index=False)
    guides.to_parquet(tmp_path / "guides.parquet", index=False)
    seen = {}

    def evaluate(names, pcs, fitness, reference_dir, settings, **kwargs):
        """Keep the scored rows; one metrics row."""
        seen["pcs"] = np.array(pcs)
        return (pd.DataFrame({"genes": [len(names)]}),
                pd.DataFrame({"gene": list(names), "reference": "CORUM"}))

    monkeypatch.setattr(ops_reference, "evaluate_gene_profiles", evaluate)
    monkeypatch.setattr(ops_reference, "specificity_metrics", lambda *a, **k: pd.DataFrame({"x": [0]}))
    monkeypatch.setattr(ops_reference, "reference_record", lambda *a, **k: {})
    settings = {"dst_root": str(tmp_path), "ops_profile_min_cells": 10, "ops_reference_dir": None}
    T._profile_state(settings, ["evaluate"], "interphase_rule", None, str(tmp_path), "", "run", {},
                     lambda text: None)
    return seen["pcs"]


def test_evaluate_keeps_the_weighted_columns(monkeypatch, tmp_path):
    genes, guides, _block, columns = _profile()
    w_genes, w_guides, _info = contrastive_weighting(genes, guides, columns, control_prefix="nontargeting")
    pcs = _evaluated(monkeypatch, tmp_path, w_genes, w_guides)
    weighted = w_genes[[c for c in w_genes.columns if c.startswith("w_")]].to_numpy(float)
    assert np.array_equal(pcs, weighted)
    restandardised = ops_reference.embed_gene_profiles(weighted)
    assert pcs.shape != restandardised.shape or not np.allclose(pcs, restandardised)
    spread = pcs.std(0)
    assert spread.max() > 3 * spread[spread > 0].min()


def test_evaluate_without_weighting_is_unchanged(monkeypatch, tmp_path):
    genes, guides, _block, columns = _profile()
    pcs = _evaluated(monkeypatch, tmp_path, genes, guides)
    assert pcs.tobytes() == ops_reference.embed_gene_profiles(genes[columns].to_numpy(float)).tobytes()
