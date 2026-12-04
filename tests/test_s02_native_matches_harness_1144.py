"""Item 1144: the native S02 weighting (and S02 + JACKS) clusters what the research harness clusters.

The harness standardises the gene profile, keeps the PCA components holding
99 % of the variance, weights them by signal over guide noise (S02, the
Wiener weight of the contrastive eigenproblem) and clusters that weighted
matrix directly. Before the fix the consensus inputs standardised every
``w_*`` column again, which set every Wiener weight back to 1 and let the
noise directions dominate.

The reference below is written in this file from the method description,
independent of the spaCR functions it checks: the profile has planted
complexes in a few signal features and much larger guide noise in the other
features, so the weighting decides the partition.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import eigh
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from spacr import ops_clusters as oc
from spacr import ops_reference
from spacr.gene_measurement_compare import contrastive_weighting

N_COMPLEX, PER_COMPLEX, GUIDES, SIGNAL, NOISE, N_CONTROL = 6, 8, 4, 6, 10, 60


def _profile(seed=0):
    """Gene and guide tables (``PC_*``) with planted complexes and per-feature guide noise."""
    rng = np.random.default_rng(seed)
    width = SIGNAL + NOISE
    spread = np.r_[np.full(SIGNAL, 0.35), np.full(NOISE, 3.0)]
    genes, guides, block = [], [], []
    for c in range(N_COMPLEX):
        centre = np.zeros(width)
        centre[:SIGNAL] = 2.5 * rng.standard_normal(SIGNAL)
        for i in range(PER_COMPLEX):
            name = f"G{c}_{i}"
            members = centre + spread * rng.standard_normal((GUIDES, width))
            cells = rng.integers(20, 60, GUIDES).astype(float)
            for g in range(GUIDES):
                guides.append([f"{name}_sg{g}", name, cells[g], *members[g]])
            genes.append([name, cells.sum(), *(cells @ members / cells.sum())])
            block.append(c)
    for i in range(N_CONTROL):
        name = f"nontargeting_{i}"
        row = spread * rng.standard_normal(width)
        guides.append([f"{name}_sg", name, 40.0, *row])
        genes.append([name, 40.0, *row])
        block.append(-1)
    columns = [f"PC_{j}" for j in range(width)]
    return (pd.DataFrame(genes, columns=["gene", "n_cells", *columns]),
            pd.DataFrame(guides, columns=["guide", "gene", "n_cells", *columns]), np.array(block), columns)


def _harness(genes, guides, columns):
    """The harness order: standardise, PCA 0.99, S02 weights in that space; gene and guide rows."""
    x = genes[columns].to_numpy(float)
    mean, sd = x.mean(0), x.std(0)
    pca = PCA(n_components=0.99, random_state=0)
    gene_rows = pca.fit_transform((x - mean) / sd)
    guide_rows = pca.transform((guides[columns].to_numpy(float) - mean) / sd)
    control_guides = guides["gene"].str.startswith("nontargeting").to_numpy()
    targeting = ~genes["gene"].str.startswith("nontargeting").to_numpy()
    kbar = guides.loc[~control_guides, "gene"].value_counts().mean()
    noise = guide_rows[control_guides] - guide_rows[control_guides].mean(0)
    lam, vectors = eigh(np.cov(gene_rows[targeting], rowvar=False), LedoitWolf().fit(noise).covariance_ / kbar)
    lam, vectors = lam[::-1], vectors[:, ::-1]
    weights = np.clip((lam - 1) / lam, 0, None)
    return (gene_rows @ vectors) * weights, (guide_rows @ vectors) * weights, weights


def _jacks(z, names, guide_rows, guide_genes, cells, groups=None, iters=20, emax=1.0):
    """The harness JACKS blend: a rank-one efficacy fit per gene, then ``Z/|Z| + M/|M|``."""
    m_rows = np.array(z, float)
    for i, name in enumerate(names):
        index = np.flatnonzero(guide_genes == name) if groups is None else groups[i]
        if len(index) == 0:
            continue
        x, w, e = guide_rows[index], cells[index], np.ones(len(index))
        for _ in range(iters):
            m = (w * e) @ x / (w * e ** 2).sum()
            new = np.clip(x @ m / (m @ m), 0, emax)
            new = new / new.max() if new.max() > 0 else np.ones(len(index))
            done = np.allclose(new, e, atol=1e-6)
            e = new
            if done:
                break
        m_rows[i] = (w * e) @ x / (w * e ** 2).sum()

    def unit(a):
        """Rows scaled to length 1."""
        return a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)

    return unit(z) + unit(m_rows)


def _reference_draw(z, names, guide_rows, guide_genes, cells, seed, jacks):
    """The harness guide bootstrap: each targeting gene's guides drawn with replacement, row order."""
    rng = np.random.default_rng(seed)
    out, drawn_groups = np.array(z, float), []
    for i, name in enumerate(names):
        own = np.flatnonzero(guide_genes == name) if not name.startswith("nontargeting") else np.array([], int)
        drawn = rng.choice(own, len(own), replace=True) if len(own) else own
        drawn_groups.append(drawn if len(own) else np.flatnonzero(guide_genes == name))
        if len(own):
            out[i] += (cells[drawn] @ guide_rows[drawn] / cells[drawn].sum()
                       - cells[own] @ guide_rows[own] / cells[own].sum())
    return _jacks(out, names, guide_rows, guide_genes, cells, drawn_groups) if jacks else out


def _signs(a, b):
    """``a`` with every column's sign set to agree with ``b``."""
    flip = np.sign((a * b).sum(0))
    return a * np.where(flip == 0, 1, flip)


def _native(genes, guides, columns, **extra):
    """The native consensus inputs after ``ops_profile_weighting`` (and the given settings)."""
    w_genes, w_guides, _info = contrastive_weighting(genes, guides, columns, control_prefix="nontargeting")
    settings = {"ops_profile_min_cells": 10, **extra}
    return oc._guide_inputs(settings, w_genes, w_guides), w_genes, w_guides


def _within_minus_between(rows, block):
    """Mean within-complex cosine minus mean between-complex cosine of the targeting rows."""
    keep = block >= 0
    unit = rows[keep] / np.linalg.norm(rows[keep], axis=1, keepdims=True)
    sim, b = unit @ unit.T, block[keep]
    same = (b[:, None] == b[None, :]) & ~np.eye(len(b), dtype=bool)
    other = b[:, None] != b[None, :]
    return sim[same].mean() - sim[other].mean()


@pytest.mark.parametrize("jacks", [False, True], ids=["s02", "s02_jacks"])
def test_the_native_clustered_matrix_equals_the_harness_matrix(jacks):
    genes, guides, _block, columns = _profile()
    extra = {"ops_guide_efficacy": "jacks_blend"} if jacks else {}
    data, _w, _g = _native(genes, guides, columns, **extra)
    ref_genes, ref_guides, _weights = _harness(genes, guides, columns)
    names = genes["gene"].to_numpy().astype(str)
    if jacks:
        ref_genes = _jacks(ref_genes, names, ref_guides, guides["gene"].to_numpy().astype(str),
                           guides["n_cells"].to_numpy(float))
    native = oc._draw(data, None)
    assert native.shape == ref_genes.shape
    assert np.allclose(_signs(native, ref_genes), ref_genes, rtol=1e-4, atol=1e-5 * np.abs(ref_genes).max())
    for seed in (8000, 8003):
        drawn = oc._draw(data, seed)
        expected = _reference_draw(_signs(data["rows"], _harness(genes, guides, columns)[0]), names,
                                   _signs(data["guide_rows"], _harness(genes, guides, columns)[1]),
                                   guides["gene"].to_numpy().astype(str), guides["n_cells"].to_numpy(float),
                                   seed, jacks)
        assert np.allclose(_signs(drawn, expected), expected, rtol=1e-4, atol=1e-5 * np.abs(expected).max())


@pytest.mark.parametrize("jacks", [False, True], ids=["s02", "s02_jacks"])
def test_the_native_partition_equals_the_harness_partition(jacks):
    pytest.importorskip("phate")
    pytest.importorskip("leidenalg")
    genes, guides, block, columns = _profile()
    extra = {"ops_guide_efficacy": "jacks_blend"} if jacks else {}
    settings = {"ops_consensus_bootstraps": 4, "ops_consensus_k": N_COMPLEX, **extra}
    data, _w, _g = _native(genes, guides, columns, **settings)
    options = oc._consensus_options(settings, int(data["mask"].sum()))
    native = oc._run_consensus(data, options, options.seed, options.draw_seed, oc._draw(data, None))["labels"]
    names = genes["gene"].to_numpy().astype(str)
    guide_genes, cells = guides["gene"].to_numpy().astype(str), guides["n_cells"].to_numpy(float)
    ref_genes, ref_guides, _weights = _harness(genes, guides, columns)
    base = _jacks(ref_genes, names, ref_guides, guide_genes, cells) if jacks else ref_genes
    reference = oc.guide_bootstrap_consensus(
        lambda b: _reference_draw(ref_genes, names, ref_guides, guide_genes, cells, options.draw_seed + b, jacks),
        options.n_boot, options.k, data["mask"], seed=options.seed, knn=options.knn, method=options.method,
        min_cooc=options.min_cooc, rows=base, match=options.match, force_genes=options.force_genes,
        min_stability=options.min_stability)["labels"]
    mask = data["mask"]
    assert adjusted_rand_score(reference[mask], native[mask]) == pytest.approx(1.0)
    assert adjusted_rand_score(block[mask], native[mask]) > 0.5


@pytest.mark.parametrize("jacks", [False, True], ids=["s02", "s02_jacks"])
def test_the_weighting_changes_the_clustered_matrix(jacks):
    genes, guides, block, columns = _profile()
    extra = {"ops_guide_efficacy": "jacks_blend"} if jacks else {}
    data, w_genes, _g = _native(genes, guides, columns, **extra)
    clustered = oc._draw(data, None)
    weights = _harness(genes, guides, columns)[2]
    assert (weights < 0.5).any() and (weights > 0.9).any()
    if not jacks:
        assert np.allclose(clustered, w_genes[[c for c in w_genes.columns if c.startswith("w_")]].to_numpy(),
                           rtol=1e-5, atol=1e-6)
    plain, _ = ops_reference.hybrid_profile_rows(genes, None, columns)
    plain = plain[[c for c in plain.columns if c.startswith("E_")]].to_numpy()
    restandardised = ops_reference.embed_gene_profiles(
        w_genes[[c for c in w_genes.columns if c.startswith("w_")]].to_numpy())
    assert _within_minus_between(clustered, block) > _within_minus_between(plain, block) + 0.1
    assert _within_minus_between(clustered, block) > _within_minus_between(restandardised, block) + 0.1


def test_the_no_option_path_is_unchanged():
    genes, guides, _block, columns = _profile()
    data = oc._guide_inputs({"ops_profile_min_cells": 10}, genes, guides)
    hybrid, guide_rows = ops_reference.hybrid_profile_rows(genes.reset_index(drop=True), guides, columns)
    embedded = ops_reference._GeneEmbedding(genes[columns].to_numpy(float))
    expected = embedded.rows.astype(np.float32).astype(float)
    assert data["rows"].tobytes() == expected.tobytes()
    assert data["guide_rows"].tobytes() == embedded.transform(
        guides[columns].to_numpy(float)).astype(np.float32).astype(float).tobytes()
    assert "efficacy" not in data and data["transform"] is None
    assert np.array_equal(hybrid[[c for c in hybrid.columns if c.startswith("E_")]].to_numpy(), embedded.rows)
    refit = oc._guide_inputs({"ops_profile_min_cells": 10, "ops_consensus_space": "refit"}, genes, guides)
    assert refit["transform"] is ops_reference.embed_gene_profiles
    assert oc._draw(refit, None).tobytes() == ops_reference.embed_gene_profiles(
        genes[columns].to_numpy(float)).tobytes()
    assert ops_reference.gene_space_rows(genes[columns].to_numpy(float), columns).tobytes() == \
        ops_reference.embed_gene_profiles(genes[columns].to_numpy(float)).tobytes()


def test_jacks_without_weighting_is_refused():
    genes, guides, _block, columns = _profile()
    with pytest.raises(ValueError, match="weighted space"):
        oc._guide_inputs({"ops_profile_min_cells": 10, "ops_guide_efficacy": "jacks_blend"}, genes, guides)
