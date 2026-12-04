"""Items 1144 / 1144b: the native S02 weighting (and S02 + JACKS) clusters what the research harness clusters.

The reference below follows the paper's harness specification D1-D6 and is
written in this file, independent of the spaCR functions it checks:

D1  standardise the gene rows (controls included), PCA 0.99 (random_state 0),
    then S02 in that space: Ledoit-Wolf covariance of the centred control
    guide rows over kbar, ``eigh(cov(Z[targeting]), Sn)``, ``w = clip((l -
    1) / l, 0)``, gene and guide rows times ``V[:, w > 0] * w``; nothing is
    standardised afterwards.
D2  the blend is ``Z*/|Z*| + M/|M|``, one to one, not renormalised.
D3/D6  the outer replicate rows (single_partition and match_count) are the
    blend of draw ``7000 + r``.
D4  M is a rank-one power iteration on the drawn guide indices of the shift
    (weights n_cells, e from 1, at most 20 rounds, ``e = clip(X m / m.m, 0,
    1)`` scaled to a maximum of 1, atol 1e-6, ``M = (w e) X / sum w e^2``);
    control rows and genes without guides keep ``M = Z*``.
D5  every inner consensus draw fits M again on that draw's indices.
Seeds: outer 7000 + r, inner 8000 + 20 r + b, cluster 100 (100 + r) + b.

Before item 1144 the consensus inputs standardised every ``w_*`` column
again, which set every Wiener weight back to 1. The profile has planted
complexes in a few signal features and much larger guide noise in the
others, so the weighting decides the partition.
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
from spacr import ops_tvn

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
    """D1: standardise, PCA 0.99, S02 in that space; gene rows, guide rows and the weights."""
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
    basis = vectors[:, weights > 0] * weights[weights > 0]
    return gene_rows @ basis, guide_rows @ basis, weights


class _Reference:
    """The harness guide bootstrap and JACKS blend (D2-D5) on the D1 rows."""

    def __init__(self, genes, guides, columns):
        """Embed and weight the tables (D1) and keep each targeting gene's guide indices."""
        self.rows, self.guide_rows, self.weights = _harness(genes, guides, columns)
        self.names = genes["gene"].to_numpy().astype(str)
        self.guide_genes = guides["gene"].to_numpy().astype(str)
        self.cells = guides["n_cells"].to_numpy(float)
        self.own = [np.array([], int) if n.startswith("nontargeting") else np.flatnonzero(self.guide_genes == n)
                    for n in self.names]

    def draw(self, seed, jacks):
        """``Z*`` (and the blend with ``jacks``) of one draw; every guide once when ``seed`` is None."""
        rng = None if seed is None else np.random.default_rng(seed)
        z, drawn_all = np.array(self.rows, float), []
        for i, own in enumerate(self.own):
            drawn = own if rng is None or not len(own) else rng.choice(own, len(own), replace=True)
            drawn_all.append(drawn)
            if len(own):
                z[i] += (self.cells[drawn] @ self.guide_rows[drawn] / self.cells[drawn].sum()
                         - self.cells[own] @ self.guide_rows[own] / self.cells[own].sum())
        return self.blend(z, drawn_all) if jacks else z

    def blend(self, z, drawn_all, iters=20, emax=1.0):
        """D2 / D4: ``Z*/|Z*| + M/|M|`` with M fitted on the drawn indices, ``M = Z*`` without guides."""
        m_rows = np.array(z, float)
        for i, index in enumerate(drawn_all):
            if not len(index):
                continue
            x, w, e = self.guide_rows[index], self.cells[index], np.ones(len(index))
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


def _native(genes, guides, columns, **extra):
    """The native consensus inputs after the G9 profile weighting (and the given settings)."""
    w_genes, w_guides, _record = ops_tvn._profile_weight(genes, guides, columns, "nontargeting")
    settings = {"ops_profile_min_cells": 10, **extra}
    return oc._guide_inputs(settings, w_genes, w_guides), w_genes, w_guides


def _close(native, expected):
    """True when ``native`` equals ``expected`` within single-precision rounding."""
    return native.shape == expected.shape and np.allclose(native, expected, rtol=1e-4,
                                                          atol=1e-5 * np.abs(expected).max())


def _within_minus_between(rows, block):
    """Mean within-complex cosine minus mean between-complex cosine of the targeting rows."""
    keep = block >= 0
    unit = rows[keep] / np.linalg.norm(rows[keep], axis=1, keepdims=True)
    sim, b = unit @ unit.T, block[keep]
    same = (b[:, None] == b[None, :]) & ~np.eye(len(b), dtype=bool)
    other = b[:, None] != b[None, :]
    return sim[same].mean() - sim[other].mean()


def _aligned(data, reference):
    """``reference`` with every column's sign set to agree with the native rows (eigenvector signs)."""
    flip = np.sign((np.asarray(data["rows"]) * reference.rows).sum(0))
    flip = np.where(flip == 0, 1, flip)
    reference.rows, reference.guide_rows = reference.rows * flip, reference.guide_rows * flip
    return reference


@pytest.mark.parametrize("jacks", [False, True], ids=["s02", "s02_jacks"])
def test_the_native_clustered_matrix_equals_the_harness_matrix(jacks):
    genes, guides, _block, columns = _profile()
    data, _w, _g = _native(genes, guides, columns, **({"ops_guide_efficacy": "jacks_blend"} if jacks else {}))
    reference = _aligned(data, _Reference(genes, guides, columns))
    assert _close(np.asarray(data["rows"]), reference.rows)
    for seed in (None, 7000, 7001, 8000, 8000 + 20 + 3):
        assert _close(oc._draw(data, seed), reference.draw(seed, jacks)), seed


@pytest.mark.parametrize("jacks", [False, True], ids=["s02", "s02_jacks"])
def test_the_native_bench_replicates_equal_the_harness_replicates(jacks):
    pytest.importorskip("phate")
    pytest.importorskip("leidenalg")
    genes, guides, block, columns = _profile()
    settings = {"ops_consensus_bootstraps": 4, "ops_consensus_k": N_COMPLEX,
                **({"ops_guide_efficacy": "jacks_blend"} if jacks else {})}
    data, _w, _g = _native(genes, guides, columns, **settings)
    consensus = oc._consensus_options(settings, int(data["mask"].sum()))
    bench = oc._bench_options(settings)
    assert (bench.replicate_seed, bench.cluster_seed, consensus.draw_seed, consensus.knn, consensus.method) == \
        (7000, 100, 8000, 10, "average")
    assert (oc.CONSENSUS_REPLICATE_STRIDE, oc.CONSENSUS_SEED_STRIDE) == (20, 100)
    reference = _aligned(data, _Reference(genes, guides, columns))
    mask, k = data["mask"], consensus.k
    for r in range(2):
        outer = oc._draw(data, 7000 + r)
        ref_outer = reference.draw(7000 + r, jacks)
        assert _close(outer, ref_outer)
        native = oc._run_consensus(data, consensus, 100 + r, 8000 + 20 * r, outer)
        expected = oc.guide_bootstrap_consensus(
            lambda b: reference.draw(8000 + 20 * r + b, jacks), 4, k, mask, seed=100 + r, knn=10,
            method="average", rows=ref_outer)
        assert [run["seed"] for run in native["runs"]] == [100 * (100 + r) + b for b in range(4)]
        assert adjusted_rand_score(expected["labels"][mask], native["labels"][mask]) == pytest.approx(1.0)
        assert adjusted_rand_score(block[mask], native["labels"][mask]) > 0.5
        single, _info = oc.single_partition(outer, k, mask, seed=100 + r, knn=10)
        ref_single, _info = oc.single_partition(ref_outer, k, mask, seed=100 + r, knn=10)
        assert adjusted_rand_score(ref_single[mask], single[mask]) == pytest.approx(1.0)


@pytest.mark.parametrize("jacks", [False, True], ids=["s02", "s02_jacks"])
def test_the_weighting_changes_the_clustered_matrix(jacks):
    genes, guides, block, columns = _profile()
    data, w_genes, _g = _native(genes, guides, columns, **({"ops_guide_efficacy": "jacks_blend"} if jacks else {}))
    clustered = oc._draw(data, None)
    weights = _harness(genes, guides, columns)[2]
    assert (weights == 0).any() and (weights < 0.5).any() and (weights > 0.9).any()
    weighted = w_genes[[c for c in w_genes.columns if c.startswith("w_")]].to_numpy()
    assert weighted.shape[1] == int((weights > 0).sum())
    if not jacks:
        assert np.allclose(clustered, weighted, rtol=1e-5, atol=1e-6)
    plain, _ = ops_reference.hybrid_profile_rows(genes, None, columns)
    plain = plain[[c for c in plain.columns if c.startswith("E_")]].to_numpy()
    restandardised = ops_reference.embed_gene_profiles(weighted)
    assert _within_minus_between(clustered, block) > _within_minus_between(plain, block) + 0.1
    assert _within_minus_between(clustered, block) > _within_minus_between(restandardised, block) + 0.1


def test_control_rows_and_genes_without_guides_keep_their_own_profile_in_the_blend():
    genes, guides, _block, columns = _profile()
    data, _w, _g = _native(genes, guides, columns, ops_guide_efficacy="jacks_blend")
    rows = np.asarray(data["rows"], float)
    control = np.char.startswith(data["names"].astype(str), "nontargeting")
    unit = rows[control] / np.linalg.norm(rows[control], axis=1, keepdims=True)
    for seed in (None, 7000):
        assert np.allclose(oc._draw(data, seed)[control], 2 * unit)


def test_the_no_option_path_is_unchanged():
    genes, guides, _block, columns = _profile()
    data = oc._guide_inputs({"ops_profile_min_cells": 10}, genes, guides)
    hybrid, _guide_rows = ops_reference.hybrid_profile_rows(genes.reset_index(drop=True), guides, columns)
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
