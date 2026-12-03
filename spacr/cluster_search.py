"""Automatic search for the best gene clustering and 2-D map, scored on known biology (item 1123, alpha).

This file is STANDALONE on purpose: it imports nothing from spaCR, only numpy,
pandas, scipy and scikit-learn at the top, and every other package lazily inside the function that needs it
(igraph, leidenalg, networkx, infomap, phate, umap, pacmap, trimap, pymde/torch, graph_tool, matplotlib,
threadpoolctl, joblib). That lets ParaScape vendor the file byte for byte (a sync test keeps the two copies equal).
Torch is never imported at the top (item 1119 rule).

What it does. Given gene profiles (several inputs: whitened, rescaled and whitened, first 50 components, ...) and a
:class:`KnownBiology` (known pairs, known complexes/pathways/compartments, held-out groups), it runs a grid of
clusterings (Louvain, Leiden, Leiden CPM, Infomap, HDBSCAN, Leiden on the PHATE diffusion graph, nested SBM) on cosine
kNN graphs, scores every set by how well known pairs and sets fall in one cluster, picks the best set that passes a
guard against giant clusters, then runs a grid of 2-D maps (PHATE, UMAP, densMAP, PaCMAP, TriMap, MDE) and picks the
one that puts known partners closest. Held-out columns are reported, never used to choose.

Scoring contract (item 1123c): identical to ParaScape's ``parascape/cluster_search.py`` so the numbers of the two
searches can be compared; every function that reproduces a ParaScape definition names it in its docstring. Primary
score of a clustering (chosen on development genes, reported on held-out genes): known pairs and known sets in one
cluster above random gene pairs, recovery F1, combined = their mean each divided by ParaScape's BASELINE (whitened
Leiden k 10 resolution 4); the guard (largest cluster <= 10 %, development F1 >= 97 % of the baseline's) is applied
before choosing; every leader is a 5-seed consensus with 2 extra seed bases. Maps: known-pair AUROC of -distance
against random pairs, the secondary measures, and :func:`choose_map` (near-ties within 0.02 held-out AUROC go to
the highest trustworthiness at k 30). ParaScape's method names ``nsbm`` and ``leiden_phate`` are accepted for
``sbm`` and ``brieflow_phate``; the grid's ``parascape_set`` column gives each set's ParaScape name.

Public API: ``METHODS``, ``MAPS``, ``available``, ``knn_graph``, ``phate_operator``, ``partition``, ``consensus``,
``consensus_partition``, ``embed_map``, ``unavailable``, ``KnownBiology``, ``score_partition``, ``score_map``,
``map_rank_scores``, ``choose_map``, ``combine``, ``guard``, ``select``, ``sample_plan``, ``run_search``,
``figure_hyperparameter_search``.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import pickle
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import hypergeom

METHODS = ("louvain", "leiden", "leiden_cpm", "infomap", "hdbscan", "brieflow_phate", "sbm")
MAPS = ("phate", "umap", "densmap", "pacmap", "trimap", "mde")
DEFAULT_METHOD = "leiden_cpm"
DEFAULT_PARAM = {"leiden_cpm": 0.005, "leiden": 4.0, "louvain": 1.0}
DEFAULT_KNN = {"leiden_cpm": 15}
DEFAULT_KNN_OTHER = 10
#: The scoring contract is ParaScape's (parascape/cluster_search.py, item 1123c): the constants below are its
#: CONSENSUS, MAX_LARGEST, F1_KEEP, MAP_AUC_TIE, LEADERS, SEEDS_EXTRA, RES_MOD/RES_CPM/RES_LOUV/MARKOV/RES_PH,
#: PH_GRAPH_KNN, HDB_MCS/HDB_MS and BASELINE/BRIEFLOW, so the numbers of the two searches are comparable.
MAX_LARGEST = 0.10
F1_KEEP = 0.97
CONSENSUS = 5
LEADERS = 6
EXTRA_SEEDS = 2
TIE = 0.005
#: ParaScape MAP_AUC_TIE: maps whose held-out known-pair AUROC is within this of the leader's are near-ties
MAP_AUC_TIE = 0.02

#: the grid (item 1123 DESIGN section 7; resolutions are ParaScape's RES_MOD, RES_CPM, RES_LOUV, MARKOV, RES_PH)
RES_GRID = {"leiden": (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0),
            "leiden_cpm": (0.005, 0.01, 0.02, 0.05, 0.1, 0.2),
            "louvain": (1.0, 2.0, 4.0, 8.0), "infomap": (0.5, 1.0, 2.0), "sbm": (0, 1, 2),
            "brieflow_phate": (1.0, 2.0, 5.0, 12.0, 20.0)}
SBM_KNN = (10, 15, 30)
HDB_MCS = (5, 10, 20, 40, 80)
HDB_MS = (0, 3)
PHATE_GRAPH_KNN = 10
PHATE_GRAPH_KNNS = (5, 10, 30)
GRAPH_METHODS = ("louvain", "leiden", "leiden_cpm", "infomap", "sbm")
#: ParaScape's names of two methods (its grid keys); both spellings are accepted everywhere
METHOD_ALIASES = {"nsbm": "sbm", "leiden_phate": "brieflow_phate"}
PARASCAPE_METHOD = {"sbm": "nsbm", "brieflow_phate": "leiden_phate"}
#: ParaScape's names of the inputs (a_whitened424 is its whitened PCA 99 %, b_pca99 the same unwhitened, ...)
PARASCAPE_INPUT = {"whitened": "a_whitened424", "pca99": "b_pca99", "top50": "d_top50w", "pca99_top50": "d_top50"}
#: ParaScape BASELINE (a_whitened424__leiden__k10__r4__s0): every combined score is divided by this set's, and the
#: guard's F1 floor is relative to it
BASELINE = {"input": "whitened", "method": "leiden", "knn": 10, "param": 4.0}
#: ParaScape BRIEFLOW (a_whitened424__leiden_phate__k10__r12__s0): Leiden 12 on the cosine PHATE operator
BRIEFLOW = {"input": "whitened", "method": "brieflow_phate", "knn": 10, "param": 12.0}
#: the E24 winner, the clustering default (always run and reported)
E24_DEFAULT = {"input": "whitened", "method": "leiden_cpm", "knn": 15, "param": 0.005}
#: ParaScape SECONDARY: the map measures whose percentile ranks make the secondary map score
SECONDARY = ("trustworthiness_10", "trustworthiness_30", "continuity_10", "continuity_30", "knn10_preserved",
             "intercluster_dist_spearman", "island_silhouette")


def canonical_method(name) -> str:
    """The method name used here for ``name`` (ParaScape's ``nsbm`` -> ``sbm``, ``leiden_phate`` -> ``brieflow_phate``).

    :param name: a method name, in either spelling and any case.
    :returns: the lower-case name this module uses.
    """
    name = str(name).lower()
    return METHOD_ALIASES.get(name, name)

_IMPORTS = {"louvain": ("networkx",), "leiden": ("igraph", "leidenalg"), "leiden_cpm": ("igraph", "leidenalg"),
            "infomap": ("infomap",), "hdbscan": (), "brieflow_phate": ("phate", "igraph", "leidenalg"),
            "sbm": ("graph_tool",), "phate": ("phate",), "umap": ("umap",), "densmap": ("umap",),
            "pacmap": ("pacmap",), "trimap": ("trimap",), "mde": ("pymde", "torch")}
_DIST = {"umap": "umap-learn", "graph_tool": "graph-tool"}


def _have(module: str) -> bool:
    """Whether ``module`` can be imported, without importing it."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ValueError, ImportError):
        return False


def available() -> dict:
    """{name: bool} for every method and map: does everything it needs import (found, not imported)."""
    return {name: all(_have(m) for m in mods) for name, mods in _IMPORTS.items()}


def _missing(name: str) -> str:
    """The packages ``name`` needs that are not installed, as one line; ``""`` when none are missing."""
    gone = [m for m in _IMPORTS.get(name, ()) if not _have(m)]
    return f"{', '.join(_DIST.get(m, m) for m in gone)} not installed" if gone else ""


def unavailable(names=None) -> dict:
    """{method or map: note} for each one that cannot run here, e.g. ``{"mde": "pymde, torch not installed"}``;
    a name that is neither a method nor a map gets ``"unknown method or map"``. The search skips these and writes
    the note in the grid table (``skipped_reason``); it never raises for them.

    :param names: the methods and maps to check (default: all of ``METHODS`` and ``MAPS``).
    """
    names = list(_IMPORTS) if names is None else [str(n).lower() for n in names]
    out = {}
    for name in names:
        real = METHOD_ALIASES.get(name, name)
        note = _missing(real) if real in _IMPORTS else "unknown method or map"
        if note:
            out[name] = note
    return out


def _limit(threads: int = 1):
    """Cap the BLAS and OpenMP pools of this process at ``threads``, when threadpoolctl is installed."""
    try:
        import threadpoolctl
        threadpoolctl.threadpool_limits(threads)
    except Exception:
        pass


def knn_graph(X, k: int):
    """Cosine kNN graph, binary and symmetric (csr, never a dense n x n).

    :param X: one row per gene.
    :param k: neighbours per gene (capped at n - 1).
    """
    from sklearn.neighbors import NearestNeighbors
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    k = int(max(1, min(k, n - 1)))
    _, ind = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(X).kneighbors(X)
    r = np.repeat(np.arange(n), k)
    A = sparse.csr_matrix((np.ones(len(r)), (r, ind[:, 1:].ravel())), shape=(n, n))
    return ((A + A.T) > 0).astype(float).tocsr()


def phate_operator(X, knn: int = 10, decay: int = 40, metric: str = "cosine", seed: int = 0):
    """PHATE diffusion operator symmetrised, (P + P.T) / 2 (the Brieflow phate_leiden recipe).

    :param X: one row per gene.
    """
    import phate
    p = phate.PHATE(n_components=2, knn=int(knn), knn_dist=metric, decay=decay, random_state=int(seed) + 42,
                    n_jobs=1, verbose=0)
    p.fit(np.asarray(X, dtype=np.float64))
    W = p.graph.diff_op
    W = W if sparse.issparse(W) else sparse.csr_matrix(np.asarray(W))
    if W.shape[0] != len(X):
        raise RuntimeError(f"PHATE diffusion operator is {W.shape}, not genes x genes")
    return ((W + W.T) / 2).tocsr()


def _igraph(A):
    """The weighted undirected igraph graph of the symmetric sparse matrix ``A``."""
    import igraph as ig
    U = sparse.triu(A, k=1).tocoo()
    g = ig.Graph(n=A.shape[0], edges=list(zip(U.row.tolist(), U.col.tolist())))
    g.es["weight"] = U.data.tolist()
    return g


def _louvain(A, resolution, seed):
    """Louvain communities of ``A`` (networkx) at ``resolution``, as one label per node."""
    import networkx as nx
    g = nx.from_scipy_sparse_array(A)
    out = np.empty(A.shape[0], int)
    for c, m in enumerate(nx.community.louvain_communities(g, weight="weight", resolution=resolution, seed=int(seed))):
        out[list(m)] = c
    return out


def _leiden(A, resolution, seed):
    """Leiden partition of ``A`` with the modularity (RB configuration) quality at ``resolution``."""
    import leidenalg as la
    return np.asarray(la.find_partition(_igraph(A), la.RBConfigurationVertexPartition, weights="weight",
                                        resolution_parameter=resolution, seed=int(seed)).membership, int)


def _leiden_cpm(A, resolution, seed):
    """Leiden partition of ``A`` with the constant Potts model quality at ``resolution``."""
    import leidenalg as la
    return np.asarray(la.find_partition(_igraph(A), la.CPMVertexPartition, weights="weight",
                                        resolution_parameter=resolution, seed=int(seed)).membership, int)


def _infomap(A, markov, seed):
    """Two-level Infomap modules of ``A`` at Markov time ``markov``, one label per node."""
    from infomap import Infomap
    im = Infomap(silent=True, two_level=True, num_trials=1, seed=int(seed) + 1, markov_time=float(markov))
    U = sparse.triu(A, k=1).tocoo()
    for a, b, w in zip(U.row.tolist(), U.col.tolist(), U.data.tolist()):
        im.add_link(a, b, w)
    for i in range(A.shape[0]):
        im.add_node(i)
    im.run()
    out = np.full(A.shape[0], -1)
    for node, mod in im.get_modules().items():
        out[node] = mod
    return out


def _sbm(A, level, seed):
    """Nested stochastic block model of ``A`` (graph-tool), read at hierarchy ``level``."""
    import graph_tool.all as gt
    gt.openmp_set_num_threads(1)
    U = sparse.triu(A, k=1).tocoo()
    gt.seed_rng(int(seed) + 1)
    np.random.seed(int(seed) + 1)
    g = gt.Graph(directed=False)
    g.add_vertex(A.shape[0])
    g.add_edge_list(np.c_[U.row, U.col])
    st = gt.minimize_nested_blockmodel_dl(g)
    return np.asarray(st.project_level(int(level)).get_blocks().a, int)


def _hdbscan(X, param):
    """HDBSCAN of the row-normalised ``X``; ``param`` is min_cluster_size or (min_cluster_size, min_samples). Noise is -1."""
    from sklearn.cluster import HDBSCAN
    mcs, ms = (param if isinstance(param, (tuple, list)) else (param, 0))
    X = np.asarray(X, dtype=np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    kw = {"min_cluster_size": int(mcs), "min_samples": None if not ms else int(ms)}
    try:
        return HDBSCAN(copy=True, **kw).fit_predict(X)
    except TypeError:
        return HDBSCAN(**kw).fit_predict(X)


def _renumber(lab):
    """Renumber clusters by size, largest first; -1 (unassigned) stays -1."""
    lab = np.asarray(lab)
    out = np.full(len(lab), -1, np.int32)
    on = lab >= 0
    if on.any():
        order = np.argsort(-np.bincount(lab[on]), kind="stable")
        new = np.empty(len(order), np.int64)
        new[order] = np.arange(len(order))
        out[on] = new[lab[on]]
    return out


def partition(A, method: str, param, seed: int = 0, X=None):
    """One clustering run -> int labels (-1 = unassigned), clusters numbered by size. ``A`` is the kNN graph
    (binary, symmetric); for ``brieflow_phate`` it is the PHATE diffusion operator; ``hdbscan`` takes ``X`` (it is
    L2-normalised here) and ``param`` = min_cluster_size or (min_cluster_size, min_samples).

    :param A: the kNN graph (or the PHATE operator for brieflow_phate); None for hdbscan.
    :param method: one of METHODS.
    :param param: the resolution, Markov time, SBM level, or (min_cluster_size, min_samples) for hdbscan.
    """
    method = canonical_method(method)
    if method not in METHODS:
        raise ValueError(f"unknown clustering method {method!r}; choose from {list(METHODS)}")
    if method == "hdbscan":
        if X is None:
            raise ValueError("hdbscan needs X")
        return _renumber(_hdbscan(X, param))
    fn = {"louvain": _louvain, "leiden": _leiden, "leiden_cpm": _leiden_cpm, "brieflow_phate": _leiden,
          "infomap": _infomap, "sbm": _sbm}[method]
    return _renumber(fn(A, param, seed))


def consensus(runs):
    """cluster_all rule (ParaScape ``cluster_all.consensus_of_runs``: ``consensus_cut`` then ``size_order``):
    co-association over the runs, average linkage on 1 - co-association cut at the median
    number of groups, clusters renumbered by size (cluster 0 largest). Returns (labels, confidence per gene,
    cohesion per cluster).

    :param runs: a list of label vectors, one per seed.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    runs = [np.asarray(r) for r in runs]
    n = len(runs[0])
    C = None
    if len(runs) == 1:
        part = runs[0]
    else:
        C = np.zeros((n, n), np.float32)
        for lab in runs:
            C += lab[:, None] == lab[None, :]
        C /= len(runs)
        kk = max(int(np.median([len(np.unique(lab)) for lab in runs])), 2)
        D = 1.0 - C
        np.fill_diagonal(D, 0.0)
        part = fcluster(linkage(squareform(D, checks=False), method="average"), t=kk, criterion="maxclust") - 1
        del D
    confidence = np.full(n, np.nan)
    cohesion = {}
    for c in np.unique(part[part >= 0]):
        m = np.flatnonzero(part == c)
        if len(m) < 2:
            cohesion[int(c)] = np.nan
            continue
        per = (C[np.ix_(m, m)].sum(axis=1) - 1.0) / (len(m) - 1) if C is not None else np.ones(len(m))
        confidence[m] = per
        cohesion[int(c)] = float(per.mean())
    on = part >= 0
    labels = np.full(n, -1, np.int32)
    order = np.argsort(-np.bincount(part[on]), kind="stable")
    new = np.empty(len(order), np.int64)
    new[order] = np.arange(len(order))
    labels[on] = new[part[on]]
    return labels, confidence, {int(new[c]): v for c, v in cohesion.items()}


def _default_knn(method: str) -> int:
    """The neighbour count ``method`` uses when none is given."""
    return DEFAULT_KNN.get(method, DEFAULT_KNN_OTHER)


def consensus_partition(X, method=None, knn=None, param=None, consensus_runs: int = CONSENSUS, seed: int = 0, **kw):
    """Cosine kNN graph built once, ``consensus_runs`` seeds (``seed + 97 b``), then :func:`consensus` (ParaScape
    ``task_graph``: ``consensus_of_runs([fn(A, r, seed + 97 * b) for b in range(CONSENSUS)])``).
    ``consensus=`` is accepted as a keyword for the cluster_all signature. Returns (labels, confidence, cohesion).

    :param X: one row per gene.
    """
    consensus_runs = int(kw.pop("consensus", consensus_runs))
    if kw:
        raise TypeError(f"unexpected arguments {sorted(kw)}")
    method = canonical_method(method or DEFAULT_METHOD)
    if method not in METHODS:
        raise ValueError(f"unknown clustering method {method!r}; choose from {list(METHODS)}")
    param = DEFAULT_PARAM.get(method) if param is None else param
    knn = _default_knn(method) if knn is None else knn
    if method == "hdbscan":
        return consensus([partition(None, method, param, seed, X=X)])
    A = phate_operator(X, knn, seed=seed) if method == "brieflow_phate" else knn_graph(X, knn)
    runs = [partition(A, method, param, seed + 97 * b) for b in range(max(int(consensus_runs), 1))]
    return consensus(runs)


def embed_map(X, method: str, params: dict | None = None, seed: int = 0):
    """A 2-D map (n, 2) float32. Missing optional packages raise ImportError.

    :param X: one row per gene.
    :param method: one of MAPS.
    """
    params = dict(params or {})
    X = np.asarray(X, dtype=np.float64)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    method = method.lower()
    if method == "phate":
        import phate
        Y = phate.PHATE(n_components=2, knn=params.get("knn", 10), decay=params.get("decay", 40),
                        t=params.get("t", "auto"), gamma=params.get("gamma", 1), knn_dist="cosine",
                        random_state=int(seed), n_jobs=1, verbose=0).fit_transform(X)
    elif method in ("umap", "densmap"):
        import umap
        Y = umap.UMAP(n_neighbors=params.get("n_neighbors", 15), min_dist=params.get("min_dist", 0.1),
                      metric="cosine", densmap=method == "densmap", random_state=int(seed),
                      n_jobs=1).fit_transform(X)
    elif method == "pacmap":
        import pacmap
        Y = pacmap.PaCMAP(n_components=2, n_neighbors=params.get("n_neighbors", 10),
                          random_state=int(seed)).fit_transform(Xn)
    elif method == "trimap":
        import trimap
        Y = trimap.TRIMAP(n_inliers=params.get("n_inliers", 10), distance="angular",
                          verbose=False).fit_transform(Xn)
    elif method == "mde":
        import pymde
        import torch
        torch.set_num_threads(1)
        pymde.seed(int(seed))
        Y = pymde.preserve_neighbors(torch.tensor(Xn, dtype=torch.float32), embedding_dim=2,
                                     n_neighbors=params.get("n_neighbors", 10), device="cpu",
                                     verbose=False).embed().numpy()
    else:
        raise ValueError(f"unknown map {method!r}; choose from {list(MAPS)}")
    return np.asarray(Y, np.float32)


def _bh(p):
    """Benjamini-Hochberg adjusted q-values of the p-values ``p``, in their input order."""
    p = np.asarray(p, float)
    m = len(p)
    if not m:
        return p
    order = np.argsort(p)
    q = p[order] * m / (np.arange(m) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def _as_groups(items):
    """``(members, flag)`` items with sorted unique int64 members and the flag as bool or None."""
    out = []
    for members, flag in items:
        out.append((np.unique(np.asarray(members, dtype=np.int64)), None if flag is None else bool(flag)))
    return out


class KnownBiology:
    """Known pairs and known groups, over the scored genes (indices 0..n-1).

    Attributes::

        pairs      {name: (P int[m, 2], dev bool[m])}          known partners; dev = development pair
        groups     {name: [(members int[], dev)]}              complexes / pathways / compartments of one source;
                                                               dev True = SELECT half, False = REPORT (held-out) half,
                                                               None = split by ``gene_dev`` (single-label benchmarks)
        f1_labels  {name: [(members, dev)]}                    what the F1 is computed on (default: ``groups``)
        train, evaluate  bool[n]                               gene split of the F1 (train: enrichment is learned;
                                                               evaluate: F1 is read)
        folds      [(train, evaluate)]                         inner folds of the development F1 for dev=None groups

    :param pairs: {name: (P int[m, 2], dev bool[m])} known partners.
    :param groups: {name: [(members, dev)]} known groups per source.
    """

    def __init__(self, pairs, groups, f1_labels=None, train=None, evaluate=None, folds=None, *, gene_dev=None,
                 heldout_split=None, pair_sources=None, min_group=5, f1_min_train=3, f1_min_eval=3):
        """Index the known pairs and groups over the scored genes; see the class for each argument."""
        if train is None or evaluate is None:
            raise ValueError("train and evaluate (bool arrays over the scored genes) are required")
        self.train = np.asarray(train, bool)
        self.evaluate = np.asarray(evaluate, bool)
        self.n = len(self.train)
        self.pairs = {}
        for name, (P, dev) in pairs.items():
            P = np.asarray(P, dtype=np.int64).reshape(-1, 2)
            self.pairs[str(name)] = (P, np.asarray(dev, bool))
        self.groups = {str(k): _as_groups(v) for k, v in groups.items()}
        self.f1_labels = ({str(k): _as_groups(v) for k, v in f1_labels.items()} if f1_labels is not None
                          else self.groups)
        self.gene_dev = None if gene_dev is None else np.asarray(gene_dev, bool)
        self.folds = None if folds is None else [(np.asarray(a, bool), np.asarray(b, bool)) for a, b in folds]
        self.heldout_split = None if heldout_split is None else tuple(np.asarray(x, bool) for x in heldout_split)
        self.pair_sources = list(self.pairs) if pair_sources is None else [s for s in pair_sources if s in self.pairs]
        self.min_group = int(min_group)
        self.f1_min_train = int(f1_min_train)
        self.f1_min_eval = int(f1_min_eval)

    @classmethod
    def from_labels(cls, labels, pairs, dev, fin, folds, rows=None, pair_sources=None, min_dev=5, max_binary=1500):
        """ParaScape form: ``labels`` {name: (values over all genes, "binary" | "multi")}, ``pairs`` {name: int[m, 2]}
        of row positions, ``dev``/``fin`` masks over all genes, ``folds`` [(train, val)] over all genes, ``rows``
        = positions of the scored genes among all genes (default all).

    :param labels: {name: (values over all genes, 'binary' or 'multi')}.
    :param pairs: {name: int[m, 2] of row positions}.
    :param dev: bool mask over all genes: development genes.
    :param fin: bool mask over all genes: held-out genes.
    :param folds: [(train mask, validation mask)] over all genes.
    """
        dev = np.asarray(dev, bool)
        fin = np.asarray(fin, bool)
        rows = np.arange(len(dev)) if rows is None else np.asarray(rows)
        dev_r, fin_r = dev[rows], fin[rows]
        pr = {}
        for name, P in pairs.items():
            P = np.asarray(P, dtype=np.int64)
            pr[name] = (P, dev_r[P[:, 0]] & dev_r[P[:, 1]])
        sets, f1 = {}, {}
        for lab, (y, kind) in labels.items():
            yr = np.asarray(y, object)[rows]
            ok = pd.notna(yr)
            vc = pd.Series(yr[ok & dev_r]).value_counts()
            values = [vc.index[-1]] if kind == "binary" else list(vc.index[vc >= min_dev])
            S = []
            for v in values:
                m = np.flatnonzero(ok & (yr == v))
                if kind == "binary" and len(m) > max_binary:
                    continue
                S.append((m, None))
            if S:
                sets[lab] = S
            counts = pd.Series(yr[ok & dev_r]).value_counts()
            classes = [counts.index[-1]] if (kind == "binary" and len(counts)) else list(counts.index)
            f1[lab] = [(np.flatnonzero(ok & (yr == c)), None) for c in classes]
        fo = [(np.asarray(a, bool)[rows], np.asarray(b, bool)[rows]) for a, b in folds]
        return cls(pr, sets, f1, train=dev_r, evaluate=fin_r, folds=fo, gene_dev=dev_r,
                   heldout_split=(dev_r, fin_r), pair_sources=pair_sources, min_group=min_dev,
                   f1_min_train=1, f1_min_eval=1)

    def known_gene_mask(self):
        """Genes that take part in a development pair or a development group (kept first when sampling)."""
        m = np.zeros(self.n, bool)
        for P, dev in self.pairs.values():
            m[P[dev].ravel()] = True
        for items in self.groups.values():
            for members, flag in items:
                if flag is None or flag:
                    m[members] = True
        return m

    def coverage(self) -> dict:
        """How much known biology there is: development pairs and development groups, per source and in total."""
        pairs = {k: int(dev.sum()) for k, (P, dev) in self.pairs.items()}
        groups = {k: int(sum(1 for mem, f in v if (f is None or f) and len(mem) >= self.min_group))
                  for k, v in self.groups.items()}
        return {"dev_pairs": pairs, "dev_groups": groups, "dev_pairs_total": int(sum(pairs.values())),
                "dev_groups_total": int(sum(groups.values()))}

    def subset(self, idx):
        """The same knowledge restricted to the genes ``idx`` (renumbered 0..len(idx)-1).

    :param idx: indices of the genes kept.
    """
        idx = np.asarray(idx, np.int64)
        remap = np.full(self.n, -1, np.int64)
        remap[idx] = np.arange(len(idx))

        def grp(d):
            """The groups of ``d`` with members remapped to the sample and empty groups dropped."""
            out = {}
            for k, items in d.items():
                new = []
                for mem, flag in items:
                    mm = remap[mem]
                    mm = mm[mm >= 0]
                    if len(mm):
                        new.append((mm, flag))
                out[k] = new
            return out
        pairs = {}
        for k, (P, dev) in self.pairs.items():
            R = remap[P]
            keep = (R >= 0).all(axis=1)
            pairs[k] = (R[keep], dev[keep])
        sl = (lambda a: None if a is None else a[idx])
        return KnownBiology(
            pairs, grp(self.groups), grp(self.f1_labels), train=self.train[idx], evaluate=self.evaluate[idx],
            folds=None if self.folds is None else [(a[idx], b[idx]) for a, b in self.folds],
            gene_dev=sl(self.gene_dev),
            heldout_split=None if self.heldout_split is None else tuple(x[idx] for x in self.heldout_split),
            pair_sources=self.pair_sources, min_group=self.min_group, f1_min_train=self.f1_min_train,
            f1_min_eval=self.f1_min_eval)


def _null(p):
    """The chance that two random clustered genes share a cluster under partition ``p`` (noise excluded)."""
    c = np.bincount(p[p >= 0]).astype(float) if (p >= 0).any() else np.zeros(1)
    n = len(p)
    return float((c * (c - 1)).sum() / (n * (n - 1))) if n > 1 else 0.0


def _same_pairs(p, members):
    """How many pairs of ``members`` partition ``p`` puts in the same cluster (noise excluded)."""
    q = p[members]
    q = q[q >= 0]
    if not len(q):
        return 0.0
    c = np.bincount(q).astype(float)
    return float((c * (c - 1) / 2).sum())


def _f1_source(p, groups, train, evaluate, min_train, min_eval, parts=False):
    """Macro F1 of 'my cluster is enriched (train genes, hypergeometric, BH q < 0.05) for my group' over groups
    (ParaScape ``infer_benchmark.recovery_f1`` / ``score_partition``). With ``parts`` returns (F1, precision,
    recall), each the macro mean over groups, so a recall gain from giant clusters shows as lost precision."""
    nan3 = (np.nan, np.nan, np.nan)
    if not groups:
        return nan3 if parts else np.nan
    n = len(p)
    rows = np.concatenate([np.full(len(m), g) for g, (m, _f) in enumerate(groups)])
    cols = np.concatenate([m for m, _f in groups])
    M = sparse.csr_matrix((np.ones(len(rows)), (cols, rows)), shape=(n, len(groups)))
    labelled = np.asarray(M.sum(axis=1)).ravel() > 0
    tr = train & labelled & (p >= 0)
    N = int(tr.sum())
    if N == 0:
        return nan3 if parts else np.nan
    ks, inv = np.unique(p[tr], return_inverse=True)
    onehot = sparse.csr_matrix((np.ones(N), (inv, np.arange(N))), shape=(len(ks), N))
    X = (onehot @ M[tr]).toarray()
    nk = X_n = np.bincount(inv, minlength=len(ks)).astype(float)
    cnt = np.asarray(M[tr].sum(axis=0)).ravel()
    kk, gg = np.nonzero(X)
    pv = hypergeom.sf(X[kk, gg] - 1, N, cnt[gg], nk[kk]) if len(kk) else np.array([])
    q = _bh(pv)
    enriched = {}
    for k, g, qq in zip(kk, gg, q):
        if qq < 0.05:
            enriched.setdefault(int(g), []).append(int(ks[k]))
    va = evaluate & labelled
    per, prec, rec = [], [], []
    for g, (members, _f) in enumerate(groups):
        mask = np.zeros(n, bool)
        mask[members] = True
        if cnt[g] < max(min_train, 1) or int((evaluate & mask).sum()) < max(min_eval, 1):
            continue
        truth = va & mask
        pred = va & np.isin(p, enriched.get(g, []))
        tp = int((truth & pred).sum())
        pr = tp / pred.sum() if pred.sum() else 0.0
        rc = tp / truth.sum() if truth.sum() else np.nan
        per.append(2 * pr * rc / (pr + rc) if (pr + rc) and np.isfinite(rc) else 0.0)
        prec.append(pr)
        rec.append(rc)
    if parts:
        return tuple(float(np.nanmean(v)) if v and np.isfinite(v).any() else np.nan for v in (per, prec, rec))
    return float(np.mean(per)) if per else np.nan


def score_partition(p, kb: KnownBiology) -> dict:
    """Scores of one partition ``p`` (labels over the scored genes, -1 = unassigned).

    Matches ParaScape ``cluster_search.Scorer.primary``: ``null_same_cluster`` (share of random gene pairs in one
    cluster), ``pairs_*`` (share of known pairs in one cluster minus that null, mean over the pair sources),
    ``sets_*`` (the same excess for pairs inside known groups), ``f1_*`` (recovery F1; development = mean over the
    inner folds) and the size columns. Added here, never used to choose: ``precision_*``/``recall_*`` of the F1 and
    ``tiny_clusters`` (clusters under 5 genes), reported next to every recall-type score.

    :param p: labels of the scored genes, -1 = unassigned.
    :param kb: the known biology.
    """
    p = np.asarray(p)
    n = len(p)
    out = {}
    nul = _null(p)
    out["null_same_cluster"] = nul
    px = {"dev": [], "heldout": []}
    for name, (P, dev) in kb.pairs.items():
        same = (p[P[:, 0]] == p[P[:, 1]]) & (p[P[:, 0]] >= 0)
        for part, m in (("dev", dev), ("heldout", ~dev)):
            sh = float(same[m].mean()) if m.any() else np.nan
            out[f"pairs_{part} | {name}"] = sh - nul
            out[f"pairs_enrich_{part} | {name}"] = sh / nul if nul else np.nan
            if name in kb.pair_sources:
                px[part].append(sh - nul)
    for part in px:
        v = [x for x in px[part] if np.isfinite(x)]
        out[f"pairs_{part}"] = float(np.mean(v)) if v else np.nan
    sx = {"dev": [], "heldout": []}
    for src, items in kb.groups.items():
        per = {"dev": [], "heldout": []}
        for members, flag in items:
            if flag is None:
                gd = kb.gene_dev if kb.gene_dev is not None else kb.train
                md = members[gd[members]]
                s_all, s_dev = _same_pairs(p, members), _same_pairs(p, md)
                t_all, t_dev = len(members) * (len(members) - 1) / 2, len(md) * (len(md) - 1) / 2
                if t_dev:
                    per["dev"].append(s_dev / t_dev - nul)
                if t_all - t_dev:
                    per["heldout"].append((s_all - s_dev) / (t_all - t_dev) - nul)
            else:
                if len(members) < kb.min_group:
                    continue
                s_all, t_all = _same_pairs(p, members), len(members) * (len(members) - 1) / 2
                per["dev" if flag else "heldout"].append(s_all / t_all - nul)
        for part in per:
            v = float(np.mean(per[part])) if per[part] else np.nan
            out[f"sets_{part} | {src}"] = v
            sx[part].append(v)
    for part in sx:
        v = [x for x in sx[part] if np.isfinite(x)]
        out[f"sets_{part}"] = float(np.mean(v)) if v else np.nan
    fx = {(m, part): [] for m in ("f1", "precision", "recall") for part in ("dev", "heldout")}

    def nanmean3(vals):
        """The mean of each of the three score columns (F1, precision, recall), ignoring NaN."""
        A = np.asarray(vals, float).reshape(-1, 3)
        return tuple(float(np.nanmean(A[:, j])) if np.isfinite(A[:, j]).any() else np.nan for j in range(3))
    for src, items in kb.f1_labels.items():
        if any(f is None for _m, f in items):
            folds = kb.folds if kb.folds else [(kb.train, kb.evaluate)]
            hs = kb.heldout_split if kb.heldout_split else (kb.train, kb.evaluate)
            res = {"dev": nanmean3([_f1_source(p, items, a, b, kb.f1_min_train, kb.f1_min_eval, True)
                                    for a, b in folds]),
                   "heldout": nanmean3([_f1_source(p, items, hs[0], hs[1], kb.f1_min_train, kb.f1_min_eval, True)])}
        else:
            res = {"dev": _f1_source(p, [g for g in items if g[1]], kb.train, kb.evaluate,
                                     kb.f1_min_train, kb.f1_min_eval, True),
                   "heldout": _f1_source(p, [g for g in items if not g[1]], kb.train, kb.evaluate,
                                         kb.f1_min_train, kb.f1_min_eval, True)}
        for part, trio in res.items():
            for m, v in zip(("f1", "precision", "recall"), trio):
                out[f"{m}_{part} | {src}"] = v
                fx[(m, part)].append(v)
    for (m, part), vals in fx.items():
        v = [x for x in vals if np.isfinite(x)]
        out[f"{m}_{part}"] = float(np.mean(v)) if v else np.nan
    on = p[p >= 0]
    sizes = np.bincount(on) if len(on) else np.array([0])
    sizes = sizes[sizes > 0] if len(on) else np.array([0])
    out.update({"clusters": int(len(on) and len(sizes)), "assigned_share": float(len(on) / n) if n else 0.0,
                "largest_share": float(sizes.max() / n) if n else 0.0,
                "size_median": float(np.median(sizes)) if len(on) else 0.0,
                "clusters_15_150": int(((sizes >= 15) & (sizes <= 150)).sum()),
                "tiny_clusters": int((sizes < 5).sum()) if len(on) else 0})
    return out


def score_map(X, Y, p_ref, kb: KnownBiology, sample: int = 5000, seed: int = 0) -> dict:
    """Scores of a 2-D map ``Y`` of the profile ``X``: AUROC of known-pair map distance against random pairs
    (the map's own primary score, all pairs), plus trustworthiness/continuity (k 10 and 30), kNN-10 preservation,
    inter-cluster centroid distance Spearman, island silhouette and stray share against ``p_ref`` on a sample.

    Matches ParaScape ``cluster_search.map_scores``: ``rng = default_rng(seed)``; per pair source 5 x len(P) random
    index pairs without i == j; AUROC of ``-distance`` (positives = known pairs of the part, negatives = random
    pairs), a part with fewer than 10 pairs skipped; ``pair_auc_<part>`` = mean over sources. Secondary measures on
    the L2-normalised profile. ParaScape scores every gene; here above ``sample`` genes the secondary measures use a
    random sample (identical at or below ``sample``).

    :param X: the profile the map was made from.
    :param Y: the map, (n, 2).
    :param p_ref: the reference partition.
    :param kb: the known biology.
    """
    from sklearn.metrics import roc_auc_score
    Y = np.asarray(Y, np.float64)
    out = {}
    if not np.isfinite(Y).all():
        return {"error": "non-finite coordinates"}
    rng = np.random.default_rng(seed)
    aucs = {"dev": [], "heldout": []}
    for name in kb.pair_sources:
        P, dev = kb.pairs[name]
        if not len(P):
            continue
        R = rng.integers(0, len(Y), size=(len(P) * 5, 2))
        R = R[R[:, 0] != R[:, 1]]
        dr = np.linalg.norm(Y[R[:, 0]] - Y[R[:, 1]], axis=1)
        dp = np.linalg.norm(Y[P[:, 0]] - Y[P[:, 1]], axis=1)
        for part, m in (("dev", dev), ("heldout", ~dev)):
            if m.sum() < 10:
                continue
            a = float(roc_auc_score(np.r_[np.ones(m.sum()), np.zeros(len(dr))], -np.r_[dp[m], dr]))
            out[f"pair_auc_{part} | {name}"] = a
            aucs[part].append(a)
    for part in aucs:
        out[f"pair_auc_{part}"] = float(np.mean(aucs[part])) if aucs[part] else np.nan
    X = np.asarray(X, np.float64)
    idx = np.arange(len(Y))
    if len(Y) > sample:
        idx = np.sort(rng.choice(len(Y), sample, replace=False))
    Xn = X[idx] / np.maximum(np.linalg.norm(X[idx], axis=1, keepdims=True), 1e-12)
    Ys, ps = Y[idx], np.asarray(p_ref)[idx]
    out["sample"] = int(len(idx))
    out.update({c: np.nan for c in SECONDARY})
    out["stray_share"] = np.nan
    try:
        from sklearn.manifold import trustworthiness
        from sklearn.neighbors import NearestNeighbors
        for k in (10, 30):
            kk = min(k, max(1, len(idx) // 2 - 1))
            out[f"trustworthiness_{k}"] = float(trustworthiness(Xn, Ys, n_neighbors=kk))
            out[f"continuity_{k}"] = float(trustworthiness(Ys, Xn, n_neighbors=kk))
        _, iX = NearestNeighbors(n_neighbors=11).fit(Xn).kneighbors(Xn)
        _, iY = NearestNeighbors(n_neighbors=16).fit(Ys).kneighbors(Ys)
        out["knn10_preserved"] = float(np.mean([len(set(a[1:]) & set(b[1:11])) / 10 for a, b in zip(iX, iY)]))
        sizes = np.bincount(ps[ps >= 0])
        big = np.flatnonzero(sizes >= 5)
        if len(big) >= 3:
            from scipy.spatial.distance import pdist
            from scipy.stats import spearmanr
            cX = np.array([Xn[ps == c].mean(0) for c in big])
            cY = np.array([Ys[ps == c].mean(0) for c in big])
            out["intercluster_dist_spearman"] = float(spearmanr(pdist(cX, "cosine"), pdist(cY)).correlation)
        isl = np.isin(ps, np.flatnonzero(sizes >= 15))
        if isl.sum() > 2 and len(np.unique(ps[isl])) > 1:
            from sklearn.metrics import silhouette_score
            out["island_silhouette"] = float(silhouette_score(Ys[isl], ps[isl], random_state=0))
            stray = (ps[iY[:, 1:]] == ps[:, None]).mean(1) < 0.5
            out["stray_share"] = float(stray[isl].mean())
    except Exception as error:
        out["secondary_error"] = f"{type(error).__name__}: {error}"
    return out


def map_rank_scores(M: pd.DataFrame) -> pd.DataFrame:
    """ParaScape ``stage_score`` map ranking: ``secondary_score`` = mean percentile rank of the ``SECONDARY``
    measures and of ``-stray_share`` (1 = best), ``map_primary_dev``/``map_primary_heldout`` = percentile rank of
    ``pair_auc_dev``/``pair_auc_heldout``, ``map_score_dev`` = mean of ``secondary_score`` and ``map_primary_dev``.
    A measure missing for a map is left out of that map's mean (ParaScape always has all of them; with all present
    the numbers are identical).

    :param M: one row per map with the score_map columns.
    """
    M = M.copy()
    for c in (*SECONDARY, "stray_share", "pair_auc_dev", "pair_auc_heldout"):
        if c not in M:
            M[c] = np.nan
    ranks = np.vstack([M[c].astype(float).rank(pct=True).to_numpy() for c in SECONDARY]
                      + [(-M["stray_share"].astype(float)).rank(pct=True).to_numpy()])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        M["secondary_score"] = np.nanmean(ranks, axis=0)
    M["map_primary_dev"] = M["pair_auc_dev"].astype(float).rank(pct=True)
    M["map_primary_heldout"] = M["pair_auc_heldout"].astype(float).rank(pct=True)
    M["map_score_dev"] = (M["secondary_score"] + M["map_primary_dev"]) / 2
    return M


def choose_map(M: pd.DataFrame, auc_tie: float = MAP_AUC_TIE) -> str:
    """The chosen map, ParaScape ``cluster_search.choose_map`` (2026-12-02, "the most trustworthy map among all
    near-ties"): take the best setting of each method by ``map_score_dev``; the leader is the method with the best
    ``map_score_dev``; every method whose ``pair_auc_heldout`` is within ``auc_tie`` of the leader's is a near-tie;
    among the leader and its near-ties the highest ``trustworthiness_30`` wins (stable sort). Rows without a
    ``map_score_dev`` are dropped first (ParaScape has none).

    :param M: one row per map with ``map``, ``method``, ``map_score_dev``, ``pair_auc_heldout``,
        ``trustworthiness_30`` (see :func:`map_rank_scores`).
    :param auc_tie: the near-tie margin of the held-out AUROC.
    """
    M = M[M["map_score_dev"].notna()]
    best = M.sort_values("map_score_dev").groupby("method").tail(1).sort_values("map_score_dev", ascending=False)
    lead_auc = float(best.iloc[0]["pair_auc_heldout"])
    near = best[(best["pair_auc_heldout"].astype(float) - lead_auc).abs() <= auc_tie]
    return str(near.sort_values("trustworthiness_30", ascending=False, kind="stable").iloc[0]["map"])


def combine(df: pd.DataFrame, base) -> pd.DataFrame:
    """combined_{dev,heldout} = mean of (pairs, sets, f1) each divided by the base row (ParaScape
    ``cluster_search.combine``; the base is ParaScape's BASELINE, whitened Leiden k 10 resolution 4). A component whose base is
    <= 1e-6 (or missing) is left out and ``combined_note`` says so.

    :param df: one row per set with the pairs, sets and f1 columns.
    :param base: the default row to divide by.
    """
    df = df.copy()
    notes = []
    for part in ("dev", "heldout"):
        comps = []
        for c in (f"pairs_{part}", f"sets_{part}", f"f1_{part}"):
            b = base.get(c, np.nan) if hasattr(base, "get") else base[c]
            if b is None or not np.isfinite(b) or b <= 1e-6:
                notes.append(c)
            elif c in df:
                comps.append(df[c].to_numpy(float) / b)
        df[f"combined_{part}"] = np.mean(comps, axis=0) if comps else np.nan
    df["combined_note"] = ("left out (base <= 1e-6): " + ", ".join(sorted(set(notes)))) if notes else ""
    return df


def guard(df: pd.DataFrame, base, max_largest: float = MAX_LARGEST, f1_keep: float = F1_KEEP) -> pd.DataFrame:
    """Mandatory guard, applied BEFORE choosing: eligible = largest cluster <= ``max_largest`` of the genes AND
    development F1 >= ``f1_keep`` x the base F1 (ParaScape ``stage_score``: ``(largest_share <= MAX_LARGEST) &
    (f1_dev >= F1_KEEP * base f1_dev)``; here a row without a combined score is also not eligible). Ineligible rows
    carry ``guard_reason``.

    :param df: one row per set, with combined_dev.
    :param base: the default row.
    """
    df = df.copy()
    b = base["f1_dev"] if not hasattr(base, "get") else base.get("f1_dev", np.nan)
    ok_l = df["largest_share"].to_numpy(float) <= max_largest
    f1 = df["f1_dev"].to_numpy(float)
    ok_f = f1 >= f1_keep * b if np.isfinite(b) else np.isfinite(f1)
    reasons = []
    for l, f, a, c in zip(df["largest_share"], f1, ok_l, ok_f):
        r = []
        if not a:
            r.append(f"largest cluster {l:.3f} > {max_largest:g}")
        if not c:
            r.append(f"f1_dev {f:.3f} < {f1_keep:g} x base" if np.isfinite(f) else "f1_dev missing")
        reasons.append("; ".join(r))
    df["eligible"] = ok_l & ok_f & np.isfinite(f1) & np.isfinite(df["combined_dev"].to_numpy(float))
    df["guard_reason"] = [r if r else ("" if e else "no score") for r, e in zip(reasons, df["eligible"])]
    return df


def select(df: pd.DataFrame, base_set: str, score: str = "combined_dev", tol: float = TIE) -> str:
    """The chosen set: highest ``score`` among eligible rows; ties (within ``tol``) go to the smaller largest
    cluster, then to the earlier method in ``METHODS``. None eligible -> ``base_set``. Held-out columns are
    never looked at.

    :param df: one row per set, with eligible, largest_share and the score column.
    :param base_set: the set returned when none is eligible.
    """
    e = df[df["eligible"].astype(bool) & np.isfinite(df[score].to_numpy(float))]
    if not len(e):
        return base_set
    top = float(e[score].max())
    tie = e[e[score] >= top - tol]
    order = {m: i for i, m in enumerate(METHODS)}
    meth = tie["method"].map(lambda m: order.get(m, len(order))) if "method" in tie else 0
    tie = tie.assign(_m=meth).sort_values(["largest_share", "_m", score], ascending=[True, True, False],
                                          kind="stable")
    return str(tie.iloc[0]["set"])


def _fmt(x) -> str:
    """A parameter value in its shortest form, for set names."""
    return f"{x:g}"


def _set_name(inp, method, knn, param) -> str:
    """The name of one clustering set: input, method, neighbour count and parameter."""
    return f"{inp}__{method}__k{knn}__r{_fmt(param)}"


def _config(grid, inputs) -> dict:
    """The search configuration: the defaults updated with ``grid``, restricted to the ``inputs`` present."""
    cfg = {"inputs": ["whitened", "pca99", "rescaled_whitened", "top50"], "methods": ["leiden", "leiden_cpm",
           "louvain", "infomap", "hdbscan", "brieflow_phate"], "knn": [10, 15, 30], "resolutions": None,
           "consensus": CONSENSUS, "leaders": LEADERS, "maps": list(MAPS), "max_largest": MAX_LARGEST,
           "f1_keep": F1_KEEP, "base": dict(BASELINE), "default": dict(E24_DEFAULT),
           "brieflow_param": BRIEFLOW["param"], "brieflow_extra_param": None, "hdbscan_input": "top50",
           "brieflow_input": "whitened", "extra_seeds": EXTRA_SEEDS, "control": True}
    cfg.update({k: v for k, v in (grid or {}).items()
                if v is not None or k in ("resolutions", "brieflow_param", "brieflow_extra_param", "default")})
    cfg["methods"] = [canonical_method(m) for m in cfg["methods"]]
    cfg["resolutions"] = ({canonical_method(m): v for m, v in cfg["resolutions"].items()}
                          if cfg["resolutions"] else cfg["resolutions"])
    cfg["base"] = {**cfg["base"], "method": canonical_method(cfg["base"]["method"])}
    cfg["missing_inputs"] = [i for i in cfg["inputs"] if i not in inputs]
    cfg["inputs"] = [i for i in cfg["inputs"] if i in inputs]
    cfg["unknown_methods"] = [m for m in cfg["methods"] if m not in METHODS]
    cfg["maps"] = [str(m).lower() for m in cfg["maps"]]
    cfg["unknown_maps"] = [m for m in cfg["maps"] if m not in MAPS]
    if not cfg["inputs"]:
        raise ValueError("none of the requested clustering inputs is available: " + str(list(inputs)))
    b = dict(cfg["base"])
    if b["input"] not in inputs:
        b["input"] = cfg["inputs"][0]
    cfg["base"] = b
    if b["input"] not in cfg["inputs"]:
        cfg["inputs"].append(b["input"])
    dflt = cfg.get("default")
    if dflt:
        dflt = {**dflt, "method": canonical_method(dflt["method"])}
        cfg["default"] = (dflt if dflt["input"] in cfg["inputs"] and dflt["method"] in cfg["methods"]
                          and dflt["knn"] in cfg["knn"] else None)
    return cfg


def _make_grid(cfg: dict, inputs: dict) -> list:
    """All clustering sets of the grid as dicts {set, input, method, knn, param, kind}."""
    res = {m: list(v) for m, v in RES_GRID.items()}
    for m, v in (cfg.get("resolutions") or {}).items():
        res[m] = list(v)
    out, seen = [], set()

    def add(inp, method, knn, param, kind="graph"):
        """Add one set to the plan unless a set of that name is already in it."""
        nm = _set_name(inp, method, knn, param)
        if nm in seen:
            return
        seen.add(nm)
        out.append({"set": nm, "input": inp, "method": method, "knn": int(knn), "param": param, "kind": kind})
    b = cfg["base"]
    add(b["input"], b["method"], b["knn"], b["param"], "phate" if b["method"] == "brieflow_phate" else "graph")
    if cfg.get("default"):
        f = cfg["default"]
        add(f["input"], f["method"], f["knn"], f["param"], "phate" if f["method"] == "brieflow_phate" else "graph")
    for inp in cfg["inputs"]:
        for k in cfg["knn"]:
            for m in cfg["methods"]:
                if m in ("leiden", "leiden_cpm", "louvain", "infomap"):
                    for r in res[m]:
                        add(inp, m, k, r)
                elif m == "sbm" and k in SBM_KNN:
                    for r in res["sbm"]:
                        add(inp, m, k, r)
    if "hdbscan" in cfg["methods"] and cfg["hdbscan_input"] in inputs:
        for mcs in HDB_MCS:
            for ms in HDB_MS:
                nm = f"{cfg['hdbscan_input']}__hdbscan__k{ms}__r{mcs}"
                if nm not in seen:
                    seen.add(nm)
                    out.append({"set": nm, "input": cfg["hdbscan_input"], "method": "hdbscan", "knn": ms,
                                "param": mcs, "kind": "hdb"})
    if "brieflow_phate" in cfg["methods"] and cfg["brieflow_input"] in inputs:
        rs = list(res["brieflow_phate"])
        for extra in (cfg.get("brieflow_param"), cfg.get("brieflow_extra_param")):
            if extra is not None and extra not in rs:
                rs.append(extra)
        knns = cfg.get("phate_knn") or PHATE_GRAPH_KNNS
        if cfg.get("brieflow_param") is not None and PHATE_GRAPH_KNN not in knns:
            knns = (*knns, PHATE_GRAPH_KNN)
        for pk in knns:
            for r in rs:
                add(cfg["brieflow_input"], "brieflow_phate", pk, r, "phate")
    return out


def _brieflow_recipe(cfg: dict):
    """The set name of the Brieflow PHATE recipe when the grid asks for it, else None."""
    if "brieflow_phate" in cfg["methods"] and cfg.get("brieflow_param") is not None:
        return _set_name(cfg["brieflow_input"], "brieflow_phate", PHATE_GRAPH_KNN, cfg["brieflow_param"])
    return None


def _map_grid(kind: str = "primary", reduced: bool = False) -> list:
    """[(map, params)]: ``primary`` 42 maps on the chosen clustering input; ``secondary`` 10 on each unwhitened input."""
    G = []
    if kind == "primary":
        for k in ((10, 30) if reduced else (5, 10, 30)):
            for t in (("auto",) if reduced else ("auto", 5, 10, 20)):
                for g in (1, 0):
                    G.append(("phate", {"knn": k, "t": t, "gamma": g, "decay": 40}))
        for nn in (10, 30, 50):
            for md in (0.1, 0.5):
                G.append(("umap", {"n_neighbors": nn, "min_dist": md}))
                G.append(("densmap", {"n_neighbors": nn, "min_dist": md}))
        for nn in (10, 30):
            G.append(("pacmap", {"n_neighbors": nn}))
            G.append(("mde", {"n_neighbors": nn}))
        for ni in (10, 20):
            G.append(("trimap", {"n_inliers": ni}))
    else:
        for k in (10, 30):
            for g in (1, 0):
                G.append(("phate", {"knn": k, "t": "auto", "gamma": g, "decay": 40}))
        for nn in (10, 30):
            G.append(("umap", {"n_neighbors": nn, "min_dist": 0.1}))
            G.append(("pacmap", {"n_neighbors": nn}))
            G.append(("mde", {"n_neighbors": nn}))
    return G


def _map_name(inp, method, params) -> str:
    """The name of one 2-D map: input, method and its parameters."""
    return f"{inp}__{method}__" + "_".join(f"{k}{v}" for k, v in params.items())


def sample_plan(kb: KnownBiology, n: int, max_genes: int, seed: int = 0):
    """Deterministic sample of ``max_genes`` genes: every gene with a development pair or group first (up to 70 %
    of the sample, random among them above that), the rest random.

    :param kb: the known biology.
    :param n: the number of genes.
    :param max_genes: the sample size.
    """
    if n <= max_genes:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    known = np.flatnonzero(kb.known_gene_mask())
    cap = int(0.7 * max_genes)
    if len(known) > cap:
        known = np.sort(rng.choice(known, cap, replace=False))
    rest = np.setdiff1d(np.arange(n), known)
    take = rng.choice(rest, max_genes - len(known), replace=False)
    return np.sort(np.concatenate([known, take]))


#: seconds per item at 20,000 genes (DESIGN section 9)
_SEC = {"leiden": 2, "leiden_cpm": 2, "louvain": 12, "infomap": 6, "hdbscan": 30, "brieflow_phate": 2, "sbm": 60,
        "graph": 10, "phate_graph": 60, "score": 3, "consensus_fixed": 90, "phate": 50, "umap": 25, "densmap": 45,
        "pacmap": 10, "trimap": 25, "mde": 20, "map_score": 12}
CONSENSUS_GB_PER_N2 = 1.75e-8


def _project(sets, leaders, maps, n, workers, consensus_runs, calib=1.0, extra_bases=0):
    """Projected wall time of the search in minutes, from per-step costs scaled to ``n`` genes and ``workers``."""
    s = n / 20000.0
    t = 0.0
    graphs = {(x["input"], x["knn"]) for x in sets if x["kind"] == "graph"}
    t += len(graphs) * _SEC["graph"] * s / max(workers, 1)
    t += sum(_SEC["phate_graph"] * s for x in sets if x["kind"] == "phate") / max(workers, 1) / 5.0
    t += sum((_SEC[x["method"]] + _SEC["score"]) * s for x in sets) / max(workers, 1)
    cw = max(1, min(workers, 2))
    cons = leaders * (1 + extra_bases) * (consensus_runs * _SEC["leiden"] * s + _SEC["consensus_fixed"] * s * s)
    t += cons / cw
    t += sum((_SEC[m] + _SEC["map_score"]) * s for m, _p in maps) / max(workers, 1)
    return calib * t / 60.0


_CTX = {}


def _context(d):
    """The inputs and known biology of run folder ``d``, read once per process."""
    key = os.path.abspath(d)
    if key not in _CTX:
        with np.load(os.path.join(d, "inputs.npz")) as z:
            inputs = {k: z[k].astype(np.float64) for k in z.files}
        with open(os.path.join(d, "kb.pkl"), "rb") as fh:
            kb = pickle.load(fh)
        _CTX[key] = (inputs, kb)
    return _CTX[key]


def _jload(path):
    """Read one JSON file."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _jsave(path, obj):
    """Write ``obj`` as JSON through a temporary file, so a reader never sees half a file."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)


def _asave(path, a):
    """Write array ``a`` as ``.npy`` through a temporary file."""
    tmp = path + ".tmp.npy"
    np.save(tmp, a)
    os.replace(tmp, path)


def _problem(error) -> str:
    """A short reason a step failed: the missing package for an ImportError, else the error."""
    if isinstance(error, ImportError):
        pkg = getattr(error, "name", None) or str(error)
        return f"{_DIST.get(pkg, pkg)} not installed"
    return f"error: {type(error).__name__}: {error}"[:300]


def _graph_for(X, spec_kind, knn, seed):
    """The graph a set clusters on: the PHATE operator or the cosine kNN graph."""
    return phate_operator(X, knn, seed=seed) if spec_kind == "phate" else knn_graph(X, knn)


def _t_screen(d, spec):
    """One graph (input, k), every set on it: one run each, scored. One file per set."""
    _limit()
    inputs, kb = _context(d)
    todo = [it for it in spec["items"] if not os.path.exists(os.path.join(d, "scores", f"screen__{it['set']}.json"))]
    if not todo:
        return []
    X = inputs[spec["input"]]
    A = None
    done = []
    for it in todo:
        t0 = time.time()
        rec = {"set": it["set"]}
        try:
            if it["method"] == "hdbscan":
                p = partition(None, "hdbscan", (it["param"], it["knn"]), spec["seed"], X=X)
            else:
                if A is None:
                    A = _graph_for(X, spec["kind"], spec["graph_knn"], spec["seed"])
                p = partition(A, it["method"], it["param"], spec["seed"])
            _asave(os.path.join(d, "parts", f"screen__{it['set']}.npy"), p)
            rec.update(score_partition(p, kb))
        except Exception as error:
            rec["skipped_reason"] = _problem(error)
        rec["seconds"] = round(time.time() - t0, 3)
        _jsave(os.path.join(d, "scores", f"screen__{it['set']}.json"), rec)
        done.append(it["set"])
    return done


def _consensus_runs(X, item, base, runs):
    """The ``runs`` partitions of one leader set that its consensus combines."""
    method = item["method"]
    if method == "hdbscan":
        return [partition(None, "hdbscan", (item["param"], item["knn"]), base, X=X)]
    A = phate_operator(X, item["knn"], seed=base) if method == "brieflow_phate" else knn_graph(X, item["knn"])
    return [partition(A, method, item["param"], base + 97 * b) for b in range(runs)]


def _t_consensus(d, spec):
    """Worker task: the consensus partition of one leader set per seed base, scored and saved."""
    _limit()
    inputs, kb = _context(d)
    item, runs = spec["item"], spec["runs"]
    done = []
    for base in spec["bases"]:
        name = f"cons__{item['set']}__s{base}"
        path = os.path.join(d, "scores", name + ".json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        rec = {"set": item["set"], "seed_base": base}
        try:
            labels, conf, coh = consensus(_consensus_runs(inputs[item["input"]], item, base, runs))
            _asave(os.path.join(d, "parts", name + ".npy"), labels)
            rec.update(score_partition(labels, kb))
            rec["cohesion_mean"] = float(np.nanmean(list(coh.values()))) if coh else np.nan
        except Exception as error:
            rec["skipped_reason"] = _problem(error)
        rec["seconds"] = round(time.time() - t0, 3)
        _jsave(path, rec)
        done.append(name)
    return done


def _t_control(d, spec):
    """The same set on column-shuffled input (negative control): expected excess near 0."""
    _limit()
    inputs, kb = _context(d)
    item, runs = spec["item"], spec["runs"]
    name = f"control__{item['set']}"
    path = os.path.join(d, "scores", name + ".json")
    if os.path.exists(path):
        return []
    rng = np.random.default_rng(spec["seed"] + 424242)
    X = inputs[item["input"]].copy()
    for j in range(X.shape[1]):
        X[:, j] = X[rng.permutation(len(X)), j]
    rec = {"set": item["set"], "seed_base": spec["seed"]}
    t0 = time.time()
    try:
        labels, _c, _h = consensus(_consensus_runs(X, item, spec["seed"], runs))
        rec.update(score_partition(labels, kb))
    except Exception as error:
        rec["skipped_reason"] = _problem(error)
    rec["seconds"] = round(time.time() - t0, 3)
    _jsave(path, rec)
    return [name]


def _t_map(d, spec):
    """Worker task: compute and save one 2-D map, or record why it failed."""
    _limit()
    inputs, kb = _context(d)
    name = spec["name"]
    path = os.path.join(d, "maps", name + ".npy")
    if os.path.exists(path) or os.path.exists(os.path.join(d, "map_scores", name + ".fail.json")):
        return []
    t0 = time.time()
    try:
        Y = embed_map(inputs[spec["input"]], spec["method"], spec["params"], spec["seed"])
        _asave(path, Y)
    except Exception as error:
        _jsave(os.path.join(d, "map_scores", name + ".fail.json"), {"map": name, "skipped_reason": _problem(error)})
        return []
    _jsave(os.path.join(d, "maps", name + ".seconds.json"), {"seconds": round(time.time() - t0, 3)})
    return [name]


def _t_map_score(d, spec):
    """Worker task: score one saved 2-D map against the known biology."""
    _limit()
    inputs, kb = _context(d)
    name = spec["name"]
    path = os.path.join(d, "map_scores", name + ".json")
    if os.path.exists(path) or not os.path.exists(os.path.join(d, "maps", name + ".npy")):
        return []
    Y = np.load(os.path.join(d, "maps", name + ".npy"))
    p = np.load(os.path.join(d, "chosen_partition_sample.npy"))
    rec = {"map": name, **score_map(inputs[spec["input"]], Y, p, kb, sample=spec["sample"], seed=spec["seed"])}
    _jsave(path, rec)
    return [name]


def _pmap(fn, d, specs, workers, log=None):
    """Run ``fn(d, spec)`` for every spec, in ``workers`` processes, and join the returned rows."""
    if not specs:
        return []
    out = []
    if workers <= 1 or len(specs) == 1:
        for s in specs:
            out.extend(fn(d, s))
        return out
    from joblib import Parallel, delayed
    for res in Parallel(n_jobs=workers, backend="loky")(delayed(fn)(d, s) for s in specs):
        out.extend(res)
    return out


def _versions() -> dict:
    """Installed versions of the packages the search can use, for the run record."""
    out = {}
    try:
        from importlib import metadata
        for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "networkx", "igraph", "leidenalg", "phate",
                    "umap-learn", "pacmap", "trimap", "pymde", "infomap", "graph-tool", "hdbscan"):
            try:
                out[pkg] = metadata.version(pkg)
            except Exception:
                pass
    except Exception:
        pass
    return out


def _rows_from(d, prefix, names=None):
    """The saved score rows of run folder ``d`` whose file names start with ``prefix``."""
    out = []
    folder = os.path.join(d, "scores")
    for f in sorted(os.listdir(folder)):
        if f.startswith(prefix) and f.endswith(".json") and ".fail" not in f:
            out.append(_jload(os.path.join(folder, f)))
    return out


def _stage_done(d, name):
    """Whether stage ``name`` of run folder ``d`` has finished."""
    return os.path.exists(os.path.join(d, name + ".DONE"))


def _mark(d, name):
    """Record that stage ``name`` of run folder ``d`` has finished."""
    with open(os.path.join(d, name + ".DONE"), "w", encoding="utf-8") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))


_AGG = ("combined_dev", "combined_heldout", "pairs_dev", "pairs_heldout", "sets_dev", "sets_heldout", "f1_dev",
        "f1_heldout")


def run_search(inputs, kb: KnownBiology, grid=None, out_dir=None, workers: int = 4, budget_minutes: float = 60,
               max_genes: int = 20000, seed: int = 0, log=print, map_inputs=None, names=None, record=None):
    """The whole search (screen, leaders with consensus and extra seeds, selection, maps, controls, outputs).

    ``inputs`` {name: array (n, d)} the clustering inputs (rows = the scored genes of ``kb``); ``map_inputs`` extra
    inputs used only by maps (unwhitened PCA). ``grid`` overrides of the defaults (see ``_config``). Every set writes
    its own file under ``out_dir`` and a re-run resumes from them. Returns a dict with the grid DataFrame, the chosen
    set and map, and their partition/coordinates; writes ``hyperparameter_grid.csv``, ``chosen.json``,
    ``partition_chosen.csv`` and ``map_chosen.csv``.

    :param inputs: {name: array (n, d)} the clustering inputs.
    :param kb: the known biology of those n genes.
    """
    if out_dir is None:
        raise ValueError("out_dir is required")
    t_start = time.time()
    d = os.path.abspath(out_dir)
    for sub in ("parts", "scores", "maps", "map_scores"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    cfg = _config(grid, inputs)
    n_all = kb.n
    inputs = {k: np.asarray(v, np.float64) for k, v in inputs.items()}
    map_inputs = {k: np.asarray(v, np.float64) for k, v in (map_inputs or {}).items()}
    for k, v in {**inputs, **map_inputs}.items():
        if len(v) != n_all:
            raise ValueError(f"input {k!r} has {len(v)} rows, the known biology has {n_all} genes")
    names = np.asarray([str(i) for i in range(n_all)] if names is None else names)
    avail = available()
    drops, notes = [], []

    cap = max_genes
    ram_cap = int(math.sqrt(16.0 / CONSENSUS_GB_PER_N2))
    if n_all * n_all * CONSENSUS_GB_PER_N2 > 16.0:
        cap = min(cap, ram_cap)
    idx = sample_plan(kb, n_all, cap, seed)
    sampled = len(idx) < n_all
    if sampled:
        log(f"cluster search: {n_all} genes > {cap}; the search runs on a sample of {len(idx)}, "
            "the chosen set is re-run on all genes")
    skb = kb.subset(idx) if sampled else kb
    sinputs = {k: v[idx] for k, v in {**inputs, **map_inputs}.items()}
    n = len(idx)
    np.savez(os.path.join(d, "inputs.npz"), **sinputs)
    with open(os.path.join(d, "kb.pkl"), "wb") as fh:
        pickle.dump(skb, fh, protocol=4)
    _CTX.pop(os.path.abspath(d), None)

    sets = _make_grid(cfg, inputs)
    base_set = _set_name(cfg["base"]["input"], cfg["base"]["method"], cfg["base"]["knn"], cfg["base"]["param"])
    brief_set = _brieflow_recipe(cfg)
    dflt = cfg.get("default")
    default_set = _set_name(dflt["input"], dflt["method"], dflt["knn"], dflt["param"]) if dflt else None
    skip_rows = []
    runnable = []
    for s in sets:
        why = _missing(s["method"])
        if why:
            skip_rows.append({**s, "skipped_reason": why})
        else:
            runnable.append(s)
    for inp in cfg["missing_inputs"]:
        skip_rows.append({"set": f"{inp}__*", "input": inp, "skipped_reason":
                          f"input {inp!r} not built (built: {', '.join(sorted(inputs))})"})
    for m in cfg["unknown_methods"]:
        skip_rows.append({"set": f"*__{m}", "method": m, "skipped_reason":
                          f"unknown clustering method; choose from {', '.join(METHODS)}"})
    protect = {base_set, brief_set, default_set}
    clusters_workers = max(1, int(workers))

    base_item = next(s for s in runnable if s["set"] == base_set) if any(s["set"] == base_set for s in runnable) else None
    pilot_path = os.path.join(d, "pilot.json")
    calib = 1.0
    if base_item is not None:
        t0 = time.time()
        _t_screen(d, {"input": base_item["input"], "kind": base_item["kind"],
                     "graph_knn": base_item["knn"], "items": [base_item], "seed": seed})
        if os.path.exists(pilot_path):
            pilot = _jload(pilot_path)["seconds"]
        else:
            pilot = max(time.time() - t0, _jload(os.path.join(d, "scores", f"screen__{base_set}.json")).get("seconds", 0))
            _jsave(pilot_path, {"seconds": pilot})
        predicted = (_SEC["graph"] + _SEC[base_item["method"]] + _SEC["score"]) * n / 20000.0
        calib = float(min(max(pilot / max(predicted, 1e-9), 0.02), 200.0))

    maps_primary = [(m, p) for m, p in _map_grid("primary") if m in cfg["maps"]]
    reduced_map = False
    extra_bases = cfg["extra_seeds"]
    inputs_order = list(cfg["inputs"])

    def projection():
        """Projected minutes for what is still runnable."""
        return _project(runnable, 2 * cfg["leaders"] + 3, maps_primary + [(m, p) for m, p in _map_grid("secondary")
                        if m in cfg["maps"]] * (1 if map_inputs else 0), n, clusters_workers,
                        cfg["consensus"], calib, extra_bases=extra_bases)

    projected = projection()
    log(f"cluster search: projected {projected:.1f} min on {n} genes, budget {budget_minutes:g} min")
    budget_rows = []

    def drop_sets(pred, label):
        """Skip the unprotected runnable sets ``pred`` selects, recording them as over budget."""
        keep = []
        for s in runnable:
            if pred(s) and s["set"] not in protect:
                budget_rows.append({**s, "skipped_reason": "budget"})
            else:
                keep.append(s)
        if len(keep) != len(runnable):
            drops.append(label)
        runnable[:] = keep
    steps = [("extra seed bases", lambda: None), ("PHATE map grid reduced", lambda: None),
             ("k 30", lambda: drop_sets(lambda s: s["method"] != "hdbscan" and s["knn"] == 30
                                        and s["kind"] != "phate", "k 30")),
             ("louvain", lambda: drop_sets(lambda s: s["method"] == "louvain", "louvain")),
             ("third input", lambda: drop_sets(lambda s: len(inputs_order) > 2 and s["input"] == inputs_order[2]
                                               and s["input"] != cfg["base"]["input"] and s["method"] != "hdbscan",
                                               "third input"))]
    for label, fn in steps:
        if projected <= budget_minutes:
            break
        if label == "extra seed bases":
            if extra_bases:
                extra_bases = 0
                drops.append(label)
        elif label == "PHATE map grid reduced":
            if not reduced_map and "phate" in cfg["maps"]:
                reduced_map = True
                full = {_map_name("x", m, p) for m, p in maps_primary}
                maps_primary = [(m, p) for m, p in _map_grid("primary", True) if m in cfg["maps"]]
                kept = {_map_name("x", m, p) for m, p in maps_primary}
                for nm in sorted(full - kept):
                    budget_rows.append({"kind": "map", "map": nm.replace("x__", "<input>__", 1),
                                        "skipped_reason": "budget"})
                drops.append(label)
        else:
            fn()
        projected = projection()
    log(f"cluster search: after drops {drops or 'none'}: projected {projected:.1f} min")

    groups = {}
    for s in runnable:
        if s["kind"] == "hdb":
            key = ("hdb", s["input"], s["knn"], s["param"])
            groups[key] = {"input": s["input"], "kind": "hdb", "graph_knn": 0, "items": [s], "seed": seed}
        else:
            gk = s["knn"]
            key = (s["kind"], s["input"], gk)
            g = groups.setdefault(key, {"input": s["input"], "kind": s["kind"], "graph_knn": gk, "items": [],
                                        "seed": seed})
            g["items"].append(s)
    if not _stage_done(d, "screen"):
        order = sorted(groups.values(), key=lambda g: (g["kind"] != "phate", -len(g["items"])))
        _pmap(_t_screen, d, order, clusters_workers)
        _mark(d, "screen")
    meta = {s["set"]: s for s in runnable}

    def screen_frame():
        """The screen-stage rows of every runnable set, from their saved scores."""
        rows = []
        for s in runnable:
            f = os.path.join(d, "scores", f"screen__{s['set']}.json")
            r = _jload(f) if os.path.exists(f) else {"skipped_reason": "not run"}
            rows.append({**s, **{k: v for k, v in r.items() if k != "set"}, "stage": "screen", "seed_base": seed})
        return pd.DataFrame(rows)
    S = screen_frame()
    if "skipped_reason" not in S:
        S["skipped_reason"] = np.nan
    ok = S[S["skipped_reason"].isna() & S["largest_share"].notna()] if "largest_share" in S else S.iloc[0:0]
    if "set" not in ok or base_set not in set(ok["set"]):
        raise RuntimeError("the default set could not be scored; the search has no base to compare with")
    base_row = ok[ok["set"] == base_set].iloc[0]
    S = combine(S, base_row)
    S["eligible"] = False
    S["guard_reason"] = "not scored"
    scored = S["skipped_reason"].isna() & S["largest_share"].notna()
    S.loc[scored, ["eligible", "guard_reason"]] = guard(S[scored], base_row, cfg["max_largest"], cfg["f1_keep"])[
        ["eligible", "guard_reason"]]
    S["eligible"] = S["eligible"].eq(True)

    ranked = S[scored].sort_values("combined_dev", ascending=False, kind="stable")
    elig = S[S["eligible"]].sort_values("combined_dev", ascending=False, kind="stable")
    leaders = list(dict.fromkeys(list(ranked["set"].head(cfg["leaders"])) + list(elig["set"].head(cfg["leaders"]))))
    for must in (base_set, brief_set, default_set):
        if must and must in meta and must not in leaders:
            leaders.append(must)
    runs = cfg["consensus"]
    cw = max(1, min(clusters_workers, 2))
    if not _stage_done(d, "consensus"):
        _pmap(_t_consensus, d, [{"item": meta[s], "runs": runs, "bases": [seed]} for s in leaders], cw)
        _mark(d, "consensus")

    def cons_frame(bases=None):
        """The consensus-stage rows of every leader for the given seed bases."""
        rows = []
        for s in leaders:
            for b in (bases or [seed]):
                f = os.path.join(d, "scores", f"cons__{s}__s{b}.json")
                if os.path.exists(f):
                    r = _jload(f)
                    rows.append({**meta[s], **{k: v for k, v in r.items() if k != "set"}, "stage": "consensus"})
        return pd.DataFrame(rows)

    def with_base(C):
        """combine/guard every consensus row against the base consensus row of the same seed base."""
        parts = []
        for b, grp in C.groupby("seed_base"):
            br = grp[grp["set"] == base_set]
            if br.empty or not np.isfinite(br.iloc[0].get("largest_share", np.nan)):
                continue
            g = combine(grp, br.iloc[0])
            g = guard(g, br.iloc[0], cfg["max_largest"], cfg["f1_keep"])
            parts.append(g)
        return pd.concat(parts, ignore_index=True) if parts else C.iloc[0:0]
    C0 = with_base(cons_frame())
    if C0.empty:
        raise RuntimeError("the default set has no consensus score; the search has no base to compare with")
    extra_sets = [s_ for s_ in leaders if s_ in set(C0["set"])]
    bases = [seed + i for i in range(1, extra_bases + 1)]
    if bases and not _stage_done(d, "extra_seeds"):
        _pmap(_t_consensus, d, [{"item": meta[s], "runs": runs, "bases": bases} for s in extra_sets], cw)
        _mark(d, "extra_seeds")
    allb = [seed] + (bases if bases else [])
    C = with_base(cons_frame(allb))
    for col in _AGG:
        if col in C:
            g = C.groupby("set")[col]
            C[f"{col}_mean"] = g.transform("mean")
            C[f"{col}_sd"] = g.transform(lambda x: x.std(ddof=1) if len(x) > 1 else np.nan)
    C["seeds"] = C.groupby("set")["seed_base"].transform("size")
    C0 = C[C["seed_base"] == seed].copy()
    chosen_set = select(C0, base_set, score="combined_dev", tol=0.0)
    chosen_reason = "highest combined development score among sets that pass the guard"
    if not (C0["set"].eq(chosen_set) & C0["eligible"]).any():
        chosen_reason = "no set passed the guard"
        chosen_set = base_set
    chosen_item = meta[chosen_set]
    p_chosen_sample = np.load(os.path.join(d, "parts", f"cons__{chosen_set}__s{seed}.npy"))
    _asave(os.path.join(d, "chosen_partition_sample.npy"), p_chosen_sample)

    map_specs, map_meta = [], {}
    for m, p in maps_primary:
        nm = _map_name(chosen_item["input"], m, p)
        map_specs.append({"name": nm, "input": chosen_item["input"], "method": m, "params": p, "seed": seed,
                          "sample": 5000})
    for inp in map_inputs:
        for m, p in _map_grid("secondary"):
            if m in cfg["maps"]:
                nm = _map_name(inp, m, p)
                map_specs.append({"name": nm, "input": inp, "method": m, "params": p, "seed": seed, "sample": 5000})
    for sp in map_specs:
        map_meta[sp["name"]] = sp
    map_skip = {sp["name"]: _missing(sp["method"]) for sp in map_specs if _missing(sp["method"])}
    map_run = [sp for sp in map_specs if sp["name"] not in map_skip]
    if not _stage_done(d, "maps"):
        _pmap(_t_map, d, map_run, clusters_workers)
        _mark(d, "maps")
    if not _stage_done(d, "map_scores"):
        _pmap(_t_map_score, d, map_run, clusters_workers)
        _mark(d, "map_scores")
    map_rows = [{"kind": "map", "map": f"*__{m}", "method": m, "stage": "map",
                 "skipped_reason": f"unknown map; choose from {', '.join(MAPS)}"} for m in cfg["unknown_maps"]]
    for sp in map_specs:
        nm = sp["name"]
        row = {"kind": "map", "map": nm, "input": sp["input"], "method": sp["method"], "stage": "map",
               **{f"param_{k}": v for k, v in sp["params"].items()}}
        f, fail = (os.path.join(d, "map_scores", nm + ".json"), os.path.join(d, "map_scores", nm + ".fail.json"))
        if nm in map_skip and not os.path.exists(f):
            row["skipped_reason"] = map_skip[nm]
        elif os.path.exists(f):
            row.update({k: v for k, v in _jload(f).items() if k != "map"})
        elif os.path.exists(fail):
            row["skipped_reason"] = _jload(fail)["skipped_reason"]
        else:
            row["skipped_reason"] = "not run"
        secs = os.path.join(d, "maps", nm + ".seconds.json")
        if os.path.exists(secs):
            row["seconds"] = _jload(secs)["seconds"]
        map_rows.append(row)
    M = pd.DataFrame(map_rows)
    for col in ("error", "skipped_reason", "pair_auc_dev"):
        if col not in M:
            M[col] = np.nan
    okm = M[M["skipped_reason"].isna() & M["error"].isna() & M["pair_auc_dev"].notna()]
    chosen_map = None
    best_per = []
    if okm.empty:
        notes.append("no map could be computed (none of phate, umap, pacmap, trimap, pymde ran)")
        log("cluster search: " + notes[-1])
    else:
        ranked_maps = map_rank_scores(okm)
        M = M.drop(columns=[c for c in ("secondary_score", "map_primary_dev", "map_primary_heldout",
                                        "map_score_dev") if c in M])
        M = M.merge(ranked_maps[["map", "secondary_score", "map_primary_dev", "map_primary_heldout",
                                 "map_score_dev"]], on="map", how="left")
        if ranked_maps["map_score_dev"].notna().any():
            chosen_map = choose_map(ranked_maps)
            best_per = (ranked_maps[ranked_maps["map_score_dev"].notna()].sort_values("map_score_dev")
                        .groupby("method").tail(1)["map"])
    M["chosen"] = M["map"] == chosen_map
    M["best_of_method"] = M["map"].isin(set(best_per))

    ctrl_sets = list(dict.fromkeys([chosen_set, base_set])) if cfg["control"] else []
    if ctrl_sets and not _stage_done(d, "control"):
        _pmap(_t_control, d, [{"item": meta[s], "runs": runs, "seed": seed} for s in ctrl_sets], cw)
        _mark(d, "control")
    ctrl_rows = []
    for s in ctrl_sets:
        f = os.path.join(d, "scores", f"control__{s}.json")
        if os.path.exists(f):
            r = _jload(f)
            ctrl_rows.append({**meta[s], **{k: v for k, v in r.items() if k != "set"}, "set": f"{s}__shuffled",
                              "control_of": s, "kind": "control", "stage": "control"})

    final_row = None
    p_chosen, conf_chosen, Y_chosen = p_chosen_sample, None, None
    best_row = C0[C0["set"] == chosen_set].iloc[0]
    if sampled:
        fp = os.path.join(d, "final_partition.npy")
        fs = os.path.join(d, "final_score.json")
        fm = os.path.join(d, "final_map.npy")
        if not (os.path.exists(fp) and os.path.exists(fs)):
            t0 = time.time()
            labels, conf, coh = consensus(_consensus_runs(inputs[chosen_item["input"]], chosen_item, seed, runs))
            _asave(fp, labels)
            _jsave(fs, {**score_partition(labels, kb), "seconds": round(time.time() - t0, 3),
                        "cohesion_mean": float(np.nanmean(list(coh.values()))) if coh else np.nan})
            np.save(os.path.join(d, "final_confidence.npy"), conf)
        p_chosen = np.load(fp)
        conf_chosen = np.load(os.path.join(d, "final_confidence.npy"))
        final_row = {**chosen_item, **{k: v for k, v in _jload(fs).items()}, "stage": "final", "seed_base": seed,
                     "sampled": False, "kind": "clustering"}
        if chosen_map is not None and not os.path.exists(fm):
            sp = map_meta[chosen_map]
            src = inputs if sp["input"] in inputs else map_inputs
            _asave(fm, embed_map(src[sp["input"]], sp["method"], sp["params"], seed))
        Y_chosen = np.load(fm) if chosen_map is not None else None
    else:
        Y_chosen = np.load(os.path.join(d, "maps", chosen_map + ".npy")) if chosen_map is not None else None
        cf = os.path.join(d, "chosen_confidence.npy")
        if not os.path.exists(cf):
            _l, conf, _c = consensus(_consensus_runs(sinputs[chosen_item["input"]], chosen_item, seed, runs)) \
                if chosen_item["method"] != "hdbscan" else (None, np.full(n, np.nan), None)
            np.save(cf, conf)
        conf_chosen = np.load(cf)

    S["kind"] = "clustering"
    C["kind"] = "clustering"
    S["sampled"] = sampled
    C["sampled"] = sampled
    pieces = [S, C]
    if ctrl_rows:
        pieces.append(pd.DataFrame(ctrl_rows))
    if final_row:
        pieces.append(pd.DataFrame([final_row]))
    if skip_rows or budget_rows:
        pieces.append(pd.DataFrame([{**r, "kind": "map" if r.get("kind") == "map" else "clustering",
                                     "stage": "screen"} for r in skip_rows + budget_rows]))
    G = pd.concat(pieces, ignore_index=True, sort=False)
    G["is_current_default"] = G["set"] == base_set
    G["is_brieflow_recipe"] = G["set"] == brief_set if brief_set else False
    G["is_e24_default"] = G["set"] == default_set if default_set else False
    G["parascape_set"] = [_parascape_key(r) for r in G.to_dict("records")]
    final_stage = "final" if final_row else "consensus"
    G["chosen"] = (G["set"] == chosen_set) & (G["stage"] == final_stage) & (G["seed_base"] == seed)
    if sampled:
        G["selected_on_sample"] = (G["set"] == chosen_set) & (G["stage"] == "consensus") & (G["seed_base"] == seed)
    top_unc = S[scored.reindex(S.index, fill_value=False)].sort_values("combined_dev", ascending=False,
                                                                       kind="stable")
    G["unconstrained_top"] = (G["set"] == (top_unc.iloc[0]["set"] if len(top_unc) else "")) & (G["stage"] == "screen")
    G["chosen_reason"] = np.where(G["chosen"], chosen_reason, "")
    G = pd.concat([G, M], ignore_index=True, sort=False)
    G["chosen"] = G["chosen"].eq(True)
    G["eligible"] = G["eligible"].astype("boolean") if "eligible" in G else np.nan
    lead = ["kind", "set", "map", "input", "method", "knn", "param", "seed_base", "stage", "chosen",
            "is_current_default", "is_brieflow_recipe", "eligible", "guard_reason", "combined_dev",
            "combined_heldout", "combined_dev_mean", "combined_dev_sd", "combined_heldout_mean",
            "combined_heldout_sd", "pairs_dev", "sets_dev", "f1_dev", "pairs_heldout", "sets_heldout", "f1_heldout",
            "precision_dev", "recall_dev", "precision_heldout", "recall_heldout",
            "null_same_cluster", "clusters", "assigned_share", "largest_share", "size_median", "clusters_15_150",
            "tiny_clusters", "pair_auc_dev", "pair_auc_heldout", "map_score_dev", "secondary_score",
            "trustworthiness_10", "trustworthiness_30", "continuity_10", "continuity_30", "knn10_preserved",
            "seconds", "skipped_reason", "sampled", "parascape_set", "is_e24_default"]
    lead = [c for c in lead if c in G]
    G = G[lead + [c for c in G.columns if c not in lead]]
    G.to_csv(os.path.join(d, "hyperparameter_grid.csv"), index=False, float_format="%.6g")

    def row_dict(df, **q):
        """The first row of ``df`` matching every ``column=value`` in ``q``, as a dict; None if none matches."""
        m = np.ones(len(df), bool)
        for k, v in q.items():
            m &= (df[k] == v).to_numpy()
        return df[m].iloc[0].dropna().to_dict() if m.any() else None
    info = {
        "chosen": {"set": chosen_set, "input": chosen_item["input"], "method": chosen_item["method"],
                   "knn": chosen_item["knn"], "parameter": chosen_item["param"], "reason": chosen_reason,
                   "row": row_dict(G, set=chosen_set, chosen=True)},
        "chosen_map": ({"map": chosen_map, "input": map_meta[chosen_map]["input"],
                        "method": map_meta[chosen_map]["method"], "params": map_meta[chosen_map]["params"],
                        "row": row_dict(G, kind="map", map=chosen_map)} if chosen_map is not None else None),
        "base": {"set": base_set, "row": row_dict(G, set=base_set, stage="consensus", seed_base=seed)},
        "brieflow": ({"set": brief_set, "row": row_dict(G, set=brief_set, stage="consensus", seed_base=seed)}
                     if brief_set else None),
        "default": ({"set": default_set, "row": row_dict(G, set=default_set, stage="consensus", seed_base=seed)}
                    if default_set else None),
        "guard": {"max_largest": cfg["max_largest"], "f1_keep": cfg["f1_keep"]},
        "map_auc_tie": MAP_AUC_TIE,
        "budget": {"minutes": budget_minutes, "projected_minutes": projected, "drops": drops},
        "sample": {"genes": int(n_all), "searched_on": int(n), "sampled": bool(sampled)},
        "seed": seed, "versions": _versions(), "available": avail,
        "coverage": kb.coverage(), "elapsed_seconds": round(time.time() - t_start, 1),
        "skipped": {**unavailable(list(cfg["methods"]) + list(cfg["maps"])),
                    **{f"input {i}": "not built" for i in cfg["missing_inputs"]}},
        "notes": notes,
    }
    if record:
        info["record"] = record
    _jsave(os.path.join(d, "chosen.json"), info)
    labels_out = np.asarray(p_chosen)
    pd.DataFrame({"gene": names, "cluster": labels_out,
                  "confidence": conf_chosen if conf_chosen is not None and len(conf_chosen) == len(labels_out)
                  else np.nan}).to_csv(os.path.join(d, "partition_chosen.csv"), index=False)
    if Y_chosen is not None:
        pd.DataFrame({"gene": names, "x": Y_chosen[:, 0], "y": Y_chosen[:, 1], "cluster": labels_out}).to_csv(
            os.path.join(d, "map_chosen.csv"), index=False)
    _mark(d, "search")
    log(f"cluster search: chose {chosen_set} (combined {_g(best_row.get('combined_dev_mean', best_row.get('combined_dev')))}"
        f" vs default 1; largest cluster {_g(best_row.get('largest_share'))}); map {chosen_map}")
    return {"grid": G, "info": info, "chosen_set": chosen_set, "chosen_map": chosen_map, "partition": labels_out,
            "coords": None if Y_chosen is None else np.asarray(Y_chosen), "out_dir": d}


def _parascape_key(r) -> str:
    """ParaScape's name of a grid row (``input__method__k__r__s`` with its input and method names), "" for maps
    and skipped rows."""
    if r.get("kind") not in ("clustering", "control") or not isinstance(r.get("method"), str) \
            or r.get("param") is None or (isinstance(r.get("param"), float) and not np.isfinite(r["param"])):
        return ""
    try:
        seed = int(r.get("seed_base", 0)) if r.get("seed_base") is not None and np.isfinite(r.get("seed_base")) else 0
        return (f"{PARASCAPE_INPUT.get(r['input'], r['input'])}__{PARASCAPE_METHOD.get(r['method'], r['method'])}"
                f"__k{int(r['knn'])}__r{float(r['param']):g}__s{seed}")
    except (TypeError, ValueError, KeyError):
        return ""


def _g(x):
    """A number to three decimals, or ``n/a``."""
    try:
        return f"{float(x):.3f}"
    except Exception:
        return "n/a"


def figure_hyperparameter_search(grid: pd.DataFrame, coords=None, labels=None, path=None):
    """Supplementary figure of the search (A4 width, 8 pt): A combined development score against the largest
    cluster with the guard line; B held-out pairs/sets/F1 of chosen, default, Brieflow recipe and unconstrained top;
    C best eligible combined score per method; D held-out pair AUROC of the best map per method (by map score;
    chosen map dark, trustworthiness at k 30 as diamonds); E the chosen map coloured by the chosen clusters. Returns the matplotlib Figure; with ``path`` writes .png and .pdf.

    :param grid: the hyperparameter_grid table.
    """
    import matplotlib
    from matplotlib.figure import Figure
    rc = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
          "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
    with matplotlib.rc_context(rc):
        return _draw_figure(Figure, matplotlib, grid, coords, labels, path)


def _draw_figure(Figure, matplotlib, grid, coords, labels, path):
    """Draw the hyperparameter search figure (screen, consensus and map panels) and save it to ``path``.

    It writes with ``Figure.savefig`` rather than ``spacr.plot.save_figure``:
    this module is standalone (item 1123) and may not import spaCR.
    """
    G = grid
    clus = G[(G["kind"] == "clustering")]
    screen = clus[(clus["stage"] == "screen") & clus["largest_share"].notna()]
    cons = clus[clus["stage"].isin(["consensus", "final"])]
    palette = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756", "#72b7b2", "#9d755d", "#bab0ac"]
    methods = [m for m in METHODS if m in set(screen["method"])] or sorted(set(screen["method"]))
    col = {m: palette[i % len(palette)] for i, m in enumerate(methods)}
    fig = Figure(figsize=(8.27, 9.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.25], hspace=0.55, wspace=0.35, left=0.09, right=0.98,
                          top=0.96, bottom=0.06)
    ax = fig.add_subplot(gs[0, 0])
    ax.set_title("A  combined development score against the largest cluster", loc="left")
    for m in methods:
        s = screen[screen["method"] == m]
        ax.scatter(s["largest_share"], s["combined_dev"], s=10, alpha=0.6, color=col[m], label=m, linewidths=0)
    for flag, color in (("is_current_default", "0.35"), ("is_brieflow_recipe", "0.6")):
        s = screen[screen[flag].eq(True)] if flag in screen else screen.iloc[0:0]
        ax.scatter(s["largest_share"], s["combined_dev"], s=34, facecolors="none", edgecolors=color, linewidths=1.2)
    ch = cons[cons["chosen"].eq(True)]
    ax.scatter(ch["largest_share"], ch["combined_dev"] if "combined_dev" in ch else [], s=70, facecolors="none",
               edgecolors="black", linewidths=1.4)
    ax.axvline(MAX_LARGEST, color="0.4", lw=0.8, ls="--")
    ax.set_xlabel("largest cluster (share of genes)")
    ax.set_ylabel("combined score (default = 1)")
    ax.legend(frameon=False, ncol=2, loc="upper right", handletextpad=0.2, columnspacing=0.8)
    ax = fig.add_subplot(gs[0, 1])
    ax.set_title("B  held-out scores", loc="left")
    picks = []
    unc = screen.sort_values("combined_dev", ascending=False).head(1)
    for label, rows in (("chosen", ch), ("default", cons[cons["is_current_default"].eq(True)]),
                        ("Brieflow", cons[cons["is_brieflow_recipe"].eq(True)]), ("unconstrained top", unc)):
        if len(rows):
            picks.append((label, rows.iloc[0]))
    metrics = [("pairs_heldout", "pairs"), ("sets_heldout", "sets"), ("f1_heldout", "F1")]
    w = 0.8 / max(len(picks), 1)
    shades = ["black", "0.5", "0.7", "#e45756"]
    for i, (label, r) in enumerate(picks):
        vals = [r.get(f"{c}_mean", r.get(c, np.nan)) for c, _ in metrics]
        sds = [r.get(f"{c}_sd", np.nan) for c, _ in metrics]
        ax.bar(np.arange(len(metrics)) + i * w, vals, w * 0.9, yerr=[0 if not np.isfinite(s) else s for s in sds],
               color=shades[i % len(shades)], alpha=0.6, label=label, error_kw={"lw": 0.8})
    ax.set_xticks(np.arange(len(metrics)) + w * (len(picks) - 1) / 2)
    ax.set_xticklabels([m[1] for m in metrics])
    ax.set_ylabel("held-out score")
    ax.legend(frameon=False)
    ax = fig.add_subplot(gs[1, 0])
    ax.set_title("C  best eligible set per method", loc="left")
    el = screen[screen["eligible"].eq(True)]
    best = el.sort_values("combined_dev").groupby("method").tail(1).sort_values("combined_dev")
    ax.barh(best["method"], best["combined_dev"], color=[col.get(m, "0.5") for m in best["method"]], alpha=0.6)
    ax.set_xlabel("combined development score")
    ax = fig.add_subplot(gs[1, 1])
    ax.set_title("D  held-out pair AUROC of the best map per method", loc="left")
    maps = G[(G["kind"] == "map") & G["pair_auc_dev"].notna()]
    if len(maps):
        if "best_of_method" in maps and maps["best_of_method"].eq(True).any():
            bm = maps[maps["best_of_method"].eq(True)].sort_values("pair_auc_heldout")
        else:
            bm = maps.sort_values("pair_auc_dev").groupby("method").tail(1).sort_values("pair_auc_heldout")
        chosen = bm["chosen"].eq(True).to_numpy() if "chosen" in bm else np.zeros(len(bm), bool)
        ax.barh(bm["method"], bm["pair_auc_heldout"], color=["black" if c else "#4c78a8" for c in chosen],
                alpha=0.6)
        if "trustworthiness_30" in bm:
            ax.scatter(bm["trustworthiness_30"], bm["method"], marker="D", s=14, color="black",
                       label="trustworthiness (k 30)")
            ax.legend(frameon=False, loc="lower right")
        ax.axvline(0.5, color="0.4", lw=0.8, ls="--")
    ax.set_xlabel("AUROC of known partners")
    ax = fig.add_subplot(gs[2, :])
    ax.set_title("E  chosen map coloured by the chosen clusters", loc="left")
    if coords is not None:
        c = np.asarray(coords)
        lab = np.zeros(len(c), int) if labels is None else np.asarray(labels)
        cmap = matplotlib.colormaps["tab20"]
        ax.scatter(c[:, 0], c[:, 1], s=3, c=[cmap(int(x) % 20) if x >= 0 else (0.8, 0.8, 0.8, 1) for x in lab],
                   linewidths=0, alpha=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    if path:
        base = os.path.splitext(path)[0]
        fig.savefig(base + ".png", dpi=200)
        fig.savefig(base + ".pdf")
    return fig
