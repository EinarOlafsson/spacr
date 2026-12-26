"""Gene clusters of an optical pooled screen and their benchmarks.

Gene profiles are embedded (standardised, PCA to 99 % of the variance),
turned into a PHATE diffusion graph (k = 10 nearest neighbours, cosine
distance) and split into clusters with Leiden community detection. A sweep of
Leiden resolutions finds the one whose cluster count is closest to a target.
This is the clustering Funk et al. 2022 and Brieflow (Cheeseman lab,
``workflow/lib/cluster``, MIT licence) report; the code here is a clean
reimplementation of that published method, not a copy.

Every clustering is scored the way Brieflow scores it:

* **CORUM % and KEGG %**, the share of clusters with at least one enriched
  group: a two-sided Fisher exact test for every group in every cluster,
  Benjamini-Hochberg within the cluster, enriched at FDR < 0.05. The
  background is every clustered row, non-targeting rows included. Two
  variants are reported: ``may2025`` counts every member of a group
  (Brieflow's release of May 2025, which reproduces Funk et al.'s 24.3 % and
  13.5 %) and ``head`` only the members in the background (Brieflow's
  current code).
* **STRING precision and recall** of the gene pairs that share a cluster.
* **STRING AUPRC**: every gene pair ranked by the cosine of the two
  profiles, which needs no clustering at all.
* **ARI** against a reference clustering, such as Funk et al.'s.

Controls: the same pipeline on PCA columns permuted independently (the
shuffled-PC control), k-means on the same components at the same cluster
count (a baseline that shows how much the enrichment share depends on
cluster sizes alone), and a gene-label shuffle for the AUPRC.

:func:`consensus_clustering` repeats the clustering on bootstrap samples of
genes and of the guides within each gene, with its own seed and resolution
each time; :func:`co_membership` turns the runs into the probability that
two genes share a cluster.

:func:`guide_bootstrap_consensus` (item 928) clusters guide bootstraps of
the gene profile with PHATE + Leiden at a matched cluster count and cuts
their co-clustering matrix into one partition in which every gene has a
cluster. :func:`paired_replicate_test` (item 929) compares two clusterings
over paired guide-bootstrap replicates, with a two-level (replicates x
units) bootstrap interval and a p-value from the same draws (item 1151;
complexes are resampled as complexes, pairs by gene, item 1151b; the
exact sign-flip p with the genes fixed is kept as a secondary column), after
the jitter-null
:func:`calibration_gate` has checked its false-positive rate.

PHATE (``phate``), Leiden (``leidenalg``) and ``igraph`` are optional: they
are the ``clustering`` extra, ``pip install "spacr[clustering]"``. Only the
PHATE + Leiden steps need them. The benchmark files (CORUM, KEGG and STRING
tables in Brieflow's format) are the user's own: spaCR does not ship them.
"""
from __future__ import annotations

import os
from functools import lru_cache, partial
from importlib import import_module
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .ops_settings import ops_setting
from .project_layout import reports_dir as _reports_dir

#: The message when the clustering extra is missing.
CLUSTERING_MISSING_MESSAGE = (
    "PHATE + Leiden clustering needs the optional packages phate, leidenalg "
    "and igraph. Install them with:  pip install \"spacr[clustering]\"")

#: The Leiden resolutions the plate A pilot swept.
DEFAULT_RESOLUTIONS = (5, 10, 12, 15, 16, 17, 18, 20, 22)


def _optional(module: str):
    """Import one of the clustering extra's modules, or explain how to get it."""
    try:
        return import_module(module)
    except ImportError as exc:
        raise ImportError(CLUSTERING_MISSING_MESSAGE) from exc


def _is_control(names: Sequence[str], prefix: str) -> np.ndarray:
    """True for every name that starts with the control prefix (any case)."""
    return pd.Series(np.asarray(names, dtype=object)).astype(str).str.lower().str.startswith(
        prefix.lower()).to_numpy()


def read_benchmark(path: str) -> pd.DataFrame:
    """Read a benchmark table in Brieflow's format.

    :param path: a tab-separated file. Group tables (CORUM, KEGG) have
        ``gene_name`` and ``group`` columns; the STRING pair table has
        ``gene_name`` and ``pair``.
    :returns: the table.
    :raises ValueError: when neither ``group`` nor ``pair`` is present.
    """
    from .tabular import read_table

    table = read_table(path, sep="\t", report=None)
    if "gene_name" not in table or not ({"group", "pair"} & set(table.columns)):
        raise ValueError(
            f"{path} is not a benchmark table: it needs gene_name and either "
            f"group or pair columns; it has {list(table.columns)}")
    return table


def benchmark_rows(genes: pd.DataFrame, guides: pd.DataFrame,
                   features: Sequence[str], *, min_cells: int = 10,
                   control_prefix: str = "nontargeting") -> pd.DataFrame:
    """The rows Brieflow clusters: targeting genes plus every control guide.

    :param genes: the gene table (``gene``, ``n_cells`` and ``features``).
    :param guides: the guide table (``guide``, ``gene``, ``n_cells``, ...).
    :param features: the profile columns.
    :param min_cells: rows with this many cells or fewer are left out.
    :param control_prefix: the control gene prefix.
    :returns: ``gene, n_cells, <features>``; each control guide is its own
        row, named ``<prefix>_<guide>``.
    """
    nt = guides[_is_control(guides["gene"], control_prefix)].copy()
    nt["gene"] = f"{control_prefix}_" + nt["guide"].astype(str)
    targeting = genes[~_is_control(genes["gene"], control_prefix)]
    columns = ["gene", "n_cells", *features]
    table = pd.concat([targeting[columns], nt[columns]], ignore_index=True)
    return table[table["n_cells"] > min_cells].reset_index(drop=True)


def embed_profiles(frame: pd.DataFrame, features: Sequence[str], *,
                   variance: float = 0.99, seed: int = 0
                   ) -> Tuple[np.ndarray, int, int]:
    """Standardise the profiles and keep the PCs holding ``variance``.

    :param frame: one row per gene.
    :param features: the profile columns.
    :param variance: the share of variance kept.
    :param seed: the PCA seed.
    :returns: ``(components, n_components, n_features_used)``. Columns with
        5 % or more missing values are dropped, other gaps take the column
        median, and constant columns are dropped.
    """
    from .ops_reference import _GeneEmbedding

    fitted = _GeneEmbedding(frame[list(features)].to_numpy(float), variance, seed,
                            rows_from="transform")
    return fitted.rows, int(fitted.pca.n_components_), int(fitted.keep.sum())


def shuffle_columns(components: np.ndarray, seed: Any = 0) -> np.ndarray:
    """Permute every column independently: the shuffled-PC control.

    :param components: one row per gene.
    :param seed: the permutation seed, or a ``numpy.random.Generator`` to
        draw from (it is advanced).
    :returns: a copy whose columns keep their values but lose their rows.
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    out = components.copy()
    for j in range(out.shape[1]):
        out[:, j] = rng.permutation(out[:, j])
    return out


def phate_leiden(components: np.ndarray, resolutions: Iterable[float], *,
                 knn: int = 10, metric: str = "cosine", seed: int = 42,
                 n_jobs: int = 1) -> Dict[float, np.ndarray]:
    """Leiden clusters of the PHATE diffusion graph, one per resolution.

    :param components: one row per gene.
    :param resolutions: Leiden resolution parameters.
    :param knn: PHATE's nearest neighbours.
    :param metric: PHATE's distance.
    :param seed: the PHATE and Leiden seed.
    :param n_jobs: PHATE's worker count.
    :returns: ``{resolution: labels}``.
    :raises ImportError: when the ``clustering`` extra is not installed.

    The graph is PHATE's diffusion operator made symmetric, ``(P + P.T) / 2``;
    Leiden optimises the RB configuration model on it with
    ``n_iterations=-1`` (until it stops improving).
    """
    graph, weights = _phate_graph(components, metric, seed=seed, knn=knn, n_jobs=n_jobs)
    graph.es["weight"] = weights.tolist()
    resolutions = list(resolutions)
    found = leiden_partitions(graph, resolutions, [seed])
    return {resolution: found[(int(seed), resolution)] for resolution in resolutions}


def _phate_graph(x: np.ndarray, knn_dist: str, *, seed: int, knn: int, n_jobs: int):
    """The diffusion operator of PHATE on ``x``, made symmetric, as an unweighted igraph graph.

    The one PHATE graph of :func:`phate_leiden`, :func:`gene_graph` and
    :func:`fused_phate_graph`: ``(P + P.T) / 2`` of the PHATE ``diff_op``,
    one undirected edge per nonzero upper-triangle entry.

    :param x: the rows PHATE is fitted on (a precomputed distance matrix
        when ``knn_dist`` is ``'precomputed_distance'``).
    :param knn_dist: the PHATE ``knn_dist``.
    :param seed: the PHATE seed.
    :param knn: the PHATE neighbours.
    :param n_jobs: the PHATE worker count.
    :returns: ``(graph, weights)``: the graph without weights, and the edge
        weights in edge order, for the caller to set.
    :raises ImportError: when the ``clustering`` extra is not installed.
    """
    from scipy.sparse import coo_matrix

    phate = _optional("phate")
    igraph = _optional("igraph")
    model = phate.PHATE(random_state=seed, n_jobs=n_jobs, knn=knn, knn_dist=knn_dist,
                        verbose=False)
    model.fit(x)
    w = model.graph.diff_op
    w = (w + w.T) / 2
    w = w.tocoo() if hasattr(w, "tocoo") else coo_matrix(w)
    upper = w.row < w.col
    graph = igraph.Graph(n=x.shape[0], edges=list(zip(w.row[upper], w.col[upper])),
                         directed=False)
    return graph, w.data[upper]


def _fisher_p(a: int, k: int, n: int, *, n_background: int) -> float:
    """The Fisher exact p-value of one cluster against one group.

    :param a: genes both in the cluster and in the group.
    :param k: genes in the group.
    :param n: genes in the cluster.
    :param n_background: genes in the background.
    :returns: the two-sided Fisher exact p-value of the 2x2 table.
    """
    from scipy.stats import fisher_exact

    b, c = k - a, n - a
    return fisher_exact([[a, b], [c, max(n_background - (a + b + c), 0)]])[1]


def group_enrichment(groups: pd.DataFrame, genes: Sequence[str], clusters: np.ndarray, *,
                     restrict: bool = True, control_prefix: str = "nontargeting"
                     ) -> Tuple[float, pd.DataFrame]:
    """The share of clusters enriched for at least one group.

    :param groups: ``gene_name, group`` rows (CORUM or KEGG).
    :param genes: the clustered row names, controls included.
    :param clusters: one label per row.
    :param restrict: True keeps only the group members in the background
        (Brieflow's current ``head`` code); False counts every member
        (Brieflow's May 2025 release, the ``may2025`` variant).
    :param control_prefix: control rows are background, never cluster
        members.
    :returns: ``(share, table)``; the table has one row per cluster with
        its size, the number of enriched groups and up to ten of them.
    """
    from .multiple_testing import adjust_p_values

    background = set(genes)
    keep = ~_is_control(genes, control_prefix)
    members = {g: (set(d.gene_name) & background if restrict else set(d.gene_name))
               for g, d in groups.groupby("group")}
    members = {g: s for g, s in members.items() if s}
    names = list(members)
    sizes = np.array([len(members[n]) for n in names])
    n_background = len(background)

    fisher = lru_cache(maxsize=None)(partial(_fisher_p, n_background=n_background))

    table = []
    frame = pd.DataFrame({"gene": np.asarray(genes)[keep], "cluster": np.asarray(clusters)[keep]})
    for cluster, d in frame.groupby("cluster"):
        in_cluster = set(d.gene)
        n = len(in_cluster)
        overlap = [len(in_cluster & members[name]) for name in names]
        p = np.array([fisher(int(a), int(k), n) for a, k in zip(overlap, sizes)])
        q = adjust_p_values(p, "fdr_bh")[0]
        enriched = [names[i] for i in np.flatnonzero(q < 0.05)]
        table.append({"cluster": int(cluster), "n_genes": n, "n_enriched": len(enriched),
                      "enriched": "; ".join(enriched[:10])})
    table = pd.DataFrame(table, columns=["cluster", "n_genes", "n_enriched", "enriched"])
    return (float((table.n_enriched > 0).mean()) if len(table) else 0.0), table


def string_positives(pairs: pd.DataFrame) -> Set[Tuple[str, str]]:
    """The STRING gene pairs, each as an ordered ``(a, b)`` with ``a < b``.

    :param pairs: ``gene_name, pair`` rows of the STRING benchmark.
    :returns: the set of pairs.
    """
    positives: Set[Tuple[str, str]] = set()
    for _, d in pairs.groupby("pair"):
        u = sorted(d.gene_name.unique())
        positives |= {(u[i], u[j]) for i in range(len(u)) for j in range(i + 1, len(u))}
    return positives


def string_cluster_pairs(positives: Set[Tuple[str, str]], genes: Sequence[str],
                         clusters: np.ndarray, *, control_prefix: str = "nontargeting"
                         ) -> Dict[str, float]:
    """STRING precision and recall of the pairs that share a cluster.

    :param positives: :func:`string_positives`.
    :param genes: the clustered row names.
    :param clusters: one label per row.
    :param control_prefix: control rows are left out.
    :returns: ``precision, recall, f1, tp, fp, fn``. Recall counts only the
        STRING pairs with both genes clustered.
    """
    keep = ~_is_control(genes, control_prefix)
    g = np.asarray(genes)[keep]
    c = np.asarray(clusters)[keep]
    tp = fp = 0
    for cluster in np.unique(c):
        m = sorted(g[c == cluster])
        for i in range(len(m)):
            for j in range(i + 1, len(m)):
                if (m[i], m[j]) in positives:
                    tp += 1
                else:
                    fp += 1
    gene_cluster = dict(zip(g, c))
    fn = sum(1 for a, b in positives
             if a in gene_cluster and b in gene_cluster and gene_cluster[a] != gene_cluster[b])
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "tp": tp, "fp": fp, "fn": fn}


def string_auprc(components: np.ndarray, genes: Sequence[str],
                 positives: Set[Tuple[str, str]], *, shuffle_seed: Optional[int] = None,
                 control_prefix: str = "nontargeting", curve_points: int = 400
                 ) -> Tuple[float, float, pd.DataFrame]:
    """Area under the STRING precision-recall curve of profile cosines.

    :param components: one row per gene.
    :param genes: the row names; control rows are left out.
    :param positives: :func:`string_positives`.
    :param shuffle_seed: shuffle the gene labels with this seed first (the
        control); None scores the real labels.
    :param control_prefix: the control prefix.
    :param curve_points: points kept on the returned curve.
    :returns: ``(auprc, base_rate, curve)``. Every gene pair is ranked by
        the cosine of its two profiles; the base rate is the share of pairs
        that are STRING pairs, which a random ranking scores.
    """
    from sklearn.metrics import average_precision_score

    keep = ~_is_control(genes, control_prefix)
    x = np.asarray(components)[keep]
    g = np.asarray(genes)[keep]
    if shuffle_seed is not None:
        g = np.random.default_rng(shuffle_seed).permutation(g)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    upper = np.triu_indices(len(g), 1)
    scores = (x @ x.T)[upper]
    a, b = g[upper[0]], g[upper[1]]
    labels = np.fromiter(((min(p, q), max(p, q)) in positives for p, q in zip(a, b)), bool,
                         len(scores))
    labels = labels[np.argsort(-scores, kind="stable")]
    tp = np.cumsum(labels)
    rank = np.arange(1, len(labels) + 1)
    ap = float(average_precision_score(labels, -np.arange(len(labels))))
    pick = np.unique(np.r_[np.geomspace(1, len(labels), curve_points).astype(int) - 1,
                           len(labels) - 1])
    curve = pd.DataFrame({"rank": rank[pick], "precision": (tp / rank)[pick],
                          "recall": (tp / max(labels.sum(), 1))[pick]})
    return ap, float(labels.mean()), curve


def score_clusters(name: str, genes: Sequence[str], clusters: np.ndarray, *,
                   corum: pd.DataFrame, kegg: pd.DataFrame,
                   positives: Set[Tuple[str, str]],
                   control_prefix: str = "nontargeting") -> Dict[str, Any]:
    """One benchmark row: cluster count, CORUM %, KEGG % and STRING P/R.

    :param name: the row's label.
    :param genes: the clustered row names.
    :param clusters: one label per row.
    :param corum: CORUM groups (:func:`read_benchmark`).
    :param kegg: KEGG groups.
    :param positives: :func:`string_positives`.
    :param control_prefix: the control prefix.
    :returns: ``profile, clusters, genes, CORUM_pct_enriched_head,
        CORUM_pct_enriched_may2025, KEGG_..., STRING_precision,
        STRING_recall, STRING_f1, STRING_tp, STRING_fp, STRING_fn``.
    """
    clusters = np.asarray(clusters)
    keep = ~_is_control(genes, control_prefix)
    row: Dict[str, Any] = {"profile": name, "clusters": int(len(np.unique(clusters[keep]))),
                           "genes": int(keep.sum())}
    for label, groups in (("CORUM", corum), ("KEGG", kegg)):
        for restrict, tag in ((True, "head"), (False, "may2025")):
            share, _ = group_enrichment(groups, genes, clusters, restrict=restrict,
                                        control_prefix=control_prefix)
            row[f"{label}_pct_enriched_{tag}"] = round(100 * share, 1)
    pairs = string_cluster_pairs(positives, genes, clusters, control_prefix=control_prefix)
    row.update({f"STRING_{k}": (round(v, 4) if isinstance(v, float) else v)
                for k, v in pairs.items()})
    return row


def closest_resolution(counts: Mapping[float, int], target: int) -> float:
    """The resolution whose cluster count is closest to ``target``.

    :param counts: ``{resolution: cluster count}``.
    :param target: the wanted cluster count.
    :returns: the resolution; ties go to the one listed first.
    """
    return min(counts, key=lambda r: abs(counts[r] - target))


def search_resolution_to_target(cluster_fn, counts: Mapping[float, int], target: int, *,
                                max_steps: int = 16, factor: float = 2.0, refine: int = 6
                                ) -> Tuple[Dict[float, np.ndarray], Dict[str, Any]]:
    """Extend a resolution list until it brackets a target cluster count (item 1135).

    A target inside the counts already known changes nothing. A target
    outside them used to take the edge resolution without a word; here the
    resolution is multiplied (target above the counts) or divided (below) by
    ``factor`` until the count passes the target, then bisected on a log scale
    inside the bracket, ``refine`` times at most, stopping at exactly
    ``target``. The total number of new clusterings is capped by
    ``max_steps``.

    :param cluster_fn: ``resolution -> (labels, count)``.
    :param counts: ``{resolution: cluster count}`` already known.
    :param target: the wanted cluster count.
    :param max_steps: the most new clusterings.
    :param factor: the geometric step of the extension.
    :param refine: the most bisection steps once bracketed.
    :returns: ``(new, info)``: ``{resolution: (labels, count)}`` of every new
        clustering, and ``info`` with ``resolution_bracketed``,
        ``reached_resolution``, ``reached_count``, ``target`` and ``steps``.
        A warning is raised when the target is still not bracketed.
    """
    import warnings

    known = {float(r): int(c) for r, c in counts.items()}
    new: Dict[float, Any] = {}
    steps = 0

    def probe(r: float) -> int:
        """Cluster at resolution ``r``, remember the labels and return the cluster count."""
        nonlocal steps
        steps += 1
        labels, count = cluster_fn(r)
        new[r] = (labels, int(count))
        known[r] = int(count)
        return int(count)

    target = int(target)
    bracketed = min(known.values()) <= target <= max(known.values())
    if not bracketed and known:
        up = max(known.values()) < target
        r = (max(known) if up else min(known))
        while steps < int(max_steps):
            r = r * factor if up else r / factor
            count = probe(r)
            if (count >= target) if up else (count <= target):
                bracketed = True
                break
        if bracketed:
            ordered = sorted(known)
            pair = [(x, y) for x, y in zip(ordered, ordered[1:])
                    if (known[x] - target) * (known[y] - target) <= 0]
            lo, hi = (pair[-1] if up else pair[0]) if pair else (ordered[0], ordered[-1])
            for _ in range(int(refine)):
                if steps >= int(max_steps) or target in (known[lo], known[hi]):
                    break
                mid = float(np.sqrt(lo * hi))
                if mid in known:
                    break
                count = probe(mid)
                if (count - target) * (known[lo] - target) > 0:
                    lo = mid
                else:
                    hi = mid
    best = closest_resolution(known, target) if known else None
    info = {"resolution_bracketed": bool(bracketed), "target": target, "steps": steps,
            "reached_resolution": best, "reached_count": known[best] if known else None}
    if not bracketed:
        warnings.warn(f"the Leiden resolution search did not reach {target} clusters: "
                      f"the closest count is {info['reached_count']} at resolution "
                      f"{best:g} after {steps} extension steps", RuntimeWarning, stacklevel=2)
    return new, info


def adjusted_rand_vs(reference: pd.DataFrame, genes: Sequence[str], clusters: np.ndarray, *,
                     null_draws: int = 200, seed: Any = 0) -> Dict[str, float]:
    """Adjusted Rand index of a clustering against a reference clustering.

    :param reference: ``gene, cluster`` rows, such as Funk et al.'s
        published interphase clusters.
    :param genes: the clustered row names.
    :param clusters: one label per row.
    :param null_draws: label shuffles for the control.
    :param seed: the shuffle seed, or a ``numpy.random.Generator``.
    :returns: ``ari``, ``ari_shuffled_p95`` and ``genes`` (the genes in both).
    """
    from sklearn.metrics import adjusted_rand_score

    merged = pd.DataFrame({"gene": genes, "c": clusters}).merge(
        reference[["gene", "cluster"]], on="gene")
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    ari = adjusted_rand_score(merged["cluster"], merged["c"])
    null = [adjusted_rand_score(merged["cluster"], rng.permutation(merged["c"]))
            for _ in range(null_draws)]
    return {"ari": float(ari), "ari_shuffled_p95": float(np.percentile(null, 95)) if null else 0.0,
            "genes": int(len(merged))}


def benchmark_clusters(table: pd.DataFrame, features: Sequence[str], *,
                       corum: pd.DataFrame, kegg: pd.DataFrame, string: pd.DataFrame,
                       resolutions: Sequence[float] = DEFAULT_RESOLUTIONS,
                       target: int = 251, seed: int = 42,
                       reference: Optional[pd.DataFrame] = None,
                       baselines: Sequence[int] = (222, 251), label: str = "spaCR",
                       control_prefix: str = "nontargeting", n_jobs: int = 1,
                       shuffles: int = 5) -> Dict[str, Any]:
    """The plate A pilot's cluster benchmark, from one profile table.

    :param table: :func:`benchmark_rows` output.
    :param features: the profile columns.
    :param corum: CORUM groups.
    :param kegg: KEGG groups.
    :param string: the STRING pair table.
    :param resolutions: the Leiden resolution sweep.
    :param target: the cluster count the headline resolution is chosen for.
    :param seed: the PHATE and Leiden seed.
    :param reference: an optional ``gene, cluster`` reference clustering,
        scored on the same genes and used for the ARI.
    :param baselines: extra k-means cluster counts besides the headline
        count; counts that are not below the number of rows are skipped.
    :param label: the profile name in the table.
    :param control_prefix: the control prefix.
    :param n_jobs: PHATE's worker count.
    :param shuffles: gene-label shuffles for the AUPRC control.
    :returns: ``{"table", "summary", "assignments", "curve", "components"}``:
        the benchmark rows (every resolution, its shuffled-PC control, the
        k-means baseline and its control, the reference), a summary, the
        cluster labels per resolution, the STRING precision-recall curve
        and the embedded components.
    :raises ImportError: when the ``clustering`` extra is not installed.
    """
    from sklearn.cluster import KMeans

    components, n_components, n_features = embed_profiles(table, features)
    names = table["gene"].to_numpy()
    positives = string_positives(string)
    real = phate_leiden(components, resolutions, seed=seed, n_jobs=n_jobs)
    rng = np.random.default_rng(0)
    shuffled = shuffle_columns(components, seed=rng)
    control = phate_leiden(shuffled, resolutions, seed=seed, n_jobs=n_jobs)
    rows = []
    kwargs = {"corum": corum, "kegg": kegg, "positives": positives,
              "control_prefix": control_prefix}
    targeting = ~_is_control(names, control_prefix)
    for r in resolutions:
        rows.append(dict(score_clusters(label, names, real[r], **kwargs), resolution=r,
                         method="PHATE+Leiden"))
        rows.append(dict(score_clusters(f"{label} shuffled PCs (control)", names, control[r],
                                        **kwargs), resolution=r, method="PHATE+Leiden"))
    counts = {r: int(len(np.unique(real[r][targeting]))) for r in resolutions}

    def _cluster_one(r):
        """PHATE+Leiden labels at resolution ``r`` and their count among targeting genes."""
        labels = phate_leiden(components, [r], seed=seed, n_jobs=n_jobs)[r]
        return labels, len(np.unique(labels[targeting]))

    extra, search = search_resolution_to_target(_cluster_one, counts, target)
    if extra:
        resolutions = list(resolutions) + sorted(extra)
        for r in sorted(extra):
            real[r] = extra[r][0]
            counts[r] = extra[r][1]
        control.update(phate_leiden(shuffled, sorted(extra), seed=seed, n_jobs=n_jobs))
        for r in sorted(extra):
            rows.append(dict(score_clusters(label, names, real[r], **kwargs), resolution=r,
                             method="PHATE+Leiden"))
            rows.append(dict(score_clusters(f"{label} shuffled PCs (control)", names, control[r],
                                            **kwargs), resolution=r, method="PHATE+Leiden"))
    best = closest_resolution(counts, target)
    for k in sorted(k for k in {counts[best], *baselines} if 1 < k < len(table)):
        km = KMeans(k, n_init=4, random_state=0).fit_predict(components)
        rows.append(dict(score_clusters(f"{label} k-means baseline", names, km, **kwargs),
                         resolution=None, method=f"k-means k={k}"))
        km = KMeans(k, n_init=4, random_state=0).fit_predict(shuffled)
        rows.append(dict(score_clusters(f"{label} k-means shuffled PCs (control)", names, km,
                                        **kwargs), resolution=None, method=f"k-means k={k}"))
    summary: Dict[str, Any] = {"rows_clustered": int(len(table)), "genes": int(targeting.sum()),
                               "pcs": n_components, "features_used": n_features,
                               "cluster_counts": counts, "headline_resolution": best,
                               "seed": seed, "resolution_bracketed": search["resolution_bracketed"],
                               "reached_count": counts[best],
                               "resolutions_added": sorted(extra)}
    if reference is not None:
        ref = reference[reference["gene"].isin(set(names))]
        rows.append(dict(score_clusters("reference clusters (same genes)",
                                        ref["gene"].to_numpy(), ref["cluster"].to_numpy(),
                                        **kwargs), resolution=None, method="reference"))
        ari = adjusted_rand_vs(reference, names, real[best], seed=rng)
        summary.update({"reference_ARI": round(ari["ari"], 4),
                        "reference_ARI_shuffled_p95": round(ari["ari_shuffled_p95"], 4)})
    ap, base, curve = string_auprc(components, names, positives, control_prefix=control_prefix)
    shuffled_ap = [string_auprc(components, names, positives, shuffle_seed=s,
                                control_prefix=control_prefix)[0] for s in range(shuffles)]
    summary.update({"string_AUPRC_cosine": round(ap, 5),
                    "string_AUPRC_shuffled_mean": round(float(np.mean(shuffled_ap)), 5)
                    if shuffled_ap else None,
                    "string_pair_base_rate": round(base, 5)})
    assignments = pd.DataFrame({"gene": names, "n_cells": table["n_cells"].to_numpy()})
    for r in resolutions:
        assignments[f"leiden_r{r}"] = real[r]
    out = pd.DataFrame(rows)
    out.insert(0, "arm", label)
    return {"table": out, "summary": summary, "assignments": assignments, "curve": curve,
            "components": components}


def consensus_rows(genes: pd.DataFrame, guides: pd.DataFrame, columns: Sequence[str], *,
                   rng: Optional[np.random.Generator] = None, min_cells: int = 10,
                   control_prefix: str = "nontargeting", pseudo_size: int = 4,
                   pseudo_seed: int = 0) -> pd.DataFrame:
    """Gene profiles for consensus clustering, optionally with guides resampled.

    :param genes: the gene table; genes with ``min_cells`` cells or fewer
        are left out.
    :param guides: the guide table with ``columns``.
    :param columns: the profile columns.
    :param rng: when given, each gene's guides are drawn with replacement
        before the median is taken (the guide bootstrap).
    :param min_cells: the gene cell-count floor.
    :param control_prefix: the control prefix.
    :param pseudo_size: control guides are grouped at random into
        pseudo-genes of this many guides, named ``NTpseudo_<k>``, so the
        controls are clustered at the same resolution as the genes.
    :param pseudo_seed: the seed of that grouping.
    :returns: ``gene, n_cells, <columns>``, one row per gene and
        pseudo-gene, sorted by name.
    """
    g = guides[guides["n_cells"] > 0].copy()
    nt = g[_is_control(g["gene"], control_prefix)].reset_index(drop=True)
    perm = np.random.default_rng(pseudo_seed).permutation(len(nt))
    nt["gene"] = ["NTpseudo_%02d" % (k // pseudo_size) for k in np.argsort(perm)]
    nt = nt[nt["gene"].map(nt["gene"].value_counts()) == pseudo_size]
    targeting = g[~_is_control(g["gene"], control_prefix)]
    targeting = targeting[targeting["gene"].isin(set(genes[genes["n_cells"] > min_cells]["gene"]))]
    names, profiles, cells = [], [], []
    for gene, d in pd.concat([targeting, nt], ignore_index=True).groupby("gene", sort=True):
        x = d[list(columns)].to_numpy(float)
        if rng is not None:
            x = x[rng.integers(0, len(x), len(x))]
        names.append(gene)
        profiles.append(np.median(x, axis=0))
        cells.append(int(d["n_cells"].sum()))
    out = pd.DataFrame(np.vstack(profiles), columns=list(columns))
    out.insert(0, "gene", names)
    out.insert(1, "n_cells", cells)
    return out


def consensus_run(genes: pd.DataFrame, guides: pd.DataFrame, columns: Sequence[str],
                  run: int, *, resolutions: Sequence[float], base_seed: int = 1000,
                  subsample: float = 0.9, **row_options) -> Tuple[float, int, np.ndarray]:
    """One consensus clustering run.

    :param genes: the gene table.
    :param guides: the guide table.
    :param columns: the profile columns.
    :param run: the run number; its generator is seeded ``base_seed + run``.
    :param resolutions: the sweep; run ``k`` uses ``resolutions[k % len]``.
    :param base_seed: see ``run``.
    :param subsample: the share of rows clustered, drawn without
        replacement (PHATE cannot take duplicated rows).
    :param row_options: passed to :func:`consensus_rows`.
    :returns: ``(resolution, clusters, labels)``; ``labels`` has one entry per
        row of :func:`consensus_rows` without resampling, -1 for rows left
        out of this run.
    :raises ImportError: when the ``clustering`` extra is not installed.
    """
    rng = np.random.default_rng(base_seed + run)
    table = consensus_rows(genes, guides, columns, rng=rng, **row_options)
    n = len(table)
    sub = np.sort(rng.choice(n, int(subsample * n), replace=False))
    components, _, _ = embed_profiles(table.iloc[sub].reset_index(drop=True), columns)
    resolution = resolutions[run % len(resolutions)]
    labels = phate_leiden(components, [resolution], seed=int(rng.integers(1, 10 ** 6)))[resolution]
    full = np.full(n, -1, np.int32)
    full[sub] = labels
    return resolution, int(len(np.unique(labels))), full


def consensus_clustering(genes: pd.DataFrame, guides: pd.DataFrame, columns: Sequence[str], *,
                         runs: int = 100,
                         resolutions: Sequence[float] = (3, 5, 8, 10, 13, 17, 22, 26),
                         base_seed: int = 1000, subsample: float = 0.9,
                         **row_options) -> Dict[str, Any]:
    """Consensus clustering: many runs on bootstrap samples of genes and guides.

    :param genes: the gene table.
    :param guides: the guide table.
    :param columns: the profile columns.
    :param runs: the number of runs.
    :param resolutions: the resolution sweep the runs cycle through.
    :param base_seed: run ``k`` is seeded ``base_seed + k``.
    :param subsample: the share of rows in each run.
    :param row_options: passed to :func:`consensus_rows`.
    :returns: ``{"genes", "labels", "runs"}``: the row names, a
        ``runs x rows`` label matrix (-1 = left out of that run) and every
        run's resolution and cluster count. Pass ``labels`` to
        :func:`co_membership`.
    :raises ImportError: when the ``clustering`` extra is not installed.

    Every run differs from the others in three ways, so the co-membership
    reflects the sampling of genes, of guides and of the algorithm: a
    ``subsample`` share of the rows, each gene's guides drawn with
    replacement, and its own PHATE and Leiden seed and resolution.
    """
    reference = consensus_rows(genes, guides, columns, **row_options)
    labels, meta = [], []
    for k in range(int(runs)):
        resolution, clusters, full = consensus_run(
            genes, guides, columns, k, resolutions=resolutions, base_seed=base_seed,
            subsample=subsample, **row_options)
        labels.append(full)
        meta.append({"run": k, "resolution": resolution, "clusters": clusters})
    return {"genes": reference["gene"].to_numpy(),
            "labels": np.vstack(labels) if labels else np.zeros((0, len(reference)), np.int32),
            "runs": meta}


def co_membership(labels: np.ndarray) -> np.ndarray:
    """How often two rows share a cluster when both were clustered.

    :param labels: a ``runs x rows`` matrix from
        :func:`consensus_clustering`; -1 marks a row left out of a run.
    :returns: a symmetric ``rows x rows`` matrix of probabilities, NaN for a
        pair never clustered together, 1 on the diagonal of every row that
        was clustered at least once.
    """
    labels = np.asarray(labels)
    n = labels.shape[1]
    together = np.zeros((n, n), np.float64)
    both = np.zeros((n, n), np.float64)
    for run in labels:
        present = run >= 0
        p = present.astype(np.float64)
        both += np.outer(p, p)
        for cluster in np.unique(run[present]):
            m = (run == cluster).astype(np.float64)
            together += np.outer(m, m)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(both > 0, together / np.where(both > 0, both, 1), np.nan)


def _pick_column(table: pd.DataFrame, path: str, given: Optional[str],
                 options: Sequence[str], what: str) -> str:
    """The column of a reference table to use for ``what``.

    :param table: the reference table.
    :param path: its file, named in the error.
    :param given: the column the caller named, or None to search ``options``.
    :param options: the column names tried in order when ``given`` is None.
    :param what: what the column holds, ``gene`` or ``cluster``.
    :returns: the column name.
    :raises ValueError: when ``given`` is absent or no option is present.
    """
    if given:
        if given not in table:
            raise ValueError(f"{path} has no {what} column {given!r}")
        return given
    for option in options:
        if option in table:
            return option
    raise ValueError(f"{path} has no {what} column; looked for {list(options)}")


def reference_clusters(path: str, *, gene: Optional[str] = None,
                       cluster: Optional[str] = None) -> pd.DataFrame:
    """Read a reference clustering, such as Funk et al.'s published table.

    :param path: a CSV, TSV or Excel file.
    :param gene: the gene column; found among ``gene``, ``gene_symbol``
        and ``gene_name`` when None.
    :param cluster: the cluster column; found among ``cluster`` and
        ``interphase_cluster`` when None.
    :returns: ``gene, cluster`` rows with a cluster, the cluster as int.
    :raises ValueError: when a column cannot be found.
    """
    from .tabular import read_table, table_format

    sniffed = table_format(path) != "csv" or str(path).lower().endswith(".txt")
    options = {} if sniffed else {"low_memory": False}
    table = read_table(path, report=None, **options)

    g = _pick_column(table, path, gene, ("gene", "gene_symbol", "gene_name"), "gene")
    c = _pick_column(table, path, cluster, ("cluster", "interphase_cluster"), "cluster")
    out = table[[g, c]].dropna().rename(columns={g: "gene", c: "cluster"})
    out["cluster"] = out["cluster"].astype(int)
    return out.reset_index(drop=True)


def _resolutions(value: Any) -> List[float]:
    """Resolutions from a setting: a list or a comma-separated string."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return list(DEFAULT_RESOLUTIONS)
    items = value.split(",") if isinstance(value, str) else list(value)
    out = []
    for item in items:
        number = float(item)
        out.append(int(number) if number == int(number) else number)
    return out


def _cluster_reference_dir(settings):
    """``ops_reference_dir``, or the separate cluster folder of a run from before item 1273."""
    from .ops_settings import merged_override

    return (merged_override(settings, "cluster_reference_dir", "ops_reference_dir")
            or settings.get("ops_reference_dir"))


def _benchmark_target(settings) -> int:
    """The cluster count of the cluster benchmark: ``ops_cluster_target_clusters``, or what an older run used."""
    from .ops_settings import merged_override, ops_setting

    return int(merged_override(settings, "benchmark_target", "ops_cluster_target_clusters")
               or ops_setting(settings, "ops_cluster_target_clusters"))


def _aggregate_benchmark(guides: pd.DataFrame, genes: pd.DataFrame, columns: Sequence[str],
                         settings: Mapping[str, Any], destination: str, stem: str,
                         control_prefix: str = "nontargeting") -> Dict[str, Any]:
    """The cluster benchmark and consensus runs of the OPS aggregate phase.

    :param guides: the guide table of the profile benchmarked.
    :param genes: its gene table.
    :param columns: its profile columns.
    :param settings: read for ``ops_benchmark_corum``,
        ``ops_benchmark_kegg``, ``ops_benchmark_string``,
        ``ops_reference_clusters``, ``ops_cluster_target_clusters``,
        ``ops_cluster_resolutions``, ``ops_cluster_seed`` and
        ``ops_consensus_runs``.
    :param destination: the output folder.
    :param stem: the output name stem, ``<plate>[tag]``.
    :param control_prefix: the control prefix.
    :returns: the benchmark summary with the paths written.
    :raises ValueError: when a benchmark file is not given or not found.
    """
    import json
    import os

    from .tabular import write_table

    paths = {}
    for name in ("corum", "kegg", "string"):
        path = settings.get(f"ops_benchmark_{name}")
        if not path or not os.path.isfile(str(path)):
            raise ValueError(
                f"ops_cluster_benchmark needs ops_benchmark_{name}, a {name.upper()} table "
                f"in Brieflow's format; got {path!r}")
        paths[name] = str(path)
    reference = settings.get("ops_reference_clusters") or None
    ref = reference_clusters(str(reference)) if reference else None
    table = benchmark_rows(genes, guides, columns, control_prefix=control_prefix)
    out = benchmark_clusters(
        table, columns, corum=read_benchmark(paths["corum"]), kegg=read_benchmark(paths["kegg"]),
        string=read_benchmark(paths["string"]),
        resolutions=_resolutions(settings.get("ops_cluster_resolutions")),
        target=_benchmark_target(settings),
        seed=int(42 if settings.get("ops_cluster_seed") is None else settings["ops_cluster_seed"]),
        reference=ref, control_prefix=control_prefix)
    if ref is not None:
        whole = score_clusters("reference clusters (all reference genes)",
                               ref["gene"].to_numpy(), ref["cluster"].to_numpy(),
                               corum=read_benchmark(paths["corum"]),
                               kegg=read_benchmark(paths["kegg"]),
                               positives=string_positives(read_benchmark(paths["string"])),
                               control_prefix=control_prefix)
        out["table"] = pd.concat([out["table"], pd.DataFrame(
            [dict(whole, arm=out["table"]["arm"].iloc[0], resolution=None,
                  method="reference")])], ignore_index=True)
    written = {}
    for name, frame in (("cluster_benchmark", out["table"]),
                        ("cluster_assignments", out["assignments"]),
                        ("string_pr_curve", out["curve"])):
        target = os.path.join(destination, f"ops_{name}_{stem}.csv")
        write_table(frame, target)
        written[name] = target
    summary = {**out["summary"], "benchmark_files": paths, "reference_clusters": reference,
               "outputs": written}
    runs = int(settings.get("ops_consensus_runs") or 0)
    if runs > 0:
        consensus = consensus_clustering(genes, guides, columns, runs=runs,
                                         control_prefix=control_prefix)
        target = write_cluster_arrays(destination, "ops_consensus_partitions", stem,
                                      consensus["genes"], {"labels": consensus["labels"]})
        written["consensus_partitions"] = target
        summary["consensus_runs"] = consensus["runs"]
    with open(os.path.join(destination, f"ops_cluster_summary_{stem}.json"), "w",
              encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1, default=str)
    return summary


#: The plate and well every cluster-array table is partitioned under in its store.
CLUSTER_PLATE = "ops_clusters"
CLUSTER_WELL = "all"


def _matrix_frame(matrix: np.ndarray, tag: str, *, sparse: bool = False, **columns: Any) -> pd.DataFrame:
    """A matrix as long rows ``(row_id, col_id, value)`` with integer ids, entries unchanged.

    :param matrix: the 2-D array.
    :param tag: the ``set_name`` of the rows.
    :param sparse: keep only the non-zero entries.
    """
    matrix = np.asarray(matrix)
    if sparse:
        rows, cols = np.nonzero(matrix)
    else:
        rows, cols = np.divmod(np.arange(matrix.size), max(matrix.shape[1], 1))
    return pd.DataFrame({"plate": CLUSTER_PLATE, "well": CLUSTER_WELL, "set_name": tag,
                         **{k: v for k, v in columns.items()},
                         "row_id": rows.astype(np.int32), "col_id": cols.astype(np.int32),
                         "value": matrix[rows, cols]})


def write_cluster_arrays(folder: str, name: str, tag: str, genes: Sequence[Any],
                         matrices: Mapping[str, np.ndarray], *, sparse: bool = False,
                         extra: Optional[Mapping[str, np.ndarray]] = None) -> str:
    """Register cluster arrays as store tables, in place of the ``.npz`` the module wrote.

    ``<name>`` holds ``set_name``, ``arm``, ``row_id``, ``col_id`` and the
    entry (``value``, dtype kept); ``<name>_genes`` maps the integer
    ``gene_id`` (the column ``col_id``) to the gene and carries the
    per-gene arrays of ``extra``.

    :param folder: the store folder.
    :param name: the table name.
    :param tag: the name of this set of arrays (a file stem).
    :param genes: the gene of each column.
    :param matrices: ``{arm: 2-D array}`` with one column per gene.
    :param sparse: store only the non-zero entries (a co-occurrence matrix).
    :param extra: per-gene arrays kept with the genes.
    :returns: ``folder``.
    """
    from . import store

    os.makedirs(folder, exist_ok=True)
    frame = pd.concat([_matrix_frame(m, tag, sparse=sparse, arm=str(arm))
                       for arm, m in matrices.items()], ignore_index=True)
    shapes = pd.DataFrame({"arm": [str(a) for a in matrices],
                           "n_rows": np.asarray([np.asarray(m).shape[0] for m in matrices.values()], np.int32)})
    gene_frame = pd.DataFrame({"plate": CLUSTER_PLATE, "well": CLUSTER_WELL, "set_name": tag,
                               "gene_id": np.arange(len(genes), dtype=np.int32),
                               "gene": np.asarray(genes).astype(str),
                               **{k: np.asarray(v) for k, v in (extra or {}).items()}})
    gene_frame["n_rows"] = np.int32(0)
    for arm, n in zip(shapes["arm"], shapes["n_rows"]):
        gene_frame[f"n_rows_{arm}"] = n
    for table, data in ((name, frame), (f"{name}_genes", gene_frame)):
        old = _read_store_table(folder, table)
        if old is not None:
            data = pd.concat([old[old["set_name"] != tag], data], ignore_index=True)
        store.write_table(folder, table, data, plate=CLUSTER_PLATE, well=CLUSTER_WELL, sort_by=())
    store.register(folder)
    return folder


def _read_store_table(folder: str, table: str) -> Optional[pd.DataFrame]:
    """A table of the store in ``folder``, or None when there is none."""
    if not os.path.isfile(os.path.join(folder, "spacr.duckdb")):
        return None
    from . import store

    handle = store.open(folder)
    try:
        if table not in handle.tables():
            return None
        return handle.sql(f"SELECT * FROM {table}")
    finally:
        handle.close()


def read_cluster_arrays(folder: str, name: str, tag: str, *, legacy: Optional[str] = None,
                        sparse: bool = False) -> Dict[str, np.ndarray]:
    """The arrays :func:`write_cluster_arrays` stored, keyed as the old ``.npz`` was.

    :param folder: the store folder.
    :param name: the table name.
    :param tag: the set name written.
    :param legacy: an older run's ``.npz`` path, read when the store holds
        no such set (read-only fallback).
    :param sparse: the set was written sparse (a co-occurrence matrix).
    :returns: ``{arm: array, "genes": ..., <extra>: ...}``.
    :raises FileNotFoundError: when neither holds the set.
    """
    long = _read_store_table(folder, name)
    names = _read_store_table(folder, f"{name}_genes")
    if long is not None and names is not None and (long["set_name"] == tag).any():
        long, names = long[long["set_name"] == tag], names[names["set_name"] == tag]
        names = names.sort_values("gene_id")
        out: Dict[str, np.ndarray] = {"genes": names["gene"].to_numpy().astype(str)}
        skip = {"plate", "well", "set_name", "gene_id", "gene", "n_rows"}
        for column in names.columns:
            if column not in skip and not column.startswith("n_rows_"):
                out[column] = names[column].to_numpy()
        for arm, part in long.groupby("arm", sort=False):
            rows = int(names[f"n_rows_{arm}"].iat[0])
            dense = np.zeros((rows, len(names)), dtype=part["value"].dtype)
            dense[part["row_id"].to_numpy(), part["col_id"].to_numpy()] = part["value"].to_numpy()
            out[str(arm)] = dense
        return out
    if legacy and os.path.isfile(legacy):
        with np.load(legacy, allow_pickle=True) as stored:
            return {k: stored[k] for k in stored.files}
    raise FileNotFoundError(f"no {name} set {tag!r} in the store {folder} (or {legacy})")


#: The MitoCarta sub-compartments the retrieval benchmark scores: each label
#: and the ``MitoCarta3.0_MitoPathways`` text that puts a gene in it.
MITOCARTA_SUBCOMPARTMENTS: Dict[str, Tuple[str, ...]] = {
    "OXPHOS": ("OXPHOS",),
    "mitoribosome": ("Mitochondrial ribosome",),
    "ATP synthase (complex V)": ("Complex V",),
    "membrane organisation (dynamics, cristae, phospholipid)":
        ("Mitochondrial dynamics", "Cristae", "Phospholipid"),
}

#: The MitoCarta 3.0 sheet that lists the human genes.
MITOCARTA_SHEET = "A Human MitoCarta3.0"


def _read_any(path: str, sheet: Optional[str] = None) -> pd.DataFrame:
    """Read a table exactly as written; ``sheet`` picks an Excel sheet."""
    from .tabular import read_table

    options = {"sheet_name": sheet} if sheet else {}
    if str(path).lower().endswith((".csv", ".csv.gz")):
        options["low_memory"] = False
    return read_table(str(path), canonicalise=False, report=None, **options)


def read_mitocarta(path: str, sheet: str = MITOCARTA_SHEET,
                   subcompartments: Mapping[str, Sequence[str]] = MITOCARTA_SUBCOMPARTMENTS
                   ) -> Tuple[Set[str], Dict[str, Set[str]]]:
    """The MitoCarta genes and the genes of each sub-compartment.

    :param path: MitoCarta 3.0 (``Human.MitoCarta3.0.xls``), or any table with
        ``Symbol`` and ``MitoCarta3.0_MitoPathways`` columns.
    :param sheet: the Excel sheet; ignored for other formats.
    :param subcompartments: ``{label: pathway texts}``; a gene whose pathway
        field contains any of the texts is in that sub-compartment.
    :returns: ``(genes, {label: genes})``.
    """
    excel = str(path).lower().endswith((".xls", ".xlsx"))
    table = _read_any(path, sheet if excel else None)
    table = table[["Symbol", "MitoCarta3.0_MitoPathways"]].fillna("").astype(str)
    out = {}
    for label, texts in subcompartments.items():
        hit = table["MitoCarta3.0_MitoPathways"].map(lambda s, t=tuple(texts): any(x in s for x in t))
        out[label] = set(table.Symbol[hit])
    return set(table.Symbol), out


def mitocarta_enrichment(assignments: Mapping[str, Any], mitocarta: Set[str]) -> Dict[str, Any]:
    """MitoCarta recovery of one clustering.

    :param assignments: ``{gene: cluster}`` of the targeting genes; they are
        the background.
    :param mitocarta: the MitoCarta genes.
    :returns: the gene and MitoCarta counts, the cluster count, the clusters
        enriched for MitoCarta genes (one-sided Fisher, BH q < 0.05), the
        MitoCarta genes in them, their purity and the share of MitoCarta
        recovered.
    """
    from scipy.stats import fisher_exact
    from .multiple_testing import adjust_p_values

    g = pd.Series(assignments)
    background = set(g.index)
    mito = background & mitocarta
    rows = []
    for cluster, members in g.groupby(g):
        genes = set(members.index)
        a = len(genes & mito)
        p = fisher_exact([[a, len(genes) - a], [len(mito) - a, len(background) - len(genes) - len(mito) + a]],
                         alternative="greater")[1]
        rows.append((cluster, len(genes), a, p))
    table = pd.DataFrame(rows, columns=["cluster", "size", "mito", "p"])
    table["q"] = adjust_p_values(table.p.to_numpy(), "fdr_bh")[0]
    enriched = table[table.q < 0.05]
    return {"genes": len(background), "mitocarta_genes": len(mito), "clusters": int(len(table)),
            "mito_enriched_clusters": int(len(enriched)),
            "mito_genes_in_enriched": int(enriched.mito.sum()),
            "purity_in_enriched": float(enriched.mito.sum() / max(enriched["size"].sum(), 1)),
            "share_of_mitocarta_recovered": float(enriched.mito.sum() / max(len(mito), 1))}


def _profile_cosines(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """The row names and float32 cosine matrix of a profile file (``names`` with ``pcs`` or ``S``)."""
    with np.load(path, allow_pickle=True) as stored:
        names = stored["names"]
        if "pcs" in stored:
            x = np.asarray(stored["pcs"], float)
            x = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)
            return names, (x @ x.T).astype(np.float32)
        return names, stored["S"].astype(np.float32)


def _symbols(names: Sequence[Any]) -> np.ndarray:
    """Gene symbols of profile rows; ``"A&B"`` gives ``"A"``."""
    from .ops_reference import gene_symbol

    return np.array([gene_symbol(x) for x in names])


def _controls(names: Sequence[Any]) -> np.ndarray:
    """True for control guides and pseudo-genes."""
    from .ops_reference import is_control

    return is_control(names)


def subcompartment_retrieval(label: str, names: np.ndarray, sims: np.ndarray, mitocarta: Set[str],
                             subcompartments: Mapping[str, Set[str]]) -> List[Dict[str, Any]]:
    """Retrieval mAP within MitoCarta, one row per sub-compartment.

    :param label: the arm label of the rows.
    :param names: the profile row names.
    :param sims: their similarity matrix; its diagonal is set to ``-inf``.
    :param mitocarta: the MitoCarta genes.
    :param subcompartments: ``{label: genes}`` of :func:`read_mitocarta`.
    :returns: per sub-compartment with a query: queries, mAP and its
        bootstrap interval (500 resamples, seed 0), the random expectation
        and the candidate count. The queries are the sub-compartment's
        genes, the candidates every MitoCarta gene of the arm, the positives
        the other genes of the same sub-compartment.
    """
    from .sp_stats import _expected_ap, _pair_average_precision, bootstrap_ci

    np.fill_diagonal(sims, -np.inf)
    sym = _symbols(names)
    univ = np.isin(sym, list(mitocarta)) & ~_controls(names)
    rows = []
    for name, genes in subcompartments.items():
        inc = np.isin(sym, list(genes))
        positives = inc[:, None] & inc[None, :]
        np.fill_diagonal(positives, False)
        ap, npos, ntot = _pair_average_precision(sims, positives & univ[None, :] & univ[:, None], univ)
        q = univ & inc & np.isfinite(ap)
        frame = pd.DataFrame({"ap": ap[q], "expected_ap": [_expected_ap(a, b - a)
                                                           for a, b in zip(npos[q], ntot[q])]})
        if len(frame):
            lo, hi = bootstrap_ci(frame.ap, 500)
            rows.append({"arm": label, "sub_compartment": name, "queries": int(len(frame)),
                         "mAP": float(frame.ap.mean()), "mAP_lo": lo, "mAP_hi": hi,
                         "expected_random": float(frame.expected_ap.mean()),
                         "candidates (MitoCarta genes)": int(univ.sum())})
    return rows


def _pair_comembership(labels: np.ndarray, rows: np.ndarray) -> float:
    """The share of runs in which two of ``rows`` share a cluster, over every pair clustered together."""
    sub = labels[:, rows]
    total = count = 0.0
    for a in range(len(rows)):
        for b in range(a + 1, len(rows)):
            ok = (sub[:, a] >= 0) & (sub[:, b] >= 0)
            total += ok.sum()
            count += (sub[ok, a] == sub[ok, b]).sum()
    return count / max(total, 1)


def module_coherence(consensus_dir: str, genes: Iterable[str], rng: np.random.Generator,
                     n_null: int = 200) -> Optional[Dict[str, Any]]:
    """How tightly an external module holds together in a consensus atlas.

    :param consensus_dir: a consensus folder of the modules phase
        (``rows_reference.parquet`` and the store tables, or the legacy
        ``consensus_partitions.npz`` / ``reference.npz``).
    :param genes: the module's genes; taken in sorted order.
    :param rng: the generator of the null draws (advanced).
    :param n_null: fitness-matched random gene sets of the same size.
    :returns: None without partitions; ``{"present"}`` alone for fewer than
        three genes; else the mean pairwise co-membership over the runs,
        the null mean, 99th percentile and percentile, whether it is above
        that 99th percentile, and the largest share of the module in one
        ~250-cluster of the reference clustering.
    """
    from .ops_modules import MODULE_RESOLUTIONS, read_partitions, read_reference
    from .tabular import read_table

    stored_partitions = read_partitions(consensus_dir)
    if stored_partitions is None:
        return None
    rows = read_table(os.path.join(consensus_dir, "rows_reference.parquet"), canonicalise=False, report=None)
    labels = stored_partitions["labels"]
    key = f"r{MODULE_RESOLUTIONS['~250']}"
    stored = read_reference(consensus_dir) or {}
    r250 = stored.get(key)
    ix = {g: i for i, g in enumerate(rows.gene)}
    idx = np.array([ix[g] for g in sorted(genes) if g in ix])
    if len(idx) < 3:
        return {"present": int(len(idx))}
    targeting = ~rows.gene.str.startswith("NTpseudo").to_numpy()
    dec = np.full(len(rows), -1)
    dec[targeting] = pd.qcut(rows.n_cells[targeting].rank(method="first"), 10, labels=False).to_numpy()
    observed = _pair_comembership(labels, idx)
    null = np.array([_pair_comembership(labels, np.array(
        [rng.choice(np.flatnonzero((dec == dec[i]) & targeting)) for i in idx])) for _ in range(int(n_null))])
    out = {"present": int(len(idx)), "comembership": float(observed), "null_mean": float(null.mean()),
           "null_p99": float(np.quantile(null, 0.99)), "percentile": float((null < observed).mean()),
           "recovered (above null p99)": bool(observed > np.quantile(null, 0.99))}
    if r250 is not None:
        out["largest_fraction_in_one_~250_cluster"] = float(
            pd.Series(r250[idx]).value_counts().iloc[0] / len(idx))
    return out


def _external_clusters(spec: Mapping[str, Any]) -> pd.DataFrame:
    """One external cluster table: ``table`` (and ``sheet``), its ``gene`` and ``cluster`` columns."""
    table = _read_any(spec["table"], spec.get("sheet"))
    gene, cluster = spec.get("gene", "gene_symbol"), spec.get("cluster", "cluster_id")
    for column in (gene, cluster):
        if column not in table:
            raise ValueError(f"{spec['table']} has no column {column!r}")
    return table.dropna(subset=[cluster])


def _arm_assignments(path: str, target: int) -> Tuple[Dict[str, Any], int]:
    """``{symbol: cluster}`` of an arm's targeting genes at the resolution nearest ``target`` clusters."""
    from .tabular import read_table

    table = read_table(str(path), canonicalise=False, report=None)
    counts = {c[len("leiden_r"):]: int(table[c].nunique()) for c in table.columns
              if str(c).startswith("leiden_r")}
    if not counts:
        raise ValueError(f"{path} has no leiden_r<resolution> column")
    r = min(counts, key=lambda k: abs(counts[k] - target))
    table = table[~_controls(table.gene)]
    return dict(zip(_symbols(table.gene), table[f"leiden_r{r}"])), int(float(r))


def mitocarta_benchmark(arms: Sequence[Mapping[str, Any]], mitocarta: Set[str],
                        subcompartments: Mapping[str, Set[str]], external: Mapping[str, Any], *,
                        seed: int = 0) -> Dict[str, pd.DataFrame]:
    """MitoCarta and external-module benchmark of several clusterings.

    :param arms: one mapping per arm, in report order: ``label``, and any of
        ``assignments`` (a cluster table with ``gene`` and
        ``leiden_r<resolution>`` columns, :func:`benchmark_clusters`),
        ``profiles`` (an ``.npz`` with ``names`` and ``pcs`` or a similarity
        ``S``), ``atlas`` (a consensus folder of the modules phase) and
        ``own_genes_only`` (score this arm on its own genes only, as for an
        arm restricted to active genes).
    :param mitocarta: the MitoCarta genes.
    :param subcompartments: ``{label: genes}`` of :func:`read_mitocarta`.
    :param external: the external modules, as read from
        ``ops_eval_external_modules``: ``modules`` (``name``, ``table``,
        ``sheet``, ``gene``, ``cluster``, ``clusters``: the external
        sub-modules), ``published`` (a list of published clusterings, each
        ``label``, ``table``, ``sheet``, ``gene``, ``cluster`` and
        ``score_modules``), ``named_clusters`` (a list, each ``key``,
        ``title``, ``short``, ``table``, ``sheet``, ``gene``, ``cluster``,
        ``id``, ``members_flag``, ``members_name``, ``partners``,
        ``partners_name``, ``probe``) and ``target_clusters`` (250).
    :param seed: the seed of every null draw, shared in order.
    :returns: ``{"A", "B", "C", "D_<key>", "comparison"}``: MitoCarta
        recovery, sub-compartment retrieval, the external sub-modules and
        each named cluster, then one headline row per clustering.
    """
    rng = np.random.default_rng(seed)
    target = int(external.get("target_clusters", 250))
    tag = f"~{target}"
    modules = external["modules"]
    module_table = _external_clusters(modules)
    module_genes = {int(c): set(g[modules.get("gene", "gene_symbol")])
                    for c, g in module_table.groupby(modules.get("cluster", "cluster_id"))}
    module_ids = [int(c) for c in modules.get("clusters", sorted(module_genes))]
    module_name = str(modules.get("name", "external"))
    sets: Dict[str, Dict[str, Any]] = {}
    scored_modules = []
    for published in external.get("published", []):
        table = _external_clusters(published)
        g, c = published.get("gene", "gene_symbol"), published.get("cluster", "cluster_id")
        sets[published["label"]] = dict(zip(table[g], table[c].astype(int)))
        if published.get("score_modules", True):
            scored_modules.append(published["label"])
    resolution: Dict[str, int] = {}
    own_only = set()
    for arm in arms:
        if arm.get("assignments"):
            sets[arm["label"]], resolution[arm["label"]] = _arm_assignments(arm["assignments"], target)
        if arm.get("own_genes_only"):
            own_only.add(arm["label"])
    shared = [k for k in sets if k not in own_only]
    common = set.intersection(*[set(sets[k]) for k in shared]) if shared else set()
    rows_a = []
    for label, assignments in sets.items():
        rows_a.append({"set": label, "scope": "own genes", "leiden_resolution": resolution.get(label),
                       **mitocarta_enrichment(assignments, mitocarta)})
        if label in shared:
            rows_a.append({"set": label, "scope": f"common genes ({len(common)})",
                           "leiden_resolution": resolution.get(label),
                           **mitocarta_enrichment({g: c for g, c in assignments.items() if g in common},
                                                  mitocarta)})
    rows_b = []
    for arm in arms:
        if arm.get("profiles"):
            names, sims = _profile_cosines(arm["profiles"])
            rows_b += subcompartment_retrieval(arm["label"], names, sims, mitocarta, subcompartments)
    column = f"{module_name.lower()}_cluster"
    largest = f"largest_fraction_in_one_arm_cluster_{tag}"
    rows_c = []
    for arm in arms:
        assignments = sets.get(arm["label"])
        for c in module_ids:
            genes = module_genes[c]
            row = {"arm": arm["label"], column: c, "module_genes": len(genes)}
            if assignments:
                present = [x for x in sorted(genes) if x in assignments]
                row["present_in_arm"] = len(present)
                row[largest] = float(pd.Series([assignments[x] for x in present]).value_counts().iloc[0]
                                     / len(present)) if present else np.nan
            if arm.get("atlas"):
                coherence = module_coherence(str(arm["atlas"]), genes, rng)
                if coherence:
                    row.update({f"atlas {k}": v for k, v in coherence.items()})
            rows_c.append(row)
    for label in scored_modules:
        assignments = sets[label]
        for c in module_ids:
            present = [x for x in sorted(module_genes[c]) if x in assignments]
            rows_c.append({"arm": label, column: c, "module_genes": len(module_genes[c]),
                           "present_in_arm": len(present),
                           largest: float(pd.Series([assignments[x] for x in present]).value_counts().iloc[0]
                                          / len(present)) if present else np.nan})
    out = {"A": pd.DataFrame(rows_a), "B": pd.DataFrame(rows_b), "C": pd.DataFrame(rows_c)}
    for named in external.get("named_clusters", []):
        out[f"D_{named['key']}"] = _named_cluster_rows(named, arms, sets, rng, tag)
    out["comparison"] = _mito_comparison(sets, out["A"], out["B"], out["C"], module_name,
                                         len(module_ids), largest)
    return out


def _named_cluster_rows(named: Mapping[str, Any], arms: Sequence[Mapping[str, Any]],
                        sets: Mapping[str, Mapping[str, Any]], rng: np.random.Generator,
                        tag: str) -> pd.DataFrame:
    """One row per arm: where a named external cluster's members and its partner genes land.

    :param named: the named cluster (see :func:`mitocarta_benchmark`).
    :param arms: the arms.
    :param sets: ``{label: {gene: cluster}}`` of every clustering.
    :param rng: the generator of the random-gene null (advanced).
    :param tag: the cluster-count tag of the column names, ``~250``.
    :returns: the table.
    """
    table = _external_clusters(named)
    gene = named.get("gene", "gene_symbol")
    cluster = table[table[named.get("cluster", "cluster_id")] == named["id"]]
    flag = named.get("members_flag")
    members = set(cluster[gene][cluster[flag].astype(bool)]) if flag else set(cluster[gene])
    every = set(cluster[gene])
    partners = set(named["partners"])
    probe = named.get("probe")
    key, short, title = named["key"], str(named.get("short", named["id"])), named.get("title", named["key"])
    m_name, p_name = named.get("members_name", "members"), named.get("partners_name", "partners")
    rows = []
    for arm in arms:
        assignments = sets.get(arm["label"])
        row = {"arm": arm["label"], f"{key}_{m_name.lower()}_members": len(members)}
        if assignments:
            clusters = {assignments[g] for g in partners if g in assignments}
            row[f"{p_name} clusters ({tag})"] = len(clusters)
            row[f"{short} {m_name} members sharing a cluster with the {p_name}"] = int(
                sum(assignments.get(g) in clusters for g in members if g in assignments))
            if probe and probe in assignments:
                same = {g for g, c in assignments.items() if c == assignments[probe]}
                row[f"{probe} cluster size"] = len(same)
                row[f"{probe} cluster members from {title}"] = ", ".join(sorted(same & every))
                row[f"{probe} cluster contains {p_name}"] = ", ".join(sorted(same & partners))
        if arm.get("profiles"):
            names, sims = _profile_cosines(arm["profiles"])
            sym = _symbols(names)
            ia = np.flatnonzero(np.isin(sym, list(partners)))
            io = np.flatnonzero(np.isin(sym, list(members)))
            if len(ia) and len(io):
                observed = float(sims[np.ix_(ia, io)].mean())
                targeting = np.flatnonzero(~_controls(names))
                null = [float(sims[np.ix_(rng.choice(targeting, len(ia), replace=False), io)].mean())
                        for _ in range(500)]
                row.update({f"cosine {p_name} vs {short} {m_name}": observed,
                            f"random genes vs {short} {m_name} (mean)": float(np.mean(null)),
                            "random p99": float(np.quantile(null, 0.99))})
        rows.append(row)
    return pd.DataFrame(rows)


def _mito_comparison(sets, table_a, table_b, table_c, module_name, n_modules, largest) -> pd.DataFrame:
    """The headline row of every clustering: recovery, sub-compartment mAP and sub-module coherence.

    :param sets: ``{label: {gene: cluster}}``, in report order.
    :param table_a: the MitoCarta recovery table.
    :param table_b: the sub-compartment retrieval table.
    :param table_c: the sub-module table.
    :param module_name: the external modules' name.
    :param n_modules: how many sub-modules were scored.
    :param largest: the largest-fraction column of ``table_c``.
    :returns: one row per clustering.
    """
    common = table_a[table_a.scope.str.startswith("common")].set_index("set") if len(table_a) else pd.DataFrame()
    pivot = (table_b.pivot_table(index="arm", columns="sub_compartment", values="mAP")
             if len(table_b) else pd.DataFrame())
    coherent = "atlas recovered (above null p99)"
    rows = []
    for label in sets:
        row: Dict[str, Any] = {"set": label}
        if label in common.index:
            row.update({"MitoCarta genes in mito-enriched clusters (common genes)":
                        common.loc[label, "mito_genes_in_enriched"],
                        "purity": common.loc[label, "purity_in_enriched"],
                        "mito-enriched clusters": common.loc[label, "mito_enriched_clusters"]})
        if label in pivot.index:
            row.update({f"sub-compartment mAP: {k}": v for k, v in pivot.loc[label].items()})
        c = table_c[table_c.arm == label] if len(table_c) else table_c
        if coherent in c:
            row[f"{module_name} sub-modules coherent in atlas (of {n_modules})"] = int(
                c[coherent].eq(True).sum())
        if largest in c:
            row["sub-modules: mean largest fraction in one cluster"] = float(c[largest].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def run_mitocarta_benchmark(settings: Mapping[str, Any],
                            report: Optional[Any] = None) -> Dict[str, Any]:
    """The OPS ``mitocarta`` phase: :func:`mitocarta_benchmark` from settings.

    Writes ``mito_A_mitocarta_recovery.csv``,
    ``mito_B_subcompartment_retrieval.csv``, ``mito_C_submodules.csv``, one
    ``mito_D_<key>.csv`` per named cluster and ``mito_comparison.csv`` to
    ``<dst_root>/ops_eval/mitocarta``.

    :param settings: read here: ``ops_eval_mitocarta`` (the MitoCarta 3.0
        table), ``ops_eval_external_modules`` (a JSON file with the external
        modules, published clusterings and named clusters, see
        :func:`mitocarta_benchmark`), ``ops_eval_arms`` (the arms, a list of
        mappings or a JSON file holding one) and ``dst_root``.
    :param report: called with one line when done.
    :returns: ``{"folder", "outputs", "tables"}``.
    :raises ValueError: when a setting is missing.
    """
    import json

    from .tabular import write_table

    for key in ("ops_eval_mitocarta", "ops_eval_external_modules", "ops_eval_arms", "dst_root"):
        if not settings.get(key):
            raise ValueError(f"the mitocarta phase needs {key}")
    with open(str(settings["ops_eval_external_modules"]), encoding="utf-8") as handle:
        external = json.load(handle)
    arms = settings["ops_eval_arms"]
    if isinstance(arms, str):
        with open(arms, encoding="utf-8") as handle:
            arms = json.load(handle)
    mitocarta, subcompartments = read_mitocarta(str(settings["ops_eval_mitocarta"]))
    tables = mitocarta_benchmark(arms, mitocarta, subcompartments, external)
    folder = os.path.join(str(settings["dst_root"]), "ops_eval", "mitocarta")
    os.makedirs(folder, exist_ok=True)
    names = {"A": "mito_A_mitocarta_recovery.csv", "B": "mito_B_subcompartment_retrieval.csv",
             "C": "mito_C_submodules.csv", "comparison": "mito_comparison.csv"}
    outputs = {}
    for key, table in tables.items():
        name = names.get(key, f"mito_{key}.csv")
        outputs[key] = write_table(table, os.path.join(folder, name), canonicalise=False)
    if report:
        report(f"mitocarta: {len(tables['comparison'])} clusterings scored")
    return {"folder": folder, "outputs": outputs, "tables": tables}


#: The Leiden resolution grids of the resolution sweep (item 916), per graph.
SWEEP_RESOLUTIONS: Dict[str, Tuple[float, ...]] = {
    "phate": (1, 2, 3, 5, 7, 8, 10, 12, 13, 15, 18, 22, 26, 32, 40),
    "knn": (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 13, 16),
}

#: The PHATE and Leiden seeds of the resolution sweep.
SWEEP_SEEDS: Tuple[int, ...] = (42, 1, 2)

#: The seed of the sweep's shuffled-label controls, drawn in loop order.
SWEEP_CONTROL_SEED = 20261109

#: The metrics the sweep summary averages over seeds.
SWEEP_METRICS: Tuple[str, ...] = (
    "clusters", "STRING_precision", "STRING_recall", "STRING_f1",
    "CORUM_pct_enriched_may2025", "KEGG_pct_enriched_may2025",
    "complexes_recovered_pct", "CORUM_partner_in_cluster_pct")


def gene_graph(rows: np.ndarray, kind: str = "phate", k: int = 12, seed: int = 42, *,
               knn: int = 10, n_jobs: int = 2, metric: str = "cosine"):
    """The gene graph a Leiden sweep clusters.

    :param rows: one profile row per gene (controls included).
    :param kind: ``'phate'``, the PHATE diffusion operator (``knn``
        neighbours by ``metric``) made symmetric, ``(P + P.T) / 2``; or ``'knn'``, the
        union of every row's ``k`` nearest rows by cosine, each edge weighted
        by its cosine clipped at 1e-6.
    :param k: the neighbours of the ``'knn'`` graph.
    :param seed: PHATE's seed; the ``'knn'`` graph has none.
    :param knn: PHATE's neighbours.
    :param n_jobs: PHATE's worker count.
    :param metric: the PHATE distance; the ``'knn'`` graph is always cosine.
    :returns: an undirected, weighted ``igraph.Graph``, one vertex per row.
    :raises ImportError: when the ``clustering`` extra is not installed.
    :raises ValueError: for an unknown ``kind``.
    """
    if kind not in ("phate", "knn"):
        raise ValueError(f"the gene graph must be 'phate' or 'knn'; got {kind!r}")
    _optional("igraph")
    rows = np.asarray(rows, float)
    if kind == "phate":
        graph, weights = _phate_graph(rows, metric, seed=seed, knn=knn, n_jobs=n_jobs)
        graph.es["weight"] = weights.tolist()
        return graph
    unit = rows / np.clip(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12, None)
    return _knn_graph(unit @ unit.T, k)


def _knn_graph(similarity: np.ndarray, k: int):
    """The union of every row's ``k`` most similar rows, as a weighted graph.

    :param similarity: a symmetric rows-by-rows similarity; its diagonal is
        ignored, and a pair at minus infinity is never an edge.
    :param k: the neighbours of every row.
    :returns: an undirected ``igraph.Graph``, each edge weighted by its
        similarity clipped at 1e-6.
    :raises ImportError: when the ``clustering`` extra is not installed.
    """
    igraph = _optional("igraph")
    similarity = np.array(similarity, float)
    np.fill_diagonal(similarity, -np.inf)
    nearest = np.argpartition(-similarity, k, axis=1)[:, :k]
    edges: Dict[Tuple[int, int], float] = {}
    for i in range(len(similarity)):
        for j in nearest[i]:
            if not np.isfinite(similarity[i, j]):
                continue
            a, b = (i, int(j)) if i < j else (int(j), i)
            edges[(a, b)] = max(float(similarity[a, b]), 1e-6)
    graph = igraph.Graph(n=len(similarity), edges=list(edges), directed=False)
    graph.es["weight"] = list(edges.values())
    return graph


def leiden_partitions(graph, resolutions: Iterable[float], seeds: Iterable[int], *,
                      n_iterations: int = -1) -> Dict[Tuple[int, float], np.ndarray]:
    """Leiden partitions of one graph for every seed and resolution.

    :param graph: from :func:`gene_graph`.
    :param resolutions: Leiden resolution parameters.
    :param seeds: Leiden seeds.
    :param n_iterations: the optimiser passes; -1 runs until the partition
        stops improving.
    :returns: ``{(seed, resolution): labels}`` in seed-then-resolution order;
        each partition optimises the RB configuration model on the
        ``weight`` edge attribute.
    :raises ImportError: when the ``clustering`` extra is not installed.
    """
    leidenalg = _optional("leidenalg")
    resolutions = list(resolutions)
    out: Dict[Tuple[int, float], np.ndarray] = {}
    for seed in seeds:
        for resolution in resolutions:
            partition = leidenalg.find_partition(
                graph, leidenalg.RBConfigurationVertexPartition, weights="weight",
                n_iterations=int(n_iterations), seed=int(seed),
                resolution_parameter=float(resolution))
            out[(int(seed), resolution)] = np.array(partition.membership)
    return out


def complex_metrics(genes: Sequence[str], labels: np.ndarray,
                    groups: Mapping[str, Sequence[str]], halves: Mapping[str, int]
                    ) -> Dict[str, Any]:
    """Complex recovery and partner-in-cluster share of one clustering.

    :param genes: the scored genes.
    :param labels: one cluster label per gene.
    :param groups: ``{complex: members}`` (CORUM).
    :param halves: ``{complex: 0 or 1}``; complexes of half 1 (REPORT) are
        scored for recovery.
    :returns: ``REPORT_complexes`` (REPORT complexes with at least three
        scored members), ``complexes_recovered_pct`` (those with at least
        half their scored members in one cluster) and
        ``CORUM_partner_in_cluster_pct`` (genes with a CORUM partner among
        the scored genes, of any half, that share its cluster).
    """
    labels = np.asarray(labels)
    index = {g: i for i, g in enumerate(genes)}
    recovered: List[bool] = []
    has = np.zeros(len(index), bool)
    hit = np.zeros(len(index), bool)
    for name, members in groups.items():
        idx = np.array([index[x] for x in members if x in index], dtype=int)
        if len(idx) >= 2:
            has[idx] = True
            values, counts = np.unique(labels[idx], return_counts=True)
            hit[idx[np.isin(labels[idx], values[counts >= 2])]] = True
        if len(idx) >= 3 and halves.get(name) == 1:
            recovered.append(np.unique(labels[idx], return_counts=True)[1].max() / len(idx) >= 0.5)
    return {"REPORT_complexes": len(recovered),
            "complexes_recovered_pct": 100 * float(np.mean(recovered)) if recovered else float("nan"),
            "CORUM_partner_in_cluster_pct": 100 * float(hit[has].mean()) if has.any() else float("nan")}


def sweep_references(reference_dir: Any) -> Dict[str, Any]:
    """The reference tables a resolution sweep scores against.

    :param reference_dir: the folder (or folders) holding Brieflow's
        ``corum_group_benchmark.tsv``, ``kegg_group_benchmark.tsv`` and
        ``string_pair_benchmark.tsv``.
    :returns: ``corum`` and ``kegg`` (group tables), ``positives`` (the
        STRING pairs), ``groups`` (CORUM complexes) and ``halves`` (each
        complex's half, :func:`spacr.ops_reference.group_halves`).
    """
    from . import ops_reference

    def table(name: str) -> pd.DataFrame:
        """One benchmark table by its reference name."""
        return read_benchmark(ops_reference.reference_file(name, reference_dir))

    groups = ops_reference.reference_groups("CORUM", reference_dir)
    return {"corum": table("CORUM"), "kegg": table("KEGG"),
            "positives": string_positives(table("STRING_brieflow")),
            "groups": groups, "halves": ops_reference.group_halves(groups)}


def score_partition(name: str, genes: Sequence[str], labels: np.ndarray,
                    refs: Mapping[str, Any]) -> Dict[str, Any]:
    """One sweep row: :func:`score_clusters` plus :func:`complex_metrics`.

    :param name: the row's label.
    :param genes: the scored genes.
    :param labels: their cluster labels.
    :param refs: from :func:`sweep_references`.
    :returns: the row; ``STRING_f1`` is computed from the rounded precision
        and recall, as the sweep reports them.
    """
    row = score_clusters(name, genes, np.asarray(labels), corum=refs["corum"], kegg=refs["kegg"],
                         positives=refs["positives"])
    p, r = row["STRING_precision"], row["STRING_recall"]
    row["STRING_f1"] = 2 * p * r / (p + r) if p + r else 0.0
    row.update(complex_metrics(list(genes), labels, refs["groups"], refs["halves"]))
    return row


def score_partitions(names: Sequence[str], partitions: Mapping[Tuple[str, int, float], np.ndarray],
                     refs: Mapping[str, Any], shuffles: int = 1, seed: int = SWEEP_CONTROL_SEED, *,
                     genes: Optional[Sequence[str]] = None, label: str = "spaCR",
                     report=None, control_prefix: str = "nontargeting",
                     controls_background: bool = False) -> pd.DataFrame:
    """Score every partition and its shuffled-label controls.

    :param names: the clustered row names, in the partitions' row order.
    :param partitions: ``{(graph, seed, resolution): labels}``, scored in
        this order.
    :param refs: from :func:`sweep_references`.
    :param shuffles: shuffled-label controls per partition: the scored
        genes' labels permuted, cluster sizes kept.
    :param seed: the controls' seed; one generator draws them in loop order.
    :param genes: the genes scored; every non-control row when None.
    :param label: the ``profile`` of every row.
    :param report: called with one progress line per partition.
    :param control_prefix: rows whose name starts with it (any case) are
        the run's control rows.
    :param controls_background: True adds the run's control rows to the
        Fisher background of the CORUM and KEGG shares, as
        :func:`score_published` adds a comparator's own (item 959); they
        are never cluster members, enrichment members or STRING pairs,
        the complex metrics and the shuffled control use the scored genes
        with the same draws, and every row records ``background_rows`` and
        ``control_rows_in_background``. False scores the targeting genes
        only (before item 959).
    :returns: one row per partition (``control`` ``'real'``) and per
        control (``'shuffled gene labels'``), with ``graph``, ``seed`` and
        ``resolution``.
    :raises KeyError: when a gene of ``genes`` is not a row.
    """
    names = np.asarray(names).astype(str)
    if genes is None:
        genes = names[~_is_control(names, control_prefix)]
    genes = np.asarray(genes).astype(str)
    position = pd.Series(np.arange(len(names)), index=names).loc[genes].to_numpy()
    background = (np.flatnonzero(_is_control(names, control_prefix) & ~np.isin(names, genes))
                  if controls_background else np.array([], dtype=int))
    controls = names[background]
    rng = np.random.default_rng(seed)
    rows = []
    for (graph, run_seed, resolution), labels in partitions.items():
        scored = np.asarray(labels)[position]
        control_labels = np.asarray(labels)[background]
        key = {"graph": graph, "seed": int(run_seed), "resolution": float(resolution)}
        real = dict(_score_controls_row(label, genes, scored, controls, control_labels, refs, control_prefix,
                                        controls_background), **key, control="real")
        rows.append(real)
        for _ in range(int(shuffles)):
            rows.append(dict(_score_controls_row(label, genes, scored[rng.permutation(len(scored))], controls,
                                                 control_labels, refs, control_prefix, controls_background),
                             **key, control="shuffled gene labels"))
        if report is not None:
            report(f"{graph} seed {run_seed} r {resolution}: {real['clusters']} clusters, "
                   f"CORUM {real['CORUM_pct_enriched_may2025']} %, "
                   f"STRING F1 {round(real['STRING_f1'], 4)}")
    return pd.DataFrame(rows)


def sweep_summary(rows: pd.DataFrame, target: int = 227) -> pd.DataFrame:
    """Mean, minimum and maximum of every sweep metric over the seeds.

    :param rows: from :func:`score_partitions`.
    :param target: the cluster count to flag.
    :returns: one row per graph, resolution and control, with
        ``<metric> mean|min|max`` columns and ``nearest_<target>`` True on
        each graph's real resolution whose mean cluster count is nearest
        ``target`` (the first on a tie).
    """
    summary = rows.groupby(["graph", "resolution", "control"])[list(SWEEP_METRICS)].agg(
        ["mean", "min", "max"])
    summary.columns = [f"{a} {b}" for a, b in summary.columns]
    summary = summary.reset_index()
    flag = f"nearest_{int(target)}"
    summary[flag] = np.nan
    summary[flag] = summary[flag].astype(object)
    for graph in summary["graph"].unique():
        real = summary[(summary["graph"] == graph) & (summary["control"] == "real")]
        if len(real):
            near = real.iloc[(real["clusters mean"] - target).abs().argsort()[:1]]["resolution"].iloc[0]
            summary.loc[(summary["graph"] == graph) & (summary["resolution"] == near), flag] = True
    return summary


#: The seed of the published comparators' shuffled-label controls, drawn
#: in comparator order.
PUBLISHED_CONTROL_SEED = 20261110


def published_clusters(spec: Mapping[str, Any], control_prefix: str = "nontargeting",
                       keep_controls: bool = True) -> Dict[str, int]:
    """One published clustering as ``{gene: cluster}``.

    :param spec: ``table`` (CSV, TSV, Excel or Parquet), optional ``sheet``
        (an Excel sheet), ``gene`` (default ``gene_symbol``) and
        ``cluster`` (default ``cluster_id``); Brieflow's supplementary
        workbook is ``sheet`` ``'Interphase Genes'``, and Funk et al.'s
        table has ``cluster`` ``'interphase_cluster'``.
    :param control_prefix: rows whose gene starts with it (any case) are
        the comparator's control rows.
    :param keep_controls: True keeps the control rows with their published
        clusters, which :func:`score_published` counts in the Fisher
        background and never as cluster members, as the publications did;
        False leaves them out (before item 953).
    :returns: every gene with a cluster; a gene listed twice keeps its last
        cluster.
    :raises ValueError: when a column is missing.
    """
    table = _external_clusters(spec)
    gene, cluster = spec.get("gene", "gene_symbol"), spec.get("cluster", "cluster_id")
    table = table[[gene, cluster]].dropna()
    if not keep_controls:
        table = table[~table[gene].astype(str).str.lower().str.startswith(control_prefix.lower())]
    return dict(zip(table[gene], table[cluster].astype(int)))


def _score_controls_row(name: str, scored: np.ndarray, labels: np.ndarray, controls: np.ndarray,
                        control_labels: np.ndarray, refs: Mapping[str, Any], prefix: str,
                        record: bool = False) -> Dict[str, Any]:
    """One sweep or comparator row: the control rows join the Fisher background only."""
    if not len(controls):
        row = score_partition(name, scored, labels, refs)
    else:
        row = score_clusters(name, np.r_[scored, controls], np.r_[labels, control_labels], corum=refs["corum"],
                             kegg=refs["kegg"], positives=refs["positives"], control_prefix=prefix)
        p, r = row["STRING_precision"], row["STRING_recall"]
        row["STRING_f1"] = 2 * p * r / (p + r) if p + r else 0.0
        row.update(complex_metrics(list(scored), labels, refs["groups"], refs["halves"]))
    if record:
        row["background_rows"] = int(len(set(np.r_[scored, controls].astype(str))))
        row["control_rows_in_background"] = int(len(controls))
    return row


def score_published(published: Mapping[str, Mapping[str, int]], genes: Sequence[str],
                    refs: Mapping[str, Any], shuffles: int = 1,
                    seed: int = PUBLISHED_CONTROL_SEED, *,
                    control_prefix: str = "nontargeting",
                    record_background: bool = False) -> pd.DataFrame:
    """Score published clusterings exactly as the sweep scores its partitions.

    :param published: ``{name: {gene: cluster}}``; control rows a
        comparator holds (:func:`published_clusters` with
        ``keep_controls``) are scored as its own background.
    :param genes: the sweep's scored genes; each comparator is scored on
        those it clusters, in this order, plus its own control rows, which
        enter the Fisher background of the CORUM and KEGG shares only and
        are never cluster members, enrichment members or STRING pairs.
        The complex metrics and the shuffled control use the scored genes
        only.
    :param refs: from :func:`sweep_references`.
    :param shuffles: shuffled-label controls per comparator, cluster sizes
        kept, as the sweep's.
    :param seed: the controls' seed; one generator draws them in order.
    :param control_prefix: the control rows' prefix.
    :param record_background: True adds ``background_rows`` and
        ``control_rows_in_background`` to every row, as
        :func:`score_partitions` does with ``controls_background``.
    :returns: one ``'real'`` row per comparator and its ``'shuffled gene
        labels'`` rows, with the sweep's columns, ``graph`` ``'published'``
        and no seed or resolution.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for name, clusters in published.items():
        listed = np.array([g for g in genes if g in clusters])
        scored = listed[~_is_control(listed, control_prefix)] if len(listed) else listed
        labels = np.array([clusters[g] for g in scored])
        names = np.array(list(clusters), dtype=object)
        controls = names[_is_control(names, control_prefix)] if len(names) else names
        control_labels = np.array([clusters[g] for g in controls], dtype=labels.dtype)
        key = {"graph": "published", "seed": np.nan, "resolution": np.nan}
        rows.append(dict(_score_controls_row(name, scored, labels, controls, control_labels, refs,
                                             control_prefix, record_background), **key, control="real"))
        for _ in range(int(shuffles)):
            rows.append(dict(_score_controls_row(name, scored, labels[rng.permutation(len(labels))], controls,
                                                 control_labels, refs, control_prefix, record_background),
                             **key, control="shuffled gene labels"))
    return pd.DataFrame(rows)


def published_record(rows: pd.DataFrame, published: Sequence[Mapping[str, Any]], genes: Sequence[str],
                     summary: pd.DataFrame, target: int, shuffles: int, seed: int,
                     controls: Optional[Mapping[str, int]] = None,
                     sweep_controls: Optional[int] = None) -> Dict[str, Any]:
    """What the published comparator rows match and what they do not.

    :param rows: from :func:`score_published`.
    :param published: the comparator specs (``ops_cluster_published``).
    :param genes: the sweep's scored genes.
    :param summary: from :func:`sweep_summary`, for the matched cluster count.
    :param target: the cluster count the summary flags.
    :param shuffles: shuffled-label controls per comparator.
    :param seed: their seed.
    :param controls: ``{name: control rows}`` when the comparators' control
        rows were kept (``ops_cluster_published_controls``); each
        comparator then records ``control_rows_in_background`` and the
        legend states the rule. None leaves both out (before item 953).
    :param sweep_controls: the run's control rows when the sweep rows count
        them in their Fisher background
        (``ops_cluster_sweep_controls_background``); the legend then
        states it, and that every row of the table uses one background
        rule when the comparators keep theirs. None leaves it out (before
        item 959).
    :returns: the legend and, per comparator, its source, genes scored and
        missing, clusters, and the sweep resolution nearest its cluster
        count on each graph.
    """
    real = summary[summary["control"] == "real"]
    out = []
    for spec, row in zip(published, rows[rows["control"] == "real"].to_dict("records")):
        nearest = {}
        for graph, d in real.groupby("graph"):
            pick = d.iloc[(d["clusters mean"] - row["clusters"]).abs().argsort()[:1]]
            nearest[str(graph)] = {"resolution": float(pick["resolution"].iloc[0]),
                                   "clusters_mean": float(pick["clusters mean"].iloc[0])}
        entry = {"name": row["profile"], "table": str(spec.get("table")),
                 "sheet": spec.get("sheet"), "clusters": int(row["clusters"]),
                 "genes_scored": int(row["genes"]), "genes_missing": int(len(genes) - row["genes"]),
                 "nearest_sweep_resolution": nearest}
        if controls is not None:
            entry["control_rows_in_background"] = int(controls.get(str(row["profile"]), 0))
        out.append(entry)
    rule = "" if controls is None else (
        " Each comparator's own control rows (non-targeting guides, control_rows_in_background) are kept "
        "with their published clusters: they count in the Fisher background of the CORUM and KEGG shares, "
        "as in the publications, and are never cluster members, enrichment members or STRING pairs; the "
        "complex metrics and the shuffled control use the scored genes only.")
    if sweep_controls is not None:
        rule += (
            f" The sweep rows count this run's own control rows ({int(sweep_controls)}) in the Fisher "
            "background of their CORUM and KEGG shares, never as cluster members, enrichment members or STRING "
            "pairs; every row records background_rows and control_rows_in_background.")
        if controls is not None:
            rule += (" Every row of the table, spaCR's and the published comparators', therefore uses one "
                     "background rule: the scored genes plus the control rows.")
    return {
        "legend": (
            "Published comparator rows (graph 'published', data_matched False) score the authors' own "
            "published gene clusters. Matched: the same scored gene list (genes the publication did not "
            "cluster are missing, counted per row), the same CORUM, KEGG and STRING files and the same "
            "scoring code as every sweep row, and the same control (gene labels shuffled with cluster "
            f"sizes kept, {int(shuffles)} per comparator, numpy default_rng({int(seed)})). Not matched: "
            "the data and the clustering: the published partitions come from the authors' own profiles "
            "and pipeline, not from this run's cells, and their cluster counts are the authors' choice. "
            "Compare a comparator with the sweep at a matched cluster count (nearest_sweep_resolution, "
            f"or the rows flagged nearest_{int(target)}).{rule}"),
        "comparators": out}


def _sweep_figure(summary: pd.DataFrame, path: str, published: Optional[pd.DataFrame] = None) -> str:
    """Each sweep metric against the cluster count, real and shuffled.

    :param summary: from :func:`sweep_summary`.
    :param path: the PNG written.
    :param published: rows of :func:`score_published`, drawn as points at
        their own cluster counts, real and shuffled.
    :returns: ``path``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .figures.bundle import _register_figure_data
    from .figures.style import figure_style, resolve_label_ground
    from .plot import _checked_savefig

    panels = (("CORUM_pct_enriched_may2025", "CORUM clusters enriched (%)"),
              ("KEGG_pct_enriched_may2025", "KEGG clusters enriched (%)"),
              ("STRING_f1", "STRING pair F1"),
              ("complexes_recovered_pct", "CORUM complexes in one cluster (%)"))
    colours = {"real": "#1f6f8b", "shuffled gene labels": "#9aa5b1"}
    with figure_style("print"):
        figure, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.4))
        for ax, (metric, title) in zip(axes, panels):
            for (graph, control), d in summary.groupby(["graph", "control"]):
                d = d.sort_values("clusters mean")
                ax.plot(d["clusters mean"], d[f"{metric} mean"], marker="o", ms=3,
                        color=colours.get(control, "#333333"),
                        linestyle="-" if graph == "phate" else "--",
                        label=f"{graph}, {control}")
            if published is not None:
                for k, ((name, control), d) in enumerate(published.groupby(["profile", "control"], sort=False)):
                    real = control == "real"
                    ax.scatter(d["clusters"], d[metric], s=28 if real else 14,
                               marker=("s", "^", "D", "v")[k // 2 % 4],
                               color="#0b2545" if real else "#9aa5b1", alpha=0.6, zorder=3,
                               label=f"{name}, {control} (published partition, data not matched)")
            ax.set_xscale("log")
            ax.set_xlabel("clusters (mean over seeds)")
            ax.set_title(title, fontsize=9)
        axes[-1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
        _register_figure_data(figure, summary, x="clusters mean", y=f"{panels[0][0]} mean", hue="control", kind="line")
        figure.tight_layout()
        _checked_savefig(figure, path, dpi=150, bbox_inches="tight", facecolor=resolve_label_ground("print"))
        plt.close(figure)
    return path


def _sweep_rows_from_table(table: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Row names and values of a ready profile table: ``gene`` plus numbers."""
    columns = [c for c in table.columns if c not in ("gene", "n_cells")
               and pd.api.types.is_numeric_dtype(table[c])]
    return table["gene"].astype(str).to_numpy(), table[columns].to_numpy(float)


def _sweep_setting_list(value: Any, default: Sequence[Any], cast) -> List[Any]:
    """A list setting given as a list or a comma-separated string."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return list(default)
    if isinstance(value, str):
        items = value.split(",")
    else:
        items = list(value) if isinstance(value, (list, tuple, set, np.ndarray)) else [value]
    return [cast(item) for item in items]


def _published_specs(value: Any) -> List[Dict[str, Any]]:
    """The ``ops_cluster_published`` comparators: a list of specs, or the path of a JSON list.

    :raises ValueError: when a spec has no ``name`` or ``table`` or two share a name.
    """
    import json

    if not value:
        return []
    if isinstance(value, str):
        with open(value, encoding="utf-8") as handle:
            value = json.load(handle)
    specs = [dict(spec) for spec in value]
    names = [str(spec.get("name") or "") for spec in specs]
    if any(not name for name in names) or len(set(names)) < len(names) or not all(
            spec.get("table") for spec in specs):
        raise ValueError("every ops_cluster_published entry needs a table and a name of its own")
    return specs


def cluster_sweep_phase(settings: Mapping[str, Any], genes: Optional[pd.DataFrame], folder: str,
                        report=None) -> Dict[str, Any]:
    """The ``cluster_sweep`` phase of the OPS profile path (item 916).

    :param settings: read for ``ops_cluster_rows`` (a table of ready
        profile rows, ``gene`` plus numeric columns used as given; the
        profile phase's gene rows, embedded as the evaluate phase embeds
        them, when empty), ``ops_cluster_graph`` (``'phate'``, ``'knn'`` or
        both), ``ops_cluster_knn``, ``ops_cluster_sweep_resolutions``
        (``{graph: grid}``; :data:`SWEEP_RESOLUTIONS` for a graph not
        named), ``ops_cluster_seeds``, ``ops_cluster_target_clusters``,
        ``ops_cluster_shuffles``, ``ops_reference_dir``, ``ops_cluster_gene_list`` (a table
        with a ``gene`` column; every targeting row when empty),
        ``ops_profile_min_cells``, ``ops_control_prefix``,
        ``ops_cluster_published`` (published clusterings scored as
        comparators, :func:`published_clusters` specs each with a
        ``name``, or the path of a JSON list of them),
        ``ops_cluster_published_controls`` (keep each comparator's own
        control rows in its Fisher background, default True) and
        ``ops_cluster_sweep_controls_background`` (count the run's own
        control rows in the Fisher background of the sweep rows' CORUM
        and KEGG shares, as the comparators count theirs, so every row
        of the table uses one background; default False).
    :param genes: the profile phase's gene table, or None.
    :param folder: ``dst_root``; outputs go to its
        ``results/ops_clusters``.
    :param report: called with progress lines.
    :returns: ``{"folder", "outputs", "rows", "graphs"}``.
    :raises ValueError: when no rows or no reference folder are given, a
        graph is unknown, or a published comparator has no name of its own.
    :raises ImportError: when the ``clustering`` extra is not installed.
    """
    import json
    import os

    from . import ops_reference
    from .tabular import read_table, write_table

    say = report or (lambda text: None)
    prefix = str(settings.get("ops_control_prefix") or "nontargeting")
    graphs = _sweep_setting_list(settings.get("ops_cluster_graph"), ("phate", "knn"),
                                 lambda v: str(v).strip().lower())
    unknown = [g for g in graphs if g not in SWEEP_RESOLUTIONS]
    if unknown:
        raise ValueError(f"ops_cluster_graph must name phate and/or knn; got {unknown}")
    reference_dir = _cluster_reference_dir(settings)
    if not reference_dir:
        raise ValueError("cluster_sweep needs ops_reference_dir, the folder "
                         "holding Brieflow's CORUM, KEGG and STRING benchmark tables")
    source = settings.get("ops_cluster_rows")
    if source:
        names, rows = _sweep_rows_from_table(read_table(str(source), canonicalise=False, report=None))
    elif genes is not None:
        kept = genes[genes["n_cells"] > int(settings.get("ops_profile_min_cells", 10))]
        columns = [c for c in kept.columns if c.startswith(("PC_", "w_"))]
        names = kept["gene"].astype(str).to_numpy()
        rows = ops_reference.gene_space_rows(kept[columns].to_numpy(float), columns)
    else:
        raise ValueError("cluster_sweep needs gene rows: run the profile phase first or set ops_cluster_rows")
    k = int(settings.get("ops_cluster_knn") or 12)
    grids = dict(settings.get("ops_cluster_sweep_resolutions") or {})
    seeds = _sweep_setting_list(settings.get("ops_cluster_seeds"), SWEEP_SEEDS, int)
    target = int(settings.get("ops_cluster_target_clusters") or 227)
    shuffles = int(1 if settings.get("ops_cluster_shuffles") is None else settings["ops_cluster_shuffles"])
    gene_list = settings.get("ops_cluster_gene_list")
    scored = (read_table(str(gene_list), canonicalise=False, report=None)["gene"].astype(str).to_numpy()
              if gene_list else names[~_is_control(names, prefix)])
    refs = sweep_references(reference_dir)
    out_dir = os.path.join(_reports_dir(folder), "ops_clusters")
    os.makedirs(out_dir, exist_ok=True)
    outputs: Dict[str, str] = {}
    partitions: Dict[Tuple[str, int, float], np.ndarray] = {}
    tags = []
    for kind in graphs:
        tag = "phate" if kind == "phate" else f"knn{k}"
        tags.append(tag)
        grid = list(grids.get(kind) or grids.get(tag) or SWEEP_RESOLUTIONS[kind])
        for seed in seeds:
            graph = gene_graph(rows, kind, k=k, seed=seed)
            assignments = pd.DataFrame({"gene": names})
            for (run_seed, resolution), labels in leiden_partitions(graph, grid, [seed]).items():
                partitions[(tag, run_seed, resolution)] = labels
                assignments[f"leiden_r{resolution}"] = labels
            outputs[f"assignments_{tag}_s{seed}"] = write_table(
                assignments, os.path.join(out_dir, f"assignments_{tag}_s{seed}.csv.gz"), canonicalise=False)
            say(f"cluster_sweep: {tag} seed {seed}: {len(grid)} resolutions")
    sweep_background = bool(settings.get("ops_cluster_sweep_controls_background"))
    table = score_partitions(names, partitions, refs, shuffles, genes=scored, report=say, control_prefix=prefix,
                             controls_background=sweep_background)
    summary = sweep_summary(table, target)
    outputs["sweep_rows"] = write_table(table, os.path.join(out_dir, "sweep_rows.csv"), canonicalise=False)
    outputs["sweep_summary"] = write_table(summary, os.path.join(out_dir, "sweep_summary.csv"),
                                           canonicalise=False)
    specs = _published_specs(settings.get("ops_cluster_published"))
    published_rows = None
    if specs:
        keep = bool(True if settings.get("ops_cluster_published_controls") is None
                    else settings["ops_cluster_published_controls"])
        published = {str(spec["name"]): published_clusters(spec, prefix, keep) for spec in specs}
        published_rows = score_published(published, scored, refs, shuffles, control_prefix=prefix,
                                         record_background=sweep_background)
        combined = pd.concat([table.assign(data_matched=True), published_rows.assign(data_matched=False)],
                             ignore_index=True)
        outputs["sweep_rows_with_published"] = write_table(
            combined, os.path.join(out_dir, "sweep_rows_with_published.csv"), canonicalise=False)
        counts = ({name: int(_is_control(np.array(list(clusters), dtype=object), prefix).sum())
                   for name, clusters in published.items()} if keep else None)
        sweep_controls = (int(table["control_rows_in_background"].iloc[0])
                          if sweep_background and len(table) else None)
        record = published_record(published_rows, specs, scored, summary, target, shuffles,
                                  PUBLISHED_CONTROL_SEED, counts, sweep_controls)
        path = os.path.join(out_dir, "published_comparators.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=1)
        outputs["published_comparators"] = path
        say(f"cluster_sweep: {len(specs)} published comparators scored on the same genes")
    outputs["figure"] = _sweep_figure(summary, os.path.join(out_dir, "sweep.png"), published_rows)
    return {"folder": out_dir, "outputs": outputs, "rows": int(len(names)), "graphs": tags}


#: Bootstrap ``b`` of consensus replicate ``r`` draws its guides with seed
#: ``ops_consensus_draw_seed + CONSENSUS_REPLICATE_STRIDE * r + b``.
CONSENSUS_REPLICATE_STRIDE = 20

#: Bootstrap ``b`` of a consensus run with clustering seed ``s`` builds its
#: PHATE graph and Leiden partition with seed ``s * CONSENSUS_SEED_STRIDE + b``.
CONSENSUS_SEED_STRIDE = 100

#: Brieflow's published clustering: 209 clusters over its 2,647 active
#: genes. A gene set of ``n`` genes is cut into ``round(n * 209 / 2647)``.
CONSENSUS_K_RATIO = (209, 2647)

#: The replicate count whose calibration gate passed (Design D, 2026-11-11):
#: changing it needs a new gate record.
GATED_REPLICATES = 20

#: The calibrated test's metrics: unit key and output name.
CALIBRATED_METRICS: Tuple[Tuple[str, str], ...] = (
    ("cx", "complexes"), ("pr", "STRING pairs"), ("gm", "STRING pairs, per-gene capped"))


def _is_control_row(names: Sequence[str], prefix: str) -> np.ndarray:
    """Control rows: the control prefix or a non-targeting pseudo-gene."""
    lowered = pd.Series(np.asarray(names, dtype=object)).astype(str).str.lower()
    return lowered.str.startswith((prefix.lower(), "ntpseudo")).to_numpy()


def match_resolution(graph, k: int, seed: int, mask: Optional[np.ndarray] = None, *,
                     lo: float = 1e-3, hi: float = 1e3, iters: int = 22, passes: int = -1
                     ) -> Tuple[np.ndarray, float]:
    """The Leiden partition whose cluster count is nearest a target.

    A bisection on the resolution, on a log scale: each step runs
    :func:`leiden_partitions` once at the geometric mean of the bounds.
    With ``passes`` above 0 each step runs only that many Leiden passes
    (:func:`leiden_short`), and the chosen resolution is then optimised to
    the end once, with the same seed, for the returned labels (item 948).

    :param graph: from :func:`gene_graph`.
    :param k: the target cluster count.
    :param seed: the Leiden seed of every step.
    :param mask: the rows counted (the targeting genes); every row when None.
    :param lo: the lowest resolution tried.
    :param hi: the highest resolution tried.
    :param iters: the most steps; the search stops early at exactly ``k``.
    :param passes: the Leiden passes of each step; 0 or less (every step runs
        until it stops improving) keeps the search of item 928.
    :returns: ``(labels, resolution)`` of the step nearest ``k`` (the first
        on a tie).
    :raises ImportError: when the ``clustering`` extra is not installed.
    """
    mask = np.ones(graph.vcount(), bool) if mask is None else np.asarray(mask, bool)
    best = None
    for _ in range(int(iters)):
        mid = np.sqrt(lo * hi)
        labels = (leiden_partitions(graph, [mid], [seed])[(int(seed), mid)] if int(passes) < 1
                  else leiden_short(graph, mid, seed, passes))
        count = len(np.unique(labels[mask]))
        if best is None or abs(count - k) < abs(best[2] - k):
            best = (labels, mid, count)
        if count == k:
            break
        if count < k:
            lo = mid
        else:
            hi = mid
    if int(passes) >= 1:
        return leiden_partitions(graph, [best[1]], [seed])[(int(seed), best[1])], float(best[1])
    return best[0], float(best[1])


def _unit_rows(rows: np.ndarray) -> np.ndarray:
    """Rows scaled to unit length."""
    return rows / np.clip(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12, None)


def _split_merge_to_k(unit: np.ndarray, labels: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Split the largest cluster (cosine 2-means) or merge the smallest into its nearest centroid, to ``k``."""
    labels = pd.factorize(labels)[0]
    while True:
        values, counts = np.unique(labels, return_counts=True)
        if len(values) == k:
            return pd.factorize(labels)[0]
        if len(values) < k:
            idx = np.flatnonzero(labels == values[np.argmax(counts)])
            centres = unit[rng.choice(idx, 2, replace=False)]
            for _ in range(20):
                side = np.argmax(unit[idx] @ centres.T, axis=1)
                if side.min() == side.max():
                    side = np.arange(len(idx)) % 2
                centres = _unit_rows(np.vstack([unit[idx[side == j]].mean(0) for j in (0, 1)]))
            labels[idx[side == 1]] = labels.max() + 1
        else:
            small = values[np.argmin(counts)]
            centres = _unit_rows(np.vstack([unit[labels == j].mean(0) for j in values]))
            similarity = centres @ centres[values == small][0]
            similarity[values == small] = -np.inf
            labels[labels == small] = values[np.argmax(similarity)]
            labels = pd.factorize(labels)[0]


def match_count(rows: np.ndarray, labels: np.ndarray, k: int, mask: Optional[np.ndarray] = None,
                seed: int = 0, tolerance: float = 0.1) -> Tuple[np.ndarray, bool]:
    """Bring a partition to the target cluster count when it is too far off.

    :param rows: the clustered rows, one per label.
    :param labels: the partition.
    :param k: the target count, over the ``mask`` rows.
    :param mask: the rows counted (the targeting genes); every row when None.
    :param seed: the seed of the 2-means splits.
    :param tolerance: a count within ``k * tolerance`` of ``k`` is kept.
    :returns: ``(labels, adjusted)``: labels renumbered from 0 in order of
        first appearance. When adjusted, the ``mask`` rows are split (the
        largest cluster by cosine 2-means) or merged (the smallest into its
        nearest centroid) to exactly ``k``; a control row keeps its cluster
        when no targeting row shared it, else it follows the most common new
        label of that cluster's targeting rows.
    """
    labels = np.asarray(labels)
    mask = np.ones(len(labels), bool) if mask is None else np.asarray(mask, bool)
    count = len(np.unique(labels[mask]))
    if abs(count - k) <= tolerance * k:
        return pd.factorize(labels)[0], False
    targeting = _split_merge_to_k(_unit_rows(np.asarray(rows, float)[mask]), labels[mask].copy(), int(k),
                                  np.random.default_rng(seed))
    out = np.empty(len(labels), int)
    out[mask] = targeting
    following = targeting.max() + 1
    old = pd.Series(labels[mask]).to_numpy()
    for i in np.flatnonzero(~mask):
        same = old == labels[i]
        out[i] = np.bincount(targeting[same]).argmax() if same.any() else following + int(labels[i])
    return pd.factorize(out)[0], True


def guide_bootstrap_profiles(rows: np.ndarray, names: Sequence[str], guide_rows: np.ndarray,
                             guide_genes: Sequence[str], guide_cells: Sequence[float], seed: int, *,
                             control_prefix: str = "nontargeting") -> np.ndarray:
    """One guide bootstrap of a gene profile table.

    Every targeting gene's guides are drawn with replacement, and its row is
    shifted by the change of the cell-weighted guide mean:
    ``row + (mean of the drawn guides - mean of all its guides)``, each mean
    weighted by the guides' cell counts. This rebuilds the profile from the
    drawn guides without aggregating the cells again. Control rows (one
    barcode each) and genes without guide rows are not resampled.

    :param rows: the gene profile, one row per name.
    :param names: the row names; guides are matched on them.
    :param guide_rows: one row per guide, in the profile's columns.
    :param guide_genes: each guide's gene.
    :param guide_cells: each guide's cell count.
    :param seed: the generator seed; genes draw in row order.
    :param control_prefix: rows named with it (or ``NTpseudo``) are controls.
    :returns: the bootstrap rows, a new array.
    """
    groups, drawn = _guide_draw(names, guide_genes, seed, control_prefix)
    return _guide_shift(rows, groups, drawn, guide_rows, guide_cells)


def _guide_draw(names: Sequence[str], guide_genes: Sequence[str], seed: int, control_prefix: str
                ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Every row's own guide indices and one bootstrap draw of them (:func:`guide_bootstrap_profiles`).

    :param names: the row names.
    :param guide_genes: each guide's gene.
    :param seed: the generator seed; genes draw in row order.
    :param control_prefix: rows named with it (or ``NTpseudo``) are controls and draw nothing.
    :returns: ``(groups, drawn)``, one integer array per row each.
    """
    names = np.asarray(names).astype(str)
    groups = _guide_groups(names, guide_genes, _is_control_row(names, control_prefix))
    rng = np.random.default_rng(seed)
    drawn = [rng.choice(ix, len(ix), replace=True) if len(ix) else ix for ix in groups]
    return groups, drawn


def _guide_groups(names: Sequence[str], guide_genes: Sequence[str],
                  control: np.ndarray) -> List[np.ndarray]:
    """The guide indices of every profile row; empty for a control row or a gene without guides.

    :param names: the row names.
    :param guide_genes: each guide's gene.
    :param control: True for the control rows.
    :returns: one integer array per row, in guide order.
    """
    members: Dict[str, List[int]] = {}
    for i, gene in enumerate(np.asarray(guide_genes).astype(str)):
        members.setdefault(gene, []).append(i)
    empty = np.array([], int)
    return [np.array(members[g], int) if g in members and not control[i] else empty
            for i, g in enumerate(np.asarray(names).astype(str))]


def _guide_shift(rows: np.ndarray, groups: Sequence[np.ndarray], drawn: Sequence[np.ndarray],
                 guide_rows: np.ndarray, guide_cells: Sequence[float]) -> np.ndarray:
    """A gene profile rebuilt from drawn guides.

    Every row with guides moves by the cell-weighted mean of its drawn guides
    minus the cell-weighted mean of its own guides.

    :param rows: the gene profile.
    :param groups: each row's own guide indices (:func:`_guide_groups`).
    :param drawn: each row's drawn guide indices.
    :param guide_rows: one row per guide.
    :param guide_cells: each guide's cell count.
    :returns: the shifted rows, a new array.
    """
    guide_rows = np.asarray(guide_rows, float)
    cells = np.asarray(guide_cells, float)
    shift = np.zeros((len(groups), guide_rows.shape[1]))
    for i, (ix, bx) in enumerate(zip(groups, drawn)):
        if len(ix):
            shift[i] = ((cells[bx] @ guide_rows[bx]) / cells[bx].sum()
                        - (cells[ix] @ guide_rows[ix]) / cells[ix].sum())
    return np.asarray(rows, float) + shift


def coclustering_matrix(partitions: Sequence[np.ndarray]) -> np.ndarray:
    """The share of partitions in which two rows share a cluster.

    :param partitions: label vectors over the same rows; -1 marks a row left
        out of that partition.
    :returns: a symmetric single-precision ``rows x rows`` matrix in [0, 1]
        with ones on the diagonal (every row present at least once). With
        no row left out it is the co-occurrence count divided by the number
        of partitions; otherwise each pair is divided by the partitions
        holding both rows, and a pair never held together is 0.
    :raises ValueError: when no partition is given.
    """
    partitions = [np.asarray(p) for p in partitions]
    if not partitions:
        raise ValueError("coclustering_matrix needs at least one partition")
    n = len(partitions[0])
    together = np.zeros((n, n), np.float32)
    missing = any((p < 0).any() for p in partitions)
    both = np.zeros((n, n), np.float32) if missing else None
    for labels in partitions:
        present = labels >= 0
        together += (labels[:, None] == labels[None, :]) & present[:, None]
        if missing:
            both += present[:, None] & present[None, :]
    if not missing:
        together /= len(partitions)
        return together
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(both > 0, together / np.where(both > 0, both, 1), 0).astype(np.float32)


def consensus_partition(cooc: np.ndarray, k: int, mask: Optional[np.ndarray] = None, *,
                        method: str = "average", seed: int = 0, min_cooc: float = 0.0
                        ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """The consensus partition of a co-clustering matrix, at a target count.

    :param cooc: from :func:`coclustering_matrix`.
    :param k: the target cluster count over the ``mask`` rows.
    :param mask: the rows counted (the targeting genes); every row when None.
    :param method: ``'average'``, average linkage on ``1 - cooc`` cut into
        ``t`` clusters with ``t`` bisected over [2, 4k] to the count nearest
        ``k`` (Monti et al. 2003); or ``'leiden'``, Leiden on the graph of
        the pairs whose co-clustering exceeds ``min_cooc`` (weight = the
        co-clustering), its resolution matched to ``k`` by
        :func:`match_resolution`.
    :param seed: the Leiden seed (``'leiden'`` only).
    :param min_cooc: the edge floor (``'leiden'`` only).
    :returns: ``(labels, info)``; every row has a cluster. ``info`` holds the
        ``cut`` (average) or ``resolution`` (leiden) and ``clusters``.
    :raises ValueError: for an unknown method.
    """
    cooc = np.asarray(cooc)
    mask = np.ones(len(cooc), bool) if mask is None else np.asarray(mask, bool)
    if method == "average":
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        distance = 1 - cooc
        np.fill_diagonal(distance, 0)
        tree = linkage(squareform(distance, checks=False), "average")
        lo, hi, best = 2, 4 * int(k), None
        while lo <= hi:
            mid = (lo + hi) // 2
            labels = fcluster(tree, mid, "maxclust")
            count = len(np.unique(labels[mask]))
            if best is None or abs(count - k) < abs(best[1] - k):
                best = (labels, count, mid)
            if count == k:
                break
            if count < k:
                lo = mid + 1
            else:
                hi = mid - 1
        return best[0], {"cut": int(best[2]), "clusters": int(best[1])}
    if method == "leiden":
        igraph = _optional("igraph")
        i, j = np.nonzero(np.triu(cooc > min_cooc, 1))
        graph = igraph.Graph(n=len(cooc), edges=list(zip(i.tolist(), j.tolist())), directed=False)
        graph.es["weight"] = cooc[i, j].astype(float).tolist()
        labels, resolution = match_resolution(graph, int(k), int(seed), mask)
        return labels, {"resolution": resolution, "clusters": int(len(np.unique(labels[mask])))}
    raise ValueError(f"the consensus method must be 'average' or 'leiden'; got {method!r}")


def consensus_stability(cooc: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Each row's mean co-clustering with the other rows of its own cluster.

    A description of a partition, not a criterion for choosing one: no
    stability measure (this one, :func:`_draw_agreement`, or the half-split
    adjusted Rand index S) selects the cluster count or the number of
    draws, because S is too flat (about 0.03 between the top settings) to
    tell them apart (item 1179). Any selector that uses one must warn.

    :param cooc: from :func:`coclustering_matrix`.
    :param labels: the consensus partition.
    :returns: one value per row in [0, 1]; 1 for a row alone in its cluster.
    """
    labels = np.asarray(pd.factorize(np.asarray(labels))[0])
    out = np.ones(len(labels))
    for cluster in np.unique(labels):
        idx = np.flatnonzero(labels == cluster)
        if len(idx) > 1:
            out[idx] = (cooc[np.ix_(idx, idx)].sum(1) - 1) / (len(idx) - 1)
    return out


def guide_bootstrap_consensus(draw, n_boot: int, k: int, mask: Optional[np.ndarray] = None, *,
                              seed: int = 100, knn: int = 10, method: str = "average",
                              min_cooc: float = 0.0, rows: Optional[np.ndarray] = None,
                              match: bool = True, force_genes: bool = True, min_stability: float = 0.5,
                              n_jobs: int = 1, report=None, graph_of=None,
                              resolutions: Optional[Mapping[int, float]] = None) -> Dict[str, Any]:
    """Guide-bootstrap consensus clustering (item 928).

    Bootstrap ``b`` clusters ``draw(b)`` (a guide bootstrap of the profile,
    :func:`guide_bootstrap_profiles`) with PHATE (``knn`` cosine
    neighbours, :func:`gene_graph`) and Leiden at the target count
    (:func:`match_resolution`), both seeded ``seed * 100 + b``. The
    co-clustering matrix of the ``n_boot`` partitions
    (:func:`coclustering_matrix`) is cut into the consensus partition
    (:func:`consensus_partition`), which :func:`match_count` then brings
    within 10 % of ``k`` on ``rows`` with ``seed``.

    :param draw: ``draw(b) -> rows`` for ``b`` from 0 to ``n_boot - 1``, or
        a sequence of row arrays; every draw has the same rows in the same
        order.
    :param n_boot: the number of bootstraps.
    :param k: the target cluster count over the ``mask`` rows.
    :param mask: the rows counted (the targeting genes); every row when None.
    :param seed: the clustering seed.
    :param knn: PHATE's neighbours.
    :param method: see :func:`consensus_partition`.
    :param min_cooc: see :func:`consensus_partition`.
    :param rows: the rows :func:`match_count` splits and merges on; the
        first draw when None.
    :param match: False skips :func:`match_count`.
    :param force_genes: True assigns every gene to a cluster. False makes
        each row whose :func:`consensus_stability` is below
        ``min_stability`` a singleton (counted as unassigned) and skips
        :func:`match_count`.
    :param min_stability: see ``force_genes``.
    :param n_jobs: PHATE's worker count.
    :param report: called with one progress line per bootstrap.
    :param graph_of: ``graph_of(rows, seed) -> graph`` builds each
        bootstrap graph instead of PHATE (item 992); None keeps PHATE.
    :param resolutions: a fixed Leiden resolution per target count, keyed by
        ``k`` (item 1154, alpha; :func:`fixed_resolutions` computes them the
        design-D A1c way). When ``k`` is a key, every bootstrap runs Leiden
        once at that resolution with its usual seed and skips the bisection
        of :func:`match_resolution`; None, or a mapping without ``k``, keeps
        the per-bootstrap bisection (bit-identical to before).
    :returns: ``{"labels", "cooc", "stability", "cut_labels", "runs",
        "adjusted", "unassigned", "cut", "resolution_mode", "draw_agreement"}``: the final labels (from 0), the
        co-clustering matrix, each row's stability, the labels of the cut
        before any adjustment, one record per bootstrap (``bootstrap``,
        ``seed``, ``resolution``, ``resolution_mode`` ('fixed' or
        'matched'), ``clusters``, ``seconds``, ``ari_to_consensus``), whether the
        count was adjusted, the unassigned rows (a boolean array), the own
        record of the consensus cut and the draw-to-consensus agreement
        (:func:`_draw_agreement`).
    :raises ValueError: for fewer than one bootstrap.
    :raises ImportError: when the ``clustering`` extra is not installed.
    """
    import time

    if int(n_boot) < 1:
        raise ValueError(f"guide_bootstrap_consensus needs at least one bootstrap; got {n_boot}")
    fetch = draw if callable(draw) else draw.__getitem__
    partitions, runs, first = [], [], None
    fixed = None if not resolutions or int(k) not in {int(key) for key in resolutions} else float(
        {int(key): value for key, value in resolutions.items()}[int(k)])
    mode = "matched" if fixed is None else "fixed"
    for b in range(int(n_boot)):
        started = time.perf_counter()
        boot = np.asarray(fetch(b), float)
        first = boot if first is None else first
        run_seed = int(seed) * CONSENSUS_SEED_STRIDE + b
        graph = (gene_graph(boot, "phate", seed=run_seed, knn=int(knn), n_jobs=n_jobs)
                 if graph_of is None else graph_of(boot, run_seed))
        boot_mask = np.ones(len(boot), bool) if mask is None else np.asarray(mask, bool)
        if fixed is None:
            labels, resolution = match_resolution(graph, int(k), run_seed, boot_mask)
        else:
            labels, resolution = leiden_partitions(graph, [fixed], [run_seed])[(run_seed, fixed)], fixed
        partitions.append(np.asarray(labels))
        runs.append({"bootstrap": b, "seed": run_seed, "resolution": resolution, "resolution_mode": mode,
                     "clusters": int(len(np.unique(labels[boot_mask]))),
                     "seconds": round(time.perf_counter() - started, 3)})
        if report is not None:
            report(f"consensus bootstrap {b + 1}/{n_boot}: {runs[-1]['clusters']} clusters")
    cooc = coclustering_matrix(partitions)
    cut, info = consensus_partition(cooc, int(k), mask, method=method, seed=int(seed), min_cooc=min_cooc)
    stability = consensus_stability(cooc, cut)
    unassigned = np.zeros(len(cut), bool)
    adjusted = False
    if not force_genes:
        labels = np.asarray(pd.factorize(cut)[0])
        unassigned = stability < min_stability
        labels[unassigned] = labels.max() + 1 + np.arange(int(unassigned.sum()))
    elif match:
        labels, adjusted = match_count(first if rows is None else rows, cut, int(k), mask, int(seed))
    else:
        labels = pd.factorize(cut)[0]
    agreement = _draw_agreement(partitions, labels, mask)
    for run, ari in zip(runs, agreement["per_draw"]):
        run["ari_to_consensus"] = ari
    return {"labels": np.asarray(labels), "cooc": cooc, "stability": stability, "cut_labels": np.asarray(cut),
            "runs": runs, "adjusted": bool(adjusted), "unassigned": unassigned, "cut": info,
            "resolution_mode": mode, "draw_agreement": agreement}


def _draw_agreement(partitions: Sequence[np.ndarray], labels: np.ndarray,
                   mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """How far each draw of a consensus is from the consensus (item 1182).

    The adjusted Rand index of the partition of every draw against the final
    consensus labels, over the ``mask`` rows. A wide spread means single
    draws disagree a lot, so a consensus of few draws moves between runs.
    It is reported, never used to choose the draws or the cluster count
    (item 1179: stability is too flat to select either; see
    :func:`consensus_stability`).

    :param partitions: one label array per draw, all over the same rows.
    :param labels: the consensus labels over those rows.
    :param mask: the rows compared (the targeting genes); every row when None.
    :returns: ``{"draws", "per_draw", "mean", "sd", "min", "max"}``: the
        number of draws, the index of each draw (rounded to 6 places) and their
        mean, standard deviation (``ddof=1``; 0 for one draw), minimum and
        maximum.
    """
    from sklearn.metrics import adjusted_rand_score

    labels = np.asarray(labels)
    counted = np.ones(len(labels), bool) if mask is None else np.asarray(mask, bool)
    per_draw = [round(float(adjusted_rand_score(labels[counted], np.asarray(part)[counted])), 6)
                for part in partitions]
    values = np.asarray(per_draw, float)
    spread = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return {"draws": len(per_draw), "per_draw": per_draw,
            "mean": round(float(values.mean()), 6) if len(values) else None,
            "sd": round(spread, 6), "min": round(float(values.min()), 6) if len(values) else None,
            "max": round(float(values.max()), 6) if len(values) else None}


def fixed_resolutions(profile: np.ndarray, ks: Sequence[int], mask: Optional[np.ndarray] = None, *,
                      seed: int = 42, knn: int = 10, n_jobs: int = 1, graph_of=None) -> Dict[int, float]:
    """One Leiden resolution per target count, from the non-resampled profile (item 1154, alpha).

    The design-D A1c way: the PHATE graph of the full profile (``knn``
    cosine neighbours, seeded ``seed``) is bisected once per target by
    :func:`match_resolution` (same seed), and the resulting resolution is
    what :func:`guide_bootstrap_consensus` (``resolutions``) reuses for every
    bootstrap and replicate.

    Fixed resolutions are the reproducibility path: on the plate A S12F
    benchmark they reproduce the recipe partitions exactly (adjusted Rand
    index 1.000 on 120 of 120). Matching the resolution per redraw (the
    default) is an equally valid alternative: its agreement with the recipe
    equals the recipe's own replicate-to-replicate agreement (0.316 against
    0.318 at 221 clusters, 0.268 against 0.267 at 466), so it differs only
    by seed noise.

    :param profile: one row per gene, controls included, not resampled.
    :param ks: the target cluster counts.
    :param mask: the rows counted (the targeting genes); every row when None.
    :param seed: the PHATE and Leiden seed.
    :param knn: PHATE's neighbours.
    :param n_jobs: PHATE's worker count.
    :param graph_of: ``graph_of(rows, seed) -> graph`` instead of PHATE.
    :returns: ``{k: resolution}``, one entry per distinct ``k``.
    :raises ImportError: when the ``clustering`` extra is not installed.
    """
    profile = np.asarray(profile, float)
    graph = (gene_graph(profile, "phate", seed=int(seed), knn=int(knn), n_jobs=n_jobs)
             if graph_of is None else graph_of(profile, int(seed)))
    counted = np.ones(len(profile), bool) if mask is None else np.asarray(mask, bool)
    return {int(k): float(match_resolution(graph, int(k), int(seed), counted)[1])
            for k in dict.fromkeys(int(k) for k in ks)}


_SNF_NEIGHBOURS, _SNF_MU, _SNF_ITERATIONS = 20, 0.5, 20
_PAIRS_FAST_PASSES = 2
_PAIRS_SEARCHES = ("fast", "exact")


def leiden_short(graph, resolution: float, seed: int, passes: int) -> np.ndarray:
    """One Leiden partition that stops after a fixed number of passes.

    :param graph: an undirected weighted ``igraph.Graph``.
    :param resolution: the RB configuration model's resolution.
    :param seed: the Leiden seed.
    :param passes: the optimiser passes (``n_iterations``).
    :returns: the labels, one per vertex.
    :raises ImportError: when the ``clustering`` extra is not installed.
    """
    return leiden_partitions(graph, [resolution], [seed],
                             n_iterations=passes)[(int(seed), resolution)]


def _snf_unit(x: np.ndarray, single: bool) -> np.ndarray:
    """Rows scaled to unit length, in the precision of :func:`snf_fuse`."""
    if not single:
        return _unit_rows(x)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norm > 0, norm, 1)


def _snf_affinity(view: np.ndarray, neighbours: int, mu: float, single: bool) -> np.ndarray:
    """One view's row-normalised scaled exponential affinity (:func:`snf_fuse`)."""
    kind = np.float32 if single else np.float64
    view = np.asarray(view, kind)
    x = _snf_unit(view + kind(1e-12) * (np.abs(view).sum(1, keepdims=True) == 0), single)
    if single:
        distance = np.sqrt(np.maximum(kind(2) - kind(2) * x @ x.T, 0))
    else:
        distance = np.sqrt(np.maximum(2 - 2 * x @ x.T, 0))
    scale = np.sort(distance, 1)[:, 1:neighbours + 1].mean(1)
    eps = (scale[:, None] + scale[None, :] + distance) / (kind(3) if single else 3)
    weight = np.exp(-distance ** 2 / ((kind(mu) if single else mu) * eps))
    return weight / weight.sum(1, keepdims=True)


def _snf_full(weight: np.ndarray, single: bool) -> np.ndarray:
    """The full transition matrix of an affinity: off-diagonal halves, 0.5 on the diagonal."""
    kind = np.float32 if single else np.float64
    out = weight.copy()
    np.fill_diagonal(out, 0)
    out = out / ((kind(2) if single else 2) * out.sum(1, keepdims=True))
    np.fill_diagonal(out, kind(0.5) if single else 0.5)
    return out


def _snf_local(weight: np.ndarray, neighbours: int, single: bool):
    """The sparse local transition matrix: each row's ``neighbours`` strongest affinities, normalised."""
    from scipy import sparse

    nearest = np.argsort(-weight, 1)[:, :neighbours]
    rows = np.repeat(np.arange(len(weight)), neighbours)
    values = weight[rows, nearest.ravel()]
    if single:
        matrix = sparse.csr_matrix((values, (rows, nearest.ravel())), shape=weight.shape, dtype=np.float32)
        return sparse.diags((1.0 / np.asarray(matrix.sum(1)).ravel()).astype(np.float32)) @ matrix
    matrix = sparse.csr_matrix((values, (rows, nearest.ravel())), shape=weight.shape)
    return sparse.diags(1.0 / np.asarray(matrix.sum(1)).ravel()) @ matrix


def snf_fuse(views: Sequence[np.ndarray], *, neighbours: int = _SNF_NEIGHBOURS, mu: float = _SNF_MU,
             iterations: int = _SNF_ITERATIONS, single: bool = False) -> np.ndarray:
    """Similarity network fusion of several views of the same rows.

    Each view's rows are scaled to unit length (a row of zeros gets a
    tiny constant first) and turned into a scaled exponential affinity on
    the Euclidean distance, with ``eps`` the mean of the two rows' mean
    distance to their ``neighbours`` nearest rows and their own distance.
    The full and the local (``neighbours`` nearest) transition matrices then
    cross-diffuse for ``iterations`` rounds, each view taking the mean of
    the others (Wang et al. 2014, Nat Methods), and the fused network is
    the symmetric mean of the views.

    :param views: arrays with the same rows, any column count.
    :param neighbours: the neighbours of the kernel scale and of the local
        matrices.
    :param mu: the kernel's width factor.
    :param iterations: the cross-diffusion rounds.
    :param single: True computes in single precision (item 948's fast
        search; differences near 1e-6 of the fused values); False in
        double precision, as the published analysis.
    :returns: the fused affinity, a symmetric double-precision matrix.
    """
    kind = np.float32 if single else np.float64
    weights = [_snf_affinity(view, int(neighbours), mu, single) for view in views]
    status = [_snf_full(w, single) for w in weights]
    kernels = [_snf_local(w, int(neighbours), single) for w in weights]
    half = kind(2) if single else 2
    for _ in range(int(iterations)):
        fused = []
        for i in range(len(status)):
            others = sum(status[j] for j in range(len(status)) if j != i) / (
                kind(len(status) - 1) if single else (len(status) - 1))
            step = np.asarray(kernels[i] @ (kernels[i] @ others.T).T)
            fused.append(_snf_full((step + step.T) / half, single))
        status = fused
    mean = sum(status) / (kind(len(status)) if single else len(status))
    return np.asarray((mean + mean.T) / half, np.float64)


def phase_guide_medians(cells: pd.DataFrame, columns: Sequence[str], *, row_column: str = "row",
                        guide_column: str = "sgRNA", mitotic_column: str = "mitotic"
                        ) -> Dict[str, Dict[str, Tuple[np.ndarray, int]]]:
    """Every guide's median cell in each cell-cycle phase.

    :param cells: one row per cell with ``row_column`` (the profile row the
        cell belongs to), ``guide_column``, ``mitotic_column`` (bool) and
        ``columns``.
    :param columns: the per-cell columns summarised (the cells' TVN PCs).
    :param row_column: the profile row of each cell.
    :param guide_column: the guide of each cell.
    :param mitotic_column: True for a mitotic cell.
    :returns: ``{"I": {...}, "M": {...}}`` for interphase and mitotic
        cells: ``"<row>|<guide>" -> (median, cell count)``, the median in
        the cells' own precision.
    """
    values = cells[list(columns)].to_numpy()
    mitotic = cells[mitotic_column].fillna(False).astype(bool).to_numpy()
    keys = cells[row_column].astype(str).to_numpy() + "|" + cells[guide_column].astype(str).to_numpy()
    out: Dict[str, Dict[str, Tuple[np.ndarray, int]]] = {}
    for phase, chosen in (("I", ~mitotic), ("M", mitotic)):
        idx = np.flatnonzero(chosen)
        groups = pd.Series(idx).groupby(keys[idx]).indices
        out[phase] = {key: (np.median(values[idx[members]], 0), len(members))
                      for key, members in groups.items()}
    return out


def phase_view(names: Sequence[str], mask: np.ndarray, guides: Mapping[str, Sequence[str]],
               medians: Mapping[str, Tuple[np.ndarray, int]], seed: Optional[int], width: int) -> np.ndarray:
    """One guide bootstrap of a cell-cycle phase view of the profile rows.

    Each targeting row draws its guides with replacement (``seed``; rows in
    order, guides in the order given); a control row keeps its guides. The
    row is the cell-weighted mean of the drawn guides' medians in this
    phase. Rows are then robust z-scored against the control rows that
    have cells in the phase (median, 1.4826 x MAD); a row without cells in
    the phase is 0, like a control.

    :param names: the clustered rows.
    :param mask: True for the targeting rows.
    :param guides: each row's guides (those with cells).
    :param medians: one phase of :func:`phase_guide_medians`.
    :param seed: the draw seed; None keeps every row's own guides.
    :param width: the median's length.
    :returns: the view, one double-precision row per name.
    """
    rng = None if seed is None else np.random.default_rng(int(seed))
    view = np.zeros((len(names), int(width)))
    has = np.zeros(len(names), bool)
    for i, name in enumerate(names):
        own = list(guides.get(str(name), ()))
        if mask[i] and rng is not None and own:
            own = [own[p] for p in rng.choice(len(own), len(own), replace=True)]
        found = [medians[f"{name}|{g}"] for g in own if f"{name}|{g}" in medians]
        if found:
            weight = np.array([n for _, n in found], float)
            view[i] = (weight[:, None] * np.vstack([v for v, _ in found])).sum(0) / weight.sum()
            has[i] = True
    controls = (~np.asarray(mask, bool)) & has
    if not controls.any():
        return np.where(has[:, None], view, 0)
    from .batch_correction import MAD_SCALE_ROUNDED, _center, _scale

    centre = _center(view[controls], True, skipna=False)
    spread = _scale(view[controls], True, centre=centre, skipna=False,
                    constant=MAD_SCALE_ROUNDED, zero_scale="unit")
    return np.where(has[:, None], (view - centre) / spread, 0)


def fused_phate_graph(fused: np.ndarray, seed: int, *, knn: int = 10):
    """PHATE's graph on a fused affinity, as a weighted igraph graph.

    The distance is ``max(S) - S`` with a zero diagonal (PHATE with a
    precomputed distance, ``knn`` neighbours, one job); the diffusion
    operator is made symmetric, ``(P + P.T) / 2``.

    :param fused: from :func:`snf_fuse`.
    :param seed: PHATE's seed.
    :param knn: PHATE's neighbours.
    :returns: an undirected weighted ``igraph.Graph``.
    :raises ImportError: when the ``clustering`` extra is not installed.
    """
    distance = fused.max() - fused
    np.fill_diagonal(distance, 0)
    return _phate_graph(distance, "precomputed_distance", seed=int(seed), knn=int(knn), n_jobs=1)


def _pairs_graph(boot: np.ndarray, phases: Sequence[np.ndarray], seed: int, knn: int, fast: bool):
    """The PHATE graph of one bootstrap of the pairs mode."""
    graph, weights = fused_phate_graph(snf_fuse([boot, *phases], single=fast), seed, knn=knn)
    graph.es["weight"] = weights.tolist()
    return graph


_PAIRS_JOB: Dict[str, Any] = {}


def _pairs_bootstrap(b: int, resolution: Optional[float] = None) -> Tuple[int, np.ndarray, float, float]:
    """One bootstrap of :func:`pairs_bootstrap_consensus` (also run in worker processes)."""
    import time

    job = _PAIRS_JOB
    started = time.process_time()
    run_seed = int(job["seed"]) * CONSENSUS_SEED_STRIDE + b
    graph = _pairs_graph(np.asarray(job["fetch"](b), float), job["views"](b), run_seed, job["knn"], job["fast"])
    if resolution is None:
        labels, resolution = match_resolution(graph, job["k"], run_seed, job["mask"],
                                              passes=_PAIRS_FAST_PASSES if job["fast"] else -1)
    else:
        labels = leiden_short(graph, resolution, run_seed, _PAIRS_FAST_PASSES)
    return b, np.asarray(labels), float(resolution), time.process_time() - started


def pairs_bootstrap_consensus(draw, views, n_boot: int, k: int, mask: Optional[np.ndarray] = None, *,
                              seed: int = 100, knn: int = 10, rows: Optional[np.ndarray] = None,
                              search: str = "fast", workers: int = 1, match: bool = True,
                              report=None) -> Dict[str, Any]:
    """The gene-pairs consensus: SNF of three views, PHATE and Leiden, over guide bootstraps (item 948).

    Bootstrap ``b`` fuses ``draw(b)`` (a guide bootstrap of the profile)
    with ``views(b)`` (the interphase and mitosis views of the same guide
    draw, :func:`phase_view`) by :func:`snf_fuse`, builds PHATE's graph on
    the fused network (:func:`fused_phate_graph`) and clusters it with
    Leiden at the target count, PHATE and Leiden seeded ``seed * 100 + b``.
    The co-clustering matrix of the partitions is cut to ``k`` by average
    linkage and the count matched on ``rows`` with ``seed``, as
    :func:`guide_bootstrap_consensus` does.

    ``search`` ``'exact'`` runs every bootstrap as the published analysis:
    double-precision fusion and a full resolution search. ``'fast'`` runs
    the resolution search on bootstrap 0 only, with 2 Leiden passes per
    step and one full run at the chosen resolution; the other bootstraps
    run Leiden once at that resolution with 2 passes, and the fusion is
    computed in single precision. Its partitions differ from the exact ones but met the
    published accuracy intervals on held-out plate A (about 10 times
    faster).

    :param draw: ``draw(b) -> rows``, or a sequence of row arrays.
    :param views: ``views(b) -> (interphase, mitosis)`` rows, or a sequence
        of such pairs.
    :param n_boot: the number of bootstraps.
    :param k: the target cluster count over the ``mask`` rows.
    :param mask: the rows counted (the targeting genes); every row when None.
    :param seed: the clustering seed.
    :param knn: PHATE's neighbours.
    :param rows: the rows :func:`match_count` splits and merges on; the
        first draw when None.
    :param search: ``'fast'`` or ``'exact'``.
    :param workers: processes for the bootstraps after the first (fork
        start only; 1 runs them in this process). The co-clustering matrix
        is summed in bootstrap order, so the result does not depend on it.
    :param match: False skips :func:`match_count`.
    :param report: called with one progress line per bootstrap.
    :returns: ``{"labels", "cooc", "stability", "cut_labels", "runs",
        "adjusted", "cut", "resolution"}``; ``runs`` holds each
        bootstrap's ``bootstrap``, ``seed``, ``resolution``, ``clusters``
        and ``cpu_seconds``.
    :raises ValueError: for fewer than one bootstrap or an unknown search.
    :raises ImportError: when the ``clustering`` extra is not installed.
    """
    import multiprocessing

    if int(n_boot) < 1:
        raise ValueError(f"pairs_bootstrap_consensus needs at least one bootstrap; got {n_boot}")
    if search not in _PAIRS_SEARCHES:
        raise ValueError(f"the pairs search must be one of {list(_PAIRS_SEARCHES)}; got {search!r}")
    fast = search == "fast"
    fetch = draw if callable(draw) else draw.__getitem__
    first = np.asarray(fetch(0), float)
    mask = np.ones(len(first), bool) if mask is None else np.asarray(mask, bool)
    _PAIRS_JOB.clear()
    _PAIRS_JOB.update(fetch=fetch, views=views if callable(views) else views.__getitem__, seed=int(seed),
                      knn=int(knn), k=int(k), mask=mask, fast=fast)
    results: Dict[int, Tuple[np.ndarray, float, float]] = {}
    pending = list(range(int(n_boot)))
    resolution = None
    if fast:
        _, labels, resolution, seconds = _pairs_bootstrap(0)
        results[0] = (labels, resolution, seconds)
        pending = pending[1:]
    use_pool = int(workers) > 1 and len(pending) > 1 and "fork" in multiprocessing.get_all_start_methods()
    if use_pool:
        from .resource_log import _guard_workers
        workers = max(1, int(_guard_workers("ops_consensus", int(workers), 3 * len(first) * len(first) * 8)))
        use_pool = workers > 1
    try:
        if use_pool:
            with multiprocessing.get_context("fork").Pool(min(int(workers), len(pending))) as pool:
                done = pool.starmap(_pairs_bootstrap, [(b, resolution) for b in pending], chunksize=1)
        else:
            done = [_pairs_bootstrap(b, resolution) for b in pending]
    finally:
        _PAIRS_JOB.clear()
    for b, labels, found, seconds in done:
        results[b] = (labels, found, seconds)
    runs, partitions = [], []
    for b in range(int(n_boot)):
        labels, found, seconds = results[b]
        partitions.append(labels)
        runs.append({"bootstrap": b, "seed": int(seed) * CONSENSUS_SEED_STRIDE + b, "resolution": found,
                     "clusters": int(len(np.unique(labels[mask]))), "cpu_seconds": round(seconds, 3)})
        if report is not None:
            report(f"pairs consensus bootstrap {b + 1}/{n_boot}: {runs[-1]['clusters']} clusters")
    cooc = coclustering_matrix(partitions)
    cut, info = consensus_partition(cooc, int(k), mask, method="average")
    if match:
        labels, adjusted = match_count(first if rows is None else rows, cut, int(k), mask, int(seed))
    else:
        labels, adjusted = pd.factorize(cut)[0], False
    return {"labels": np.asarray(labels), "cooc": cooc, "stability": consensus_stability(cooc, cut),
            "cut_labels": np.asarray(cut), "runs": runs, "adjusted": bool(adjusted), "cut": info,
            "resolution": resolution}


def single_partition(rows: np.ndarray, k: int, mask: Optional[np.ndarray] = None, *, seed: int = 100,
                     knn: int = 10, n_jobs: int = 1) -> Tuple[np.ndarray, Dict[str, Any]]:
    """One PHATE + Leiden partition at a target count: the consensus comparator.

    :param rows: the profile rows.
    :param k: the target cluster count over the ``mask`` rows.
    :param mask: the rows counted; every row when None.
    :param seed: the PHATE and Leiden seed (and :func:`match_count`'s).
    :param knn: PHATE's neighbours.
    :param n_jobs: PHATE's worker count.
    :returns: ``(labels, info)``: :func:`match_resolution` on
        :func:`gene_graph`, then :func:`match_count`; ``info`` holds the
        ``resolution``, ``clusters`` and ``adjusted``.
    :raises ImportError: when the ``clustering`` extra is not installed.
    """
    rows = np.asarray(rows, float)
    mask = np.ones(len(rows), bool) if mask is None else np.asarray(mask, bool)
    graph = gene_graph(rows, "phate", seed=int(seed), knn=int(knn), n_jobs=n_jobs)
    labels, resolution = match_resolution(graph, int(k), int(seed), mask)
    labels, adjusted = match_count(rows, labels, int(k), mask, int(seed))
    return labels, {"resolution": resolution, "clusters": int(len(np.unique(labels[mask]))),
                    "adjusted": bool(adjusted)}


def target_cluster_count(n_genes: int, ratio: Sequence[int] = CONSENSUS_K_RATIO) -> int:
    """The cluster count matched to Brieflow's for a gene set.

    The cluster count is set by this ratio (or ``ops_consensus_k``), never
    chosen by a stability measure (item 1179, :func:`consensus_stability`).

    :param n_genes: the targeting genes clustered.
    :param ratio: ``(clusters, genes)`` of the reference clustering.
    :returns: ``round(n_genes * clusters / genes)``.
    """
    return int(round(int(n_genes) * int(ratio[0]) / int(ratio[1])))


#: The cluster counts :func:`evaluate_consensus_defaults` tries, as fractions of the current default
#: count (item 1178); the default itself is always in the grid.
CONSENSUS_EVALUATION_K_FRACTIONS = (0.5, 0.625, 0.75, 1.0)

#: The consensus draws :func:`evaluate_consensus_defaults` tries; the current default is always added.
CONSENSUS_EVALUATION_DRAWS = (10, 20)


def split_reference_complexes(complexes: Mapping[str, Sequence[str]], genes: Sequence[str], seed: int = 0
                              ) -> Dict[str, Any]:
    """Split reference complexes into a tuning half and a held-out half, by complex (item 1178).

    Only complexes with at least two members among ``genes`` count. Their
    sorted names are permuted with ``seed`` and alternate between the
    halves. Each half's units are its complexes, each with the index pairs
    of its members; a held-out pair that is also a pair of a tuning complex
    is dropped from the held-out half (and a held-out complex left with no
    pair is dropped), so nothing scored as held out was seen in tuning.

    :param complexes: ``{complex: member genes}``.
    :param genes: the scored genes, in row order.
    :param seed: the permutation seed.
    :returns: ``{"tuning", "held_out"}``, each a list of ``(name, pairs)``
        with ``pairs`` an ``n x 2`` integer array of row indices.
    """
    import itertools

    index = {str(g): i for i, g in enumerate(genes)}
    members = {}
    for name, listed in complexes.items():
        rows = sorted({index[str(m)] for m in listed if str(m) in index})
        if len(rows) >= 2:
            members[str(name)] = rows
    names = sorted(members)
    order = np.random.default_rng(int(seed)).permutation(len(names))
    halves = {names[i]: k % 2 for k, i in enumerate(order)}

    def pairs_of(name: str) -> List[Tuple[int, int]]:
        """Every member pair of one complex."""
        return list(itertools.combinations(members[name], 2))

    tuning = [(n, np.array(pairs_of(n), int).reshape(-1, 2)) for n in names if halves[n] == 0]
    seen = {tuple(p) for _n, pairs in tuning for p in pairs.tolist()}
    held = []
    for name in (n for n in names if halves[n] == 1):
        kept = [p for p in pairs_of(name) if p not in seen]
        if kept:
            held.append((name, np.array(kept, int).reshape(-1, 2)))
    return {"tuning": tuning, "held_out": held}


def complex_coclustering_units(labels: np.ndarray, units: Sequence[Tuple[str, np.ndarray]],
                               mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Per complex, how much more often its pairs share a cluster than size-matched chance (item 1178).

    A complex's value is the share of its pairs in one cluster minus the
    probability that two random ``mask`` rows share a cluster given the
    cluster sizes (the pair probability of :func:`size_matched_null`),
    in percentage points.

    :param labels: one cluster per row.
    :param units: from :func:`split_reference_complexes`.
    :param mask: the rows counted for the cluster sizes (the targeting genes); every row when None.
    :returns: one value per unit.
    """
    labels = np.asarray(labels)
    counted = np.ones(len(labels), bool) if mask is None else np.asarray(mask, bool)
    sizes = np.unique(labels[counted], return_counts=True)[1].astype(float)
    n = sizes.sum()
    chance = float((sizes * (sizes - 1)).sum() / (n * (n - 1))) if n > 1 else 0.0
    return np.array([100.0 * (float(np.mean(labels[p[:, 0]] == labels[p[:, 1]])) - chance) for _n, p in units])


def _interval(values: np.ndarray, resamples: np.ndarray, ci: float) -> Tuple[float, float, float]:
    """The mean of ``values`` and the percentile interval of its means over ``resamples`` (rows of indices)."""
    means = values[resamples].mean(axis=1)
    tail = (1 - ci) / 2
    return float(values.mean()), float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def evaluate_consensus_defaults(settings: Mapping[str, Any], genes: Optional[pd.DataFrame],
                                guides: Optional[pd.DataFrame], complexes: Mapping[str, Sequence[str]], *,
                                ks: Optional[Sequence[int]] = None, draws: Optional[Sequence[int]] = None,
                                repeats: int = 3, split_seed: int = 0, resamples: int = 2000,
                                ci: float = 0.95, report=None) -> Dict[str, Any]:
    """Evaluate the consensus cluster count k and draws on held-out references (item 1178; an evaluation only).

    It NEVER changes a setting: the report says whether a change is
    supported and the user decides. The consensus is the one the
    ``cluster_consensus`` phase runs (:func:`_guide_inputs`,
    :func:`_consensus_options`, :func:`_run_consensus`), with ``k`` and
    ``ops_consensus_bootstraps`` replaced per grid cell.

    1. The reference complexes are split by complex into a tuning half and
       a held-out half (:func:`split_reference_complexes`, ``split_seed``).
    2. Every cell of the ``ks`` x ``draws`` grid (the current default k and
       draws are always in it) is clustered ``repeats`` times; repeat ``r``
       uses ``ops_consensus_seed + r`` and ``ops_consensus_draw_seed + 1000 r``
       (repeat 0 is the phase's own run). Each partition is scored per
       complex by :func:`complex_coclustering_units` (pairs in one cluster
       above size-matched chance, in points), and a complex's value is its
       mean over the repeats.
    3. The best cell is chosen on the TUNING half only (ties: the default,
       then fewer draws, then the k nearest the default).
    4. On the HELD-OUT half every grid cell is scored with a ``ci``
       percentile interval from ``resamples`` complex resamples (seed 0;
       the same resamples for every cell), reported in the grid as
       ``held_out_ci_low``/``held_out_ci_high`` (item 1178b), and so is the
       paired difference of the best cell and the default.
    5. A change is recommended only when the best is not the default, the
       paired difference's interval lies above 0 and the best's held-out
       score is above the default's interval.

    The draw-to-draw variance (item 1182) is reported per cell: the
    standard deviation of the held-out score between repeats and the
    spread of each draw's adjusted Rand index against its consensus
    (``draw_agreement``).

    :param settings: the ``ops_consensus_*`` and row settings, as the phase reads them.
    :param genes: the profile phase's gene table (or None with ``ops_cluster_rows``).
    :param guides: the profile phase's guide table (or None with ``ops_consensus_guides``).
    :param complexes: ``{complex: member genes}``, for example
        ``spacr.ops_reference.reference_groups("CORUM", folder)``.
    :param ks: the cluster counts; None takes
        :data:`CONSENSUS_EVALUATION_K_FRACTIONS` of the default k.
    :param draws: the draw counts; None takes :data:`CONSENSUS_EVALUATION_DRAWS`.
    :param repeats: consensus runs per grid cell (2 or more).
    :param split_seed: the seed of the complex split.
    :param resamples: complex resamples of the intervals.
    :param ci: the interval's coverage.
    :param report: called with one progress line per consensus run.
    :returns: ``{"default", "best", "recommendation", "applied", "grid",
        "split", "settings"}``; ``applied`` is always False.
    :raises ValueError: for fewer than two repeats or fewer than two
        complexes in either half.
    """
    from types import SimpleNamespace

    if int(repeats) < 2:
        raise ValueError("evaluate_consensus_defaults needs at least two repeats to report the draw-to-draw variance")
    say = report or (lambda text: None)
    data = _guide_inputs(settings, genes, guides)
    mask = np.asarray(data["mask"], bool)
    base = _consensus_options(settings, int(mask.sum()))
    default = (int(base.k), int(base.n_boot))
    grid_k = sorted({default[0], *(int(k) for k in (ks if ks else
                                                   (round(default[0] * f) for f in CONSENSUS_EVALUATION_K_FRACTIONS)))})
    grid_d = sorted({default[1], *(int(d) for d in (draws if draws else CONSENSUS_EVALUATION_DRAWS))})
    split = split_reference_complexes(complexes, np.asarray(data["order"]).astype(str), split_seed)
    if len(split["tuning"]) < 2 or len(split["held_out"]) < 2:
        raise ValueError(f"evaluate_consensus_defaults needs at least two reference complexes in each half; got "
                         f"{len(split['tuning'])} tuning and {len(split['held_out'])} held out")
    rows = _draw(data, None)
    cells: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for k in grid_k:
        for n_boot in grid_d:
            options = SimpleNamespace(**{**vars(base), "k": int(k), "n_boot": int(n_boot)})
            tuning, held, agreement = [], [], []
            for r in range(int(repeats)):
                result = _run_consensus(data, options, base.seed + r, base.draw_seed + 1000 * r, rows)
                tuning.append(complex_coclustering_units(result["labels"], split["tuning"], mask))
                held.append(complex_coclustering_units(result["labels"], split["held_out"], mask))
                agreement.append(result["draw_agreement"])
                say(f"consensus evaluation: k {k}, {n_boot} draws, repeat {r + 1}/{repeats}")
            cells[(k, n_boot)] = {"tuning": np.mean(tuning, axis=0), "held": np.mean(held, axis=0),
                                  "held_by_repeat": [float(np.mean(h)) for h in held], "agreement": agreement}
    best = max(cells, key=lambda key: (round(float(cells[key]["tuning"].mean()), 9), key == default,
                                       -key[1], -abs(key[0] - default[0])))
    picks = np.random.default_rng(0).integers(0, len(split["held_out"]), (int(resamples), len(split["held_out"])))
    scored = {key: _interval(cells[key]["held"], picks, ci) for key in cells}
    difference = _interval(cells[best]["held"] - cells[default]["held"], picks, ci)
    change = bool(best != default and difference[1] > 0 and scored[best][0] > scored[default][2])
    grid = []
    for (k, n_boot), cell in cells.items():
        spread = [a["sd"] for a in cell["agreement"]]
        grid.append({"k": k, "draws": n_boot, "is_default": (k, n_boot) == default, "is_best": (k, n_boot) == best,
                     "tuning_score": round(float(cell["tuning"].mean()), 6),
                     "held_out_score": round(float(cell["held"].mean()), 6),
                     "held_out_ci_low": round(scored[(k, n_boot)][1], 6),
                     "held_out_ci_high": round(scored[(k, n_boot)][2], 6),
                     "held_out_by_repeat": [round(v, 6) for v in cell["held_by_repeat"]],
                     "held_out_repeat_sd": round(float(np.std(cell["held_by_repeat"], ddof=1)), 6),
                     "held_out_repeat_range": round(float(np.ptp(cell["held_by_repeat"])), 6),
                     "draw_ari_mean": round(float(np.mean([a["mean"] for a in cell["agreement"]])), 6),
                     "draw_ari_sd": round(float(np.mean(spread)), 6)})

    def summary(key: Tuple[int, int]) -> Dict[str, Any]:
        """One grid cell's held-out score with its interval."""
        mean, low, high = scored[key]
        return {"k": key[0], "draws": key[1], "held_out_score": round(mean, 6), "ci_low": round(low, 6),
                "ci_high": round(high, 6), "tuning_score": round(float(cells[key]["tuning"].mean()), 6)}

    reason = ("the best tuning cell is the current default" if best == default else
              "the held-out gain is beyond the interval" if change else
              "the held-out gain is not beyond the interval, so the default stays")
    return {"default": summary(default), "best": summary(best),
            "recommendation": {"change": change, "k": best[0] if change else default[0],
                               "draws": best[1] if change else default[1],
                               "difference": round(difference[0], 6), "difference_ci_low": round(difference[1], 6),
                               "difference_ci_high": round(difference[2], 6), "reason": reason,
                               "how": ("set ops_consensus_k and ops_consensus_bootstraps by hand after review; "
                                       "this evaluation never changes a setting")},
            "applied": False, "grid": sorted(grid, key=lambda row: (row["k"], row["draws"])),
            "split": {"seed": int(split_seed), "tuning_complexes": len(split["tuning"]),
                      "held_out_complexes": len(split["held_out"]),
                      "held_out_pairs": int(sum(len(p) for _n, p in split["held_out"]))},
            "settings": {"repeats": int(repeats), "resamples": int(resamples), "ci": float(ci),
                         "seed": int(base.seed), "draw_seed": int(base.draw_seed), "genes": int(mask.sum())}}


def write_consensus_evaluation(evaluation: Mapping[str, Any], folder: str) -> Dict[str, str]:
    """Write an :func:`evaluate_consensus_defaults` report: ``consensus_evaluation.json`` and ``_grid.csv``.

    :param evaluation: the report.
    :param folder: the output folder (made when missing).
    :returns: ``{"json", "grid"}`` paths.
    """
    import json

    from .tabular import write_table

    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "consensus_evaluation.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(evaluation, handle, indent=1, default=str)
    grid = pd.DataFrame(evaluation["grid"])
    grid["held_out_by_repeat"] = grid["held_out_by_repeat"].map(lambda v: ";".join(str(x) for x in v))
    return {"json": path, "grid": write_table(grid, os.path.join(folder, "consensus_evaluation_grid.csv"),
                                              canonicalise=False)}


def calibrated_reference(genes: Sequence[str], refs: Mapping[str, Any], half: Optional[int] = 1
                         ) -> Dict[str, Any]:
    """The units the calibrated test scores on one gene set and reference half.

    :param genes: the scored genes, in the order of the labels scored.
    :param refs: from :func:`sweep_references` (``groups``, ``halves`` and
        ``positives``).
    :param half: 0 (SELECT) or 1 (REPORT): the complexes of that half and
        the STRING pairs of that half
        (:func:`spacr.ops_reference.pair_half`); None keeps every pair and
        the REPORT complexes.
    :returns: ``{"genes", "n", "complexes", "cx_members", "pi", "pj",
        "pgenes", "pair_index"}``: CORUM complexes with at least three of
        their members among ``genes`` (name and member rows), the STRING
        pairs as sorted row indices, the genes with at least one pair and,
        for each, the indices of its pairs.
    """
    from .ops_reference import pair_half

    genes = np.asarray(genes).astype(str)
    index = {g: i for i, g in enumerate(genes)}
    wanted = 1 if half is None else int(half)
    complexes = []
    for name, members in refs["groups"].items():
        idx = np.array([index[x] for x in members if x in index], int)
        if len(idx) >= 3 and refs["halves"].get(name) == wanted:
            complexes.append((name, idx))
    pairs = {(a, b) for a, b in refs["positives"] if a in index and b in index
             and (half is None or pair_half(a, b) == half)}
    pp = np.array(sorted((index[a], index[b]) for a, b in pairs), int).reshape(-1, 2)
    by_gene: Dict[int, List[int]] = {}
    for unit, (i, j) in enumerate(zip(pp[:, 0], pp[:, 1])):
        by_gene.setdefault(int(i), []).append(unit)
        by_gene.setdefault(int(j), []).append(unit)
    pgenes = np.array(sorted(by_gene), int)
    return {"genes": genes, "n": len(genes), "complexes": complexes,
            "cx_members": [idx for _, idx in complexes], "pi": pp[:, 0], "pj": pp[:, 1],
            "pgenes": pgenes, "pair_index": [np.array(by_gene[g]) for g in pgenes]}


def _sizes(labels: np.ndarray) -> Tuple[int, ...]:
    """Cluster sizes, largest first."""
    return tuple(sorted(np.unique(labels, return_counts=True)[1].tolist(), reverse=True))


def _recovered(labels: np.ndarray, reference: Mapping[str, Any]) -> np.ndarray:
    """Per complex: at least half its members in one cluster."""
    return np.array([np.unique(labels[idx], return_counts=True)[1].max() / len(idx) >= 0.5
                     for idx in reference["cx_members"]], bool)


def size_matched_null(sizes: Sequence[int], reference: Mapping[str, Any], nperm: int = 200
                      ) -> Dict[str, Any]:
    """The size-matched null of the calibrated test's units.

    Gene labels are permuted with the exact cluster sizes kept; the seed is
    taken from the size vector, so the same sizes give the same null.

    :param sizes: cluster sizes, largest first (as a partition's sizes).
    :param reference: from :func:`calibrated_reference`.
    :param nperm: the permutations.
    :returns: ``complex_prob`` (each complex's recovery probability) and
        ``pair_prob`` (the probability two genes share a cluster, exact).
    """
    import hashlib

    sizes = tuple(int(s) for s in sizes)
    sz = np.asarray(sizes)
    labels = np.repeat(np.arange(len(sz)), sz)
    rng = np.random.default_rng(int(hashlib.md5(str(sizes).encode()).hexdigest()[:8], 16))
    recovered = [_recovered(labels[rng.permutation(len(labels))], reference) for _ in range(int(nperm))]
    n = sz.sum()
    return {"complex_prob": np.mean(recovered, 0) if recovered else np.zeros(len(reference["cx_members"])),
            "pair_prob": float((sz * (sz - 1.0)).sum() / (n * (n - 1.0)))}


def partition_units(labels: np.ndarray, reference: Mapping[str, Any],
                    nulls: Optional[Dict[Tuple[int, ...], Dict[str, Any]]] = None, nperm: int = 200
                    ) -> Dict[str, np.ndarray]:
    """Per-unit excess of one partition over the size-matched null.

    :param labels: one label per gene of ``reference``.
    :param reference: from :func:`calibrated_reference`.
    :param nulls: a cache ``{sizes: null}`` filled as needed.
    :param nperm: the null's permutations.
    :returns: ``cx`` (each complex: recovered minus its null probability),
        ``pr`` (each STRING pair: in one cluster minus the null
        co-membership probability), ``gm`` (each gene with a pair: the mean
        of its pairs' ``pr``, the per-gene-capped metric) and the raw values
        ``cx_raw``, ``pr_raw``, ``gm_raw``.
    """
    labels = np.asarray(labels)
    nulls = {} if nulls is None else nulls
    sizes = _sizes(labels)
    if sizes not in nulls:
        nulls[sizes] = size_matched_null(sizes, reference, nperm)
    null = nulls[sizes]
    recovered = _recovered(labels, reference).astype(float)
    together = (labels[reference["pi"]] == labels[reference["pj"]]).astype(float)
    pr = together - null["pair_prob"]
    return {"cx": recovered - null["complex_prob"], "pr": pr,
            "gm": np.array([pr[ix].mean() for ix in reference["pair_index"]]),
            "cx_raw": recovered, "pr_raw": together,
            "gm_raw": np.array([together[ix].mean() for ix in reference["pair_index"]])}


def stack_units(units: Sequence[Mapping[str, np.ndarray]], raw: bool = False) -> Dict[str, np.ndarray]:
    """Replicates by units arrays of :func:`partition_units` results.

    :param units: one result per replicate, in replicate order.
    :param raw: True stacks the raw values under the same keys.
    :returns: ``{"cx", "pr", "gm"}``, each ``replicates x units``.
    """
    suffix = "_raw" if raw else ""
    return {key: np.vstack([u[key + suffix] for u in units]) for key, _ in CALIBRATED_METRICS}


@lru_cache(maxsize=4)
def _sign_patterns(n: int) -> np.ndarray:
    """Every sign pattern of ``n`` replicates, single precision."""
    import itertools

    return np.array(list(itertools.product([1.0, -1.0], repeat=n)), dtype=np.float32)


def signflip_exact(d: Sequence[float], one_sided: bool = False) -> float:
    """Exact paired sign-flip p-value over replicate differences.

    :param d: one difference per replicate.
    :param one_sided: True tests ``mean(d) > 0``; False is two-sided.
    :returns: the share of the ``2^R`` sign patterns whose mean is at least
        as extreme as the observed mean (every pattern enumerated for
        ``R <= 20``; for more replicates 200,000 random patterns, seed 0);
        1.0 when every difference is 0. The comparison runs in float64 with a
        relative tolerance, and the result is never below the exact minimum
        ``2 / 2^R`` (two-sided) or ``1 / 2^R`` (one-sided), because the observed
        sign pattern is one of the ``2^R`` patterns.
    """
    d = np.asarray(d, float)
    n = len(d)
    observed = d.mean()
    if np.allclose(d, 0):
        return 1.0
    if n <= 20:
        signs = _sign_patterns(n)
    else:
        signs = np.random.default_rng(0).choice([-1.0, 1.0], size=(200000, n))
    means = (signs.astype(float) @ d) / n
    tol = 1e-12 * max(float(np.abs(d).max()), 1e-300)
    if one_sided:
        p = float(np.mean(means >= observed - tol))
        return max(p, 0.5 ** n)
    p = float(np.mean(np.abs(means) >= abs(observed) - tol))
    return max(p, 2.0 * 0.5 ** n)


#: The resampling units :func:`two_level_draws` accepts.
DRAW_UNITS = ("gene", "unit", "component")

#: The resampling unit of each calibrated endpoint (item 1151b): complex
#: recovery is resampled by complex (the cluster bootstrap of
#: :func:`complex_cluster_bootstrap`, calibrated on plate A nulls), the
#: pair-based scores (STRING pairs, capped STRING pairs) by gene (the gene
#: bootstrap, conservative on the same nulls; clustering pairs by complex was
#: liberal there).
DEFAULT_DRAW_UNITS: Dict[str, str] = {"cx": "unit", "pr": "gene", "gm": "gene"}

#: The ``ci_method`` written for each resampling unit.
CI_METHODS: Dict[str, str] = {"unit": "cluster bootstrap (replicates x units)",
                              "gene": "gene bootstrap (replicates x genes)",
                              "component": "component bootstrap (replicates x connected components)"}


def _unit_genes(kind: str, reference: Mapping[str, Any]) -> List[np.ndarray]:
    """The gene rows each unit of a metric is made of."""
    if kind == "cx":
        return [np.asarray(m, dtype=np.int64) for m in reference["cx_members"]]
    if kind == "pr":
        return [np.array([i, j], dtype=np.int64) for i, j in zip(reference["pi"], reference["pj"])]
    return [np.array([g], dtype=np.int64) for g in reference["pgenes"]]


def unit_components(kind: str, reference: Mapping[str, Any]) -> np.ndarray:
    """The connected component of each unit of a metric.

    Two units are in one component when they share a gene, directly or
    through other units (complexes through shared members, STRING pairs
    through the pair graph).

    :param kind: ``'cx'``, ``'pr'`` or ``'gm'``.
    :param reference: from :func:`calibrated_reference`.
    :returns: one component index per unit, numbered from 0.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    members = _unit_genes(kind, reference)
    n = int(reference["n"])
    if not members:
        return np.zeros(0, dtype=np.int64)
    first = np.concatenate([np.full(len(m) - 1, m[0]) for m in members if len(m)])
    rest = np.concatenate([m[1:] for m in members if len(m)])
    graph = coo_matrix((np.ones(len(first)), (first, rest)), shape=(n, n))
    _, gene_component = connected_components(graph, directed=False)
    _, labels = np.unique(gene_component[[m[0] for m in members]], return_inverse=True)
    return labels.astype(np.int64)


#: The cluster resampling schemes of :func:`cluster_bootstrap_draws`.
CLUSTER_SCHEMES = ("pairs", "wild")


class WildNullDraws(np.ndarray):
    """The raw wild-scheme draws of :func:`cluster_bootstrap_draws` (item 1161b).

    They are null draws centred on 0 (the sign flip imposes the null), not
    draws of the effect, so :func:`two_level_p` refuses them (it would test
    the null draws against 0 and give p near 1 for any effect). Use
    :func:`per_query_cluster_test` (or :func:`per_query_cluster_bootstrap`,
    which returns ``estimate - draws`` as a plain array). ``np.asarray``
    gives the plain values.
    """


WILD_RAW_DRAWS_MESSAGE = (
    "two_level_p got the raw null-centred draws of cluster_bootstrap_draws(scheme='wild'); they are null "
    "draws, not effect draws, and give p near 1 whatever the effect. Use per_query_cluster_test(d, clusters, "
    "B, seed, 'wild') for the estimate, interval and p (or per_query_cluster_bootstrap for draws on the "
    "estimate scale).")


def cluster_bootstrap_draws(d_rep: np.ndarray, clusters: Optional[Sequence[int]] = None, *, draws: int = 10000,
                            seed: int = 0, chunk_cells: int = 4_000_000, scheme: str = "pairs",
                            on_dominant: str = "raise") -> np.ndarray:
    """The replicate x cluster bootstrap draws of a paired per-unit effect (item 1151b).

    Each draw first resamples the ``R`` replicates with replacement
    (``rng.integers(0, R, R)``), averages the drawn replicates per unit,
    then resamples the clusters with replacement (``rng.integers(0, C, C)``)
    and takes the mean over units weighted by how often each unit's
    cluster was drawn. With ``clusters`` None every unit is its own cluster:
    this is the cluster bootstrap over CORUM complexes of
    :func:`complex_cluster_bootstrap`. The draws equal, for the same seed,
    the loop::

        for b in range(B):
            dU = d[rng.integers(0, R, R)].mean(0)
            w = np.bincount(rng.integers(0, C, C), minlength=C)[clusters]
            stat[b] = (w * dU).sum() / max(w.sum(), 1e-12)

    computed here for blocks of draws at once.

    ``scheme='wild'`` (item 1161) keeps the replicate draw and replaces the
    cluster multiplicities by one random sign per cluster
    (``2 * rng.integers(0, 2, C) - 1``): the draw is
    ``sum(s * dU) / units``, the wild cluster bootstrap (sign flip of the
    cluster sums) with the null of no effect imposed. Its draws are centred
    on 0, not on the estimate (:func:`per_query_cluster_bootstrap` shifts
    them). Item 1161b: they come back as :class:`WildNullDraws`, which
    :func:`two_level_p` refuses, and the scheme refuses clusters whose
    largest holds more than :data:`DOMINANT_CLUSTER_SHARE` of the units
    (``on_dominant``). The ``'pairs'`` draws are unchanged (a plain array).

    :param d_rep: ``replicates x units`` per-replicate, per-unit
        differences (arm minus comparator, paired by replicate).
    :param clusters: one cluster index per unit (``0 .. C-1``); None makes
        every unit a cluster.
    :param draws: the bootstrap draws (B).
    :param seed: the generator seed.
    :param chunk_cells: the largest ``draws x units`` block held at once.
    :param scheme: ``'pairs'`` resamples the clusters (the default, item
        1151b); ``'wild'`` flips the sign of each cluster (item 1161).
    :param on_dominant: ``'wild'`` only: ``'raise'`` (default), ``'warn'``
        or ``'ignore'`` when the largest cluster holds more than
        :data:`DOMINANT_CLUSTER_SHARE` of the units.
    :returns: one effect per draw, in the units of ``d_rep``
        (:class:`WildNullDraws` for ``'wild'``).
    :raises ValueError: for an unknown ``scheme``, a ``clusters`` of the
        wrong length, or a dominant cluster under ``'wild'``.
    """
    if scheme not in CLUSTER_SCHEMES:
        raise ValueError(f"scheme must be one of {list(CLUSTER_SCHEMES)}; got {scheme!r}")
    d = np.atleast_2d(np.asarray(d_rep, float))
    replicates, units = d.shape
    cluster = np.arange(units) if clusters is None else np.asarray(clusters, dtype=np.int64)
    if len(cluster) != units:
        raise ValueError(f"clusters has {len(cluster)} entries for {units} units")
    n = int(cluster.max()) + 1 if len(cluster) else 0
    wild = scheme == "wild"
    if wild:
        _check_dominant(cluster, on_dominant)
    rng = np.random.default_rng(seed)
    draws = int(draws)
    picks = np.empty((draws, replicates), dtype=np.int64)
    drawn = np.empty((draws, n), dtype=np.int64)
    for b in range(draws):
        picks[b] = rng.integers(0, replicates, replicates)
        drawn[b] = rng.integers(0, 2, n) if wild else rng.integers(0, n, n)
    out = np.empty(draws)
    step = max(1, int(chunk_cells) // max(units * replicates, n, 1))
    for start in range(0, draws, step):
        stop = min(draws, start + step)
        block = stop - start
        if wild:
            w = (2 * drawn[start:stop] - 1).astype(float)[:, cluster]
        else:
            offsets = np.arange(block)[:, None]
            w = np.bincount((offsets * n + drawn[start:stop]).ravel(), minlength=block * n).reshape(block, n)
            w = w.astype(float)[:, cluster]
        mean_units = d[picks[start:stop]].mean(1)
        out[start:stop] = (w * mean_units).sum(1) / np.maximum(np.abs(w).sum(1), 1e-12)
    return out.view(WildNullDraws) if wild else out


def complex_cluster_bootstrap(d_rep_cx: np.ndarray, B: int = 10000, seed: int = 0
                              ) -> Tuple[float, float, float, float]:
    """The complex-cluster bootstrap of complex excess (item 1151b), the one implementation.

    Replicates and CORUM complexes are resampled
    (:func:`cluster_bootstrap_draws`, every complex a cluster); the interval
    is the 2.5 and 97.5 percentiles of the draws and the p-value is
    :func:`two_level_p` of the same draws,
    ``min(1, 2 min(P(D* <= 0), P(D* >= 0)) + 1/B)``.

    Calibration (the null-check recipe): ``B = 2000`` and seed = the null
    index ``i``; (1a) ``numpy.random.default_rng(1151000 + i)`` permutes the
    gene labels across all replicate partitions of both arms, (1b)
    ``numpy.random.default_rng(1152000 + i)`` splits 20 seed partitions
    10 / 10. On plate A the complexes p < 0.05 rate was 6.7 % (1a, 95 %
    interval 3.9 to 10.6 %; resampling genes instead gave 15.4 %) and 4.2 %
    (1b, 2.0 to 7.5 %). Endpoints of one comparison are Holm-corrected
    together (:func:`call_effects`).

    :param d_rep_cx: ``R x C`` per-replicate, per-complex excess of arm A
        minus arm B, paired by replicate (fractions).
    :param B: the bootstrap draws.
    :param seed: the generator seed.
    :returns: ``(effect_pts, ci_low_pts, ci_high_pts, p)``: 100 times the
        mean of ``d_rep_cx``, 100 times the percentile interval, and p.
    """
    d = np.atleast_2d(np.asarray(d_rep_cx, float))
    stat = cluster_bootstrap_draws(d, None, draws=B, seed=seed)
    return (100 * float(d.mean()), 100 * float(np.percentile(stat, 2.5)), 100 * float(np.percentile(stat, 97.5)),
            two_level_p(stat))


#: The clustering rules of :func:`query_clusters`.
QUERY_CLUSTER_RULES = ("primary", "component", "community", "split")

#: Item 1161b: the largest share of the query genes one cluster may hold in
#: the ``'split'`` and ``'community'`` rules of :func:`query_clusters`; a
#: larger cluster is cut into Louvain communities of the co-membership graph.
QUERY_CLUSTER_SHARE_CAP = 0.2

#: Item 1161b: above this share of the units in one cluster the wild cluster
#: bootstrap is refused (:func:`cluster_bootstrap_draws`,
#: :func:`per_query_cluster_test`): the sign flip of that one cluster decides
#: half of the draws, so the null draws are nearly two-point at about
#: plus/minus the estimate and p stays near 1 whatever the effect. See
#: ``CALIBRATION_1161b.md`` for the size and power curve that sets it.
DOMINANT_CLUSTER_SHARE = 0.5

#: Item 1161b: the error text of the dominant-cluster guard.
DOMINANT_CLUSTER_MESSAGE = (
    "the largest cluster holds {share:.1%} of the units (more than DOMINANT_CLUSTER_SHARE = {limit:.0%}); "
    "the wild cluster bootstrap then has almost no power (the sign of that one cluster decides the draws). "
    "Cluster the queries with query_clusters(queries, complexes, rule='split') so no cluster holds more than "
    "QUERY_CLUSTER_SHARE_CAP, or pass on_dominant='warn' to run anyway.")

#: The ``ci_method`` of :func:`per_query_cluster_test` for each scheme.
QUERY_CLUSTER_CI_METHODS: Dict[str, str] = {
    "wild": "wild cluster bootstrap (sign flip of query-gene cluster sums, null imposed)",
    "pairs": "cluster bootstrap (query-gene clusters resampled)"}

#: The test of each calibrated endpoint (items 1151b and 1161). Complex
#: recovery keeps :func:`complex_cluster_bootstrap`; STRING pairs and capped
#: pairs keep the gene unit of :func:`two_level_draws`; a per-gene statistic
#: without a query-cluster structure keeps :func:`gene_stat_test`. The G7
#: plate-level mAP difference (mean per-query AP of arm minus comparator)
#: uses :func:`per_query_cluster_test` with the wild scheme over
#: :func:`query_clusters` rule ``'component'``: on 240 gene-label
#: permutation nulls (plate A, 829 CORUM query genes, B = 2000) the gene
#: bootstrap rejected 19.2 % (95 % interval 14.4 to 24.7 %), the pairs
#: cluster bootstrap 7.5 % (components) and 8.8 % (largest complex), the
#: studentised cluster bootstrap-t 13.8 to 15.0 %, the wild cluster
#: bootstrap over largest complexes 6.2 % (3.5 to 10.1 %) and over
#: components 3.8 % (1.7 to 7.0 %; 9 to 11 of 240 over five seed sets).
#:
#: Item 1161b: the CORUM query clusters are :func:`query_clusters` rule
#: ``'split'`` (connected components, those above
#: :data:`QUERY_CLUSTER_SHARE_CAP` of the queries cut into Louvain
#: communities of the co-membership graph). With ``'component'`` one
#: dominant component (83.7 % of the queries in the 1141 rescore) decides
#: the sign flip, and an effect carried by the largest component is never
#: detected (3 to 5 % rejections at shifts up to +0.05, at every share).
#: ``'split'`` keeps the size (240 nulls: 3.8 %, 1.7 to 7.0 %; bridged to
#: largest shares of 50 to 84 %: 2.9 to 3.8 %; synthetic nulls at 20 to
#: 84 %: 5.8 to 7.1 %, every interval covering 5 %) and detects that effect
#: (real, +0.01: 86 % at a 35 % share, 100 % at 70 %); the observed G7
#: delta -0.00724 gets p 0.0095 (component: 0.0705). ``CALIBRATION_1161b.md``
#: has the size and power curve by largest share.
#: ``'split'`` was chosen over Louvain everywhere (``'community'``, as
#: STRING) because it equals ``'component'`` when no component is over the
#: cap, so small components stay exact, independent clusters, with the same
#: size and power. STRING keeps its Louvain communities (largest share
#: 21 %, unchanged). The wild scheme refuses a largest cluster share above
#: :data:`DOMINANT_CLUSTER_SHARE`.
ENDPOINT_TESTS: Dict[str, str] = {
    "cx": "complex_cluster_bootstrap",
    "pr": "two_level_draws(unit='gene')",
    "gm": "two_level_draws(unit='gene')",
    "stat": "gene_stat_test",
    "g7_map": "per_query_cluster_test(scheme='wild', clusters=query_clusters(rule='split'))"}


def _comembership_graph(n: int, members: Sequence[np.ndarray]):
    """The gene co-membership graph: edge weight = number of complexes two genes share."""
    from scipy.sparse import coo_matrix

    rows, cols = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]
    for m in members:
        i, j = np.triu_indices(len(m), 1)
        rows.append(m[i])
        cols.append(m[j])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    a = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    a.sum_duplicates()
    return (a + a.T).tocsr()


def _louvain_labels(graph, resolution: float, seed: int) -> np.ndarray:
    """Louvain communities of ``graph``: the one implementation of :mod:`spacr.cluster_search`."""
    from .cluster_search import partition

    return np.asarray(partition(graph, "louvain", float(resolution), int(seed)), dtype=np.int64)


def _split_dominant(graph, label: np.ndarray, is_query: np.ndarray, cap: float, resolution: float,
                    seed: int) -> np.ndarray:
    """Cut every cluster holding more than ``cap`` of the queries into Louvain communities.

    A cluster over the cap is split by Louvain on its own subgraph at
    ``resolution``; when Louvain keeps it whole the resolution is doubled (up
    to 64 times); parts still over the cap are split again. A cluster that
    cannot be split is left as it is.
    """
    label = label.copy()
    total = max(int(is_query.sum()), 1)
    stuck: Set[int] = set()
    while True:
        on = label >= 0
        share = np.bincount(label[on & is_query], minlength=int(label.max(initial=-1)) + 1) / total
        over = [c for c in np.argsort(-share, kind="stable") if share[c] > cap and c not in stuck]
        if not over:
            return label
        c = int(over[0])
        idx = np.flatnonzero(label == c)
        sub = graph[idx][:, idx]
        res = float(resolution)
        while True:
            part = _louvain_labels(sub, res, seed)
            if len(np.unique(part)) > 1 or res >= 64 * float(resolution):
                break
            res *= 2
        if len(np.unique(part)) == 1:
            stuck.add(c)
            continue
        nxt = int(label.max()) + 1
        label[idx] = np.where(part == 0, c, nxt + part - 1)


def query_clusters(queries: Sequence[str], complexes: Any, rule: str = "split", *,
                   share_cap: float = QUERY_CLUSTER_SHARE_CAP, resolution: float = 1.0, seed: int = 0) -> np.ndarray:
    """The cluster of each query gene for :func:`per_query_cluster_test` (items 1161, 1161b).

    Per-query scores (the AP of a query against its complex partners) are
    correlated between queries that share partners, so the bootstrap
    resamples clusters of queries, not single queries.

    * ``'split'`` (default; item 1161b, the G7 / CORUM rule): the connected
      components of ``'component'``, with every component that holds more
      than ``share_cap`` (:data:`QUERY_CLUSTER_SHARE_CAP`, 0.2) of the
      queries cut into Louvain communities of the gene co-membership graph
      (edge weight = complexes shared; :func:`spacr.cluster_search.partition`
      ``'louvain'``, the implementation the STRING communities use), again
      until no part is over the cap. Small components stay whole, so only
      the dominant component's queries can share partners across clusters.
      Chosen in item 1161b (``CALIBRATION_1161b.md``): on the 240 G7 nulls
      it is as calibrated as ``'component'`` and keeps its power when one
      component holds most queries, where ``'component'`` loses it (the
      1141 rescore: one component held 83.7 % of 907 queries, p near 1).
    * ``'component'`` (item 1161, the earlier default): the connected
      components of the complexes, two complexes joined when they share a
      member
      (:func:`unit_components`); every query of a component is one cluster,
      so clusters share no partner. For partners defined as complex
      co-members this equals the connected components of the
      query-partner graph. Calibrated, but a dominant component (largest
      share above :data:`DOMINANT_CLUSTER_SHARE`) takes the power away.
    * ``'community'``: Louvain communities of the whole co-membership
      graph at ``resolution`` (no cap), as for STRING.
    * ``'primary'``: a query's cluster is its largest complex (ties: the
      complex whose name sorts first, or the earlier one for a list); a
      gene in several complexes counts in its largest one only, so
      clusters can share partners (6.2 % on the G7 nulls, above 5 %).

    A query in no complex is its own cluster. ``'split'`` and
    ``'community'`` are deterministic for a given ``seed``.

    :param queries: the query genes, in the order of the per-query scores.
    :param complexes: ``{name: members}`` or a list of member lists; members
        that are not queries are allowed.
    :param rule: one of :data:`QUERY_CLUSTER_RULES`.
    :param share_cap: ``'split'``: the largest share of the queries one
        cluster may keep.
    :param resolution: the Louvain resolution (``'split'``, ``'community'``).
    :param seed: the Louvain seed.
    :returns: one cluster index per query, numbered from 0.
    :raises ValueError: for an unknown ``rule``.
    """
    if rule not in QUERY_CLUSTER_RULES:
        raise ValueError(f"rule must be one of {list(QUERY_CLUSTER_RULES)}; got {rule!r}")
    if isinstance(complexes, Mapping):
        named = sorted(((str(k), list(v)) for k, v in complexes.items()), key=lambda kv: kv[0])
    else:
        named = [(f"{i:09d}", list(m)) for i, m in enumerate(complexes)]
    queries = [str(q) for q in queries]
    genes = {g: i for i, g in enumerate(dict.fromkeys(queries + [str(g) for _, m in named for g in m]))}
    members = [np.unique([genes[str(g)] for g in m]).astype(np.int64) for _, m in named]
    query_rows = np.array([genes[q] for q in queries], dtype=np.int64)
    if rule in ("split", "community"):
        in_complex = np.zeros(len(genes), bool)
        for m in members:
            in_complex[m] = True
        graph = _comembership_graph(len(genes), members)
        is_query = np.zeros(len(genes), bool)
        is_query[query_rows] = True
        if rule == "community":
            label = _louvain_labels(graph, resolution, seed)
        else:
            gene_component = np.full(len(genes), -1, dtype=np.int64)
            if members:
                comp = unit_components("cx", {"n": len(genes), "cx_members": members})
                for k, m in enumerate(members):
                    gene_component[m] = comp[k]
            label = _split_dominant(graph, gene_component, is_query, float(share_cap), resolution, seed)
        label = np.where(in_complex, label, -1)
        query_label = label[query_rows]
    else:
        if rule == "component":
            complex_label = unit_components("cx", {"n": len(genes), "cx_members": members}) if members \
                else np.zeros(0, dtype=np.int64)
        else:
            complex_label = np.arange(len(members), dtype=np.int64)
        order = sorted(range(len(members)), key=lambda k: (-len(members[k]), named[k][0]))
        label = np.full(len(genes), -1, dtype=np.int64)
        for k in order:
            m = members[k]
            label[m[label[m] < 0]] = complex_label[k]
        query_label = label[query_rows]
    alone = query_label < 0
    query_label[alone] = query_label.max(initial=-1) + 1 + np.arange(int(alone.sum()))
    return np.unique(query_label, return_inverse=True)[1].astype(np.int64)


def largest_cluster_share(clusters: Sequence[int]) -> float:
    """The share of the units in the largest cluster (item 1161b); 0.0 for no units.

    :param clusters: one cluster index per unit (``0 .. C-1``).
    :returns: the largest cluster's units over all units.
    """
    c = np.asarray(clusters, dtype=np.int64)
    return float(np.bincount(c).max() / len(c)) if len(c) else 0.0


def _check_dominant(clusters: np.ndarray, on_dominant: str) -> None:
    """The dominant-cluster guard of the wild scheme (:data:`DOMINANT_CLUSTER_SHARE`)."""
    if on_dominant not in ("raise", "warn", "ignore"):
        raise ValueError(f"on_dominant must be 'raise', 'warn' or 'ignore'; got {on_dominant!r}")
    share = largest_cluster_share(clusters)
    if share <= DOMINANT_CLUSTER_SHARE or on_dominant == "ignore":
        return
    message = DOMINANT_CLUSTER_MESSAGE.format(share=share, limit=DOMINANT_CLUSTER_SHARE)
    if on_dominant == "raise":
        raise ValueError(message)
    import warnings

    warnings.warn(message, RuntimeWarning, stacklevel=3)


def per_query_cluster_bootstrap(d: Sequence[float], clusters: Sequence[int], B: int = 10000, seed: int = 0,
                                scheme: str = "wild", on_dominant: str = "raise") -> np.ndarray:
    """The cluster bootstrap draws of a mean per-query difference (item 1161).

    ``d`` holds one difference per query gene (for G7: AP of arm minus AP of
    comparator); the statistic is ``mean(d)``. The draws come from
    :func:`cluster_bootstrap_draws` with the per-query differences as one
    replicate and ``clusters`` as the clusters, and are returned on the
    scale of the estimate so the interval and p come from the same draws:

    * ``'wild'``: ``mean(d) - D*`` with ``D*`` the sign-flip draws (null of
      no effect imposed), so the percentile interval is the estimate minus
      the null quantiles and :func:`two_level_p` of the draws is
      ``min(1, 2 min(P(D* >= mean), P(D* <= mean)) + 1/B)``;
    * ``'pairs'``: the cluster bootstrap draws themselves (centred on the
      estimate), as :func:`complex_cluster_bootstrap`.

    Non-finite differences are dropped with their cluster entries.

    :param d: one difference per query.
    :param clusters: one cluster index per query (:func:`query_clusters`).
    :param B: the bootstrap draws.
    :param seed: the generator seed.
    :param scheme: ``'wild'`` or ``'pairs'`` (:data:`CLUSTER_SCHEMES`).
    :param on_dominant: ``'wild'``: what to do when the largest cluster
        holds more than :data:`DOMINANT_CLUSTER_SHARE` of the finite
        queries (``'raise'``, ``'warn'``, ``'ignore'``; item 1161b).
    :returns: ``B`` draws in the units of ``d`` (a plain array).
    :raises ValueError: when ``clusters`` and ``d`` differ in length, for
        an unknown ``scheme``, or for a dominant cluster under ``'wild'``
        with ``on_dominant='raise'``.
    """
    d = np.asarray(d, float)
    cluster = np.asarray(clusters, dtype=np.int64)
    if len(cluster) != len(d):
        raise ValueError(f"clusters has {len(cluster)} entries for {len(d)} queries")
    keep = np.isfinite(d)
    d, cluster = d[keep], np.unique(cluster[keep], return_inverse=True)[1]
    draws = cluster_bootstrap_draws(d[None, :], cluster, draws=int(B), seed=int(seed), scheme=scheme,
                                    on_dominant=on_dominant)
    return float(d.mean()) - np.asarray(draws) if scheme == "wild" else draws


def per_query_cluster_test(d: Sequence[float], clusters: Sequence[int], B: int = 10000, seed: int = 0,
                           scheme: str = "wild", on_dominant: str = "raise"
                           ) -> Tuple[float, float, float, float, str, str]:
    """The calibrated plate-level test of a mean per-query difference (item 1161).

    The test of the G7 mAP difference (:data:`ENDPOINT_TESTS`): the
    estimate ``mean(d)``, the 2.5 and 97.5 percentiles of
    :func:`per_query_cluster_bootstrap` and :func:`two_level_p` of the same
    draws (two-sided), so ``p < 0.05`` agrees with "the interval excludes 0".

    Calibration (``tools/calibrate_g7_1161.py``): 240 gene-label
    permutation nulls of plate A (829 query genes, B = 2000, seed = the null
    index). Rate of p < 0.05: gene bootstrap 19.2 % (14.4 to 24.7 %); pairs
    cluster bootstrap over query clusters 7.5 % (components) and 8.8 %
    (largest complex); wild over largest complexes 6.2 % (3.5 to 10.1 %);
    wild over components 3.8 % (1.7 to 7.0 %), the 1161 choice.

    Item 1161b: with the wild scheme one dominant cluster takes the power
    away (its sign flip decides half the draws, p stays near 1 whatever the
    effect), so the clusters for CORUM come from :func:`query_clusters`
    ``rule='split'`` (no cluster above :data:`QUERY_CLUSTER_SHARE_CAP` of
    the queries) and the wild scheme refuses clusters whose largest holds
    more than :data:`DOMINANT_CLUSTER_SHARE` of the finite queries
    (``on_dominant='raise'``; ``'warn'`` runs with a RuntimeWarning).
    Size and power by largest share: ``CALIBRATION_1161b.md``.

    :param d: one difference per query (non-finite values dropped).
    :param clusters: one cluster index per query (:func:`query_clusters`).
    :param B: the bootstrap draws.
    :param seed: the generator seed.
    :param scheme: ``'wild'`` (default, calibrated) or ``'pairs'``.
    :param on_dominant: the dominant-cluster guard of the wild scheme
        (:func:`per_query_cluster_bootstrap`).
    :returns: ``(estimate, low, high, p, ci_method, draw_unit)``;
        ``ci_method`` from :data:`QUERY_CLUSTER_CI_METHODS`, ``draw_unit``
        ``'query_cluster'``.
    """
    draws = per_query_cluster_bootstrap(d, clusters, B, seed, scheme, on_dominant)
    x = np.asarray(d, float)
    return (float(x[np.isfinite(x)].mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)),
            float(two_level_p(draws)), QUERY_CLUSTER_CI_METHODS[scheme], "query_cluster")


def gene_bootstrap_draws(stat_fn: Callable[[np.ndarray], float], n_genes: int, B: int = 10000,
                         seed: int = 0) -> np.ndarray:
    """The gene-bootstrap draws of an arbitrary per-gene statistic (item 1155), the one implementation.

    Each draw resamples the ``n_genes`` genes with replacement and evaluates
    ``stat_fn`` on the per-gene MULTIPLICITY vector ``w`` (length ``n_genes``,
    float; not indices). With ``rng = numpy.random.default_rng(seed)`` draw
    ``b`` is ``stat_fn(numpy.bincount(rng.integers(0, n, n), minlength=n).astype(float))``,
    the generator advancing once per draw. The first ``k`` draws do not
    depend on ``B``.

    :param stat_fn: maps the multiplicity vector to a float.
    :param n_genes: the number of genes (``n >= 1``).
    :param B: the number of draws (``B >= 1``).
    :param seed: the generator seed.
    :returns: ``B`` floats.
    :raises ValueError: for ``B < 1``, ``n_genes < 1`` or a non-callable ``stat_fn``.
    """
    if not callable(stat_fn):
        raise ValueError("stat_fn must be callable")
    n, B = int(n_genes), int(B)
    if n < 1:
        raise ValueError(f"n_genes must be >= 1; got {n_genes!r}")
    if B < 1:
        raise ValueError(f"B must be >= 1; got {B!r}")
    rng = np.random.default_rng(int(seed))
    return np.array([stat_fn(np.bincount(rng.integers(0, n, n), minlength=n).astype(float))
                     for _ in range(B)], float)


def gene_stat_test(stat_fn: Callable[[np.ndarray], float], n_genes: int, B: int = 10000,
                   seed: int = 0) -> Tuple[float, float, float]:
    """The percentile interval and p-value of a per-gene statistic (item 1155).

    :param stat_fn: see :func:`gene_bootstrap_draws`.
    :param n_genes: the number of genes.
    :param B: the number of draws.
    :param seed: the generator seed.
    :returns: ``(low, high, p)``: the 2.5 and 97.5 percentiles of the draws
        and :func:`two_level_p` of them.
    """
    d = gene_bootstrap_draws(stat_fn, n_genes, B, seed)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(two_level_p(d))


def two_level_draws(differences: Optional[np.ndarray], kind: str, reference: Mapping[str, Any], *, draws: int = 10000,
                    seed: int = 0, unit: Optional[str] = None, chunk_cells: int = 4_000_000,
                    stat_fn: Optional[Callable[[np.ndarray], float]] = None) -> np.ndarray:
    """The two-level bootstrap draws of a paired effect (items 1151 and 1151b).

    Each draw resamples the replicates with replacement and, with
    replacement, the resampling unit ``unit``:

    * ``'gene'``: the genes (a block bootstrap over genes); a pair is
      weighted by the product of its genes' multiplicities, a complex by
      the mean multiplicity of its members, a gene (the capped metric) by
      its own;
    * ``'unit'``: the metric's units themselves
      (:func:`cluster_bootstrap_draws` with every unit a cluster); for
      complexes this is the cluster bootstrap over CORUM complexes of
      :func:`complex_cluster_bootstrap`, for STRING pairs every pair
      independently;
    * ``'component'``: the connected components of :func:`unit_components`
      as the clusters of :func:`cluster_bootstrap_draws`.

    The draw is the weighted mean over units of the mean over the drawn
    replicates. With ``'gene'`` the generator draws the genes and then the
    replicates of each draw in turn (the order of cal_lib's interval); the
    cluster units draw the replicates first (:func:`cluster_bootstrap_draws`).
    The first ``k`` draws do not depend on ``draws``. spaCR and the paper
    tables call this one function.

    :param differences: ``replicates x units`` per-unit differences.
    :param kind: ``'cx'``, ``'pr'``, ``'gm'`` or ``'stat'`` (item 1155: the
        draws of ``stat_fn`` over ``reference['n']`` genes,
        :func:`gene_bootstrap_draws`; ``differences`` is ignored).
    :param reference: from :func:`calibrated_reference`.
    :param draws: the bootstrap draws.
    :param seed: the generator seed.
    :param unit: one of :data:`DRAW_UNITS`; None takes
        :data:`DEFAULT_DRAW_UNITS` of ``kind``.
    :param chunk_cells: the largest ``draws x units`` block held at once.
    :param stat_fn: the per-gene statistic of ``kind='stat'``.
    :returns: one effect per draw, as fractions (not points).
    :raises ValueError: for an unknown ``unit``.
    """
    if kind == "stat":
        return gene_bootstrap_draws(stat_fn, int(reference["n"]), draws, seed)
    unit = DEFAULT_DRAW_UNITS.get(kind, "gene") if unit is None else str(unit)
    if unit not in DRAW_UNITS:
        raise ValueError(f"unit must be one of {list(DRAW_UNITS)}; got {unit!r}")
    differences = np.atleast_2d(np.asarray(differences, float))
    if unit != "gene":
        clusters = None if unit == "unit" else unit_components(kind, reference)
        return cluster_bootstrap_draws(differences, clusters, draws=draws, seed=seed, chunk_cells=chunk_cells)
    rng = np.random.default_rng(seed)
    replicates, units = differences.shape
    n = int(reference["n"])
    cluster = None
    draws = int(draws)
    genes = np.empty((draws, n), dtype=np.int64)
    picks = np.empty((draws, replicates), dtype=np.int64)
    for i in range(draws):
        genes[i] = rng.integers(0, n, n)
        picks[i] = rng.integers(0, replicates, replicates)
    if kind == "cx" and unit == "gene":
        members = [np.asarray(m, dtype=np.int64) for m in reference["cx_members"]]
        flat = np.concatenate(members) if members else np.zeros(0, dtype=np.int64)
        sizes = np.array([len(m) for m in members], dtype=float)
        starts = np.concatenate([[0], np.cumsum(sizes[:-1])]).astype(np.int64) if len(members) else flat
    out = np.empty(draws)
    step = max(1, int(chunk_cells) // max(units, n, 1))
    for start in range(0, draws, step):
        stop = min(draws, start + step)
        block = stop - start
        offsets = np.arange(block)[:, None]
        w = np.bincount((offsets * n + genes[start:stop]).ravel(), minlength=block * n).reshape(block, n)
        w = w.astype(float)
        if cluster is not None:
            weight = w[:, cluster]
        elif kind == "pr":
            weight = w[:, reference["pi"]] * w[:, reference["pj"]]
        elif kind == "cx":
            weight = np.add.reduceat(w[:, flat], starts, axis=1) / np.maximum(sizes, 1.0) if len(sizes) \
                else np.zeros((block, 0))
        else:
            weight = w[:, reference["pgenes"]]
        counts = np.bincount((offsets * replicates + picks[start:stop]).ravel(),
                             minlength=block * replicates).reshape(block, replicates).astype(float)
        per_replicate = weight @ differences.T
        numerator = (counts * per_replicate).sum(1) / replicates
        out[start:stop] = numerator / np.maximum(weight.sum(1), 1e-12)
    return out


def two_level_ci(differences: np.ndarray, kind: str, reference: Mapping[str, Any], *, draws: int = 2000,
                 seed: int = 0, level: float = 0.95, unit: Optional[str] = None) -> Tuple[float, float]:
    """The two-level bootstrap interval of a paired effect.

    The percentile interval of :func:`two_level_draws`.

    :param differences: ``replicates x units`` per-unit differences.
    :param kind: ``'cx'``, ``'pr'`` or ``'gm'``.
    :param reference: from :func:`calibrated_reference`.
    :param draws: the bootstrap draws.
    :param seed: the generator seed.
    :param level: the interval's coverage.
    :param unit: the resampling unit (:func:`two_level_draws`).
    :returns: ``(low, high)`` as fractions (not points).
    """
    out = two_level_draws(differences, kind, reference, draws=draws, seed=seed, unit=unit)
    tail = 100 * (1 - level) / 2
    return float(np.percentile(out, tail)), float(np.percentile(out, 100 - tail))


def two_level_p(draws: np.ndarray, one_sided: bool = False) -> float:
    """The p-value of a paired effect from its two-level bootstrap draws (item 1151).

    With ``B`` draws ``D*``, ``L = P(D* <= 0)`` and ``U = P(D* >= 0)``:

    * two-sided: ``p = min(1, 2 min(L, U) + 1/B)``;
    * one-sided (``a > b``): ``p = min(1, L + 1/B)``.

    The equal-tailed percentile interval at level ``1 - alpha`` excludes 0
    exactly when ``L < alpha/2`` or ``U < alpha/2``, that is when
    ``2 min(L, U) < alpha``, so ``p < alpha`` and "the interval of the same
    draws excludes 0" agree, apart from the ``1/B`` term (which keeps p
    above 0 at a finite ``B``) and the interpolation of the percentile:
    the two can differ only when ``2 min(L, U)`` is within about ``2/B``
    of ``alpha``. Both carry the gene-level variance the interval carries.

    Item 1161b: the raw null-centred draws of
    :func:`cluster_bootstrap_draws` ``scheme='wild'``
    (:class:`WildNullDraws`) are refused; they are not effect draws.

    :param draws: the draws of :func:`two_level_draws`.
    :param one_sided: True tests ``a > b``.
    :returns: the p-value; 1.0 when there are no draws.
    :raises TypeError: for :class:`WildNullDraws`.
    """
    if isinstance(draws, WildNullDraws):
        raise TypeError(WILD_RAW_DRAWS_MESSAGE)
    draws = np.asarray(draws, float)
    b = len(draws)
    if b == 0:
        return 1.0
    low = float(np.mean(draws <= 0))
    high = float(np.mean(draws >= 0))
    if one_sided:
        return min(1.0, low + 1.0 / b)
    return min(1.0, 2.0 * min(low, high) + 1.0 / b)


def paired_replicate_test(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray],
                          reference: Mapping[str, Any], *, one_sided: bool = False,
                          labels: Optional[Mapping[str, Any]] = None, seed: int = 0,
                          draws: int = 10000, draw_units: Optional[Mapping[str, str]] = None) -> List[Dict[str, Any]]:
    """The calibrated paired-replicate test of two clusterings (items 929 and 1151).

    The interval and ``p`` come from the same two-level bootstrap draws
    (:func:`two_level_draws`: replicates and genes resampled), so ``p`` has
    the gene-level variance the interval has and ``p < 0.05`` agrees with
    "the 95 % interval excludes 0" (:func:`two_level_p`). The sign-flip
    p over the replicate means with the genes fixed is kept as the
    secondary column ``p_signflip_genes_fixed``; it ignores the gene-level
    variance, is anti-conservative against the interval and is used by no
    gate or call.

    :param a: :func:`stack_units` of the arm's replicates.
    :param b: :func:`stack_units` of the comparator's replicates, paired by
        replicate row.
    :param reference: from :func:`calibrated_reference`.
    :param one_sided: True tests ``a > b``.
    :param labels: extra columns of every row.
    :param seed: the seed of the bootstrap draws.
    :param draws: the number of two-level bootstrap draws (B).
    :param draw_units: ``{metric key: resampling unit}`` overriding
        :data:`DEFAULT_DRAW_UNITS` (complexes resampled as complexes, STRING
        pairs and capped pairs by gene); see :func:`two_level_draws`.
    :returns: one row per metric (complexes, STRING pairs, per-gene-capped
        pairs): ``a_excess_pts`` and ``b_excess_pts`` (mean excess over the
        size-matched null, points), ``diff_pts`` (the mean over replicates
        of the difference), its 95 % two-level interval ``ci_low`` /
        ``ci_high``, ``sd_rep_diff_pts``, ``p`` (:func:`two_level_p` of the
        same draws), ``p_signflip_genes_fixed`` (:func:`signflip_exact`
        over the replicate differences, secondary), ``bootstrap_draws``,
        ``draw_unit`` and ``ci_method`` (:data:`CI_METHODS`: the cluster
        bootstrap for complex recovery, the gene bootstrap for pair-based
        scores).
    """
    rows = []
    for kind, name in CALIBRATED_METRICS:
        x, y = np.asarray(a[kind], float), np.asarray(b[kind], float)
        per_replicate = x.mean(1) - y.mean(1)
        unit = dict(DEFAULT_DRAW_UNITS, **dict(draw_units or {}))[kind]
        effect = two_level_draws(x - y, kind, reference, draws=draws, seed=seed, unit=unit)
        low, high = float(np.percentile(effect, 2.5)), float(np.percentile(effect, 97.5))
        rows.append(dict(unit=name, n_units=x.shape[1], replicates=x.shape[0], a_excess_pts=100 * x.mean(),
                         b_excess_pts=100 * y.mean(), diff_pts=100 * per_replicate.mean(),
                         ci_low=100 * low, ci_high=100 * high,
                         sd_rep_diff_pts=100 * per_replicate.std(ddof=1),
                         p=two_level_p(effect, one_sided),
                         p_signflip_genes_fixed=signflip_exact(per_replicate, one_sided),
                         bootstrap_draws=int(draws), draw_unit=unit,
                         ci_method=CI_METHODS[unit],
                         sided="one (a > b)" if one_sided else "two", **dict(labels or {})))
    return rows


def jitter_rows(rows: np.ndarray, copy: int, size: float = 1.7e-3, seed_base: int = 50000) -> np.ndarray:
    """A jitter copy of profile rows: the calibration gate's null.

    :param rows: the rows (one replicate draw).
    :param copy: the copy number; its noise is seeded ``seed_base + copy``
        and so is the same in every replicate.
    :param size: the noise norm relative to each row's norm.
    :param seed_base: see ``copy``.
    :returns: ``rows`` plus Gaussian noise whose norm is ``size`` times each
        row's norm.
    """
    rows = np.asarray(rows, float)
    noise = np.random.default_rng(int(seed_base) + int(copy)).standard_normal(rows.shape)
    noise = noise / np.linalg.norm(noise, axis=1, keepdims=True) * np.linalg.norm(rows, axis=1, keepdims=True) * size
    return rows + noise


def calibration_gate(base: Mapping[str, np.ndarray], copies: Sequence[Mapping[str, np.ndarray]],
                     reference: Mapping[str, Any], *, alpha: float = 0.05, limit: float = 0.05,
                     labels: Optional[Mapping[str, Any]] = None,
                     draws: int = 10000,
                     draw_units: Optional[Mapping[str, str]] = None) -> Tuple[pd.DataFrame, Dict[str, float], bool]:
    """The jitter-null calibration gate of the paired-replicate test.

    Each jitter copy's replicates are tested against the base profile's
    with :func:`paired_replicate_test` (seed = the copy number); a jitter
    copy differs from the base by noise only, so every rejection is a false
    positive. A rejection is ``p < alpha`` on the two-level ``p`` (item
    1151), not on ``p_signflip_genes_fixed``.

    :param base: :func:`stack_units` of the base profile.
    :param copies: :func:`stack_units` of each jitter copy, in copy order.
    :param reference: from :func:`calibrated_reference`.
    :param alpha: the test level.
    :param limit: the largest false-positive share that passes.
    :param labels: extra columns of every row.
    :param draws: the two-level bootstrap draws of each test.
    :param draw_units: the resampling units (:func:`paired_replicate_test`).
    :returns: ``(table, false_positive_share, passed)``: one row per copy and
        metric, the share of copies with ``p < alpha`` per metric, and
        whether complexes and STRING pairs are both at or under ``limit``.
    """
    rows = []
    for j, units in enumerate(copies):
        rows += paired_replicate_test(units, base, reference, labels=dict(dict(labels or {}), copy=j), seed=j,
                                      draws=draws, draw_units=draw_units)
    table = pd.DataFrame(rows)
    share = table.groupby("unit").p.apply(lambda p: float((p < alpha).mean())).to_dict()
    passed = all(share.get(unit, 1.0) <= limit + 1e-9 for unit in ("complexes", "STRING pairs"))
    return table, share, passed


def noise_floor_margin(gate: pd.DataFrame, by: Sequence[str] = ("unit",), quantile: float = 0.95,
                       alpha: float = 0.05, limit: float = 0.05) -> pd.DataFrame:
    """The noise-floor margin of a gate table, with its cross-validated check.

    delta = the ``quantile`` of ``|diff_pts|`` over the jitter copies. The
    check fits delta on the first half of the copies and counts the copies
    of the second half with ``p < alpha`` and ``|diff| > delta``, then the
    reverse; the two shares are averaged.

    :param gate: :func:`calibration_gate`'s table (``copy``, ``p``,
        ``diff_pts`` and the ``by`` columns).
    :param by: the columns a margin is computed per (setup, cluster count,
        metric).
    :param quantile: see above.
    :param alpha: the test level.
    :param limit: the largest false-positive share that passes.
    :returns: one row per group: ``delta_pts``,
        ``raw_false_positive_share``, ``margin_rule_false_positive_share_cv``
        and ``passed``.
    """
    rows = []
    for key, group in gate.groupby(list(by)):
        key = key if isinstance(key, tuple) else (key,)
        absd = group["diff_pts"].abs()
        half = (group["copy"].max() + 1) // 2
        rates = []
        for fit, test in ((group["copy"] < half, group["copy"] >= half),
                          (group["copy"] >= half, group["copy"] < half)):
            delta = absd[fit].quantile(quantile)
            rates.append(float(((group.p[test] < alpha) & (absd[test] > delta)).mean()))
        rows.append(dict(zip(by, key), delta_pts=float(absd.quantile(quantile)),
                         raw_false_positive_share=float((group.p < alpha).mean()),
                         margin_rule_false_positive_share_cv=float(np.mean(rates)),
                         passed=bool(np.mean(rates) <= limit + 1e-9)))
    return pd.DataFrame(rows)


def _holm(p: Sequence[float]) -> np.ndarray:
    """Holm-adjusted p-values, in input order."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def call_effects(tests: pd.DataFrame, margins: Optional[Mapping[str, float]] = None, *, alpha: float = 0.05,
                 gated: Optional[bool] = None) -> pd.DataFrame:
    """Holm q values and the call of every metric of one comparison family.

    :param tests: :func:`paired_replicate_test` rows of one family.
    :param margins: ``{metric: delta_pts}``; a call then also needs
        ``|diff_pts| > delta`` (the noise-floor rule). None calls on q alone.
    :param alpha: the level of q.
    :param gated: True when the setup's gate passed, False when it failed,
        None when it was not run; written as ``gate``.
    :returns: the rows with ``q`` (Holm), ``margin_pts``, ``call``
        (``'higher'``, ``'lower'`` or ``'no detectable effect'``) and
        ``gate`` (``'passed'``, ``'failed: margin rule'`` or ``'not gated'``).
    """
    out = tests.copy()
    out["q"] = _holm(out["p"].to_numpy()) if len(out) else []
    margins = dict(margins or {})
    out["margin_pts"] = [float(margins.get(unit, 0.0)) for unit in out["unit"]]
    out["call"] = ["higher" if q < alpha and d > m else "lower" if q < alpha and d < -m else "no detectable effect"
                   for q, d, m in zip(out["q"], out["diff_pts"], out["margin_pts"])]
    out["gate"] = "not gated" if gated is None else ("passed" if gated else "failed: margin rule")
    return out


#: The spaces ``ops_consensus_space`` can cluster the profile phase's tables in.
CONSENSUS_SPACES = ("hybrid", "refit")


def _guide_inputs(settings: Mapping[str, Any], genes: Optional[pd.DataFrame], guides: Optional[pd.DataFrame]
                  ) -> Dict[str, Any]:
    """The profile rows, their guide rows and the rows clustered, for the consensus and bench phases.

    Ready rows (``ops_cluster_rows``) are clustered as given, with their
    guides from ``ops_consensus_guides`` (a table with ``gene``,
    ``n_cells`` and the same numeric columns). Otherwise the profile
    phase's gene and guide tables are put in the Hybrid space
    (:func:`spacr.ops_reference.hybrid_profile_rows`: the gene-level
    embedding the evaluate phase uses, fitted once on the gene rows, with
    the guide rows sent through the same transform), rounded to single
    precision (the precision of the profile tables and of the plate A rows
    Design F clustered; on plate A one replicate in 20 changes its
    partition without the rounding), and every draw moves the genes within
    that space. ``ops_consensus_space`` ``'refit'`` keeps the behaviour
    before it: the raw profile columns are drawn and every draw is embedded
    again as the evaluate phase embeds them. Weighted profile columns
    (``w_*``, ``ops_profile_weighting``) are already standardised, embedded
    and weighted, so both spaces keep them as they are
    (:func:`spacr.ops_reference.gene_space`); with ``ops_guide_efficacy``
    ``'jacks_blend'`` the rows clustered are the blend
    ``Z/|Z| + M/|M|`` of
    :func:`spacr.gene_measurement_compare.guide_efficacy_profiles`, and
    every bootstrap fits ``M`` again on the drawn guides.

    :raises ValueError: when no rows or no guide rows are available, a
        listed gene is not a row, or ``ops_consensus_space`` is unknown.
    """
    from . import ops_reference
    from .tabular import read_table

    prefix = str(settings.get("ops_control_prefix") or "nontargeting")
    space = str(settings.get("ops_consensus_space") or "hybrid").strip().lower()
    if space not in CONSENSUS_SPACES:
        raise ValueError(f"ops_consensus_space must be one of {list(CONSENSUS_SPACES)}; got {space!r}")
    transform = None
    source = settings.get("ops_cluster_rows")
    guide_source = settings.get("ops_consensus_guides")
    efficacy = str(settings.get("ops_guide_efficacy") or "").strip().lower() or None
    if efficacy not in (None, "jacks_blend"):
        raise ValueError(f"ops_guide_efficacy must be empty or jacks_blend; got {efficacy!r}")
    if source:
        table = read_table(str(source), canonicalise=False, report=None)
        names, rows = _sweep_rows_from_table(table)
        columns = [c for c in table.columns if c not in ("gene", "n_cells")
                   and pd.api.types.is_numeric_dtype(table[c])]
    elif genes is not None:
        kept = genes[genes["n_cells"] > int(settings.get("ops_profile_min_cells", 10))]
        columns = [c for c in kept.columns if c.startswith(("PC_", "w_"))]
        if guide_source:
            guides = read_table(str(guide_source), canonicalise=False, report=None)
        if guides is None:
            raise ValueError("guide-bootstrap consensus needs the guide rows: set ops_consensus_guides (gene, "
                             "n_cells and the profile's columns) or run the profile phase first")
        if efficacy and not ops_reference.weighted_columns(columns):
            raise ValueError("ops_guide_efficacy runs in the weighted space; set ops_profile_weighting "
                             "to contrastive_wiener")
        if space == "refit":
            names, rows = kept["gene"].astype(str).to_numpy(), kept[columns].to_numpy(float)
            if not ops_reference.weighted_columns(columns):
                transform = ops_reference.embed_gene_profiles
        else:
            hybrid, guides = ops_reference.hybrid_profile_rows(kept.reset_index(drop=True), guides, columns)
            columns = [c for c in hybrid.columns if c.startswith("E_")]
            names = hybrid["gene"].astype(str).to_numpy()
            rows = hybrid[columns].to_numpy(np.float32).astype(float)
            guides = guides.assign(**{c: guides[c].to_numpy(np.float32).astype(float) for c in columns})
        guide_source = None
    else:
        raise ValueError("the consensus and bench phases need gene rows: run the profile phase first or set "
                         "ops_cluster_rows")
    if guide_source:
        guides = read_table(str(guide_source), canonicalise=False, report=None)
    if guides is None:
        raise ValueError("guide-bootstrap consensus needs the guide rows: set ops_consensus_guides (gene, n_cells "
                         "and the profile's columns) or run the profile phase first")
    missing = [c for c in [*columns, "gene", "n_cells"] if c not in guides.columns]
    if missing:
        raise ValueError(f"the guide table lacks the profile's columns {missing[:5]}")
    gene_list = settings.get("ops_cluster_gene_list")
    control = _is_control_row(names, prefix)
    if gene_list:
        scored = read_table(str(gene_list), canonicalise=False, report=None)["gene"].astype(str).tolist()
        unknown = sorted(set(scored) - set(names))
        if unknown:
            raise ValueError(f"{len(unknown)} listed genes are not profile rows, such as {unknown[:3]}")
    else:
        scored = names[~control].tolist()
    order = scored + names[control].tolist()
    position = pd.Series(np.arange(len(names)), index=names).loc[order].to_numpy()
    mask = np.zeros(len(order), bool)
    mask[:len(scored)] = True
    data = {"names": names, "rows": rows, "guide_rows": guides[columns].to_numpy(float),
            "guide_genes": guides["gene"].astype(str).to_numpy(),
            "guide_cells": guides["n_cells"].to_numpy(float), "position": position, "order": np.array(order),
            "mask": mask, "prefix": prefix, "transform": transform}
    if efficacy and not source:
        data["efficacy"] = _efficacy_inputs(settings, data)
    return data


def _efficacy_inputs(settings: Mapping[str, Any], data: Mapping[str, Any]) -> Dict[str, Any]:
    """The ``jacks_blend`` options: ``ops_guide_efficacy_iters`` and ``ops_guide_efficacy_emax``."""
    return {"iters": int(settings.get("ops_guide_efficacy_iters") or 20),
            "emax": float(settings.get("ops_guide_efficacy_emax") or 1.0)}


def _efficacy_draw(data: Mapping[str, Any], seed: Optional[int]) -> np.ndarray:
    """The ``jacks_blend`` rows of one guide bootstrap (all guides, undrawn, when ``seed`` is None).

    The all-cell profile ``Z*`` moves as :func:`guide_bootstrap_profiles`
    moves it; the efficacy-weighted profile ``M`` of every targeting gene is
    fitted on the same drawn guide indices
    (:func:`spacr.gene_measurement_compare.efficacy_profile_rows`), control
    rows and genes without guides keep ``M = Z*``, and the rows are
    ``Z*/|Z*| + M/|M|``, one to one and not renormalised.
    """
    from .gene_measurement_compare import efficacy_blend, efficacy_profile_rows

    options = data["efficacy"]
    if seed is None:
        names = np.asarray(data["names"]).astype(str)
        drawn = _guide_groups(names, data["guide_genes"], _is_control_row(names, data["prefix"]))
        z = np.asarray(data["rows"], float)
    else:
        groups, drawn = _guide_draw(data["names"], data["guide_genes"], int(seed), data["prefix"])
        z = _guide_shift(data["rows"], groups, drawn, data["guide_rows"], data["guide_cells"])
    m_rows, _values = efficacy_profile_rows(z, drawn, data["guide_rows"], data["guide_cells"],
                                            iters=options["iters"], emax=options["emax"])
    return efficacy_blend(z, m_rows)


def _draw(data: Mapping[str, Any], seed: Optional[int], copy: Optional[int] = None, noise: float = 1.7e-3
          ) -> np.ndarray:
    """One guide bootstrap (``seed``; the base rows when None) of the clustered rows, optionally jittered."""
    if data.get("efficacy") is not None:
        rows = _efficacy_draw(data, seed)[data["position"]]
        return rows if copy is None else jitter_rows(rows, copy, noise)
    rows = data["rows"] if seed is None else guide_bootstrap_profiles(
        data["rows"], data["names"], data["guide_rows"], data["guide_genes"], data["guide_cells"], int(seed),
        control_prefix=data["prefix"])
    rows = rows[data["position"]]
    if copy is not None:
        rows = jitter_rows(rows, copy, noise)
    return rows if data.get("transform") is None else data["transform"](rows)


def _consensus_options(settings: Mapping[str, Any], n_genes: int) -> SimpleNamespace:
    """The ``ops_consensus_*`` settings with their defaults."""
    method = str(settings.get("ops_consensus_method") or "average").lower()
    if method not in ("average", "leiden"):
        raise ValueError(f"ops_consensus_method must be 'average' or 'leiden'; got {method!r}")
    ratio = settings.get("ops_consensus_k_ratio") or CONSENSUS_K_RATIO
    k = settings.get("ops_consensus_k")
    return SimpleNamespace(**{"n_boot": int(ops_setting(settings, "ops_consensus_bootstraps")),
            "seed": int(100 if settings.get("ops_consensus_seed") is None else settings["ops_consensus_seed"]),
            "draw_seed": int(8000 if settings.get("ops_consensus_draw_seed") is None
                             else settings["ops_consensus_draw_seed"]),
            "knn": int(settings.get("ops_consensus_knn") or 10), "method": method,
            "min_cooc": float(settings.get("ops_consensus_min_cooc") or 0.0),
            "k": int(k) if k else target_cluster_count(n_genes, ratio),
            "force_genes": bool(True if settings.get("ops_consensus_force_genes") is None
                                else settings["ops_consensus_force_genes"]),
            "min_stability": float(0.5 if settings.get("ops_consensus_min_stability") is None
                                   else settings["ops_consensus_min_stability"]),
            "match": bool(True if settings.get("ops_consensus_match_count") is None
                          else settings["ops_consensus_match_count"]),
            "mode": _choice(settings, "ops_consensus_mode", "profile", _CONSENSUS_MODES),
            "pairs_search": _choice(settings, "ops_consensus_pairs_search", "fast", _PAIRS_SEARCHES),
            "workers": max(1, int(settings.get("ops_consensus_workers") or 1)),
            "view_columns": int(settings.get("ops_consensus_view_columns") or 50),
            "resolution": _fixed_resolution_setting(settings.get("ops_consensus_resolution"))})


def _fixed_resolution_setting(value: Any) -> Any:
    """``ops_consensus_resolution``: None (off), a positive number, or ``'auto'`` (item 1154)."""
    if value is None or value == "" or value is False:
        return None
    if isinstance(value, str) and value.strip().lower() == "auto":
        return "auto"
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"ops_consensus_resolution must be empty, 'auto' or a positive number; got {value!r}")
    if not number > 0:
        raise ValueError(f"ops_consensus_resolution must be positive; got {value!r}")
    return number


_CONSENSUS_MODES = ("profile", "pairs")


def _choice(settings: Mapping[str, Any], key: str, default: str, allowed: Sequence[str]) -> str:
    """A lower-case text setting checked against its allowed values."""
    value = str(settings.get(key) or default).strip().lower()
    if value not in allowed:
        raise ValueError(f"{key} must be one of {list(allowed)}; got {value!r}")
    return value


def _pairs_inputs(settings: Mapping[str, Any], data: Mapping[str, Any], width: int) -> Dict[str, Any]:
    """The per-cell phase medians and each clustered row's guides, for the pairs mode (item 948).

    Reads ``ops_consensus_cells``: one per-cell table, or a list of them
    (``gene``, ``sgRNA``, ``mitotic`` and the TVN columns ``PC_0`` ..
    ``PC_<width - 1>``). A targeting cell belongs to its gene's row, a
    control cell to the row ``<prefix>_<sgRNA>``.

    :raises ValueError: when the setting is empty or a table lacks a column.
    """
    from .tabular import read_table

    source = settings.get("ops_consensus_cells")
    if not source:
        raise ValueError("ops_consensus_mode 'pairs' needs ops_consensus_cells: the per-cell table (gene, sgRNA, "
                         "mitotic and the TVN columns PC_0 ..) that the interphase and mitosis views are built from")
    paths = [source] if isinstance(source, str) else list(source)
    columns = [f"PC_{i}" for i in range(int(width))]
    parts = []
    for path in paths:
        table = read_table(str(path), canonicalise=False, report=None)
        missing = [c for c in ("gene", "sgRNA", "mitotic", *columns) if c not in table.columns]
        if missing:
            raise ValueError(f"{path} lacks the per-cell columns {missing[:5]}")
        parts.append(table[["gene", "sgRNA", "mitotic", *columns]])
    cells = pd.concat(parts, ignore_index=True)
    control = _is_control(cells["gene"], data["prefix"])
    cells["row"] = np.where(control, data["prefix"] + "_" + cells["sgRNA"].astype(str), cells["gene"].astype(str))
    cells = cells[cells["row"].isin(set(data["order"].tolist()))].reset_index(drop=True)
    guides = {row: sorted(group) for row, group in cells.groupby("row")["sgRNA"].unique().items()}
    return {"medians": phase_guide_medians(cells, columns), "guides": guides, "width": int(width)}


def _pairs_views(b: int, *, order: np.ndarray, mask: np.ndarray, phases: Mapping[str, Any], draw_seed: int
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """The interphase and mitosis views of bootstrap ``b`` (guides drawn with ``draw_seed + b``)."""
    return tuple(phase_view(order, mask, phases["guides"], phases["medians"][phase], draw_seed + b,
                            phases["width"]) for phase in ("I", "M"))


def _run_pairs(data: Mapping[str, Any], options: SimpleNamespace, phases: Mapping[str, Any], seed: int,
               draw_seed: int, rows: np.ndarray, report=None) -> Dict[str, Any]:
    """:func:`pairs_bootstrap_consensus` of one replicate."""
    order, mask = data["order"], data["mask"]
    views = partial(_pairs_views, order=order, mask=mask, phases=phases, draw_seed=draw_seed)
    result = pairs_bootstrap_consensus(lambda b: _draw(data, draw_seed + b), views, options.n_boot, options.k,
                                       mask, seed=seed, knn=options.knn, rows=rows, search=options.pairs_search,
                                       workers=options.workers, match=options.match, report=report)
    result["unassigned"] = np.zeros(len(result["labels"]), bool)
    return result


def _run_consensus(data: Mapping[str, Any], options: SimpleNamespace, seed: int, draw_seed: int,
                   rows: np.ndarray, copy: Optional[int] = None, noise: float = 1.7e-3, report=None
                   ) -> Dict[str, Any]:
    """:func:`guide_bootstrap_consensus` of one replicate."""
    resolutions = None
    setting = getattr(options, "resolution", None)
    if setting == "auto":
        resolutions = fixed_resolutions(_draw(data, None), [options.k], data["mask"], knn=options.knn)
    elif setting is not None:
        resolutions = {int(options.k): float(setting)}
    return guide_bootstrap_consensus(
        lambda b: _draw(data, draw_seed + b, copy, noise), options.n_boot, options.k, data["mask"],
        seed=seed, knn=options.knn, method=options.method, min_cooc=options.min_cooc, rows=rows,
        match=options.match, force_genes=options.force_genes, min_stability=options.min_stability,
        report=report, resolutions=resolutions)


def _consensus_figure(cooc: np.ndarray, labels: np.ndarray, path: str) -> str:
    """The co-clustering matrix with rows and columns ordered by consensus cluster."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    from .figures.bundle import _register_figure_data
    from .figures.style import figure_style, resolve_label_ground
    from .plot import _checked_savefig

    order = np.argsort(labels, kind="stable")
    shown = cooc[np.ix_(order, order)]
    with figure_style("print"):
        figure = Figure(figsize=(6, 5.4))
        ax = figure.subplots()
        image = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"{len(labels)} rows, ordered by consensus cluster")
        figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="share of bootstraps in one cluster")
        _register_figure_data(figure, pd.DataFrame(shown), kind="heatmap", matrix=True)
        figure.tight_layout()
        _checked_savefig(figure, path, dpi=150, bbox_inches="tight", facecolor=resolve_label_ground("print"))
    return path


def cluster_consensus_phase(settings: Mapping[str, Any], genes: Optional[pd.DataFrame],
                            guides: Optional[pd.DataFrame], folder: str, report=None) -> Dict[str, Any]:
    """The ``cluster_consensus`` phase of the OPS profile path (item 928, alpha).

    Clusters ``ops_consensus_bootstraps`` guide bootstraps of the gene
    profile (bootstrap ``b`` draws its guides with seed
    ``ops_consensus_draw_seed + b`` and clusters with PHATE + Leiden at the
    target count, seed ``ops_consensus_seed * 100 + b``) and cuts their
    co-clustering matrix into the consensus partition
    (:func:`guide_bootstrap_consensus`); the count is then matched on the
    profile's own rows with seed ``ops_consensus_seed``.

    :param settings: read for ``ops_cluster_rows`` and
        ``ops_consensus_guides`` (ready rows and their guide rows; when
        empty, the profile phase's gene and guide tables in the space
        ``ops_consensus_space`` names: ``'hybrid'``, that of
        :func:`spacr.ops_reference.hybrid_profile_rows`, or ``'refit'``,
        the embedding fitted again on every draw), ``ops_cluster_gene_list`` (the
        targeting genes clustered, in order; every targeting row when
        empty; control rows are always clustered and never counted),
        ``ops_consensus_bootstraps``, ``ops_consensus_seed``,
        ``ops_consensus_draw_seed``, ``ops_consensus_knn``,
        ``ops_consensus_k`` (the target count; ``round(genes *
        ops_consensus_k_ratio)`` when empty), ``ops_consensus_k_ratio``,
        ``ops_consensus_method``, ``ops_consensus_min_cooc``,
        ``ops_consensus_force_genes``, ``ops_consensus_min_stability``,
        ``ops_consensus_match_count``, ``ops_profile_min_cells`` and
        ``ops_control_prefix``. ``ops_consensus_mode`` ``'pairs'`` (item
        948) clusters each bootstrap by :func:`pairs_bootstrap_consensus`
        instead: the profile, fused with interphase and mitosis views of
        the same guide draw built from ``ops_consensus_cells`` (its first
        ``ops_consensus_view_columns`` TVN columns), with the search
        ``ops_consensus_pairs_search`` and ``ops_consensus_workers``
        processes; every gene is assigned.
    :param genes: the profile phase's gene table, or None.
    :param guides: the profile phase's guide table, or None.
    :param folder: ``dst_root``; outputs go to its ``results/ops_clusters``.
    :param report: called with progress lines.
    :returns: ``{"folder", "outputs", "k", "clusters", "adjusted"}``.
    :raises ValueError: when no rows or guide rows are given, or a setting is
        out of range.
    :raises ImportError: when the ``clustering`` extra is not installed.
    """
    import json

    from .tabular import write_table

    say = report or (lambda text: None)
    data = _guide_inputs(settings, genes, guides)
    options = _consensus_options(settings, int(data["mask"].sum()))
    out_dir = os.path.join(_reports_dir(folder), "ops_clusters")
    os.makedirs(out_dir, exist_ok=True)
    if options.mode == "pairs":
        phases = _pairs_inputs(settings, data, options.view_columns)
        result = _run_pairs(data, options, phases, options.seed, options.draw_seed, _draw(data, None), report=say)
    else:
        result = _run_consensus(data, options, options.seed, options.draw_seed, _draw(data, None), report=say)
    labels, mask = result["labels"], data["mask"]
    outputs: Dict[str, str] = {}
    outputs["consensus_cooc"] = write_cluster_arrays(
        out_dir, "consensus_cooc", "consensus_cooc", data["order"], {"cooc": result["cooc"]},
        sparse=True, extra={"targeting": mask})
    partition = pd.DataFrame({"gene": data["order"], "cluster": labels, "stability": result["stability"],
                              "unassigned": result["unassigned"], "targeting": mask})
    outputs["consensus_partition"] = write_table(partition, os.path.join(out_dir, "consensus_partition.csv"),
                                                 canonicalise=False)
    outputs["consensus_runs"] = write_table(pd.DataFrame(result["runs"]),
                                            os.path.join(out_dir, "consensus_runs.csv"), canonicalise=False)
    outputs["consensus_figure"] = _consensus_figure(result["cooc"], labels,
                                                    os.path.join(out_dir, "consensus.png"))
    recorded = {key: value for key, value in vars(options).items()
                if options.mode == "pairs" or key not in ("mode", "pairs_search", "workers", "view_columns")}
    record = {"k": options.k, "clusters": int(len(np.unique(labels[mask]))), "adjusted": result["adjusted"],
              "cut": result["cut"], "options": recorded, "rows": int(len(labels)), "genes": int(mask.sum())}
    if result.get("draw_agreement") is not None:
        record["draw_agreement"] = result["draw_agreement"]
    path = os.path.join(out_dir, "consensus_summary.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=1, default=str)
    outputs["consensus_summary"] = path
    say(f"cluster_consensus: {record['clusters']} clusters (target {options.k}) from "
        f"{options.n_boot} guide bootstraps ({options.mode} mode)")
    return {"folder": out_dir, "outputs": outputs, "k": options.k, "clusters": record["clusters"],
            "adjusted": result["adjusted"]}


def _bench_options(settings: Mapping[str, Any]) -> SimpleNamespace:
    """The ``ops_bench_*`` settings with their defaults, R checked against the gate record."""
    def get(key, default):
        """One setting, its default when unset."""
        return default if settings.get(key) is None else settings[key]

    options = SimpleNamespace(**{"replicates": int(get("ops_bench_replicates", GATED_REPLICATES)),
               "replicate_seed": int(get("ops_bench_replicate_seed", 7000)),
               "cluster_seed": int(get("ops_bench_cluster_seed", 100)),
               "gate_copies": int(get("ops_bench_gate_copies", 40)),
               "gate_noise": float(get("ops_bench_gate_noise", 1.7e-3)),
               "alpha": float(get("ops_bench_gate_alpha", 0.05)),
               "limit": float(get("ops_bench_gate_limit", 0.05)),
               "margin_quantile": float(get("ops_bench_margin_quantile", 0.95)),
               "gate_record": settings.get("ops_bench_gate_record") or None,
               "half": None if settings.get("ops_bench_half", 1) is None else int(settings.get("ops_bench_half", 1)),
               "nperm": int(get("ops_bench_null_permutations", 1000)),
               "gate_arm": str(get("ops_bench_gate_arm", "consensus")).lower()})
    if options.gate_arm not in ("consensus", "phate_leiden"):
        raise ValueError(f"ops_bench_gate_arm must be 'consensus' or 'phate_leiden'; got {options.gate_arm!r}")
    if options.replicates < 2:
        raise ValueError("ops_bench_replicates must be at least 2")
    if options.replicates != GATED_REPLICATES and options.gate_copies < 1 and not options.gate_record:
        raise ValueError(
            f"ops_bench_replicates={options.replicates} has no gate record: R = {GATED_REPLICATES} is the gated "
            "value, and another R needs a new calibration gate (ops_bench_gate_copies > 0) or "
            "ops_bench_gate_record")
    return options


GATE_RECORD_LEGACY_DRAWS = 10


def _gate_record_draws(path: str, table: pd.DataFrame) -> pd.Series:
    """The consensus draws each row of a saved gate table was calibrated at (item 1182b).

    In order: the table's own ``draws`` column; else ``consensus.n_boot`` of
    the ``bench_test_summary.json`` beside it, when that run computed the
    gate (``options.gate_copies > 0``); else
    :data:`GATE_RECORD_LEGACY_DRAWS` (10, the ``ops_consensus_bootstraps``
    default before item 1182).

    :param path: the gate table file.
    :param table: its rows.
    :returns: one integer per row.
    """
    import json

    if "draws" in table.columns:
        return table["draws"].astype(int)
    draws = GATE_RECORD_LEGACY_DRAWS
    summary = os.path.join(os.path.dirname(os.path.abspath(str(path))), "bench_test_summary.json")
    if os.path.isfile(summary):
        try:
            with open(summary, encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            record = {}
        gated = int((record.get("options") or {}).get("gate_copies") or 0) > 0
        n_boot = (record.get("consensus") or {}).get("n_boot")
        if gated and n_boot is not None:
            draws = int(n_boot)
    return pd.Series(draws, index=table.index, dtype=int)


def _gate_record(path: str, options: SimpleNamespace, arm: str,
                 draws: Optional[int] = None) -> Optional[pd.DataFrame]:
    """A saved gate table that matches this run's R, jitter size, setup and consensus draws, or None.

    The consensus draws (``ops_consensus_bootstraps``) are matched only for
    the consensus arm; the PHATE + Leiden arm draws once. A record that
    names no draws is read by :func:`_gate_record_draws`, so a record
    without them counts as 10 draws, the default before item 1182.

    :param path: the gate table file (``ops_bench_gate_record``).
    :param options: :func:`_bench_options`.
    :param arm: the gated arm.
    :param draws: this run's consensus draws; None skips the draws match.
    :raises ValueError: when the table has no gate of this setup, was
        calibrated at other consensus draws, or was written before item
        1151 (no ``p_signflip_genes_fixed`` column), so that its ``p`` is
        the sign-flip p with the genes fixed.
    """
    from .tabular import read_table

    table = read_table(str(path), canonicalise=False, report=None)
    if "p_signflip_genes_fixed" not in table.columns:
        raise ValueError(f"ops_bench_gate_record {path} was written before item 1151: its p column is the "
                         "sign-flip p with the genes fixed, not the two-level p; run the gate again "
                         "(ops_bench_gate_copies > 0)")
    same = ((table["replicates"] == options.replicates) & (table["arm"] == arm)
            & np.isclose(table["jitter"].astype(float), options.gate_noise))
    if not same.any():
        raise ValueError(f"ops_bench_gate_record {path} has no gate of {arm} at R = {options.replicates} and "
                         f"jitter {options.gate_noise}: run the gate (ops_bench_gate_copies > 0)")
    if draws is not None and arm == "consensus":
        recorded = _gate_record_draws(path, table)
        if not (recorded[same] == int(draws)).any():
            found = sorted(set(int(d) for d in recorded[same]))
            raise ValueError(f"ops_bench_gate_record {path} was calibrated at {found} consensus draws, not "
                             f"ops_consensus_bootstraps = {int(draws)}: run the gate (ops_bench_gate_copies > 0) "
                             "or set ops_consensus_bootstraps to the recorded draws")
        same = same & (recorded == int(draws))
    return table[same].reset_index(drop=True)


def _bench_figure(units: Mapping[str, Mapping[str, np.ndarray]], path: str) -> str:
    """Bars (mean) and jittered replicate points of each arm's excess, per metric."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    from .figures.bundle import _register_figure_data
    from .figures.style import figure_style, resolve_label_ground
    from .plot import _checked_savefig

    colours = {"consensus": "#1b6f8a", "phate_leiden": "#23395d"}
    with figure_style("print"):
        figure = Figure(figsize=(3.2 * len(CALIBRATED_METRICS), 3.4))
        axes = figure.subplots(1, len(CALIBRATED_METRICS))
        rng = np.random.default_rng(0)
        for ax, (kind, name) in zip(axes, CALIBRATED_METRICS):
            for x, arm in enumerate(units):
                values = 100 * units[arm][kind].mean(1)
                ax.bar(x, values.mean(), color=colours.get(arm, "#4a90b8"), alpha=0.6, width=0.6)
                ax.scatter(x + rng.uniform(-0.15, 0.15, len(values)), values, s=10, color="#0d1b2a", alpha=0.6)
            ax.set_xticks(range(len(units)))
            ax.set_xticklabels([a.replace("_", " + ").replace("phate", "PHATE").replace("leiden", "Leiden")
                                for a in units], fontsize=8)
            ax.set_title(name, fontsize=9)
            ax.set_ylabel("excess over size-matched null (points)", fontsize=8)
        _register_figure_data(figure, lambda: pd.DataFrame(
            [{"arm": arm, "metric": name, "excess": float(v)} for kind, name in CALIBRATED_METRICS
             for arm in units for v in 100 * units[arm][kind].mean(1)]),
            x="arm", y="excess", hue="metric", kind="bar")
        figure.tight_layout()
        _checked_savefig(figure, path, dpi=150, bbox_inches="tight", facecolor=resolve_label_ground("print"))
    return path


def cluster_bench_test_phase(settings: Mapping[str, Any], genes: Optional[pd.DataFrame],
                             guides: Optional[pd.DataFrame], folder: str, report=None) -> Dict[str, Any]:
    """The ``cluster_bench_test`` phase: consensus vs PHATE + Leiden under the calibrated test (item 929, alpha).

    Replicate ``r`` of both arms clusters the guide bootstrap seeded
    ``ops_bench_replicate_seed + r`` with clustering seed
    ``ops_bench_cluster_seed + r``: the single PHATE + Leiden run
    (:func:`single_partition`) and the consensus
    (:func:`guide_bootstrap_consensus`, inner bootstrap ``b`` drawn with
    seed ``ops_consensus_draw_seed + 20 r + b``). Each partition of the
    scored genes is turned into per-unit excess over the size-matched null
    (:func:`partition_units`) on the ``ops_bench_half`` reference half, and
    the arms are compared by :func:`paired_replicate_test`. Before the test
    is used, the gate (:func:`calibration_gate`) tests
    ``ops_bench_gate_copies`` jitter copies of the gated arm against it;
    when it fails, every call also needs ``|effect|`` above the noise-floor
    margin (:func:`noise_floor_margin`), and a metric whose margin rule
    still fails its cross-validated check is marked not calibrated.

    :param settings: read for the inputs of :func:`cluster_consensus_phase`
        and its ``ops_consensus_*`` settings, ``ops_reference_dir``, ``ops_bench_replicates``
        (R; a value other than 20 needs a gate in this run or a matching
        ``ops_bench_gate_record``), ``ops_bench_replicate_seed``,
        ``ops_bench_cluster_seed``, ``ops_bench_gate_copies``,
        ``ops_bench_gate_noise``, ``ops_bench_gate_alpha``,
        ``ops_bench_gate_limit``, ``ops_bench_margin_quantile``,
        ``ops_bench_gate_record`` (matched on R, jitter, arm and, for the
        consensus arm, ``ops_consensus_bootstraps``; item 1182b),
        ``ops_bench_gate_arm``,
        ``ops_bench_half`` (None scores every STRING pair) and
        ``ops_bench_null_permutations``.
    :param genes: the profile phase's gene table, or None.
    :param guides: the profile phase's guide table, or None.
    :param folder: ``dst_root``; outputs go to its ``results/ops_clusters``.
    :param report: called with progress lines.
    :returns: ``{"folder", "outputs", "gate_passed", "calls"}``.
    :raises ValueError: for missing inputs, a changed R without a gate
        record, or an unknown gated arm.
    :raises ImportError: when the ``clustering`` extra is not installed.
    """
    import json

    from .tabular import write_table

    say = report or (lambda text: None)
    options = _bench_options(settings)
    data = _guide_inputs(settings, genes, guides)
    consensus = _consensus_options(settings, int(data["mask"].sum()))
    reference_dir = _cluster_reference_dir(settings)
    if not reference_dir:
        raise ValueError("cluster_bench_test needs ops_reference_dir, the folder "
                         "holding Brieflow's CORUM, KEGG and STRING benchmark tables")
    mask, k = data["mask"], consensus.k
    reference = calibrated_reference(data["order"][mask], sweep_references(reference_dir), options.half)
    nulls: Dict[Tuple[int, ...], Dict[str, Any]] = {}
    out_dir = os.path.join(_reports_dir(folder), "ops_clusters")
    os.makedirs(out_dir, exist_ok=True)

    def replicate(arm: str, r: int, copy: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """One replicate partition of one arm (optionally of jitter copy ``copy``)."""
        rows = _draw(data, options.replicate_seed + r, copy, options.gate_noise)
        seed = options.cluster_seed + r
        if arm == "phate_leiden":
            return single_partition(rows, k, mask, seed=seed, knn=consensus.knn)
        result = _run_consensus(data, consensus, seed, consensus.draw_seed + CONSENSUS_REPLICATE_STRIDE * r,
                                rows, copy, options.gate_noise)
        return result["labels"], {"clusters": int(len(np.unique(result["labels"][mask]))),
                                  "adjusted": result["adjusted"]}

    labels: Dict[str, List[np.ndarray]] = {"consensus": [], "phate_leiden": []}
    records = []
    for r in range(options.replicates):
        for arm in labels:
            part, info = replicate(arm, r)
            labels[arm].append(np.asarray(part)[mask])
            records.append({"arm": arm, "replicate": r, **info})
        say(f"cluster_bench_test: replicate {r + 1}/{options.replicates}")
    units = {arm: stack_units([partition_units(lab, reference, nulls, options.nperm) for lab in parts])
             for arm, parts in labels.items()}
    outputs: Dict[str, str] = {}
    outputs["bench_partitions"] = write_cluster_arrays(
        out_dir, "bench_partitions", "bench_partitions", data["order"][mask],
        {arm: np.vstack(parts) for arm, parts in labels.items()})
    outputs["bench_replicates"] = write_table(pd.DataFrame(records), os.path.join(out_dir, "bench_replicates.csv"),
                                              canonicalise=False)
    gate_arm = options.gate_arm
    level = {"alpha": options.alpha, "limit": options.limit}
    gate, share, passed = None, None, None
    if options.gate_copies > 0:
        copies = []
        for j in range(options.gate_copies):
            parts = [np.asarray(replicate(gate_arm, r, j)[0])[mask] for r in range(options.replicates)]
            copies.append(stack_units([partition_units(lab, reference, nulls, options.nperm) for lab in parts]))
            say(f"cluster_bench_test: gate copy {j + 1}/{options.gate_copies}")
        gate, share, passed = calibration_gate(units[gate_arm], copies, reference, **level,
                                               labels={"arm": gate_arm, "jitter": options.gate_noise})
        outputs["calibration_gate"] = write_table(gate, os.path.join(out_dir, "calibration_gate.csv"),
                                                  canonicalise=False)
    elif options.gate_record:
        gate = _gate_record(options.gate_record, options, gate_arm, consensus.n_boot)
        share = gate.groupby("unit").p.apply(lambda p: float((p < options.alpha).mean())).to_dict()
        passed = all(share.get(u, 1.0) <= options.limit + 1e-9 for u in ("complexes", "STRING pairs"))
    tests = pd.DataFrame(paired_replicate_test(units["consensus"], units["phate_leiden"], reference,
                                               labels={"arm": "consensus", "comparator": "phate_leiden",
                                                       "k": k, "half": options.half}))
    margins, calibrated = None, {}
    if gate is not None and not passed:
        margin = noise_floor_margin(gate, ("unit",), options.margin_quantile, options.alpha, options.limit)
        outputs["calibration_margin"] = write_table(margin, os.path.join(out_dir, "calibration_margin.csv"),
                                                    canonicalise=False)
        margins = dict(zip(margin["unit"], margin["delta_pts"]))
        calibrated = dict(zip(margin["unit"], margin["passed"]))
    stats = call_effects(tests, margins, gated=passed, **{"alpha": options.alpha})
    stats["calibrated"] = [bool(calibrated.get(u, passed is not False)) for u in stats["unit"]]
    outputs["test_stats"] = write_table(stats, os.path.join(out_dir, "test_stats.csv"), canonicalise=False)
    outputs["bench_figure"] = _bench_figure(units, os.path.join(out_dir, "bench_test.png"))
    recorded = {key: value for key, value in vars(consensus).items()
                if consensus.mode == "pairs" or key not in ("mode", "pairs_search", "workers", "view_columns")}
    record = {"options": vars(options), "consensus": recorded, "k": k, "genes": int(mask.sum()),
              "gate_passed": passed, "gate_false_positive_share": share,
              "calls": dict(zip(stats["unit"], stats["call"])), "outputs": outputs}
    path = os.path.join(out_dir, "bench_test_summary.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=1, default=str)
    outputs["bench_test_summary"] = path
    say(f"cluster_bench_test: {record['calls']}")
    return {"folder": out_dir, "outputs": outputs, "gate_passed": passed, "calls": record["calls"]}
