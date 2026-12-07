"""The ``cluster_search`` phase of the OPS profile path (item 1123, alpha, default off).

A hyperparameter search over clustering methods, graph sizes and 2-D maps, scored on known biology (CORUM, STRING,
KEGG, optional compartments), run on the gene profiles the ``profile`` phase wrote. The search itself is the
standalone :mod:`spacr.cluster_search`; this module only builds its inputs and its known biology with spaCR code
(:func:`spacr.ops_clusters.embed_profiles`, :func:`spacr.ops_tvn.tvn_on_controls`, :mod:`spacr.ops_reference`) and
writes the outputs.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

#: development pairs and groups below which the search refuses to run (a search with no known biology must not
#: fall back to geometry)
MIN_DEV_PAIRS = 50
MIN_DEV_GROUPS = 10
#: below this many control rows the whitening reference is every targeting gene (ParaScape's rule)
MIN_CONTROLS = 20
#: group references whose members are scored as known sets
GROUP_REFERENCES = ("CORUM", "KEGG")
#: the whiten_epsilon candidates of the automatic whitening choice (item 1141b); 3 is the cell-level default
WHITEN_EPSILONS = (0.0, 0.3, 1.0, 3.0, 10.0)
#: the component caps of the automatic whitening choice, as shares of the reference rows minus one
WHITEN_CAPS = (1.0, 0.5, 0.2, 0.1)
#: bootstrap draws of the development pair AUROC (the interval of the best candidate)
WHITEN_BOOT = 200
#: shuffles of the development genes averaged in the negative control
WHITEN_SHUFFLES = 5
#: development pairs below which the automatic choice cannot be made from data
WHITEN_MIN_PAIRS = 20
#: the setting the automatic choice falls back to without enough development pairs: the cell-level default
WHITEN_FALLBACK = (3.0, 1.0)
#: pair references the whitening is chosen on (pair partners, not pathways)
WHITEN_PAIR_SOURCES = ("CORUM", "STRING")


def _parity(text: str) -> bool:
    """A seed-free split of a symbol or class name: True is the development side."""
    return int(hashlib.md5(str(text).encode()).hexdigest(), 16) % 2 == 0


def search_options(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """The ``ops_cluster_search_*`` settings as the keyword grid of :func:`spacr.cluster_search.run_search`.

    ``settings`` must carry every key (:func:`spacr.ops_settings.ops_defaults` fills them: the one default of each
    setting lives there).

    :param settings: the OPS settings, defaults filled in.
    """
    resolutions = settings["ops_cluster_search_resolutions"]
    return {"grid": {"inputs": list(settings["ops_cluster_search_inputs"]),
                     "methods": list(settings["ops_cluster_search_methods"]),
                     "knn": [int(k) for k in settings["ops_cluster_search_knn"]],
                     "resolutions": dict(resolutions) if resolutions else None,
                     "consensus": int(settings["ops_cluster_search_consensus"]),
                     "leaders": int(settings["ops_cluster_search_leaders"]),
                     "maps": [str(m).lower() for m in settings["ops_cluster_search_maps"]],
                     "max_largest": float(settings["ops_cluster_search_max_largest"]),
                     "f1_keep": float(settings["ops_cluster_search_f1_keep"])},
            "workers": int(settings["ops_cluster_search_workers"]), "seed": int(settings["ops_cluster_search_seed"]),
            "budget_minutes": float(settings["ops_cluster_search_budget_minutes"]),
            "max_genes": int(settings["ops_cluster_search_max_genes"]),
            "apply": bool(settings["ops_cluster_search_apply"])}


def _filled(values: np.ndarray) -> np.ndarray:
    """The finite feature columns (under 5 % missing), each gap filled with its column median."""
    x = np.where(np.isfinite(values), values, np.nan)
    keep = np.isnan(x).mean(axis=0) < 0.05
    x = x[:, keep]
    return np.where(np.isnan(x), np.nanmedian(x, axis=0), x)


def _centre_scaled(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Brieflow ``centerscale_on_controls``: centre and scale every feature on the reference rows.

    The mean and SD come from :func:`spacr.ops_tvn._column_mean_sd` (rule 43),
    its population SD rescaled to the sample SD (ddof 1) Brieflow divides by.
    """
    from .ops_tvn import _column_mean_sd

    x = _filled(values)
    rows = np.arange(len(x))[reference]
    mean, sd = _column_mean_sd(x, rows, zero_sd="keep")
    with np.errstate(invalid="ignore", divide="ignore"):
        sd = sd * np.sqrt(len(rows) / (len(rows) - 1.0))
    ok = np.isfinite(sd) & (sd > 0)
    return (x[:, ok] - mean[ok]) / sd[ok]


def _rescaled_components(values: np.ndarray, reference: np.ndarray, variance: float, seed: int) -> np.ndarray:
    """:func:`_centre_scaled`, then PCA keeping ``variance``."""
    from .gpu_reduce import make_reducer

    x = _centre_scaled(values, reference)
    pca, _backend = make_reducer("pca", n_components=variance, random_state=seed)
    return pca.fit(x).transform(x)


def _control_rows(rows: pd.DataFrame, settings: Mapping[str, Any]) -> np.ndarray:
    """The control rows of :func:`spacr.ops_clusters.benchmark_rows` (``ops_control_prefix`` and the usual prefixes)."""
    from . import ops_reference

    prefix = str(settings["ops_control_prefix"])
    names = rows["gene"].astype(str).to_numpy()
    return np.asarray(ops_reference.is_control(names, (prefix, *ops_reference.CONTROL_PREFIXES)), bool)


def whiten_setting(settings: Mapping[str, Any], key: str = "ops_cluster_search_whiten_epsilon") -> Optional[float]:
    """A whitening-epsilon setting as a number, or None for ``'auto'``.

    :param settings: the OPS settings, defaults filled in.
    :param key: the setting read: ``ops_cluster_search_whiten_epsilon`` or ``ops_profile_guide_tvn_whiten_epsilon``.
    :raises ValueError: for a negative number or a text other than ``'auto'``.
    """
    value = settings[key]
    if isinstance(value, str):
        if value.strip().lower() == "auto":
            return None
        try:
            value = float(value)
        except ValueError:
            raise ValueError(f"{key} must be 'auto' or a number >= 0; got {value!r}") from None
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be 'auto' or a number >= 0; got {value!r}")
    return value


def _whiten(components: np.ndarray, reference: np.ndarray, keep: int, eps: float) -> np.ndarray:
    """``components`` whitened on the reference rows by :func:`spacr.ops_tvn.tvn_on_controls`."""
    from .ops_tvn import tvn_on_controls

    out, _info = tvn_on_controls(np.asarray(components, float), reference, None, components=int(keep),
                                 whiten_epsilon=float(eps), rotation="eigh")
    return out


def _pair_cosine(x: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """The cosine similarity of each row pair."""
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    unit = x / np.where(norm > 0, norm, 1.0)
    return np.einsum("ij,ij->i", unit[pairs[:, 0]], unit[pairs[:, 1]])


def _local_pairs(pairs: np.ndarray, genes: np.ndarray) -> np.ndarray:
    """The pairs with both genes in ``genes`` (a mask), renumbered to positions among those genes."""
    from .sp_stats import heldout_pair_mask

    local = np.full(len(genes), -1, np.int64)
    local[genes] = np.arange(int(genes.sum()))
    inside = heldout_pair_mask(pairs, ~genes)
    out = np.sort(local[pairs[inside]], axis=1)
    out = out[out[:, 0] != out[:, 1]]
    return np.unique(out, axis=0) if len(out) else out.reshape(0, 2)


def _pair_test(pairs: np.ndarray, genes: np.ndarray, seed: int) -> Optional[Dict[str, np.ndarray]]:
    """Known pairs among ``genes`` with their degree-matched decoys (:func:`spacr.sp_stats.degree_matched_decoys`)."""
    from .sp_stats import degree_matched_decoys

    P = _local_pairs(pairs, genes)
    if len(P) < WHITEN_MIN_PAIRS:
        return None
    known = {(int(a), int(b)) for a, b in P}
    D = degree_matched_decoys(P, known, int(genes.sum()), np.random.default_rng(seed))
    if not len(D):
        return None
    rows = np.flatnonzero(genes)
    return {"P": rows[P], "D": rows[D], "n": int(genes.sum())}


def _test_auroc(x: np.ndarray, test: Mapping[str, np.ndarray]) -> float:
    """AUROC of the known pairs over their decoys, by cosine similarity in ``x``."""
    from .sp_stats import _auroc

    value = _auroc(_pair_cosine(x, test["P"]), _pair_cosine(x, test["D"]))
    return float("nan") if value is None else float(value)


def _known_pairs(kb: Any) -> np.ndarray:
    """Every known pair of the partner references (CORUM, STRING) of ``kb``; every pair source when neither is there."""
    names = [n for n in kb.pairs if str(n).upper().startswith(WHITEN_PAIR_SOURCES)] or list(kb.pairs)
    found = [np.asarray(kb.pairs[n][0], np.int64).reshape(-1, 2) for n in names]
    return np.concatenate(found) if found else np.zeros((0, 2), np.int64)


def _grid_choice(components: np.ndarray, reference: np.ndarray, target: np.ndarray,
                 test: Mapping[str, np.ndarray], check: Optional[Mapping[str, np.ndarray]], *, top: int, seed: int,
                 epsilons: Sequence[float], caps: Sequence[float], boot: int, score: str,
                 check_name: Optional[str] = None, fresh: bool = True) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any], float, float]:
    """Score every whitening candidate on ``test`` and pick one by the parsimony rule of :func:`choose_whitening`.

    The one candidate grid and selection rule of both automatic whitening choices (:func:`choose_whitening`, scored
    on known pairs, and :func:`choose_whitening_by_replicates`, scored on guide replicates).

    :param components: one row per profile row.
    :param reference: the rows the whitening is fitted on.
    :param target: the scored rows; ``test`` and ``check`` index them in order.
    :param test: the pairs ``P`` and decoys ``D`` the candidates are chosen on.
    :param check: pairs and decoys recorded for every candidate but never used in the choice, or None.
    :param top: the most components a candidate may keep.
    :param seed: the bootstrap seed.
    :param epsilons: the ``whiten_epsilon`` candidates.
    :param caps: the component caps.
    :param boot: bootstrap resamples.
    :param score: the grid key of the ``test`` AUROC.
    :param check_name: the grid key of the ``check`` AUROC; None leaves it out of the grid.
    :param fresh: whiten a copy of ``components`` for every candidate. False is the behaviour of item 1141b, kept
        so the runs it made reproduce: :func:`_whiten` at ``whiten_epsilon`` 0 scales ``components`` IN PLACE on
        the reference rows, so every later candidate (and the caller's array) starts from the scaled values, and
        a positive epsilon no longer shrinks the axes the controls barely vary on.
    :returns: ``(grid, best, chosen, lower, upper)``: one dict per candidate, the best and the chosen candidate and
        the bootstrap 95 % interval of the best.
    """
    from .sp_stats import _auroc

    rng = np.random.default_rng(seed)
    draws = [(rng.integers(0, len(test["P"]), len(test["P"])), rng.integers(0, len(test["D"]), len(test["D"])))
             for _ in range(int(boot))]
    keeps = sorted({max(1, min(top, int(round(c * top)))) for c in caps}, reverse=True)
    grid, scores = [], {}
    for eps in sorted(float(e) for e in epsilons):
        for keep in keeps:
            x = _whiten(components.copy() if fresh else components, reference, keep, eps)[target]
            row = {"whiten_epsilon": eps, "components": int(keep), score: _test_auroc(x, test)}
            if check_name is not None:
                row[check_name] = _test_auroc(x, check) if check is not None else float("nan")
            scores[(eps, keep)] = (_pair_cosine(x, test["P"]), _pair_cosine(x, test["D"]))
            grid.append(row)
    finite = [r for r in grid if np.isfinite(r[score])]
    best = max(finite, key=lambda r: r[score])
    pos, neg = scores[(best["whiten_epsilon"], best["components"])]
    boots = np.array([_auroc(pos[i], neg[j]) for i, j in draws] or [best[score]], float)
    lo, hi = float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))
    chosen = next(r for r in finite if r[score] >= lo)
    for r in grid:
        r["best"] = r is best
        r["chosen"] = r is chosen
        r["within_best_interval"] = bool(np.isfinite(r[score]) and r[score] >= lo)
    return grid, best, chosen, lo, hi


def _shuffled_auroc(x: np.ndarray, test: Mapping[str, np.ndarray], rows: np.ndarray, seed: int) -> float:
    """The mean AUROC of ``test`` over :data:`WHITEN_SHUFFLES` shuffles of ``rows`` (the negative control)."""
    shuffle = np.random.default_rng(seed)
    shuffled = []
    for _ in range(WHITEN_SHUFFLES):
        perm = np.arange(len(x))
        perm[rows] = shuffle.permutation(rows)
        shuffled.append(_test_auroc(x[perm], test))
    return float(np.nanmean(shuffled))


def choose_whitening(components: np.ndarray, reference: np.ndarray, target: np.ndarray, kb: Any, *,
                     n_pc: int, seed: int = 0, epsilons: Sequence[float] = WHITEN_EPSILONS,
                     caps: Sequence[float] = WHITEN_CAPS, boot: int = WHITEN_BOOT) -> Dict[str, Any]:
    """Choose the whitening of the cluster search from data, with controls (item 1141b).

    Every ``whiten_epsilon`` in ``epsilons`` is tried with every component cap in ``caps`` (a share of the
    reference rows minus one, never above ``n_pc``), through :func:`spacr.ops_tvn.tvn_on_controls`. Each candidate
    is scored on the DEVELOPMENT genes only (:func:`_parity`, the gene split of the search): the AUROC of their known
    CORUM and STRING pairs over degree-matched decoy pairs (:func:`spacr.sp_stats.degree_matched_decoys`), by cosine
    similarity. Held-out genes never take part in the choice; the AUROC of the pairs among them
    (:func:`spacr.sp_stats.heldout_pair_mask`) is recorded for every candidate as the check.

    Selection rule (the most parsimonious setting that is as good as the best): the best development AUROC and its
    bootstrap interval (``boot`` resamples of the pairs and of the decoys, the same draws for every candidate) are
    found; of the candidates whose AUROC reaches the lower end of that interval, the least regularised is taken:
    the smallest ``whiten_epsilon``, then the most components (:func:`_grid_choice`).

    Controls: the chosen setting is scored again with the development genes shuffled (negative control, the mean of
    :data:`WHITEN_SHUFFLES` shuffles, about 0.5)
    and the unwhitened components are scored on the same pairs (positive control: the pairs are recoverable at all).

    The pairs it is scored on are the CORUM and STRING pairs the profile metrics score
    (:func:`spacr.ops_reference.evaluate_gene_profiles`): a profile whitened with this choice has optimistic
    metrics on the development genes. The guide-level TVN therefore chooses on guide replicates
    (:func:`choose_whitening_by_replicates`) unless asked for this criterion (item 1173).

    :param components: one row per gene and control row, e.g. the PCA components.
    :param reference: the rows the whitening is fitted on.
    :param target: the scored (targeting gene) rows; ``kb`` indexes them in order.
    :param kb: the :class:`spacr.cluster_search.KnownBiology` of the scored genes.
    :param n_pc: the most components a candidate may keep.
    :param seed: the decoy, bootstrap and shuffle seed.
    :param epsilons: the ``whiten_epsilon`` candidates.
    :param caps: the component caps.
    :param boot: bootstrap resamples.
    :returns: ``whiten_epsilon``, ``components``, ``rule``, ``grid`` (one dict per candidate), ``controls`` and
        ``reason``; without enough development pairs, the :data:`WHITEN_FALLBACK` setting and that reason.
    """
    components = np.asarray(components, float)
    target = np.asarray(target, bool)
    top = max(1, min(int(n_pc), int(np.asarray(reference, bool).sum()) - 1))
    dev = np.asarray(kb.train, bool)
    pairs = _known_pairs(kb)
    rule = ("least regularised (smallest whiten_epsilon, then most components) whose development pair AUROC "
            "reaches the lower end of the bootstrap 95 % interval of the best")
    tests = {"dev": _pair_test(pairs, dev, seed), "heldout": _pair_test(pairs, ~dev, seed + 1)}
    if tests["dev"] is None:
        eps, cap = WHITEN_FALLBACK
        return {"whiten_epsilon": eps, "components": max(1, int(round(cap * top))), "rule": rule, "grid": [],
                "controls": {}, "reason": (f"fewer than {WHITEN_MIN_PAIRS} development pairs (or no decoys): the "
                                           f"cell-level default whiten_epsilon {eps:g} was used")}
    test = tests["dev"]
    grid, best, chosen, lo, hi = _grid_choice(components, reference, target, test, tests["heldout"], top=top,
                                              seed=seed, epsilons=epsilons, caps=caps, boot=boot,
                                              score="dev_auroc", check_name="heldout_auroc", fresh=False)
    keeps = sorted({r["components"] for r in grid}, reverse=True)
    x = _whiten(components, reference, chosen["components"], chosen["whiten_epsilon"])[target]
    controls = {"shuffled_genes_auroc": _shuffled_auroc(x, test, np.flatnonzero(dev), seed + 2),
                "unwhitened_auroc": _test_auroc(components[target], test),
                "unregularised_auroc": next(r["dev_auroc"] for r in grid
                                            if r["whiten_epsilon"] == 0 and r["components"] == keeps[0])
                if 0.0 in [float(e) for e in epsilons] else float("nan")}
    return {"whiten_epsilon": float(chosen["whiten_epsilon"]), "components": int(chosen["components"]),
            "rule": rule, "grid": grid, "controls": controls,
            "best": {"whiten_epsilon": best["whiten_epsilon"], "components": best["components"],
                     "dev_auroc": best["dev_auroc"], "interval": [float(lo), float(hi)]},
            "dev_pairs": int(len(test["P"])), "dev_decoys": int(len(test["D"])),
            "heldout_pairs": int(len(tests["heldout"]["P"])) if tests["heldout"] is not None else 0,
            "reason": "chosen by data"}


def replicate_test(groups: Sequence[Any], seed: int = 0) -> Optional[Dict[str, np.ndarray]]:
    """Replicate pairs (two rows of the same group) and their decoys (one row of another group), for a label-free score.

    Every pair of rows that share a group (two guides of the same gene) is a replicate pair; each end of it is
    paired once with a row of another group drawn at random (20 tries, then dropped), so every row is as often in
    a decoy as in a replicate pair. Rows whose group is empty or None take part in neither.

    :param groups: one group label per row.
    :param seed: the decoy seed.
    :returns: ``P`` and ``D`` (row positions), or None with fewer than :data:`WHITEN_MIN_PAIRS` replicate pairs.
    """
    labels = np.array(["" if g is None else str(g) for g in groups], dtype=object)
    used = np.flatnonzero(labels != "")
    order = used[np.argsort(labels[used], kind="stable")]
    P = []
    for _name, members in pd.Series(order).groupby(labels[order], sort=True):
        members = members.to_numpy()
        P.extend((int(members[a]), int(members[b])) for a in range(len(members)) for b in range(a + 1, len(members)))
    if len(P) < WHITEN_MIN_PAIRS:
        return None
    P = np.asarray(P, np.int64)
    rng = np.random.default_rng(seed)
    D = []
    for row in P.reshape(-1):
        for _ in range(20):
            other = int(used[rng.integers(0, len(used))])
            if labels[other] != labels[row]:
                D.append((int(row), other))
                break
    if not D:
        return None
    return {"P": P, "D": np.asarray(D, np.int64)}


def choose_whitening_by_replicates(components: np.ndarray, reference: np.ndarray, target: np.ndarray,
                                   groups: Sequence[Any], *, n_pc: int, seed: int = 0,
                                   null_rows: Optional[np.ndarray] = None, null_groups: Optional[Sequence[Any]] = None,
                                   epsilons: Sequence[float] = WHITEN_EPSILONS, caps: Sequence[float] = WHITEN_CAPS,
                                   boot: int = WHITEN_BOOT) -> Dict[str, Any]:
    """Choose the whitening from guide replicates alone, never from a reference the profiles are scored on (item 1173).

    The label-free criterion of the guide-level TVN: the candidates of :func:`choose_whitening` (every
    ``whiten_epsilon`` with every component cap) are scored by how well two guides of the same gene agree, the
    AUROC of the cosine similarity of same-gene guide pairs over pairs of a guide with a random guide of another
    gene (:func:`replicate_test`), and chosen by the same rule (:func:`_grid_choice`: the least regularised
    candidate whose AUROC reaches the lower end of the bootstrap 95 % interval of the best). No CORUM, STRING,
    KEGG or other known biology is read, so the profile metrics scored on them stay unbiased by the choice.

    Controls: the chosen setting is scored again with the guide rows shuffled (negative control, about 0.5), the
    unwhitened components are scored on the same pairs, and, when ``null_rows`` and ``null_groups`` are given, the
    replicate AUROC of control guides grouped into pseudo-genes (a null: their groups are arbitrary, about 0.5).

    :param components: one row per profile row.
    :param reference: the rows the whitening is fitted on.
    :param target: the guide rows scored; ``groups`` labels them in order.
    :param groups: the gene of every target row (empty or None: not scored).
    :param n_pc: the most components a candidate may keep.
    :param seed: the decoy, bootstrap and shuffle seed.
    :param null_rows: the control guide rows of the null control, or None.
    :param null_groups: their pseudo-gene, one per ``null_rows`` row.
    :param epsilons: the ``whiten_epsilon`` candidates.
    :param caps: the component caps.
    :param boot: bootstrap resamples.
    :returns: ``criterion`` (``'guide_replicates'``), ``whiten_epsilon``, ``components``, ``rule``, ``grid``,
        ``controls``, ``best``, ``replicate_pairs``, ``replicate_decoys`` and ``reason``; with fewer than
        :data:`WHITEN_MIN_PAIRS` replicate pairs, the :data:`WHITEN_FALLBACK` setting and that reason.
    """
    components = np.asarray(components, float)
    target = np.asarray(target, bool)
    top = max(1, min(int(n_pc), int(np.asarray(reference, bool).sum()) - 1))
    rule = ("least regularised (smallest whiten_epsilon, then most components) whose same-gene guide replicate "
            "AUROC reaches the lower end of the bootstrap 95 % interval of the best")
    test = replicate_test(groups, seed)
    if test is None:
        eps, cap = WHITEN_FALLBACK
        return {"criterion": "guide_replicates", "whiten_epsilon": eps, "components": max(1, int(round(cap * top))),
                "rule": rule, "grid": [], "controls": {},
                "reason": (f"fewer than {WHITEN_MIN_PAIRS} same-gene guide pairs: the cell-level default "
                           f"whiten_epsilon {eps:g} was used")}
    grid, best, chosen, lo, hi = _grid_choice(components, reference, target, test, None, top=top, seed=seed,
                                              epsilons=epsilons, caps=caps, boot=boot, score="replicate_auroc")
    keeps = sorted({r["components"] for r in grid}, reverse=True)
    whitened = _whiten(components.copy(), reference, chosen["components"], chosen["whiten_epsilon"])
    x = whitened[target]
    scored = np.unique(test["P"].reshape(-1))
    controls = {"shuffled_guides_auroc": _shuffled_auroc(x, test, scored, seed + 2),
                "unwhitened_auroc": _test_auroc(components[target], test),
                "unregularised_auroc": next(r["replicate_auroc"] for r in grid
                                            if r["whiten_epsilon"] == 0 and r["components"] == keeps[0])
                if 0.0 in [float(e) for e in epsilons] else float("nan")}
    if null_rows is not None and null_groups is not None:
        null = replicate_test(null_groups, seed + 3)
        controls["nontargeting_null_auroc"] = (_test_auroc(whitened[np.asarray(null_rows, bool)], null)
                                               if null is not None else float("nan"))
    return {"criterion": "guide_replicates", "whiten_epsilon": float(chosen["whiten_epsilon"]),
            "components": int(chosen["components"]), "rule": rule, "grid": grid, "controls": controls,
            "best": {"whiten_epsilon": best["whiten_epsilon"], "components": best["components"],
                     "replicate_auroc": best["replicate_auroc"], "interval": [float(lo), float(hi)]},
            "replicate_pairs": int(len(test["P"])), "replicate_decoys": int(len(test["D"])),
            "reason": "chosen by data"}


def resolve_whitening(components: np.ndarray, reference: np.ndarray, target: np.ndarray, kb: Any, *, n_pc: int,
                      epsilon: Optional[float], seed: int = 0, groups: Optional[Sequence[Any]] = None,
                      null_rows: Optional[np.ndarray] = None, null_groups: Optional[Sequence[Any]] = None
                      ) -> Dict[str, Any]:
    """The whitening of a profile table on its reference rows: a fixed ``epsilon``, or chosen from data.

    The one place a whitening setting becomes a ``whiten_epsilon`` and a component count, for the cluster search
    (:func:`build_inputs`) and the guide-level TVN of :func:`spacr.ops_tvn.cells_to_profiles` (item 1141d).

    :param components: one row per profile row.
    :param reference: the rows the whitening is fitted on.
    :param target: the scored rows; ``kb`` or ``groups`` indexes them in order.
    :param kb: the :class:`spacr.cluster_search.KnownBiology` of the scored rows, or None.
    :param n_pc: the most components kept.
    :param epsilon: a fixed ``whiten_epsilon`` (all ``min(n_pc, reference rows - 1)`` components kept), or None
        for the automatic choice: on guide replicates when ``groups`` is given
        (:func:`choose_whitening_by_replicates`, item 1173, never reading ``kb``), else on the known pairs of ``kb``
        (:func:`choose_whitening`); with neither, the :data:`WHITEN_FALLBACK` setting.
    :param seed: the seed of the automatic choice.
    :param groups: the gene of every target row, for the replicate criterion, or None.
    :param null_rows: the control rows of the replicate null control (:func:`choose_whitening_by_replicates`).
    :param null_groups: their pseudo-gene.
    :returns: ``mode`` (``'fixed'`` or ``'auto'``), ``whiten_epsilon``, ``components`` and, for ``'auto'``, the
        record of the choice or the fallback ``reason``.
    """
    keep = max(1, min(int(n_pc), int(np.asarray(reference, bool).sum()) - 1))
    if epsilon is not None:
        return {"mode": "fixed", "whiten_epsilon": float(epsilon), "components": int(keep)}
    if groups is not None:
        return {"mode": "auto", **choose_whitening_by_replicates(components, reference, target, groups, n_pc=n_pc,
                                                                 seed=seed, null_rows=null_rows,
                                                                 null_groups=null_groups)}
    if kb is None:
        eps, cap = WHITEN_FALLBACK
        return {"mode": "auto", "whiten_epsilon": eps, "components": max(1, int(round(cap * keep))),
                "reason": f"no known biology given: the cell-level default whiten_epsilon {eps:g} was used"}
    return {"mode": "auto", **choose_whitening(components, reference, target, kb, n_pc=n_pc, seed=seed)}


def build_inputs(rows: pd.DataFrame, features: Sequence[str], settings: Mapping[str, Any], kb: Any = None
                 ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, Dict[str, Any]]:
    """The clustering inputs and the map-only inputs of the targeting genes (DESIGN section 5).

    :param rows: from :func:`spacr.ops_clusters.benchmark_rows` (targeting genes plus one row per control guide).
    :param features: the profile columns.
    :param settings: read for ``ops_cluster_search_whiten_epsilon``, ``ops_cluster_search_seed`` and
        ``ops_control_prefix``.
    :param kb: the :class:`spacr.cluster_search.KnownBiology` of the targeting genes, which ``'auto'`` (the default
        of ``ops_cluster_search_whiten_epsilon``) chooses the whitening on (:func:`choose_whitening`); without it
        ``'auto'`` takes the :data:`WHITEN_FALLBACK` setting.
    :returns: ``(inputs, map_inputs, targeting mask, info)``. Inputs (``ops_cluster_search_inputs`` picks among
        them): ``whitened``, ``rescaled_whitened``, ``top50``, ``pca99`` (the Brieflow rule: PCA keeping 99 % of the
        variance, not whitened) and ``raw`` (the profile columns centred and scaled on the reference rows, no PCA);
        map inputs: ``pca99`` and ``pca99_top50``. Control rows are used only to fit the whitening and the scaling.
        ``info["whitening"]`` records the whitening used and, for ``'auto'``, the candidate grid, the rule and the
        controls.
    """
    from .ops_clusters import embed_profiles

    seed = int(settings["ops_cluster_search_seed"])
    eps = whiten_setting(settings)
    nt = _control_rows(rows, settings)
    target = ~nt
    reference, label = (nt, "controls") if int(nt.sum()) >= MIN_CONTROLS else (target, "all genes")
    pca, n_pc, _used = embed_profiles(rows, features, variance=0.99, seed=seed)
    whitening = resolve_whitening(pca, reference, target, kb, n_pc=n_pc, epsilon=eps, seed=seed)
    eps, keep = whitening["whiten_epsilon"], whitening["components"]
    whitened = _whiten(pca, reference, keep, eps)
    values = rows[list(features)].to_numpy(float)
    rescaled = _whiten(_rescaled_components(values, reference, 0.99, seed), reference, keep, eps)
    inputs = {"whitened": whitened[target], "rescaled_whitened": rescaled[target], "top50": whitened[target][:, :50],
              "pca99": pca[target], "raw": _centre_scaled(values, reference)[target]}
    map_inputs = {"pca99": pca[target], "pca99_top50": pca[target][:, :50]}
    cov = np.atleast_2d(np.cov(whitened[reference], rowvar=False))
    info = {"whiten_reference": label, "control_rows": int(nt.sum()), "genes": int(target.sum()),
            "components": int(n_pc), "components_whitened": int(whitened.shape[1]),
            "reference_covariance_error": float(np.abs(cov - np.eye(len(cov))).max()),
            "whitening": whitening}
    return inputs, map_inputs, target, info


def _rows_of(symbols: Sequence[str]) -> Dict[str, List[int]]:
    """The row positions of each gene symbol."""
    index: Dict[str, List[int]] = {}
    for i, s in enumerate(symbols):
        index.setdefault(s, []).append(i)
    return index


def _compartment_groups(source: Any) -> Dict[str, List[str]]:
    """Genes per compartment from a table with a gene column and one compartment column."""
    from .tabular import read_table

    table = source if isinstance(source, pd.DataFrame) else read_table(str(source), canonicalise=False, report=None)
    if "gene" not in table.columns:
        raise ValueError("ops_cluster_search_compartments needs a table with a gene column and a compartment column")
    other = [c for c in table.columns if c != "gene"]
    if not other:
        raise ValueError("ops_cluster_search_compartments needs a compartment column beside gene")
    table = table[["gene", other[0]]].dropna()
    return {str(k): sorted(set(d["gene"].astype(str))) for k, d in table.groupby(other[0])}


def build_known_biology(names: Sequence[str], settings: Mapping[str, Any]):
    """:class:`spacr.cluster_search.KnownBiology` of the scored genes, from :mod:`spacr.ops_reference`.

    Pairs ``NAME@SELECT`` are development, ``NAME@REPORT`` held out; groups of CORUM and KEGG are split by
    :func:`spacr.ops_reference.group_halves`, compartment classes by the md5 parity of their name. The gene split of
    the F1 is the md5 parity of the symbol (even = train), the same on every run.

    :raises ValueError: when fewer than 50 development pairs or 10 development groups fall on the screened genes;
        the message names the reference files that were not found.

    :param names: the scored row names.
    :param settings: the OPS settings, defaults filled in.
    """
    from . import ops_reference
    from .cluster_search import KnownBiology

    folder = settings.get("ops_cluster_reference_dir") or settings.get("ops_reference_dir")
    if not folder:
        raise ValueError("cluster_search needs ops_cluster_reference_dir (or ops_reference_dir), the folder holding "
                         "the CORUM, STRING and KEGG reference files (spacr-download references fetches the pinned "
                         "pack and prints its folder)")
    wanted = [str(n) for n in settings["ops_cluster_search_references"]]
    symbols = [ops_reference.gene_symbol(n) for n in names]
    index = _rows_of(symbols)
    missing: List[str] = []

    def rows_of(pair_a, pair_b):
        """Every row pair of two different rows holding genes ``pair_a`` and ``pair_b``."""
        return [(i, j) for i in index.get(pair_a, ()) for j in index.get(pair_b, ()) if i != j]
    pairs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    groups: Dict[str, List[Tuple[np.ndarray, bool]]] = {}
    for name in wanted:
        try:
            ops_reference.reference_file(name, folder)
        except FileNotFoundError as error:
            missing.append(str(error))
            continue
        found, dev = [], []
        for half, is_dev in (("SELECT", True), ("REPORT", False)):
            for a, b in ops_reference.reference_pairs(f"{name}@{half}", folder):
                for p in rows_of(a, b):
                    found.append(p)
                    dev.append(is_dev)
        if found:
            pairs[name] = (np.asarray(found, np.int64), np.asarray(dev, bool))
        if name in GROUP_REFERENCES:
            raw = ops_reference.reference_groups(name, folder)
            halves = ops_reference.group_halves(raw)
            items = []
            for g, members in raw.items():
                m = sorted({i for s in members for i in index.get(s, ())})
                if len(m) >= 2:
                    items.append((np.asarray(m, np.int64), halves[g] == 0))
            if items:
                groups[name] = items
    compartments = settings["ops_cluster_search_compartments"]
    if compartments is not None and (isinstance(compartments, pd.DataFrame) or str(compartments).strip()):
        items = []
        for g, members in _compartment_groups(compartments).items():
            m = sorted({i for s in members for i in index.get(s, ())})
            if len(m) >= 2:
                items.append((np.asarray(m, np.int64), _parity(g)))
        if items:
            groups["compartments"] = items
    train = np.array([_parity(s) for s in symbols])
    kb = KnownBiology(pairs, groups, None, train=train, evaluate=~train)
    cover = kb.coverage()
    if cover["dev_pairs_total"] < MIN_DEV_PAIRS or cover["dev_groups_total"] < MIN_DEV_GROUPS:
        lines = [f"cluster_search needs known biology on the screened genes: {cover['dev_pairs_total']} development "
                 f"pairs (at least {MIN_DEV_PAIRS}) and {cover['dev_groups_total']} development groups (at least "
                 f"{MIN_DEV_GROUPS}) were found among {len(names)} genes in {folder}"]
        if missing:
            lines.append("missing reference files: " + "; ".join(missing))
        raise ValueError(". ".join(lines))
    return kb


def _sweep_resolution_record(folder: str, target: int) -> Tuple[Optional[float], Optional[Dict[str, Any]]]:
    """The ``cluster_sweep`` PHATE resolution whose mean cluster count is nearest ``target``, with a record (item 1135).

    The sweep is a finished CSV with no clustering function to extend it, so a target outside its counts
    raises a ``RuntimeWarning`` and the record says ``resolution_bracketed: False`` with the reached count
    and resolution, rather than silently taking the edge. (A live search extends with
    :func:`spacr.ops_clusters.search_resolution_to_target`.)

    :returns: ``(resolution, record)``; ``(None, None)`` when the sweep did not run.
    """
    path = os.path.join(folder, "results", "ops_clusters", "sweep_summary.csv")
    if not os.path.isfile(path):
        return None, None
    from .tabular import read_table

    table = read_table(path, canonicalise=False, report=None, repair_plate_ids=False)
    real = table[(table["control"] == "real") & (table["graph"] == "phate")]
    if real.empty:
        return None, None
    from .ops_clusters import closest_resolution

    counts = dict(zip(real["resolution"], real["clusters mean"]))
    best = float(closest_resolution(counts, target))
    reached = float(counts[best])
    bracketed = min(counts.values()) <= target <= max(counts.values())
    record = {"resolution_bracketed": bool(bracketed), "target": int(target),
              "reached_resolution": best, "reached_count": reached}
    if not bracketed:
        import warnings

        warnings.warn(f"the sweep does not reach {target} clusters: the closest mean count is "
                      f"{reached:g} at resolution {best:g}", RuntimeWarning, stacklevel=2)
    return best, record


def _closest_sweep_resolution(folder: str, target: int) -> Optional[float]:
    """The sweep resolution nearest ``target`` clusters (see :func:`_sweep_resolution_record`)."""
    return _sweep_resolution_record(folder, target)[0]


def _umap_without_tensorflow() -> None:
    """Load umap through :data:`spacr.utils.umap` before the search runs.

    :mod:`spacr.cluster_search` is standalone (ParaScape vendors it), so it
    imports umap by name. Loading it here first, with the TensorFlow-backed
    roots blocked, puts the TensorFlow-free module in :data:`sys.modules`,
    which that import then finds. A missing umap is left to the search,
    which reports the map as unavailable.
    """
    try:
        from .utils import umap

        getattr(umap, "UMAP", None)
    except Exception:                                   # noqa: BLE001
        return


def cluster_search_phase(settings: Mapping[str, Any], genes: Optional[pd.DataFrame],
                         guides: Optional[pd.DataFrame], dst_root: str, report=None) -> Dict[str, Any]:
    """The ``cluster_search`` phase: pick the best clustering and map on the gene profiles, scored on known biology.

    :param settings: the ``ops_cluster_search_*`` settings (see :mod:`spacr.ops_settings`), plus
        ``ops_cluster_reference_dir`` (or ``ops_reference_dir``), ``ops_profile_min_cells``,
        ``ops_control_prefix``, ``ops_cluster_target_clusters`` and ``ops_profile_run``/``plate``.
    :param genes: the profile phase's gene table.
    :param guides: the profile phase's guide table (its control guides fit the whitening).
    :param dst_root: outputs go to ``<dst_root>/results/ops_clusters/search/<run>/``.
    :param report: called with progress lines.
    :returns: ``{"outputs", "info"}``; ``info`` is what ``runtime.json`` records (chosen set and map, their scores,
        the guard, the reason, budget drops, sample size).
    :raises ValueError: without gene or guide rows, or without enough known biology on the screened genes.
    """
    from . import cluster_search as cs
    from . import ops_reference

    _umap_without_tensorflow()
    from .ops_clusters import benchmark_rows

    from .ops_settings import ops_defaults

    settings = ops_defaults(dict(settings))
    say = report or (lambda text: None)
    if genes is None or guides is None:
        raise ValueError("cluster_search needs the profile phase's gene and guide tables: run the profile phase first")
    prefix = str(settings["ops_control_prefix"])
    features = [c for c in genes.columns if str(c).startswith(("PC_", "w_"))]
    if not features:
        raise ValueError("cluster_search found no profile columns (PC_* or w_*) in the gene table")
    rows = benchmark_rows(genes, guides, features, min_cells=int(settings["ops_profile_min_cells"]),
                          control_prefix=prefix)
    names = rows["gene"].astype(str).to_numpy()[~_control_rows(rows, settings)]
    kb = build_known_biology(names, settings)
    inputs, map_inputs, target, info_inputs = build_inputs(rows, features, settings, kb=kb)
    options = search_options(settings)
    folder = settings.get("ops_cluster_reference_dir") or settings.get("ops_reference_dir")
    wanted = [str(n) for n in settings["ops_cluster_search_references"]]
    record = {"references": ops_reference.reference_record(
        [f"{n}@{h}" for n in wanted for h in ("SELECT", "REPORT") if _has(n, folder)], folder),
        "inputs": info_inputs, "settings": {k: v for k, v in settings.items() if str(k).startswith("ops_cluster_search_")}}
    run = str(settings.get("ops_profile_run") or settings.get("plate") or "A")
    out_dir = os.path.join(str(dst_root), "results", "ops_clusters", "search", run)
    options["grid"]["brieflow_extra_param"], sweep_record = _sweep_resolution_record(
        str(dst_root), int(settings["ops_cluster_target_clusters"]))
    say(f"cluster search: {len(names)} genes, {info_inputs['control_rows']} control rows "
        f"(whitening on {info_inputs['whiten_reference']}), {kb.coverage()['dev_pairs_total']} development pairs, "
        f"{kb.coverage()['dev_groups_total']} development groups")
    chosen_whitening = info_inputs["whitening"]
    say(f"cluster search: whitening whiten_epsilon {chosen_whitening['whiten_epsilon']:g}, "
        f"{chosen_whitening['components']} components ({chosen_whitening['mode']})")
    from .resource_log import _guard_workers

    workers = max(1, int(_guard_workers(
        "cluster_search", options["workers"],
        sum(int(np.asarray(a).size) * 8 for a in inputs.values()))))
    result = cs.run_search(inputs, kb, options["grid"], out_dir, workers=workers,
                           budget_minutes=options["budget_minutes"], max_genes=options["max_genes"],
                           seed=options["seed"], log=say, map_inputs=map_inputs, names=names, record=record)
    outputs = {"cluster_search_grid": os.path.join(out_dir, "hyperparameter_grid.csv"),
               "cluster_search_chosen": os.path.join(out_dir, "chosen.json"),
               "cluster_search_partition": os.path.join(out_dir, "partition_chosen.csv"),
               "cluster_search_map": os.path.join(out_dir, "map_chosen.csv")}
    try:
        figure_hyperparameter_search(result["grid"], result["coords"], result["partition"],
                                     os.path.join(out_dir, "figure_cluster_search.png"))
        outputs["cluster_search_figure"] = os.path.join(out_dir, "figure_cluster_search.png")
        outputs["cluster_search_figure_pdf"] = os.path.join(out_dir, "figure_cluster_search.pdf")
    except ImportError:
        say("cluster search: matplotlib is not installed, the figure was skipped")
    if result["coords"] is None:
        outputs.pop("cluster_search_map")
    info = {k: result["info"][k] for k in ("chosen", "chosen_map", "base", "default", "brieflow", "guard", "budget", "sample",
                                           "skipped", "notes")}
    info["folder"] = out_dir
    info["inputs"] = info_inputs
    if sweep_record is not None:
        info["sweep_resolution"] = sweep_record
    with open(os.path.join(out_dir, "chosen.json"), encoding="utf-8") as handle:
        stored = json.load(handle)
    stored["inputs"] = info_inputs
    grid_rows = info_inputs["whitening"].get("grid") or []
    if grid_rows:
        from .tabular import write_table

        outputs["cluster_search_whitening_grid"] = write_table(
            pd.DataFrame(grid_rows), os.path.join(out_dir, "whitening_grid.csv"), canonicalise=False)
    stored["apply_requested"] = options["apply"]
    with open(os.path.join(out_dir, "chosen.json"), "w", encoding="utf-8") as handle:
        json.dump(stored, handle, indent=1, default=str)
    return {"outputs": outputs, "info": info}


def figure_hyperparameter_search(grid: pd.DataFrame, coords=None, labels=None, path: Optional[str] = None):
    """Supplementary figure of the cluster search (A4 width, 8 pt), drawn in the house print style.

    A combined development score against the largest cluster with the guard line; B held-out pairs/sets/F1 of the
    chosen, default, Brieflow recipe and unconstrained top sets; C best eligible combined score per method; D
    held-out pair AUROC of the best map per method (chosen map in ink, trustworthiness at k 30 as diamonds); E the
    chosen map coloured by the chosen clusters. The rows come from :func:`spacr.cluster_search.figure_panels`, which
    stays standalone (item 1123); the drawing lives here so it goes through the shared style, registers its data
    and is written by the checked figure writer.

    :param grid: the hyperparameter_grid table of :func:`spacr.cluster_search.run_search`.
    :param coords: the chosen map, ``(n, 2)``, or None.
    :param labels: the chosen cluster of each map row (negative = unassigned), or None.
    :param path: with a path, writes ``<stem>.png`` and ``<stem>.pdf``.
    :returns: the matplotlib Figure.
    """
    import matplotlib
    from matplotlib.figure import Figure

    from . import cluster_search as cs
    from .figures.bundle import _register_figure_data
    from .figures.style import Palette, condition_colours, embedding_colours, figure_style, reference_line, resolve_ink
    from .plot import _checked_savefig

    panels = cs.figure_panels(grid)
    A, A_chosen, B, C, D = (panels[k] for k in ("A", "A_chosen", "B", "C", "D"))
    methods = panels["methods"]
    with figure_style("print"), matplotlib.rc_context({"pdf.fonttype": 42}):
        ink = resolve_ink("print")
        col = dict(zip(methods, condition_colours(len(methods)), strict=True))
        fig = Figure(figsize=(8.27, 9.2))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.25], hspace=0.55, wspace=0.35, left=0.09, right=0.98,
                              top=0.96, bottom=0.06)
        ax = fig.add_subplot(gs[0, 0])
        ax.set_title("A  combined development score against the largest cluster", loc="left")
        for m in methods:
            part = A[A["method"] == m]
            ax.scatter(part["largest_share"], part["combined_dev"], s=10, alpha=0.6, color=col[m], label=m,
                       linewidths=0)
        for mark, colour in (("default", ink), ("brieflow", Palette.CONTROL)):
            part = A[A["mark"] == mark]
            ax.scatter(part["largest_share"], part["combined_dev"], s=34, facecolors="none", edgecolors=colour,
                       linewidths=1.2)
        ax.scatter(A_chosen["largest_share"], A_chosen["combined_dev"], s=70, facecolors="none", edgecolors=ink,
                   linewidths=1.4)
        reference_line(ax, x=panels["max_largest"])
        ax.set_xlabel("largest cluster (share of genes)")
        ax.set_ylabel("combined score (default = 1)")
        ax.legend(frameon=False, ncol=2, loc="upper right", handletextpad=0.2, columnspacing=0.8)
        ax = fig.add_subplot(gs[0, 1])
        ax.set_title("B  held-out scores", loc="left")
        picks = list(dict.fromkeys(B["pick"]))
        metric_names = list(dict.fromkeys(B["metric"])) or ["pairs", "sets", "F1"]
        w = 0.8 / max(len(picks), 1)
        shades = condition_colours(len(picks), control=[i for i, p in enumerate(picks) if p in ("default", "Brieflow")])
        for i, pick in enumerate(picks):
            rows = B[B["pick"] == pick].set_index("metric").reindex(metric_names)
            sds = [0 if not np.isfinite(v) else v for v in rows["sd"].astype(float)]
            ax.bar(np.arange(len(metric_names)) + i * w, rows["value"].astype(float), w * 0.9, yerr=sds,
                   color=shades[i], alpha=0.6, label=pick, error_kw={"lw": 0.8, "ecolor": ink})
        ax.set_xticks(np.arange(len(metric_names)) + w * (len(picks) - 1) / 2)
        ax.set_xticklabels(metric_names)
        ax.set_ylabel("held-out score")
        ax.legend(frameon=False)
        ax = fig.add_subplot(gs[1, 0])
        ax.set_title("C  best eligible set per method", loc="left")
        ax.barh(C["method"], C["combined_dev"], color=[col.get(m, Palette.CONTROL) for m in C["method"]], alpha=0.6)
        ax.set_xlabel("combined development score")
        ax = fig.add_subplot(gs[1, 1])
        ax.set_title("D  held-out pair AUROC of the best map per method", loc="left")
        if len(D):
            ax.barh(D["method"], D["pair_auc_heldout"],
                    color=[ink if c else condition_colours(1)[0] for c in D["chosen"]], alpha=0.6)
            if D["trustworthiness_30"].notna().any():
                ax.scatter(D["trustworthiness_30"], D["method"], marker="D", s=14, color=ink,
                           label="trustworthiness (k 30)")
                ax.legend(frameon=False, loc="lower right")
            reference_line(ax, x=0.5)
        ax.set_xlabel("AUROC of known partners")
        ax = fig.add_subplot(gs[2, :])
        ax.set_title("E  chosen map coloured by the chosen clusters", loc="left")
        if coords is not None:
            c = np.asarray(coords)
            lab = np.zeros(len(c), int) if labels is None else np.asarray(labels)
            colours = embedding_colours(np.where(lab >= 0, lab, -1), noise_label=-1)
            ax.scatter(c[:, 0], c[:, 1], s=3, c=[colours[int(x) if x >= 0 else -1] for x in lab],
                       linewidths=0, alpha=0.8)
        ax.set_xticks([])
        ax.set_yticks([])
        _register_figure_data(
            fig, lambda: A.assign(panel="A"), x="largest_share", y="combined_dev", hue="method", kind="scatter",
            title="Cluster search: combined development score against the largest cluster")
        if path:
            base = os.path.splitext(path)[0]
            _checked_savefig(fig, base + ".png", dpi=200)
            _checked_savefig(fig, base + ".pdf")
    return fig


def _has(name: str, folder: Any) -> bool:
    """Whether reference file ``name`` is available in ``folder``."""
    from . import ops_reference

    try:
        ops_reference.reference_file(name, folder)
        return True
    except (FileNotFoundError, KeyError):
        return False
