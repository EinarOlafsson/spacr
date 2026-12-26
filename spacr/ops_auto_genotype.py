"""Capped auto-genotyping (item 1109, alpha, off by default).

With ``ops_genotype_auto`` on, a well's stored field caches are voted again
over three settings -- the read quality floor ``Q``, the top-share gate ``T``
and the ring owner's margin ``M`` (on the spacer-prefix path the fewest reads
a minority barcode needs, ``R``) -- by the one revote of the shared decode core
(:func:`spacr.ops_decode.revote_grid`), so no mask and no read is made again.
Each arm is scored on its single-gene yield (the share of the owned nuclei
called as one library guide) and on up to three errors, each switchable with
``ops_err_<name>``:

* ``decoy``: the decoy false-discovery rate per 100 real calls
  (:func:`spacr.ops_decode.fdr`, k 4, seed 1, scale ``ops_fdr_scale``),
  measured along ``Q``;
* ``split``: the split-read disagreement, the share of nuclei read in two
  overlapping tiles whose call differs from the other tile's reads
  (:func:`spacr.ops_decode._split_reference`, the reference of
  :func:`spacr.ops_decode.split_read_concordance`), along ``T``; needs tile
  overlaps, so the prefix path has none;
* ``silver``: the silver k0 error, the share of silver cells
  (:func:`spacr.ops_decode_qc_panels.silver_field`) called as another guide
  once all their own reads are taken away
  (:func:`spacr.ops_decode_qc_panels.depth_field` at ``k`` 0), along ``M``.

Each carries a 95 % interval from ``ops_auto_reps`` bootstraps of the tiles
(:func:`spacr.ops_decode._bootstrap_rows`, seed ``ops_auto_seed``).

The choice is the paper prototype's (``auto_select.py``, ``auto_select_ci.py``):

1. stage 1 sweeps each setting alone at the others' defaults; each error's
   knee is on its own setting's line: the point farthest below the chord of
   the min-max normalised error against yield (:func:`knee`);
2. stage 2 revotes the joint grid of {knee - 1, knee, knee + 1, default} of
   every setting that has an error on it;
3. the cap of an error is the smaller of its error at the knee and at the
   defaults (:func:`caps`), so no error rises above the defaults';
4. the choice is the arm with the largest yield whose every enabled error is
   at or below its cap (point estimates). The silver cap binds only if the
   silver upper bound of the arm chosen with it lies below the silver lower
   bound of the arm the other caps pick; otherwise silver is report-only
   (:func:`choose`);
5. with no such arm the defaults stay, and the report names the cap that
   fails and the nearest arm.

Everything is written to ``results/ops_auto_genotype`` (:func:`write_report`):
the choice and its provenance, the per-arm table and the figure of
:func:`auto_figure`, one panel per error against yield.
"""
from __future__ import annotations

import itertools
import json
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from .project_layout import well_dir as _well_dir

#: Errors in the order of the settings they are measured along (Q, T, M or R).
ERRORS = ("decoy", "split", "silver")

#: Public name of each error's table column.
ERROR_LABELS = {"decoy": "decoy FDR (per 100 calls)", "split": "split-read disagreement (%)",
                "silver": "silver k0 error (%)"}

#: The values each setting is swept over at stage 1, loosest to strictest
#: (the design grid of the paper prototype, ``auto_select.AX``); the default of
#: the run is always added.
AUTO_GRIDS: Dict[str, Tuple[float, ...]] = {
    "Q": (0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.25, 0.4),
    "T": (0.0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0),
    "M": (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0),
    "R": (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
}

#: The quality floors of the spacer-prefix path, the item-942 grid and its neighbours.
PREFIX_Q_GRID: Tuple[float, ...] = (0.0, 0.02, 0.05, 0.075, 0.1, 0.15, 0.25, 0.4)

#: Tolerance of a point estimate against its cap.
_EPS = 1e-12


def _name(axis_name: str, prefix: bool) -> str:
    """The revote axis a setting position is, on the barcode and on the prefix path."""
    return "R" if (axis_name == "M" and prefix) else axis_name


def knee(points: Sequence[Tuple[float, float, float]]) -> Tuple[float, List[float]]:
    """The knee of an error against yield along one setting.

    Both are min-max normalised; the knee is the point at the greatest
    distance below the chord from the lowest-yield to the highest-yield point.

    :param points: ``(setting value, yield, error)`` of each arm on the line.
    :returns: ``(setting value at the knee, distance of each point below the chord)``.
    """
    pts = list(points)
    xs = [p[1] for p in pts]
    ys = [p[2] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    nx = [(x - x0) / max(x1 - x0, 1e-12) for x in xs]
    ny = [(y - y0) / max(y1 - y0, 1e-12) for y in ys]
    i0 = min(range(len(pts)), key=lambda i: (nx[i], ny[i]))
    i1 = max(range(len(pts)), key=lambda i: (nx[i], ny[i]))

    def chord(x: float) -> float:
        """The height of the chord from the first to the last point at ``x``."""
        return ny[i0] + (ny[i1] - ny[i0]) * (x - nx[i0]) / max(nx[i1] - nx[i0], 1e-12)

    distance = [chord(nx[i]) - ny[i] for i in range(len(pts))]
    best = max(range(len(pts)), key=lambda i: distance[i])
    return pts[best][0], distance


def error_knees(arms: Mapping[Tuple[float, ...], Mapping[str, Any]], default: Tuple[float, ...],
                errors: Sequence[str], axis_of: Mapping[str, int]) -> Dict[str, Dict[str, Any]]:
    """Each error's knee along its own setting, the other settings at their defaults.

    :param arms: setting tuple -> arm, with ``yield`` and one entry per error
        (each ``{"v", "lo", "hi"}``).
    :param default: the defaults of the run, ``(Q, T, M)``.
    :param errors: the errors to give a knee.
    :param axis_of: error -> position of its setting in the tuple.
    :returns: error -> ``setting`` (position), ``value`` at the knee, ``error``
        there and the ``curve`` (value, yield, error and distance below the chord).
    """
    out: Dict[str, Dict[str, Any]] = {}
    for error in errors:
        i = axis_of[error]
        points = sorted((s[i], arms[s]["yield"]["v"], arms[s][error]["v"]) for s in arms
                        if all(s[j] == default[j] for j in range(len(default)) if j != i))
        if len(points) < 3:
            continue
        value, distance = knee(points)
        out[error] = {"setting": i, "value": value,
                      "error": [p[2] for p in points if p[0] == value][0],
                      "curve": [{"value": p[0], "yield": p[1], "error": p[2], "distance": d}
                                for p, d in zip(points, distance)]}
    return out


def caps(arms: Mapping[Tuple[float, ...], Mapping[str, Any]], default: Tuple[float, ...],
         knees: Mapping[str, Mapping[str, Any]], errors: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """The cap of each error: the smaller of its error at the knee and at the defaults.

    :param arms: as :func:`error_knees`.
    :param default: the defaults of the run.
    :param knees: from :func:`error_knees`.
    :param errors: the errors with a cap; an error without a knee is report-only.
    :returns: error -> ``cap`` and ``source`` (``'knee'`` or ``'default'``).
    """
    out: Dict[str, Dict[str, Any]] = {}
    for error in errors:
        if error not in knees:
            continue
        at_knee = float(knees[error]["error"])
        at_default = float(arms[default][error]["v"])
        out[error] = {"cap": min(at_knee, at_default),
                      "source": "knee" if at_knee <= at_default else "default"}
    return out


def _pick(arms, capped: Sequence[str], limits: Mapping[str, float]):
    """The arm with the largest yield at or below every cap, and how many qualify."""
    feasible = [s for s in arms
                if all(arms[s][e]["v"] <= limits[e] + _EPS for e in capped)]
    if not feasible:
        return None, 0
    best = max(feasible, key=lambda s: (arms[s]["yield"]["v"],
                                         -arms[s]["decoy"]["v"] if "decoy" in arms[s] else 0.0))
    return best, len(feasible)


def choose(arms: Mapping[Tuple[float, ...], Mapping[str, Any]], default: Tuple[float, ...],
           cap: Mapping[str, Mapping[str, Any]], errors: Sequence[str]) -> Dict[str, Any]:
    """The capped choice with the CI rule for silver.

    :param arms: as :func:`error_knees`.
    :param default: the defaults of the run.
    :param cap: from :func:`caps`.
    :param errors: the enabled and measurable errors; one without a cap is report-only.
    :returns: ``status`` (``'ok'`` or the reason the defaults stay), ``chosen``
        (setting tuple), ``silver_binds``, ``binding`` (errors within 2 % of their
        cap at the choice), ``feasible`` (arms qualifying), ``nearest`` (without
        a qualifying arm: the arm of the smallest worst excess) and ``failing``
        (the caps it exceeds).
    """
    capped = [e for e in errors if e in cap]
    limits = {e: float(cap[e]["cap"]) for e in capped}
    if not capped:
        return {"limits": limits, "silver_binds": False, "feasible": 0, "with_silver": None,
                "without_silver": None, "status": "no error is capped; the defaults are kept",
                "chosen": default, "binding": [], "nearest": None, "failing": []}
    with_all, n_all = _pick(arms, capped, limits)
    others = [e for e in capped if e != "silver"]
    without, _ = _pick(arms, others, limits)
    silver_binds = False
    if with_all is not None and without is not None and "silver" in capped:
        silver_binds = bool(arms[with_all]["silver"]["hi"] < arms[without]["silver"]["lo"])
    if "silver" not in capped:
        picked, feasible = with_all, n_all
    else:
        picked = with_all if (silver_binds or without is None) else without
        feasible = n_all
    out: Dict[str, Any] = {"limits": limits, "silver_binds": silver_binds, "feasible": feasible,
                           "with_silver": with_all, "without_silver": without}
    if picked is None:
        def excess(s):
            """How far setting ``s`` is over each capped error, as a fraction of its cap."""
            return {e: arms[s][e]["v"] / max(limits[e], 1e-12) - 1 for e in capped}

        nearest = min(arms, key=lambda s: (max(excess(s).values()) if capped else 0.0,
                                           -arms[s]["yield"]["v"]))
        failing = [e for e, v in excess(nearest).items() if v > _EPS]
        out.update(status="no arm is within every cap; the defaults are kept (failing: "
                          + ", ".join(failing) + ")", chosen=default, nearest=nearest,
                   failing=failing, binding=[])
        return out
    binding = [e for e in capped
               if arms[picked][e]["v"] / max(limits[e], 1e-12) - 1 > -0.02]
    out.update(status="ok", chosen=picked, binding=binding, nearest=None, failing=[])
    return out


class _Arms:
    """Per-site tallies of every arm, from which counts, rates and intervals follow."""

    COLUMNS = ("real", "decoy", "nuclei", "agree", "reference", "silver_wrong", "silver_n")

    def __init__(self, sites: int):
        """Empty tallies for ``sites`` fields."""
        self.sites = int(sites)
        self.data: Dict[Tuple[float, ...], np.ndarray] = {}
        self.split_calls: Dict[Tuple[float, ...], List[np.ndarray]] = {}
        self.split_rows: Dict[Tuple[float, ...], List[np.ndarray]] = {}
        self.seen: set = set()

    def array(self, setting: Tuple[float, ...]) -> np.ndarray:
        """The per-field tally of one setting, created at zero on first use."""
        if setting not in self.data:
            self.data[setting] = np.zeros((self.sites, len(self.COLUMNS)), np.float64)
        return self.data[setting]


def _setting_of(point: Mapping[str, Any], keys: Mapping[str, Optional[str]]) -> Tuple[float, ...]:
    """The ``(Q, T, M)`` of a rule at a grid point."""
    out = []
    for name in ("Q", "T", "M"):
        key = keys.get(name)
        if key is None:
            out.append(0.0)
        elif key == "ring.margin":
            out.append(float(point["ring"]["margin"]))
        elif key == "vote.minority_min_reads":
            out.append(float(point["vote"]["minority_min_reads"]))
        else:
            out.append(float(point.get(key) or 0.0))
    return tuple(round(v, 9) for v in out)


class _Collector:
    """The ``on_point`` of :func:`spacr.ops_decode.revote_grid`: split-read and silver tallies."""

    def __init__(self, arms: _Arms, paths: Sequence[str], rule: Mapping[str, Any],
                 library: Sequence[str], decoys: Sequence[str], crosstalk: str, keys,
                 *, split: bool, silver: bool, seed: int, offset: int = 0):
        """Hold what each revote needs: the rule, library, decoys, crosstalk and the arms it adds to."""
        from .ops_decode import matcher_for
        from .ops_decode_qc_panels import universe_index

        self.arms, self.rule, self.library, self.decoys = arms, rule, list(library), decoys
        self.crosstalk, self.keys, self.split, self.silver, self.seed = crosstalk, keys, split, silver, seed
        self.offset = int(offset)
        self.sites = [int(os.path.basename(p)[4:8]) for p in paths]
        self.names, self.index, self.is_decoy = universe_index(library, decoys)
        self.matcher, self.decoy_set = matcher_for(self.library, list(decoys))
        self._site = None
        self._silver_cells = None
        self._exact = None

    def _silver_set(self, i: int, evidence: Mapping[str, Any]):
        """The silver cells of site ``i`` under the run's own rule, kept for the arms of the site."""
        if self._site == i:
            return
        from .ops_decode import field_calls
        from .ops_decode_qc_panels import _extent, exact_matches, silver_field

        self._site = i
        exact = exact_matches(evidence, self.index, self.rule, self.library, self.crosstalk)
        base = field_calls(evidence, self.rule, self.library, self.matcher, self.decoy_set,
                           threshold=self.rule["threshold"], footprint=self.rule["footprint"],
                           max_distance=self.rule["max_distance"],
                           min_fraction=self.rule["min_fraction"],
                           single_read_quality=self.rule["single_read_quality"],
                           crosstalk=self.crosstalk)["calls"]
        calls = {int(o): self.index.get(c["guide"], -1) for o, c in base.items()}
        sets = silver_field(evidence, exact, self.is_decoy, calls, _extent(evidence),
                            self.rule["threshold"])
        self._exact = exact
        self._silver_cells = sets[sets.silver] if len(sets) else sets

    def __call__(self, i: int, index, point, found, evidence) -> None:
        """Add the revote of field ``i`` at one setting to that setting's tally, once."""
        setting = _setting_of(point, self.keys)
        mark = (setting, i)
        if mark in self.arms.seen:
            return
        self.arms.seen.add(mark)
        row = self.arms.array(setting)
        if self.split:
            guides = [(int(o), self.index.get(h["guide"], -1)) for o, h in found["calls"].items()
                      if not h["decoy"]]
            self.arms.split_calls.setdefault(setting, []).append(
                np.array([(o, i + self.offset, g) for o, g in guides], np.int64).reshape(-1, 3))
            rows = [(int(owner), int(n), int(ng), self.index.get(g, -1), self.sites[i])
                    for owner, (n, ng, g) in (found.get("split") or {}).items()]
            self.arms.split_rows.setdefault(setting, []).append(
                np.array(rows, np.int64).reshape(-1, 5))
        if self.silver:
            from .ops_decode_qc_panels import depth_field

            self._silver_set(i, evidence)
            cells = self._silver_cells
            if len(cells):
                frame = depth_field(evidence, self._exact, cells, self.names, point, self.library,
                                    self.matcher, self.decoy_set, self.crosstalk, self.sites[i],
                                    self.seed, (0,), 1)
                call = frame["call"].to_numpy()
                row[i, 5] = float(((call >= 0) & (call != frame["silver_guide"].to_numpy())).sum())
                row[i, 6] = float(len(frame))


def _finish_split(arms: _Arms) -> None:
    """Turn the stored split rows and calls into per-site agreement counts."""
    import pandas as pd

    from .ops_decode import _split_reference

    for setting, calls in arms.split_calls.items():
        calls = np.concatenate(calls) if calls else np.zeros((0, 3), np.int64)
        split = arms.split_rows.get(setting) or []
        split = np.concatenate(split) if split else np.zeros((0, 5), np.int64)
        reference = _split_reference(pd.DataFrame(
            split, columns=["object_id", "n", "nguides", "guide", "other_site"]))
        frame = pd.DataFrame(calls, columns=["object_id", "site", "guide"])
        scored = reference.merge(frame, on="object_id", suffixes=("", "_call"))
        row = arms.array(setting)
        site = scored["site"].to_numpy(int)
        row[:, 3] = np.bincount(site, (scored["guide"] == scored["guide_call"]).to_numpy(float),
                                minlength=arms.sites)[:arms.sites]
        row[:, 4] = np.bincount(site, minlength=arms.sites)[:arms.sites]


def _intervals(arms: _Arms, settings_list: Sequence[Tuple[float, ...]], *, k: int, scale: float,
               reps: int, seed: int, measured: Mapping[str, bool]) -> Dict[Tuple[float, ...], Dict[str, Any]]:
    """Yield and every measured error of each arm with a tile-bootstrap 95 % interval.

    The one set of draws serves every arm and error, so arms stay paired.
    """
    from .ops_decode import _bootstrap_rows, fdr

    draws = _bootstrap_rows(arms.sites, int(reps), int(seed))
    weights = np.stack([np.bincount(row, minlength=arms.sites) for row in draws]).astype(np.float64)
    c = 100.0 * max(float(scale), 1.0) / float(k) if k else float("nan")
    out: Dict[Tuple[float, ...], Dict[str, Any]] = {}

    def block(total: np.ndarray, boot: np.ndarray, value: float) -> Dict[str, float]:
        """A value with its bootstrap 95 % interval."""
        return {"v": float(value), "lo": float(np.nanpercentile(boot, 2.5)),
                "hi": float(np.nanpercentile(boot, 97.5))}

    for s in settings_list:
        m = arms.array(s)
        total = m.sum(0)
        boot = weights @ m
        with np.errstate(divide="ignore", invalid="ignore"):
            entry = {"yield": block(total, 100 * boot[:, 0] / np.maximum(boot[:, 2], 1),
                                    100 * total[0] / max(total[2], 1)),
                     "real": int(total[0]), "decoy_calls": int(total[1]), "nuclei": int(total[2])}
            if measured.get("decoy"):
                entry["decoy"] = block(total, c * boot[:, 1] / np.maximum(boot[:, 0], 1),
                                       fdr(int(total[0]), int(total[1]), k, scale))
            if measured.get("split"):
                entry["split"] = block(total, 100 * (1 - boot[:, 3] / np.maximum(boot[:, 4], 1)),
                                       100 * (1 - total[3] / max(total[4], 1)))
            if measured.get("silver"):
                entry["silver"] = block(total, 100 * boot[:, 5] / np.maximum(boot[:, 6], 1),
                                        100 * total[5] / max(total[6], 1))
        out[s] = entry
    return out


def _flag(settings: Mapping[str, Any], key: str) -> bool:
    """Whether the OPS setting ``key`` is switched on."""
    from .ops_settings import ops_setting

    return str(ops_setting(settings, key)).strip().lower() in ("true", "1", "yes", "on")


#: What a forked shard worker reads (:func:`_shard`); set by :func:`run_auto_genotype`.
_STATE: Dict[str, Any] = {}


def _state_bytes(state: Mapping[str, Any]) -> int:
    """On-disk bytes of the stored caches a sweep reads, the RAM guard's unit."""
    import os

    total = 0
    for path in state.get("paths") or ():
        try:
            total += os.path.getsize(path)
        except (OSError, TypeError):
            continue
    return total


def _shard(job):
    """Revote one shard of the fields over some axes; the tallies of its fields.

    :param job: ``(shard index, axes)`` of :func:`run_auto_genotype`.
    :returns: the axes moved, the counts and nuclei of :func:`spacr.ops_decode.revote_grid`,
        the per-site tallies of every arm, and the split calls and rows it stored.
    """
    from .ops_decode import revote_grid

    state = _STATE
    index, axes = job
    lo, hi = state["bounds"][index]
    paths = state["paths"][lo:hi]
    arms = _Arms(len(paths))
    collector = None
    if state["split"] or state["silver"]:
        collector = _Collector(arms, paths, state["rule"], state["library"], state["decoys"],
                               state["crosstalk"], state["keys"], split=state["split"],
                               silver=state["silver"], seed=state["seed"], offset=lo)
    result = revote_grid(paths, state["rule"], state["library"], state["decoys"], axes,
                         crosstalk=state["crosstalk"], cells=state["cells"], metric=state["metric"],
                         on_point=collector)
    return (result["axes"], result["counts"], result["nuclei"], arms.data, arms.split_calls,
            arms.split_rows)


def run_auto_genotype(paths: Sequence[str], rule: Mapping[str, Any], library: Any,
                      decoys: Sequence[str], settings: Mapping[str, Any], *, crosstalk: str = "none",
                      cells: Optional[Tuple[str, str]] = None, metric: str = "hamming",
                      grids: Optional[Mapping[str, Sequence[float]]] = None,
                      workers: int = 1, log=print) -> Dict[str, Any]:
    """Choose the operating point of one well from its stored field caches.

    :param paths: the ``site<NNNN>`` field caches.
    :param rule: the rule of the run (:func:`spacr.ops_decode._cached_rule`, or
        :func:`spacr.ops_prefix.prefix_rule` on the prefix path); its ``Q``, ``T``
        and ``M`` (``R``) are the defaults the caps are drawn from.
    :param library: the guide barcodes, or the prefix whitelist with its decoys.
    :param decoys: the decoy barcodes (barcode path).
    :param settings: the settings (``ops_err_<name>``, ``ops_auto_reps``,
        ``ops_auto_seed``, ``ops_fdr_scale``, ``ops_auto_min_silver``).
    :param crosstalk: the unmixing method (barcode path).
    :param cells: ``(store, well)`` of the stored SBS cells, for the ring owner.
    :param metric: the match metric (prefix path).
    :param grids: setting values to sweep, name -> values; None takes
        :data:`AUTO_GRIDS`.
    :param workers: processes revoting fields at once (fields are sharded; the
        split-read join and the bootstrap run on the whole well).
    :param log: a callable taking one line.
    :returns: ``choice`` (:func:`choose` with the caps, knees and CIs), ``arms``
        (setting tuple -> yield and errors with intervals), ``default``,
        ``errors`` (enabled / measured / why not), ``axes`` and ``provenance``.
    """
    from .settings import decoy_seed

    from .ops_decode import revote_axis_key, revote_grid, ring_cells_or_aside
    from .ops_settings import ops_setting

    prefix = rule.get("prefix_calls") is not None
    if not prefix:
        rule = ring_cells_or_aside(rule, list(paths), cells is not None)
    names = ("Q", "T", "M")
    keys: Dict[str, Optional[str]] = {}
    why: Dict[str, str] = {}
    for position in names:
        key, reason = revote_axis_key(rule, _name(position, prefix))
        keys[position] = key
        if key is None:
            why[position] = reason

    def value_of(position: str) -> float:
        """The rule's current value at axis ``position``."""
        key = keys[position]
        if key == "ring.margin":
            return float(rule["ring"]["margin"])
        if key == "vote.minority_min_reads":
            return float(rule["vote"]["minority_min_reads"])
        return float(rule.get(key) or 0.0)

    default = tuple(round(value_of(p), 9) if keys[p] else 0.0 for p in names)
    sweep = {p: (list(grids[_name(p, prefix)]) if grids and _name(p, prefix) in grids
                 else list(PREFIX_Q_GRID if (prefix and p == "Q") else AUTO_GRIDS[_name(p, prefix)]))
             for p in names}
    for p in names:
        if keys[p]:
            sweep[p] = sorted(set(round(v, 9) for v in sweep[p]) | {default[names.index(p)]})
    enabled = {e: _flag(settings, f"ops_err_{e}") for e in ERRORS}
    reps = int(ops_setting(settings, "ops_auto_reps"))
    seed = int(ops_setting(settings, "ops_auto_seed"))
    k = int(rule.get("decoy_k") or 0)
    counted_k = (library.summary.get("decoy_multiplicity", k) if prefix
                 else rule.get("decoy_multiplicity", k))
    from .ops_decode import fdr_scale_resolution

    derivation = fdr_scale_resolution(settings, "prefix" if prefix else "barcode", k)
    scale = derivation["scale"]
    sites = [int(os.path.basename(p)[4:8]) for p in paths]
    arms = _Arms(len(paths))
    notes: Dict[str, str] = {}
    want_split = enabled["split"] and not prefix
    want_silver = enabled["silver"] and not prefix
    if prefix:
        for e in ("split", "silver"):
            if enabled[e]:
                notes[e] = ("no tile overlaps on the prefix path" if e == "split"
                            else "no silver cells on phenotype cell masks")
    if enabled["decoy"] and not k:
        notes["decoy"] = "ops_decoy_library_k is 0: no decoys, no decoy FDR"
    state = {"paths": list(paths), "rule": rule, "library": library, "decoys": list(decoys),
             "crosstalk": crosstalk, "cells": cells, "metric": metric, "keys": keys,
             "split": want_split, "silver": want_silver, "seed": seed}
    count = max(1, int(workers))
    bounds = [(int(a), int(b)) for a, b in zip(
        np.linspace(0, len(paths), min(len(paths), count * 3 if count > 1 else 1) + 1)[:-1],
        np.linspace(0, len(paths), min(len(paths), count * 3 if count > 1 else 1) + 1)[1:])]
    state["bounds"] = bounds

    def sweep_axes(axes: Mapping[str, Sequence[float]], label: str) -> None:
        """Revote every field at each value of ``axes`` and add the results to the tallies."""
        moved = {_name(p, prefix): [v for v in axes[p]] for p in axes if keys[p]}
        log(f"auto genotyping: {label}: {', '.join(f'{a} x{len(v)}' for a, v in moved.items())}")
        global _STATE
        _STATE = state
        jobs = [(i, moved) for i in range(len(bounds))]
        workers_now = count
        if count > 1:
            from .resource_log import _guard_workers

            workers_now = max(1, int(_guard_workers(
                "ops_auto_genotype", count, _state_bytes(state) // max(1, len(bounds)))))
        if workers_now > 1:
            from multiprocessing import get_context

            with get_context("fork").Pool(workers_now) as pool:
                parts = pool.map(_shard, jobs, chunksize=1)
        else:
            parts = [_shard(job) for job in jobs]
        for (lo, hi), (axes_of, counts, nuclei, data, split_calls, split_rows) in zip(bounds, parts):
            order = [n for n in names if _name(n, prefix) in axes_of]
            for index in np.ndindex(*(len(axes_of[_name(n, prefix)]) for n in order)):
                setting = list(default)
                for n, j in zip(order, index):
                    setting[names.index(n)] = round(axes_of[_name(n, prefix)][j], 9)
                setting = tuple(setting)
                row = arms.array(setting)
                row[lo:hi, 0:2] = counts[(slice(None),) + index]
                row[lo:hi, 2] = nuclei
                if setting in data:
                    row[lo:hi, 5:7] = data[setting][:, 5:7]
            for setting, chunks in split_calls.items():
                arms.split_calls.setdefault(setting, []).extend(chunks)
            for setting, chunks in split_rows.items():
                arms.split_rows.setdefault(setting, []).extend(chunks)

    sweep_axes({p: [default[names.index(p)]] for p in names if keys[p]}, "defaults")
    for p in names:
        if keys[p]:
            line = [v for v in sweep[p] if v != default[names.index(p)]]
            if line:
                sweep_axes({p: line}, f"stage 1, {_name(p, prefix)} alone")
    _finish_split(arms)
    base = arms.data[default]
    measured = {"decoy": bool(enabled["decoy"] and k and base[:, 0].sum() > 0)}
    measured["split"] = bool(want_split and base[:, 4].sum() > 0)
    measured["silver"] = bool(want_silver and base[:, 6].sum() >= int(ops_setting(settings, "ops_auto_min_silver")))
    if want_split and not measured["split"]:
        notes["split"] = "no nucleus is read in two tiles"
    if want_silver and not measured["silver"]:
        notes["silver"] = f"fewer than {int(ops_setting(settings, 'ops_auto_min_silver'))} silver cells"
    on = [e for e in ERRORS if measured[e]]
    axis_of = {"decoy": 0, "split": 1, "silver": 2}
    own = [e for e in on if keys[names[axis_of[e]]]]
    for e in on:
        if e not in own:
            notes[e] = f"report only: its setting {names[axis_of[e]]} is unavailable ({why.get(names[axis_of[e]], '')})"
    stats = _intervals(arms, list(arms.data), k=counted_k, scale=scale, reps=reps, seed=seed, measured=measured)
    knees = error_knees(stats, default, own, axis_of)
    stage2: Dict[str, List[float]] = {}
    for p in names:
        if not keys[p]:
            continue
        i = names.index(p)
        owner = [e for e in own if axis_of[e] == i and e in knees]
        if owner:
            values = sweep[p]
            j = min(range(len(values)), key=lambda x: abs(values[x] - knees[owner[0]]["value"]))
            stage2[p] = sorted(set(values[max(0, j - 1):j + 2]) | {default[i]})
        else:
            stage2[p] = [default[i]]
    sweep_axes(stage2, "stage 2, joint grid")
    _finish_split(arms)
    stats = _intervals(arms, list(arms.data), k=counted_k, scale=scale, reps=reps, seed=seed, measured=measured)
    knees = error_knees(stats, default, own, axis_of)
    cap = caps(stats, default, knees, own)
    choice = choose(stats, default, cap, on)
    from ._version import __version__

    table = _table(stats, default, choice, on)
    return {
        "choice": choice, "arms": stats, "default": default, "knees": knees, "caps": cap,
        "table": table, "axes": {n: keys[n] for n in names}, "names": [_name(n, prefix) for n in names],
        "errors": {"enabled": [e for e in ERRORS if enabled[e]], "measured": on,
                   "capped": [e for e in on if e in cap], "notes": notes},
        "provenance": {
            "spacr_version": __version__, "path": "prefix" if prefix else "barcode",
            "fields": len(paths), "sites": sites, "nuclei": int(arms.data[default][:, 2].sum()),
            "bootstrap": {"reps": reps, "seed": seed, "unit": "field"},
            "fdr": {"k": k, "scale": scale, "decoy_seed": decoy_seed(settings, prefix=prefix), "derivation": derivation},
            "grids": {_name(n, prefix): sweep[n] for n in names if keys[n]},
            "stage2": {_name(n, prefix): v for n, v in stage2.items()},
            "dropped": {_name(n, prefix): why[n] for n in why},
            "defaults": {_name(n, prefix): default[i] for i, n in enumerate(names) if keys[n]},
            "settings": {key: ops_setting(settings, key) for key in (
                "ops_genotype_auto", "ops_err_decoy", "ops_err_split", "ops_err_silver",
                "ops_auto_reps", "ops_auto_seed", "ops_fdr_scale", "ops_auto_min_silver")},
        },
    }


def _table(stats: Mapping[Tuple[float, ...], Mapping[str, Any]], default: Tuple[float, ...],
           choice: Mapping[str, Any], on: Sequence[str]) -> List[Dict[str, Any]]:
    """One row per arm: its settings, yield and each measured error with its interval.

    :param stats: arm -> yield and errors (:func:`_intervals`).
    :param default: the defaults of the run.
    :param choice: from :func:`choose`.
    :param on: the measured errors.
    :returns: the rows, largest yield first, with ``default``, ``chosen`` and
        ``within_caps`` flags.
    """
    rows = []
    limits = choice.get("limits", {})
    for s, entry in stats.items():
        row: Dict[str, Any] = {"Q": s[0], "T": s[1], "M": s[2], "default": s == default,
                               "chosen": s == choice["chosen"],
                               "within_caps": all(entry[e]["v"] <= limits[e] + _EPS
                                                  for e in limits),
                               "nuclei": entry["nuclei"], "real_calls": entry["real"],
                               "decoy_calls": entry["decoy_calls"]}
        for name in ("yield", *on):
            for part in ("v", "lo", "hi"):
                row[f"{name}_{part}"] = entry[name][part]
        rows.append(row)
    return sorted(rows, key=lambda r: -r["yield_v"])


def auto_figure(result: Mapping[str, Any], path: str, title: str = "") -> str:
    """The Option-2 figure: one panel per error against yield, the knee marked.

    Each panel plots the error of every arm against the single-gene yield (grey,
    with its interval), the line of its own setting in blue, the error of the
    defaults as a dashed horizontal line, the knee of the line and the chosen arm.

    :param result: from :func:`run_auto_genotype`.
    :param path: the PNG to write.
    :param title: a heading.
    :returns: the path.
    """
    import matplotlib

    matplotlib.use("Agg")
    import pandas as pd
    from matplotlib.figure import Figure

    from .figures.bundle import _register_figure_data
    from .figures.style import figure_style, reference_line
    from .plot import _checked_savefig

    errors = result["errors"]["measured"]
    arms, default = result["arms"], result["default"]
    chosen = result["choice"]["chosen"]
    with figure_style("print"):
        fig = Figure(figsize=(2.6 * max(len(errors), 1) + 0.6, 2.6))
        axes = fig.subplots(1, max(len(errors), 1), squeeze=False)
        for ax, error in zip(axes[0], errors):
            i = {"decoy": 0, "split": 1, "silver": 2}[error]
            xs = np.array([a["yield"]["v"] for a in arms.values()])
            ys = np.array([a[error]["v"] for a in arms.values()])
            lo = np.array([a[error]["lo"] for a in arms.values()])
            hi = np.array([a[error]["hi"] for a in arms.values()])
            ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="o", ms=2.5, color="#8d99ae",
                        ecolor="#8d99ae", elinewidth=0.5, alpha=0.6, lw=0)
            line = sorted((s for s in arms if all(s[j] == default[j] for j in range(3) if j != i)),
                          key=lambda s: s[i])
            ax.plot([arms[s]["yield"]["v"] for s in line], [arms[s][error]["v"] for s in line],
                    "-", color="#2a6f97", lw=1, alpha=0.6)
            reference_line(ax, y=arms[default][error]["v"])
            knee_row = result["knees"].get(error)
            if knee_row is not None:
                point = tuple(knee_row["value"] if j == i else default[j] for j in range(3))
                ax.plot(arms[point]["yield"]["v"], arms[point][error]["v"], "D", ms=5,
                        mfc="none", mec="#c1121f", mew=1)
            ax.plot(arms[chosen]["yield"]["v"], arms[chosen][error]["v"], "o", ms=5, color="#c1121f",
                    alpha=0.8)
            ax.set_xlabel("single-gene yield (% of nuclei)", fontsize=7)
            ax.set_ylabel(ERROR_LABELS[error], fontsize=7)
            ax.tick_params(labelsize=7)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        if title:
            fig.suptitle(title, fontsize=8)
        _register_figure_data(
            fig, lambda: pd.DataFrame([
                {"error": error, "arm": str(arm), "yield": arms[arm]["yield"]["v"],
                 "value": arms[arm][error]["v"]}
                for error in errors for arm in arms]),
            x="yield", y="value", hue="error", kind="scatter",
            title="Error against single-gene yield per arm")
        fig.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        _checked_savefig(fig, path, dpi=200)
    return path


def write_report(result: Mapping[str, Any], folder: str, name: str) -> Dict[str, str]:
    """Write the choice, the per-arm table and the figure of one well.

    :param result: from :func:`run_auto_genotype`.
    :param folder: ``results/ops_auto_genotype``.
    :param name: the well (or any label) in the file names.
    :returns: ``choice``, ``arms`` and ``figure`` paths.
    """
    import pandas as pd

    from .tabular import write_table

    os.makedirs(folder, exist_ok=True)
    choice = result["choice"]
    labels = result["names"]

    def setting_dict(s):
        """A setting as ``{name: value}`` over the axes that were searched."""
        return {labels[i]: s[i] for i in range(3) if result["axes"][("Q", "T", "M")[i]]}

    record = {
        "well": name, "status": choice["status"], "chosen": setting_dict(choice["chosen"]),
        "default": setting_dict(result["default"]),
        "caps": {e: v for e, v in result["caps"].items()},
        "knees": {e: {"setting": labels[k["setting"]], "value": k["value"], "error": k["error"]}
                  for e, k in result["knees"].items()},
        "silver_binds": choice["silver_binds"], "binding": choice["binding"],
        "feasible": choice["feasible"], "failing": choice["failing"],
        "nearest": setting_dict(choice["nearest"]) if choice["nearest"] else None,
        "errors": result["errors"], "provenance": result["provenance"],
        "chosen_row": next(r for r in result["table"] if r["chosen"]),
        "default_row": next(r for r in result["table"] if r["default"]),
    }
    paths = {"choice": os.path.join(folder, f"auto_genotype_{name}.json"),
             "arms": os.path.join(folder, f"auto_genotype_arms_{name}.parquet"),
             "figure": os.path.join(folder, f"auto_genotype_{name}.png")}
    with open(paths["choice"], "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=1, default=float)
    write_table(pd.DataFrame(result["table"]), paths["arms"], canonicalise=False)
    auto_figure(result, paths["figure"], name)
    return paths


def auto_genotype_well(cache_folder: str, settings: Mapping[str, Any], library: Optional[Sequence[str]] = None,
                       *, folder: Optional[str] = None, name: Optional[str] = None,
                       sites: Optional[Sequence[int]] = None, cell_store: Optional[str] = None,
                       read_threshold: Optional[float] = None, pixel_quality: Optional[float] = None,
                       single_read_quality: Optional[float] = None,
                       grids: Optional[Mapping[str, Sequence[float]]] = None, workers: int = 1,
                       log=print) -> Dict[str, Any]:
    """Capped auto-genotyping of one well from its field caches, on either decode path.

    :param cache_folder: the well's ``decode_cache`` folder.
    :param settings: the run's settings (``ops_library_mode`` ``'spacer_prefix'``
        takes the prefix path and its library from the settings).
    :param library: the guide barcodes (barcode path).
    :param folder: write the report here (:func:`write_report`); None writes nothing.
    :param name: the well label of the files; the cache folder's parent by default.
    :param sites: only these fields.
    :param cell_store: the run's ``sbs/fov.ome.zarr``, for the ring owner's cell labels.
    :param read_threshold: the read threshold; the settings' when None.
    :param pixel_quality: the pixel quality; the settings' when None.
    :param single_read_quality: the quality a one-read guide needs; the settings' when None.
    :param grids: setting values to sweep.
    :param workers: processes revoting fields at once.
    :param log: a callable taking one line.
    :returns: :func:`run_auto_genotype`'s result, with ``files`` when written.
    """
    from .ops_decode import _cache_paths, _cached_rule, _replay_settings
    from .ops_settings import ops_setting

    paths = _cache_paths(cache_folder, sites)
    if not paths:
        raise FileNotFoundError(f"no field cache in {cache_folder}")
    label = name or os.path.basename(os.path.dirname(os.path.abspath(cache_folder)))
    if str(settings.get("ops_library_mode") or "") == "spacer_prefix":
        from .ops_field_cache import load_field_cache
        from .ops_prefix import _prefix_library_of, _prefix_read_mode, prefix_rule, prefix_settings

        chosen = prefix_settings(settings)
        _, matching, _ = _prefix_library_of(chosen)
        with load_field_cache(paths[0]) as stored:
            bases = tuple(str(b) for b in stored["bases"]) if "bases" in stored.files else (
                "G", "T", "A", "C")
        rule = prefix_rule(settings, bases=bases, read_mode=_prefix_read_mode(settings, chosen))
        result = run_auto_genotype(paths, rule, matching, [], settings, metric=chosen["ops_prefix_metric"],
                                   grids=grids, workers=workers, log=log)
    else:
        resolved = _replay_settings(settings)
        if int(resolved.get("ops_decoy_library_k") or 0) <= 0:
            from .ops_settings import OPS_DEFAULTS

            resolved["ops_decoy_library_k"] = int(OPS_DEFAULTS["ops_decoy_library_k"])
        rule, lib, decoys, crosstalk = _cached_rule(
            resolved, library, read_threshold=float(resolved["ops_read_threshold"]
                                                    if read_threshold is None else read_threshold),
            single_read_quality=float(resolved["ops_single_read_quality"]
                                      if single_read_quality is None else single_read_quality),
            pixel_quality=float(resolved["ops_pixel_quality"] if pixel_quality is None else pixel_quality))
        cells = (str(cell_store), label) if cell_store else None
        result = run_auto_genotype(paths, rule, lib, decoys, settings, crosstalk=crosstalk,
                                   cells=cells, grids=grids, workers=workers, log=log)
    if folder:
        result["files"] = write_report(result, folder, label)
    return result


def run_auto_genotype_plate(db: str, plate: str, wells: Sequence[str], settings: Mapping[str, Any],
                            library: Sequence[str], log=print) -> Dict[str, Any]:
    """Capped auto-genotyping of the decoded wells of a plate, written to ``results/ops_auto_genotype``.

    The decode QC phase calls it under ``ops_genotype_auto``. Each well is read at
    the thresholds it was decoded at (:func:`spacr.ops_decode_qc_panels._well_thresholds`),
    with the SBS cells of the run for the ring owner when it stored them. The
    chosen settings are reported, never applied: the decode of the plate stays as run.

    :param db: the measurements database.
    :param plate: the plate.
    :param wells: the wells decoded.
    :param settings: the run's settings.
    :param library: the guide barcodes.
    :param log: a callable taking one line.
    :returns: well -> ``status``, ``chosen`` and ``default`` settings, ``files``.
    """
    from .ops_decode import _replay_settings, results_folder
    from .ops_decode_qc_panels import _well_thresholds
    from .ops_settings import ops_setting
    from .ops_field_cache import cache_folder_exists

    resolved = _replay_settings(settings)
    destination = os.path.dirname(os.path.abspath(db))
    from .image_store import _merged_store_path
    from .ops_engine import _sbs_cells_folder

    store = str(_merged_store_path(_sbs_cells_folder(db)))
    folder = results_folder(db, "ops_auto_genotype")
    report: Dict[str, Any] = {}
    for well in sorted(wells):
        cache = os.path.join(_well_dir(destination, well), "decode_cache")
        if not cache_folder_exists(cache):
            raise ValueError(f"ops_genotype_auto needs the field caches of well {well}; decode "
                             "again with ops_store_field_cache on")
        threshold, single, pixel, _ = _well_thresholds(db, well, resolved)
        result = auto_genotype_well(
            cache, settings, library, folder=folder, name=well, read_threshold=threshold,
            single_read_quality=single, pixel_quality=pixel,
            cell_store=store if os.path.isdir(store) else None,
            workers=max(1, min(4, int(ops_setting(settings, "n_workers")))), log=log)
        record = result["choice"]
        report[well] = {"status": record["status"], "chosen": list(record["chosen"]),
                        "default": list(result["default"]), "settings": result["names"],
                        "files": result["files"]}
    return report
