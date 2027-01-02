"""Typical variation normalisation (TVN) of optical pooled screen profiles.

TVN turns per-cell features into components in which the non-targeting
(control) cells of every batch have the same spread in every direction. It is
the profile normalisation of Brieflow (``workflow/lib/aggregate/align.py``,
Cheeseman lab, copyright 2025 Massachusetts Institute of Technology, MIT
licence). The functions here are a clean reimplementation of its
``centerscale_by_batch``, ``embed_by_pca`` and ``tvn_on_controls`` steps,
written so that the result can be checked value for value against it.

The steps, with the batch being the well:

1. columns with more than ``max_nonfinite`` non-finite values are dropped and
   the remaining gaps are filled with the column median;
2. every batch is centred and scaled on all of its cells;
3. a PCA keeping ``pca_variance`` of the variance is fitted on a random
   sample of ``pca_sample`` cells (seed ``seed``) and every cell is projected;
4. the projection is centred and scaled on the control cells, rotated onto
   the principal axes of the control cells, and every axis is scaled to unit
   variance on the control cells of each batch (the whitening);
5. CORAL aligns the control covariance of every batch to the pooled one
   (both regularised by ``coral_ridge`` times the identity).

ONE TVN ENGINE (item 1166b). Every gene profile spaCR builds from cells goes
through :func:`cells_to_profiles`: the cell PCA (:func:`_profile_embedding`)
and :func:`tvn_on_controls` (the ``'brieflow'`` and ``'spacr'`` axes,
row-blocked application, out of core with a scratch folder). The profile
phase (:func:`profile_cell_tables`) and the OPS aggregate phase's TVN tables
(:func:`_aggregate_tvn`, ``ops_tvn_engine`` ``'profiles'``, the default) both
call it.

LEGACY, kept only to replay files stamped before settings schema 1157
(``ops_tvn_engine`` ``'legacy'``): the aggregate phase's own engine,
:func:`tvn_in_memory` (every cell at once, as Brieflow does) and
:func:`fit_tvn_streamed` (one batch at a time, its own control stage;
:meth:`TVNModel.transform` applies it batch by batch). Its numbers cannot be
reproduced through :func:`cells_to_profiles` (a different column screen and
fill, PCA sample, per-well statistics and precision of the control stage), so
it is kept by name rather than silently changing old results; nothing new
should call it.

THE WHITENING MAKES THE LOW-VARIANCE TAIL SENSITIVE TO THE PCA FIT SAMPLE.
Step 4 divides every axis by its control spread, so an axis that holds almost
no control variance is blown up to the same weight as the first one. Which
weak directions survive step 3 depends on the cells in the PCA sample, so two
fits that differ only in that sample (or in the order the batches are read)
agree on the strong axes but not on the tail. On plate A of Funk et al. 2022
the in-memory and the streamed fits give gene-pair cosines that correlate at
only r = 0.82, while their STRING AUPRC is the same. ``whiten_epsilon`` is
added to every axis's control variance at both scaling steps
(``x / sqrt(var + epsilon)`` instead of ``x / sqrt(var)``), which shrinks the
weak axes: at 3, the default, the two fits correlate at r = 0.93 and the
STRING AUPRC is at or above Brieflow's. ``whiten_epsilon=0`` is Brieflow's TVN
exactly, the setting that reproduces the plate A pilot. ``components`` keeps
only the leading control axes; it did not help on plate A and is off by
default.

This is the cell-level TVN of an optical pooled screen.
:func:`spacr.batch_correction.spherize_features` is the sphering of
well-level profiles that pycytominer calls TVN; it is a different step.
"""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial, wraps
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

#: TVN settings and their defaults. Brieflow's values, except
#: ``whiten_epsilon``: 3 rather than Brieflow's 0 (see the module notes).
TVN_DEFAULTS: Dict[str, Any] = {
    "pca_variance": 0.99,
    "pca_sample": 100000,
    "seed": 0,
    "components": None,
    "whiten_epsilon": 3.0,
    "coral_ridge": 0.5,
    "max_nonfinite": 0.05,
}

Components = Optional[Union[int, float]]

#: Called with the name of each phase of :func:`cells_to_profiles` as it starts (``'clean'``,
#: ``'pca_fit'``, ``'projection'``, ``'tvn_fit'``, ``'tvn_apply'``, ``'aggregate'``, ...), or
#: None (the default). A memory probe sets it to attribute each reading to a phase (item 1159c);
#: it never changes a result.
PHASE_HOOK: Optional[Callable[[str], None]] = None


def _phase(name: str) -> None:
    """Tell :data:`PHASE_HOOK`, when set, that phase ``name`` starts."""
    hook = PHASE_HOOK
    if hook is not None:
        hook(name)


def _check_options(pca_variance, pca_sample, components, whiten_epsilon,
                   coral_ridge, max_nonfinite) -> None:
    """Reject option values that cannot work, with the reason."""
    if not 0 < float(pca_variance) <= 1:
        raise ValueError(f"pca_variance must be in (0, 1]; got {pca_variance}")
    if int(pca_sample) < 2:
        raise ValueError(f"pca_sample must be at least 2; got {pca_sample}")
    if components is not None:
        if isinstance(components, bool) or float(components) <= 0:
            raise ValueError(
                f"components must be a positive int, a fraction in (0, 1) or "
                f"None; got {components}")
        if float(components) >= 1 and float(components) != int(components):
            raise ValueError(
                f"components above 1 must be a whole number; got {components}")
    if float(whiten_epsilon) < 0:
        raise ValueError(f"whiten_epsilon must be 0 or more; got {whiten_epsilon}")
    if float(coral_ridge) < 0:
        raise ValueError(f"coral_ridge must be 0 or more; got {coral_ridge}")
    if not 0 <= float(max_nonfinite) <= 1:
        raise ValueError(f"max_nonfinite must be in [0, 1]; got {max_nonfinite}")


def _component_arg(components: Components):
    """The ``n_components`` argument of the control PCA."""
    if components is None:
        return None
    value = float(components)
    return value if value < 1 else int(value)


def _matrix_power(matrix: np.ndarray, power: float) -> np.ndarray:
    """A real fractional power of a symmetric positive definite matrix."""
    from scipy import linalg

    return np.real(linalg.fractional_matrix_power(matrix, power))


#: How per-batch centre-scale statistics are computed. ``two_pass`` is the
#: one routine (:func:`batch_mean_sd`); ``legacy`` reproduces settings saved
#: before schema 962 (single-precision sums, variance as E[x^2] - mean^2).
WELL_STATISTICS = ("two_pass", "legacy")

#: A standard deviation at or below this share of the batch mean's size is
#: rounding noise, not spread, and is replaced by 1 (the zero-SD policy).
ZERO_SD_RELATIVE = 1e-12

#: The zero-SD policies of :func:`batch_mean_sd`.
_ZERO_SD_POLICIES = ("relative", "exact", "keep")


def _check_well_statistics(method: Any) -> str:
    """The well-statistics method, validated."""
    method = str(method or "two_pass").strip().lower()
    if method not in WELL_STATISTICS:
        raise ValueError(f"well statistics must be one of {list(WELL_STATISTICS)}; got {method!r}")
    return method


def _read_rows(embedding, rows: np.ndarray):
    """``embedding[rows]``, as a slice when ``rows`` is one ascending run.

    A slice keeps the memory layout of an in-memory array (a column-major
    table stays column-major, so its column sums are the ones ``x.mean(0)``
    takes) and does not copy a memory map.
    """
    rows = np.asarray(rows)
    if rows.size and int(rows[-1]) - int(rows[0]) == rows.size - 1 and (
            rows.size == 1 or bool((np.diff(rows) == 1).all())):
        return embedding[int(rows[0]):int(rows[-1]) + 1]
    return embedding[rows]


def batch_mean_sd(embedding, rows: np.ndarray, batches: np.ndarray, chunk: int = 262144, *,
                  visit: Optional[Callable[[int, np.ndarray], None]] = None,
                  zero_sd: str = "relative"
                  ) -> Tuple[Dict[Any, np.ndarray], Dict[Any, np.ndarray]]:
    """Per-batch mean and population standard deviation, in two float64 passes.

    The one routine behind every per-well centre-scale: the OPS TVN
    (:func:`_centerscale_by_batch`) and the embedding robust-z/TVN
    profiles (:func:`spacr.gene_measurement_compare._well_statistics`).
    The first pass sums each batch's values, the second sums the squared
    deviations from the batch mean, both in float64, so the variance does
    not lose precision to ``E[x^2] - mean^2`` cancellation. Rows are read
    ``chunk`` at a time, so an embedding on disk never sits in memory whole;
    the result differs from an in-memory call only by float64 summation
    order. Non-finite values are ignored, as ``StandardScaler`` ignores NaN.

    Zero-SD policy (``zero_sd``): ``'relative'`` gives SD 1 to a column
    with no spread (SD zero, or at most :data:`ZERO_SD_RELATIVE` of the
    size of its mean, which is rounding noise) or with no finite value, so
    it is centred to 0 and never divided by a vanishing number;
    ``'exact'`` gives SD 1 only where the SD is exactly zero or not finite;
    ``'keep'`` returns the SD as computed, zeros included, for a caller
    that drops constant columns itself.

    :param embedding: the rows (an array or a memory map).
    :param rows: the rows used, in order.
    :param batches: the batch of each used row.
    :param chunk: rows read at a time.
    :param visit: called as ``visit(start, block)`` for every block of the
        first pass, so a caller can collect rows without a further read.
    :param zero_sd: ``'relative'``, ``'exact'`` or ``'keep'``, as above.
    :returns: ``(mean, sd)`` float64 arrays keyed by batch.
    :raises ValueError: for an unknown ``zero_sd``.
    """
    if zero_sd not in _ZERO_SD_POLICIES:
        raise ValueError(f"zero_sd must be one of {list(_ZERO_SD_POLICIES)}; got {zero_sd!r}")
    names = sorted(pd.unique(batches))
    width = np.asarray(embedding[rows[:1]]).shape[1]
    total = {w: np.zeros(width) for w in names}
    count = {w: np.zeros(width) for w in names}
    step = max(int(chunk), 1)
    for start in range(0, len(rows), step):
        block = np.asarray(_read_rows(embedding, rows[start:start + step]))
        if visit is not None:
            visit(start, block)
        x = block.astype(np.float64)
        here = batches[start:start + step]
        for w in names:
            k = here == w
            if k.any():
                xk = x if k.all() else x[k]
                finite = np.isfinite(xk)
                total[w] += np.where(finite, xk, 0.0).sum(0)
                count[w] += finite.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = {w: np.where(count[w] > 0, total[w] / count[w], 0.0) for w in names}
    squares = {w: np.zeros(width) for w in names}
    for start in range(0, len(rows), step):
        x = np.asarray(_read_rows(embedding, rows[start:start + step])).astype(np.float64)
        here = batches[start:start + step]
        for w in names:
            k = here == w
            if k.any():
                deviation = (x if k.all() else x[k]) - mean[w]
                deviation[~np.isfinite(deviation)] = 0.0
                np.square(deviation, out=deviation)
                squares[w] += deviation.sum(0)
    sd = {}
    for w in names:
        with np.errstate(invalid="ignore", divide="ignore"):
            spread = np.sqrt(squares[w] / count[w])
        if zero_sd == "relative":
            flat = ~np.isfinite(spread) | (spread <= ZERO_SD_RELATIVE * np.abs(mean[w]))
            spread[flat | (spread == 0)] = 1.0
        elif zero_sd == "exact":
            spread[~np.isfinite(spread) | (spread == 0)] = 1.0
        sd[w] = spread
    return mean, sd


def _column_mean_sd(values, rows: Optional[np.ndarray] = None, *, zero_sd: str,
                    chunk: int = 65536) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and population SD of every column of ``values``: :func:`batch_mean_sd` with one batch.

    The standardisation every profile embedding, TVN batch and
    ``'c0'`` well shares. ``rows`` picks the rows the statistics are taken
    on (all when None); ``chunk`` bounds the float64 copy. Below ``chunk``
    rows the result is bit-identical to ``x.mean(0)`` and ``x.std(0)`` of
    the float64 values.

    :returns: ``(mean, sd)``, float64, one entry per column.
    """
    rows = np.arange(len(values)) if rows is None else np.asarray(rows)
    mean, sd = batch_mean_sd(values, rows, np.zeros(len(rows), np.int8), chunk, zero_sd=zero_sd)
    return mean[0], sd[0]


def _centerscale_by_batch(values: np.ndarray, batches: np.ndarray, *,
                          method: str = "two_pass", block: int = 16384) -> np.ndarray:
    """Centre and scale every batch on all of its cells, in place.

    :param values: one row per cell; overwritten, in its own dtype.
    :param batches: the batch of every row.
    :param method: ``'two_pass'`` (:func:`batch_mean_sd`) or ``'legacy'``,
        scikit-learn's ``StandardScaler`` as settings before schema 962 used.
    :param block: rows converted to float64 at a time when applying.
    :returns: ``values`` (a writable copy when the caller handed over a
        read-only array, as pandas 3 copy-on-write ``to_numpy()`` views are).
    """
    if not values.flags.writeable:
        values = np.array(values, copy=True)
    if _check_well_statistics(method) == "legacy":
        from sklearn.preprocessing import StandardScaler

        for batch in pd.unique(batches):
            index = np.flatnonzero(batches == batch)
            if len(index) and index[-1] - index[0] + 1 == len(index):
                view = values[index[0]:index[-1] + 1]
                StandardScaler(copy=False).fit_transform(view)
            else:
                values[index, :] = StandardScaler(copy=False).fit_transform(values[index, :])
        return values
    mean, sd = batch_mean_sd(values, np.arange(len(values)), batches, int(block))
    for batch in pd.unique(batches):
        index = np.flatnonzero(batches == batch)
        for start in range(0, len(index), int(block)):
            take = index[start:start + int(block)]
            values[take, :] = ((values[take, :].astype(np.float64) - mean[batch])
                               / sd[batch]).astype(values.dtype, copy=False)
    return values


def _streamed_batch_statistics(embedding, rows: np.ndarray, batches: np.ndarray,
                               control: np.ndarray, chunk: int, *,
                               constant: float, method: str = "two_pass"
                               ) -> Tuple[Dict[Any, np.ndarray], ...]:
    """Per-batch centre-scale statistics of embedding rows read a chunk at a time.

    The streamed counterpart of :func:`_centerscale_by_batch` for an
    embedding that stays on disk: the mean and population standard
    deviation of every batch (:func:`batch_mean_sd`), and the median and
    ``constant`` times the MAD of its control rows
    (:func:`spacr.batch_correction._scale`, a zero MAD set to 1).

    :param embedding: the embedding rows (an array or a memory map).
    :param rows: the rows used, in order.
    :param batches: the batch of each used row.
    :param control: True for a control row.
    :param chunk: rows read at a time.
    :param constant: the MAD factor.
    :param method: ``'two_pass'`` or ``'legacy'`` (float32 chunk sums and a
        variance floor of 1e-12, as settings before schema 962 used).
    :returns: ``(mean, sd, median, mad)`` keyed by batch.
    """
    from .batch_correction import _center, _scale

    legacy = _check_well_statistics(method) == "legacy"
    names = sorted(pd.unique(batches))
    controls: Dict[Any, List[np.ndarray]] = {w: [] for w in names}

    def gather(start: int, block: np.ndarray) -> None:
        """Keep the control rows of one block, by batch."""
        x = np.asarray(block, dtype=np.float32)
        here = batches[start:start + len(x)]
        flag = control[start:start + len(x)]
        for w in names:
            kc = (here == w) & flag
            if kc.any():
                controls[w].append(x[kc])

    if legacy:
        width = np.asarray(embedding[rows[:1]]).shape[1]
        first = {w: np.zeros(width) for w in names}
        second = {w: np.zeros(width) for w in names}
        count = {w: 0 for w in names}
        for start in range(0, len(rows), int(chunk)):
            x = np.asarray(embedding[rows[start:start + int(chunk)]], dtype=np.float32)
            here = batches[start:start + int(chunk)]
            gather(start, x)
            for w in names:
                k = here == w
                if k.any():
                    first[w] += x[k].sum(0)
                    second[w] += (x[k].astype(np.float64) ** 2).sum(0)
                    count[w] += int(k.sum())
        mean = {w: first[w] / count[w] for w in names}
        sd = {w: np.sqrt(np.clip(second[w] / count[w] - mean[w] ** 2, 1e-12, None))
              for w in names}
    else:
        mean, sd = batch_mean_sd(embedding, rows, batches, chunk, visit=gather)
    median, mad = {}, {}
    for w in names:
        values = np.vstack(controls[w])
        median[w] = _center(values, True, skipna=False)
        mad[w] = _scale(values, True, centre=median[w], constant=constant,
                        skipna=False, zero_scale="zero_unit")
    return mean, sd, median, mad


def _row_scaler(reference: np.ndarray, epsilon: float) -> Callable[[np.ndarray], np.ndarray]:
    """The centre-and-scale on ``reference`` as a function of the rows it is applied to.

    Fitted once, so the rows can be scaled a block at a time (the
    out-of-core TVN of item 1159) with the same arithmetic, element for
    element, as one call on all of them. ``epsilon`` shrinks weak axes.
    The returned function never writes into the rows it is given (item
    1173b): before, ``epsilon`` 0 scaled them in place, so a caller that
    whitened its array kept the control-scaled values in it.
    """
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(reference)
    if epsilon <= 0:
        return lambda values: scaler.transform(values, copy=True)
    scale = np.sqrt(scaler.var_ + epsilon)
    return lambda values: ((values - scaler.mean_) / scale).astype(values.dtype, copy=False)


def _scale_rows(values: np.ndarray, reference: np.ndarray, epsilon: float) -> np.ndarray:
    """``values`` centred and scaled on ``reference``; ``epsilon`` shrinks weak axes."""
    return _row_scaler(reference, epsilon)(values)


def _row_blocks(index: np.ndarray, block: int):
    """``index`` (row numbers) a ``block`` at a time, as slices where they run without gaps."""
    for start in range(0, len(index), int(block)):
        take = index[start:start + int(block)]
        if len(take) and int(take[-1]) - int(take[0]) == len(take) - 1:
            yield slice(int(take[0]), int(take[-1]) + 1)
        else:
            yield take


def _transform_rows(model, x: np.ndarray, block: int) -> np.ndarray:
    """``model.transform(x)`` a ``block`` of rows at a time, written over ``x`` where it fits.

    Every row's projection is the same matrix product as in one call
    (a BLAS product gives each row the same value whatever rows are
    multiplied with it; the 1159 tests check it), so the result is
    bit-identical to ``model.transform(x)``. When the output is no wider
    than ``x`` and of its dtype, it is written into ``x``'s own buffer
    (row ``i`` of the output never lands on a row of ``x`` not yet read),
    so no second embedding-sized array is held; ``x`` is overwritten.
    """
    n, width = x.shape
    k = int(model.n_components_)
    reuse = k <= width and x.flags["C_CONTIGUOUS"] and x.flags["WRITEABLE"]
    out = None
    for start in range(0, n, int(block)):
        part = model.transform(x[start:start + int(block)])
        if out is None:
            out = (x.reshape(-1)[:n * k].reshape(n, k) if reuse and part.dtype == x.dtype
                   else np.empty((n, part.shape[1]), part.dtype))
        out[start:start + len(part)] = part
        _drop_pages(out)
    return out if out is not None else np.empty((0, k), x.dtype)


#: The nuisance sources ``ops_profile_nuisance`` accepts.
NUISANCE_KINDS: Tuple[str, ...] = ("cell_cycle", "stage_probs", "dna_content", "mitotic_binary",
                                   "phase_onehot", "size", "density", "position", "field")

#: The columns of a per-well cell table each nuisance source reads.
NUISANCE_COLUMNS: Dict[str, Tuple[str, ...]] = {
    "size": ("cell_area", "nucleus_area"),
    "density": ("cell_neighbors_within_50", "cell_nearest_neighbor_distance"),
    "position": ("nucleus_centroid_y", "nucleus_centroid_x"),
}
_NUISANCE_PREFIX = "nz_"
_NUISANCE_BLOCK = 50000


def _mitotic_stages() -> Tuple[str, ...]:
    """The stage names of the cell-cycle phase that are mitotic."""
    from .ops_cell_cycle import MITOTIC_STAGES

    return tuple(MITOTIC_STAGES) + ("mitotic",)


def _stage_source_columns(have: Sequence[str], kind: str) -> List[str]:
    """The column that gives the mitotic call (or the phase) of a cell, if the table has one.

    ``phase_onehot`` needs ``cell_cycle_stage``; ``mitotic_binary`` takes ``cell_cycle_stage``,
    else the stage probabilities ``p_<class>``, else the ``mitotic`` column.
    """
    if "cell_cycle_stage" in have:
        return ["cell_cycle_stage"]
    if kind == "mitotic_binary":
        probs = [c for c in have if str(c).startswith("p_")]
        if any(c[2:] in _mitotic_stages() for c in probs):
            return probs
        return [c for c in ("mitotic",) if c in have]
    return []


def _mitotic_indicator(cells: pd.DataFrame) -> np.ndarray:
    """1.0 for a mitotic cell and 0.0 for the others, from the stage call, the stage
    probabilities or the ``mitotic`` column, in that order of preference."""
    if "cell_cycle_stage" in cells:
        return np.isin(cells["cell_cycle_stage"].astype(str).to_numpy(), _mitotic_stages()).astype(float)
    mitotic = [c for c in cells.columns if str(c).startswith("p_") and str(c)[2:] in _mitotic_stages()]
    if mitotic:
        probs = cells[[c for c in cells.columns if str(c).startswith("p_")]].to_numpy(np.float64)
        names = [str(c)[2:] for c in cells.columns if str(c).startswith("p_")]
        return np.isin(np.array(names)[np.argmax(probs, axis=1)], _mitotic_stages()).astype(float)
    return pd.to_numeric(cells["mitotic"], errors="coerce").to_numpy(np.float64)


#: The DNA-fit posterior columns of the cell-cycle phase: the one name list its writer
#: (:func:`spacr.ops_cell_cycle.final_stages`) and the nuisance reader share. The second name
#: of each is an alias that older outputs used and is accepted on read.
DNA_POSTERIOR_COLUMNS: Dict[str, Tuple[str, ...]] = {
    "G1": ("dna_phase_posterior_G1", "posterior_G1"),
    "S": ("dna_phase_posterior_S", "posterior_S"),
    "G2": ("dna_phase_posterior_G2", "posterior_G2")}


def dna_posterior_column(phase: str, columns: Optional[Sequence[str]] = None) -> Optional[str]:
    """The cell-table column of one phase's DNA-fit posterior.

    :param phase: ``'G1'``, ``'S'`` or ``'G2'``.
    :param columns: the columns of a cell table; with None the name to write is returned.
    :returns: the name to write, or with ``columns`` the first of the name and its alias that
        the table has, None when it has neither.
    """
    names = DNA_POSTERIOR_COLUMNS[phase]
    if columns is None:
        return names[0]
    have = set(columns)
    return next((n for n in names if n in have), None)


def nuisance_kinds(value: Any) -> Tuple[str, ...]:
    """The checked nuisance sources of ``ops_profile_nuisance``, in canonical order.

    :param value: None or empty (off), one name, or a list of names from
        :data:`NUISANCE_KINDS`.
    :returns: the chosen names, each once.
    :raises ValueError: for a name that is not a nuisance source.
    """
    if value is None or (not isinstance(value, str) and len(value) == 0) or value == "":
        return ()
    names = [value] if isinstance(value, str) else list(value)
    unknown = sorted({str(n) for n in names} - set(NUISANCE_KINDS))
    if unknown:
        raise ValueError(f"ops_profile_nuisance has unknown sources {unknown}; use {list(NUISANCE_KINDS)}")
    return tuple(k for k in NUISANCE_KINDS if k in {str(n) for n in names})


def nuisance_source_columns(cells_columns: Sequence[str], kinds: Sequence[str]) -> List[str]:
    """The cell-table columns the nuisance sources need, checked against the table.

    :param cells_columns: the columns of the cell table.
    :param kinds: the sources, from :func:`nuisance_kinds`.
    :returns: the columns to read, in a stable order.
    :raises ValueError: when a source finds none of its columns.
    """
    have = list(cells_columns)
    wanted: List[str] = []
    for kind in kinds:
        if kind in ("cell_cycle", "stage_probs", "dna_content"):
            found = ([c for c in have if str(c).startswith("p_")]
                     + [c for c in (dna_posterior_column(ph, have) for ph in ("S", "G2")) if c]
                     if kind != "dna_content" else []) + (
                [c for c in ("dna_log2_fc",) if c in have] if kind != "stage_probs" else [])
        elif kind in ("mitotic_binary", "phase_onehot"):
            found = _stage_source_columns(have, kind)
        elif kind == "field":
            found = [c for c in ("site",) if c in have]
        else:
            found = [c for c in NUISANCE_COLUMNS[kind] if c in have]
        if not found:
            raise ValueError(
                f"ops_profile_nuisance asks for '{kind}', but the cell table has none of its columns; "
                + ("join the stage probabilities (p_<class>), posterior_S/posterior_G2 or dna_log2_fc "
                   "of the cell-cycle phase to the cell table" if kind in (
                       "cell_cycle", "stage_probs", "dna_content") else
                   "join cell_cycle_stage of the cell-cycle phase (or, for mitotic_binary, the p_<class> "
                   "or a mitotic column) to the cell table" if kind in (
                       "mitotic_binary", "phase_onehot") else
                   "the table needs a 'site' column" if kind == "field" else
                   f"it reads {list(NUISANCE_COLUMNS[kind])}"))
        wanted += [c for c in found if c not in wanted]
    if "position" in kinds or "field" in kinds:
        wanted += [c for c in ("site",) if c in have and c not in wanted]
    return wanted


def _missing_covariate(kind: str, names: Sequence[str]) -> None:
    """Raise the error of a requested nuisance covariate whose column the cell table lacks.

    :param kind: the nuisance source that needs it.
    :param names: the accepted column names.
    :raises ValueError: always.
    """
    raise ValueError(f"ops_profile_nuisance asks for '{kind}', but the cell table lacks the column "
                     f"{' or '.join(map(repr, names))}; join it from the cell-cycle phase or "
                     f"measure it, or drop '{kind}' from the nuisance sources")


def nuisance_covariates(cells: pd.DataFrame, kinds: Sequence[str]) -> pd.DataFrame:
    """The per-cell covariates of the nuisance sources, one ``nz_*`` column each.

    ``cell_cycle`` is ``stage_probs`` (``p_<class>``, the first class
    dropped, since the set sums to 1, with the ``dna_phase_posterior_S`` and ``_G2`` columns, or their older names ``posterior_S`` and ``posterior_G2``)
    plus ``dna_content`` (``dna_log2_fc`` and its square). ``mitotic_binary`` is one
    interphase-versus-mitotic indicator, the mitotic cells kept, and ``phase_onehot`` the
    S, G2 and M indicators of ``cell_cycle_stage`` against G1. ``size`` is the log cell and nucleus
    areas; ``density`` the neighbour count and the log nearest-neighbour
    distance; ``position`` the squared distance of the nucleus from the centre
    of its field (the middle of the field's centroid range). ``field`` adds
    ``nz_field`` (well and site), which :func:`regress_nuisance` centres on.

    :param cells: the cell table.
    :param kinds: the sources, from :func:`nuisance_kinds`.
    :returns: a frame row for row with ``cells``, float64 with gaps as NaN.
    :raises ValueError: when a requested source lacks a column in ``cells``.
    """
    out: Dict[str, Any] = {}
    num = lambda name: pd.to_numeric(cells[name], errors="coerce").to_numpy(np.float64)  # noqa: E731
    logs = lambda a: np.log(np.where(a > 0, a, np.nan))  # noqa: E731
    for kind in kinds:
        if kind in ("cell_cycle", "stage_probs"):
            for c in [c for c in cells.columns if str(c).startswith("p_")][1:]:
                out[f"cc_{c}"] = num(c)
            for ph in ("S", "G2"):
                c = dna_posterior_column(ph, cells.columns)
                if c is None:
                    _missing_covariate(kind, DNA_POSTERIOR_COLUMNS[ph])
                out[f"cc_posterior_{ph}"] = num(c)
        if kind in ("cell_cycle", "dna_content"):
            if "dna_log2_fc" not in cells:
                _missing_covariate(kind, ("dna_log2_fc",))
            out["cc_dna"], out["cc_dna_sq"] = num("dna_log2_fc"), num("dna_log2_fc") ** 2
        if kind == "mitotic_binary":
            out["mitotic"] = _mitotic_indicator(cells)
        elif kind == "phase_onehot":
            stage = cells["cell_cycle_stage"].astype(str).to_numpy()
            known = np.isin(stage, ("G1", "S", "G2") + _mitotic_stages())
            for phase in ("S", "G2", "M"):
                hit = np.isin(stage, _mitotic_stages()) if phase == "M" else stage == phase
                out[f"phase_{phase}"] = np.where(known, hit.astype(np.float64), np.nan)
        elif kind == "size":
            for c in NUISANCE_COLUMNS["size"]:
                if c not in cells:
                    _missing_covariate(kind, (c,))
                out[f"size_{c}"] = logs(num(c))
        elif kind == "density":
            for c in ("cell_neighbors_within_50", "cell_nearest_neighbor_distance"):
                if c not in cells:
                    _missing_covariate(kind, (c,))
            out["density_n"] = num("cell_neighbors_within_50")
            out["density_nn"] = logs(num("cell_nearest_neighbor_distance"))
        elif kind == "position":
            y, x = num("nucleus_centroid_y"), num("nucleus_centroid_x")
            field = (cells["well"].astype(str) + "_" + cells["site"].astype(str)
                     if "site" in cells and "well" in cells else pd.Series("all", index=cells.index))
            frame = pd.DataFrame({"y": y, "x": x, "f": field.to_numpy()})
            for axis in ("y", "x"):
                grouped = frame.groupby("f")[axis]
                frame[axis] = frame[axis] - (grouped.transform("min") + grouped.transform("max")) / 2
            out["position_r2"] = (frame["y"] ** 2 + frame["x"] ** 2).to_numpy()
    frame = pd.DataFrame({f"{_NUISANCE_PREFIX}{k}": v for k, v in out.items()}, index=cells.index)
    if "field" in kinds:
        frame[f"{_NUISANCE_PREFIX}field"] = (cells["well"].astype(str) + "_" + cells["site"].astype(str)).to_numpy()
    return frame


def regress_nuisance(values: List[np.ndarray], covariates: List[np.ndarray], control: List[np.ndarray],
                     fields: Optional[List[np.ndarray]] = None) -> Dict[str, Any]:
    """Remove the linear part of per-cell nuisance covariates from the features, in place.

    Per feature, ordinary least squares with an intercept on the fit cells
    (``control``), then ``x - [1 z] B`` for every cell. With ``fields`` each
    field's mean of the features and of the covariates, taken over all of its
    cells, is removed first (the field fixed effect), through the
    centre of :func:`spacr.batch_correction._center`. Columns are processed in
    blocks, float32 in place, with the normal equations accumulated in float64.

    Gaps are safe: a gap in a feature leaves that cell's value a gap and drops
    it from that feature's fit; a cell with a gap in any covariate is not
    adjusted by the slopes (its covariates stand at the fit mean) and drops
    out of the fit.

    :param values: one float array per well, cells by features; changed in place.
    :param covariates: one array per well, cells by covariates; may be empty.
    :param control: one boolean array per well, the cells the slopes are fitted on.
    :param fields: one label array per well, or None for no field effect.
    :returns: ``{"covariates", "n_fit", "coefficients"}``: ``coefficients``
        is the ``(1 + covariates) x features`` matrix ``B`` of standardised
        covariates, with ``mean`` and ``scale`` of each covariate.
    """
    from .batch_correction import _center

    for i, x in enumerate(values):
        if not x.flags.writeable:
            values[i] = np.array(x, copy=True)
    k = covariates[0].shape[1] if covariates else 0
    cov = [np.asarray(c, dtype=np.float64).copy() for c in covariates]
    if fields is not None:
        for i, labels in enumerate(fields):
            for label in pd.unique(labels):
                rows = np.flatnonzero(labels == label)
                values[i][rows] -= _center(pd.DataFrame(values[i][rows]), False).to_numpy(np.float32)
                if k:
                    cov[i][rows] -= _center(pd.DataFrame(cov[i][rows]), False).to_numpy()
    p = values[0].shape[1]
    stacked = np.vstack(cov) if k else np.empty((0, 0))
    fit_all = np.concatenate(control)
    ok_all = np.isfinite(stacked).all(axis=1) if k else np.ones(len(fit_all), bool)
    mean = np.nanmean(stacked[fit_all & ok_all], axis=0) if k and (fit_all & ok_all).any() else np.zeros(k)
    scale = np.nanstd(stacked[fit_all & ok_all], axis=0) if k and (fit_all & ok_all).any() else np.ones(k)
    scale[~np.isfinite(scale) | (scale == 0)] = 1.0
    design = []
    for c in cov:
        z = (c - mean) / scale
        bad = ~np.isfinite(z)
        z[bad] = 0.0
        design.append(np.hstack([np.ones((len(z), 1)), z]))
    ok = [np.isfinite(c).all(axis=1) for c in cov]
    xtx, xty = np.zeros((k + 1, k + 1)), np.zeros((k + 1, p))
    gap_cols: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for x, z, use, fit in zip(values, design, ok, control):
        rows = np.flatnonzero(fit & use)
        for start in range(0, len(rows), _NUISANCE_BLOCK):
            r = rows[start:start + _NUISANCE_BLOCK]
            y, zr = x[r].astype(np.float64), z[r]
            finite = np.isfinite(y)
            for j in np.flatnonzero(~finite.all(axis=0)):
                a, b = gap_cols.setdefault(int(j), (np.zeros((k + 1, k + 1)), np.zeros(k + 1)))
                a += zr[finite[:, j]].T @ zr[finite[:, j]]
                b += zr[finite[:, j]].T @ y[finite[:, j], j]
                y[~finite[:, j], j] = 0.0
            ok_cols = np.ones(p, bool)
            ok_cols[list(gap_cols)] = False
            xtx += zr.T @ zr
            xty[:, ok_cols] += zr.T @ y[:, ok_cols]
    solved = np.linalg.lstsq(xtx, xty, rcond=None)[0]
    for j, (a, b) in gap_cols.items():
        solved[:, j] = np.linalg.lstsq(a, b, rcond=None)[0]
    for x, z in zip(values, design):
        for start in range(0, len(x), _NUISANCE_BLOCK):
            x[start:start + _NUISANCE_BLOCK] -= (z[start:start + _NUISANCE_BLOCK] @ solved).astype(np.float32)
    return {"covariates": k, "n_fit": int((fit_all & ok_all).sum()), "coefficients": solved,
            "mean": mean, "scale": scale}


def tvn_on_controls(embedding: np.ndarray, control: np.ndarray,
                    batches: Optional[np.ndarray] = None, *,
                    components: Components = None, whiten_epsilon: float = 3.0,
                    coral_ridge: float = 0.5, rotation: str = "eigh",
                    block: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Whiten an embedding on its control cells and align batches with CORAL.

    :param embedding: one row per cell, for example PCA components.
    :param control: a boolean array over the rows; True marks a control cell.
    :param batches: the batch of every row (the well), or None for one batch.
    :param components: keep this many leading control axes (an int), or the
        axes holding this fraction of the control variance (a float below
        1). None keeps them all, as Brieflow does.
    :param whiten_epsilon: added to every axis's control variance before it
        is divided out, both when the embedding is first scaled on the
        control cells and when each batch is whitened, so weak axes are
        shrunk rather than blown up. 0 is Brieflow's whitening; the default,
        3, is the value that stabilised plate A of Funk et al. 2022. It is
        not the ``tvn_epsilon`` of
        :func:`spacr.batch_correction.correct_batch_effects` (default 1e-6,
        added to eigenvalues of a correlation matrix): a different knob on
        a different scale.
    :param coral_ridge: the multiple of the identity added to every
        covariance before CORAL.
    :param rotation: how the control axes are found. ``'eigh'``, the
        default, takes them from a double-precision eigendecomposition of
        the control covariance (:func:`_control_basis`); ``'brieflow'``
        fits scikit-learn's ``PCA`` on the control cells at the embedding's
        own precision, as Brieflow's ``tvn_on_controls`` does, which with
        ``whiten_epsilon`` 0 and a single-precision embedding reproduces
        Brieflow's TVN value for value.
    :param block: None (the default) works on whole arrays and leaves
        ``embedding`` unchanged (item 1173b). A number of rows
        works a block of rows at a time and IN PLACE: ``embedding`` (a
        writable, C-ordered float array) is overwritten, the rotation is
        written into its buffer when it is no wider, and no second
        embedding-sized array is made. The out-of-core path of
        :func:`cells_to_profiles` (item 1159) uses it; the result equals
        ``block=None`` up to the rounding of the matrix product, because
        every step is either element by element or a matrix product whose
        rows do not depend on the other rows multiplied with them; BLAS may
        take a different kernel for a block of a few rows, so the last bits
        can differ on some CPUs.
    :returns: ``(embedding, info)``. ``info`` lists the axes kept and the
        batches CORAL skipped because they had fewer control cells than
        axes or a singular covariance.
    :raises ValueError: when there are no control cells or ``rotation`` is
        unknown.

    The steps follow Brieflow's ``tvn_on_controls``: centre and scale on all
    control cells, rotate onto the principal axes of the control cells,
    centre and scale every axis on each batch's control cells, then CORAL.
    """

    control = np.asarray(control, bool)
    if not control.any():
        raise ValueError("TVN needs control cells; none are marked")
    if rotation not in ("eigh", "brieflow"):
        raise ValueError(f"rotation must be 'eigh' or 'brieflow'; got {rotation!r}")
    epsilon = float(whiten_epsilon)
    if block is not None and not (isinstance(embedding, np.ndarray) and embedding.flags["C_CONTIGUOUS"]
                                  and embedding.flags["WRITEABLE"]):
        raise ValueError("tvn_on_controls(block=...) works in place: pass a writable C-ordered array")
    every = np.arange(len(control))

    def picked(x: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """``x[rows]`` (a boolean mask); with ``block`` gathered a block of rows at a time, pages released."""
        return x[rows] if block is None else _masked_rows(x, rows, block)

    def apply(x: np.ndarray, rows: np.ndarray, step: Callable[[np.ndarray], np.ndarray]) -> None:
        """``x[rows] = step(x[rows])``, a block of rows at a time when ``block`` is set."""
        if block is None:
            x[rows] = step(x[rows])
            return
        for take in _row_blocks(np.flatnonzero(rows) if rows.dtype == bool else rows, block):
            x[take] = step(x[take])
            _drop_pages(x)

    _phase("tvn_scale")
    if block is None:
        x = _scale_rows(embedding, embedding[control], epsilon)
    else:
        x = embedding
        apply(x, every, _row_scaler(picked(x, control), epsilon))
    _phase("tvn_rotation_fit")
    if rotation == "brieflow":
        from sklearn.decomposition import PCA

        model = PCA(n_components=_component_arg(components)).fit(picked(x, control))
    else:
        model = _control_rotation(picked(x, control), components)
    _phase("tvn_rotate")
    x = model.transform(x) if block is None else _transform_rows(model, x, block)
    info: Dict[str, Any] = {"axes": int(x.shape[1]), "coral_skipped": []}
    if batches is None:
        if block is None:
            return _scale_rows(x, x[control], epsilon), info
        apply(x, every, _row_scaler(picked(x, control), epsilon))
        return x, info
    batches = np.asarray(batches)
    _phase("tvn_batch_scale")
    for batch in pd.unique(batches):
        rows = batches == batch
        reference = rows & control
        if reference.sum() == 0:
            continue
        apply(x, rows, _row_scaler(picked(x, reference), epsilon))
    _phase("tvn_coral")
    d = x.shape[1]
    ridge = float(coral_ridge) * np.eye(d)
    target = _matrix_power(np.cov(picked(x, control), rowvar=False, ddof=1) + ridge, 0.5)
    for batch in pd.unique(batches):
        rows = batches == batch
        reference = rows & control
        if reference.sum() < d:
            info["coral_skipped"].append(str(batch))
            continue
        source = _matrix_power(np.cov(picked(x, reference), rowvar=False, ddof=1) + ridge, -0.5)
        if not np.all(np.isfinite(source)):
            info["coral_skipped"].append(str(batch))
            continue
        if block is None:
            x[rows] = np.matmul(x[rows], source)
            x[rows] = np.matmul(x[rows], target)
        else:
            apply(x, rows, lambda part: np.matmul(np.matmul(part, source).astype(part.dtype, copy=False),
                                                  target))
    return x, info


def _masked_rows(x: np.ndarray, mask: np.ndarray, block: int) -> np.ndarray:
    """``x[mask]`` gathered ``block`` rows at a time, the mapped pages released after each block.

    The same array (the rows in order, copied), but a memory map's pages
    never pile up in the resident memory (item 1159c): a fancy index over a
    whole on-disk embedding maps nearly every page of it (each fault maps
    its neighbours too) and keeps them until the next release.
    """
    mask = np.asarray(mask, bool)
    out = np.empty((int(mask.sum()),) + tuple(x.shape[1:]), x.dtype)
    at = 0
    for a in range(0, len(mask), int(block)):
        keep = mask[a:a + int(block)]
        if keep.any():
            part = x[a:a + int(block)][keep]
            out[at:at + len(part)] = part
            at += len(part)
            _drop_pages(x)
    return out


def _control_basis(fit: np.ndarray, *, center: bool = True, scale: bool = False,
                   sign: str = "none") -> Dict[str, np.ndarray]:
    """The eigenbasis of the reference (control) rows: the core of every TVN in spaCR.

    The OPS TVN (:func:`tvn_on_controls`, :func:`fit_tvn_streamed`), the
    well-level sphering of :func:`spacr.batch_correction.spherize_features`
    (``correct_batch_effects(method="tvn")``) and the Measure profiles all
    take their whitening directions from here.

    :param fit: the reference rows, float64.
    :param center: subtract their mean first.
    :param scale: divide by their standard deviation (``ddof=1``) first, the
        correlation variant.
    :param sign: ``"none"`` keeps ``numpy.linalg.eigh``'s signs;
        ``"sklearn"`` flips every eigenvector so its largest-magnitude entry
        is positive, scikit-learn's PCA convention, so a projection equals
        ``PCA().fit(fit).transform`` up to rounding.
    :returns: ``mean``, ``sd`` (the reference spread, NaN-free; only
        computed with ``scale``), ``inv_sd``, ``eigvals`` (descending,
        clipped at 0) and ``eigvecs`` (columns).
    """
    mean = fit.mean(axis=0) if center else np.zeros(fit.shape[1])
    centered = fit - mean
    inv_sd = np.ones(fit.shape[1])
    sd = None
    if scale:
        sd = centered.std(axis=0, ddof=1)
        with np.errstate(divide="ignore"):
            inv_sd = 1.0 / sd
        centered = centered * inv_sd
    cov = np.atleast_2d(np.cov(centered, rowvar=False))
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], 0.0, None)
    eigvecs = eigvecs[:, order]
    if sign == "sklearn":
        pick = np.argmax(np.abs(eigvecs), axis=0)
        flip = np.sign(eigvecs[pick, np.arange(eigvecs.shape[1])])
        flip[flip == 0] = 1
        eigvecs = eigvecs * flip
    elif sign != "none":
        raise ValueError(f"sign must be 'none' or 'sklearn'; got {sign!r}")
    return {"mean": mean, "sd": sd, "inv_sd": inv_sd, "eigvals": eigvals, "eigvecs": eigvecs}


@dataclass
class _Rotation:
    """A centring plus a projection onto leading eigenvectors (a PCA without sklearn)."""

    mean_: np.ndarray
    components_: np.ndarray

    @property
    def n_components_(self) -> int:
        """The number of axes kept."""
        return int(self.components_.shape[0])

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Centre and project ``x``, in its own float precision."""
        x = np.asarray(x)
        out = (x.astype(np.float64) - self.mean_) @ self.components_.T
        return out.astype(np.float32 if x.dtype == np.float32 else np.float64, copy=False)


def _control_rotation(fit: np.ndarray, components: "Components") -> _Rotation:
    """The control PCA of TVN, from :func:`_control_basis`.

    ``components`` None keeps every axis (at most one fewer than the rows,
    as scikit-learn's PCA), an int that many, a fraction below 1 the
    fewest axes whose share of the variance reaches it.
    """
    basis = _control_basis(np.asarray(fit, np.float64), sign="sklearn")
    eigvals, eigvecs = basis["eigvals"], basis["eigvecs"]
    keep = min(len(eigvals), max(len(fit), 1))
    value = _component_arg(components)
    if isinstance(value, int):
        keep = min(value, keep)
    elif isinstance(value, float):
        ratio = np.cumsum(eigvals) / max(eigvals.sum(), 1e-300)
        keep = int(np.searchsorted(ratio, value, side="right")) + 1
        keep = min(keep, len(eigvals))
    return _Rotation(mean_=basis["mean"], components_=eigvecs[:, :keep].T)


def _screen_columns(values: np.ndarray, max_nonfinite: float) -> np.ndarray:
    """The columns with at most ``max_nonfinite`` non-finite values."""
    return np.isfinite(values).mean(0) >= 1 - float(max_nonfinite)


def tvn_in_memory(values: np.ndarray, batches: Sequence, control: Sequence, *,
                  pca_variance: float = 0.99, pca_sample: int = 100000,
                  seed: int = 0, components: Components = None,
                  whiten_epsilon: float = 3.0, coral_ridge: float = 0.5,
                  max_nonfinite: float = 0.05, copy: bool = True,
                  well_statistics: str = "two_pass"
                  ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """TVN with every cell in memory, as Brieflow's ``align.py`` computes it.

    :param values: one row per cell, one column per feature, worked on in
        float32, which is the precision Brieflow works in.
    :param batches: the batch of every cell (the well).
    :param control: True for every control (non-targeting) cell.
    :param pca_variance: the variance the first PCA keeps.
    :param pca_sample: the cells the first PCA is fitted on, drawn at random
        without replacement. All cells when there are fewer.
    :param seed: the seed of that draw.
    :param components: passed to :func:`tvn_on_controls`.
    :param whiten_epsilon: passed to :func:`tvn_on_controls`.
    :param coral_ridge: passed to :func:`tvn_on_controls`.
    :param max_nonfinite: columns with a larger share of non-finite values
        are dropped; the gaps left in the others are filled with the column
        median.
    :param copy: False lets a float32 ``values`` be overwritten instead of
        copied, which halves the memory a whole plate needs.
    :param well_statistics: ``'two_pass'`` (:func:`batch_mean_sd`) or
        ``'legacy'`` for the per-batch centre-scale of the PCA input.
    :returns: ``(embedding, info)``: float32 TVN components, one row per
        cell, and ``info`` with the columns kept, the PCA size and the
        :func:`tvn_on_controls` notes.
    :raises ValueError: for an option out of range, mismatched lengths or no
        control cells.

    The PCA sample is centred and scaled on itself, batch by batch, before
    the fit, which is what the plate A pilot did. Everything after that sees
    every cell. The result therefore depends on ``pca_sample`` and ``seed``
    through the PCA axes; see the module notes on the low-variance tail.
    """
    _check_options(pca_variance, pca_sample, components, whiten_epsilon,
                   coral_ridge, max_nonfinite)
    batches = np.asarray(batches)
    control = np.asarray(control, bool)
    if len(control) != len(batches):
        raise ValueError("values, batches and control must have one entry per cell")
    embedding, info = _in_memory_embedding(values, batches, pca_variance=pca_variance,
                                           pca_sample=pca_sample, seed=seed,
                                           max_nonfinite=max_nonfinite, copy=copy,
                                           well_statistics=well_statistics)
    embedding, notes = tvn_on_controls(
        embedding, control, batches, components=components,
        whiten_epsilon=whiten_epsilon, coral_ridge=coral_ridge)
    return embedding.astype(np.float32, copy=False), {**info, **notes}


def _in_memory_embedding(values, batches: np.ndarray, *, pca_variance: float,
                         pca_sample: int, seed: int, max_nonfinite: float,
                         copy: bool = True, well_statistics: str = "two_pass"
                         ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Steps 1 to 3 of :func:`tvn_in_memory`: screen, fill, centre, PCA."""
    from sklearn.decomposition import PCA

    x = np.array(values, dtype=np.float32) if copy else np.asarray(values, dtype=np.float32)
    if not len(x) == len(batches):
        raise ValueError("values, batches and control must have one entry per cell")
    keep = _screen_columns(x, max_nonfinite)
    if not keep.all():
        x = np.ascontiguousarray(x[:, keep])
    for j in range(x.shape[1]):
        column = x[:, j]
        bad = ~np.isfinite(column)
        if bad.any():
            column[bad] = np.median(column[~bad])
    spread = _column_mean_sd(x, zero_sd="keep")[1]
    kept = np.flatnonzero(keep)
    if (spread == 0).any():
        x = np.ascontiguousarray(x[:, spread > 0])
        kept = kept[spread > 0]
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(len(x), size=min(int(pca_sample), len(x)),
                                replace=False))
    pca = PCA(n_components=float(pca_variance)).fit(
        _centerscale_by_batch(x[sample].copy(), batches[sample], method=well_statistics))
    x = _centerscale_by_batch(x, batches, method=well_statistics)
    embedding = _project(pca, x)
    del x
    info = {"mode": "in_memory", "columns_kept": kept.tolist(),
            "pca_components": int(pca.n_components_), "pca_sample": int(len(sample)),
            "seed": int(seed)}
    return embedding, info


def _project(pca, x: np.ndarray, rows: int = 500000) -> np.ndarray:
    """``pca.transform(x)`` a block of rows at a time, to bound the copy it makes."""
    if len(x) <= rows:
        return pca.transform(x)
    out = np.empty((len(x), pca.n_components_), dtype=x.dtype)
    for start in range(0, len(x), rows):
        out[start:start + rows] = pca.transform(x[start:start + rows])
    return out


@dataclass
class TVNModel:
    """A TVN fitted batch by batch by :func:`fit_tvn_streamed`.

    :param columns: the input columns kept, as indices.
    :param medians: the fill value of every kept column.
    :param pca: the first PCA.
    :param control_mean: the control centre after the first PCA.
    :param control_scale: the control spread after the first PCA.
    :param control_pca: the PCA on the control cells.
    :param batch_stats: every batch's control centre and whitening scale.
    :param coral: every batch's CORAL matrix, or None where it was skipped.
    :param info: what the fit kept and skipped.
    """

    columns: np.ndarray
    medians: np.ndarray
    pca: Any
    control_mean: np.ndarray
    control_scale: np.ndarray
    control_pca: Any
    batch_stats: Dict[str, Tuple[np.ndarray, np.ndarray]]
    coral: Dict[str, Optional[np.ndarray]]
    info: Dict[str, Any] = field(default_factory=dict)

    def standardise(self, values: np.ndarray, reference: Optional[np.ndarray] = None) -> np.ndarray:
        """Kept columns, gaps filled, centred and scaled on this batch.

        :param values: one batch's cells, every input column.
        :param reference: the cells whose mean and spread centre and scale
            every cell; all of them when None.
        :returns: float32 values ready for the first PCA.
        """
        x = np.array(values, dtype=np.float32)[:, self.columns]
        bad = ~np.isfinite(x)
        if bad.any():
            x[bad] = np.broadcast_to(self.medians, x.shape)[bad]
        rows = None if reference is None else np.flatnonzero(np.asarray(reference, bool))
        mean, spread = _column_mean_sd(x, rows, zero_sd="exact")
        return (x - mean.astype(np.float32)) / spread.astype(np.float32)

    def transform(self, values: np.ndarray, batch: Any,
                  reference: Optional[np.ndarray] = None) -> np.ndarray:
        """TVN components of one batch's cells.

        :param values: the batch's cells, every input column, the same cells
            the fit saw for this batch, or more of them.
        :param batch: the batch name the fit used.
        :param reference: the cells the fit saw among ``values``, which
            centre and scale them all; all of them when None. A model fitted
            on interphase cells is applied to mitotic cells this way.
        :returns: float32 TVN components, one row per cell.
        """
        e = self.pca.transform(self.standardise(values, reference)).astype(np.float32)
        return self._from_embedding(e, batch)

    def _from_embedding(self, e: np.ndarray, batch: Any) -> np.ndarray:
        """Steps 4 and 5 applied to a batch's first-PCA embedding (float32)."""
        e = e.astype(np.float64)
        e = self.control_pca.transform((e - self.control_mean) / self.control_scale)
        key = str(batch)
        if key in self.batch_stats:
            mean, scale = self.batch_stats[key]
            e = (e - mean) / scale
        if self.coral.get(key) is not None:
            e = e @ self.coral[key]
        return e.astype(np.float32)


def fit_tvn_streamed(batches: Sequence[Any],
                     read: Callable[[Any], Tuple[np.ndarray, np.ndarray, np.ndarray]], *,
                     pca_variance: float = 0.99, pca_sample: int = 100000,
                     seed: int = 0, components: Components = None,
                     whiten_epsilon: float = 3.0, coral_ridge: float = 0.5,
                     max_nonfinite: float = 0.05) -> TVNModel:
    """Fit TVN one batch at a time, so the cells never sit in memory together.

    :param batches: the batch names (wells), in reading order.
    :param read: ``read(batch) -> (values, control, use)``. ``values`` holds
        every cell of the batch and every input column; ``control`` marks
        its control cells and ``use`` the cells to normalise (for example
        interphase cells). Column screening and fill medians look at every
        cell; everything else at the ``use`` cells only.
    :param pca_variance: the variance the first PCA keeps.
    :param pca_sample: the size of the first PCA's fit sample. Each batch
        contributes in proportion to its ``use`` cells.
    :param seed: the seed of the sample.
    :param components: passed on as in :func:`tvn_on_controls`.
    :param whiten_epsilon: as in :func:`tvn_on_controls`.
    :param coral_ridge: as in :func:`tvn_on_controls`.
    :param max_nonfinite: as in :func:`tvn_in_memory`.
    :returns: the fitted :class:`TVNModel`; apply it with
        :meth:`TVNModel.transform`, batch by batch.
    :raises ValueError: for an option out of range or no control cells.

    The batches are read three times: once for the column screen, once for
    the PCA sample, and once to project the control cells. Each batch is
    centred and scaled on all of its own cells before the sample is drawn,
    so the streamed fit differs from :func:`tvn_in_memory` in the PCA
    sample only. Batches with no control cells are left unwhitened.
    """
    from sklearn.decomposition import PCA

    _check_options(pca_variance, pca_sample, components, whiten_epsilon,
                   coral_ridge, max_nonfinite)
    batches = list(batches)
    nonfinite, total, medians = None, 0, []
    for batch in batches:
        values, _control, _use = read(batch)
        x = np.asarray(values, dtype=np.float32)
        counts, middle = np.zeros(x.shape[1], np.int64), np.full(x.shape[1], np.nan, np.float32)
        for j in range(x.shape[1]):
            finite = np.isfinite(x[:, j])
            counts[j] = len(x) - int(finite.sum())
            if finite.any():
                middle[j] = np.median(x[finite, j])
        nonfinite = counts if nonfinite is None else nonfinite + counts
        total += len(x)
        medians.append(middle)
    keep = nonfinite / max(total, 1) <= float(max_nonfinite)
    model = TVNModel(columns=np.flatnonzero(keep),
                     medians=np.nanmedian(np.vstack(medians), axis=0)[keep],
                     pca=None, control_mean=np.zeros(0), control_scale=np.zeros(0),
                     control_pca=None, batch_stats={}, coral={})
    sizes = [int(np.asarray(read(batch)[2], bool).sum()) for batch in batches]
    grand = max(sum(sizes), 1)
    rng = np.random.default_rng(seed)
    sample = []
    for batch, size in zip(batches, sizes):
        values, _control, use = read(batch)
        x = model.standardise(np.asarray(values)[np.asarray(use, bool)])
        take = min(int(round(int(pca_sample) * size / grand)), len(x))
        sample.append(x[rng.choice(len(x), take, replace=False)])
    sample = np.vstack(sample)
    sample_size = len(sample)
    model.pca = PCA(n_components=float(pca_variance), random_state=seed).fit(sample)
    del sample
    controls, control_batch = [], []
    for batch in batches:
        values, control, use = read(batch)
        use = np.asarray(use, bool)
        control = np.asarray(control, bool)[use]
        e = model.pca.transform(model.standardise(np.asarray(values)[use])).astype(np.float32)
        controls.append(e[control])
        control_batch.append(np.full(int(control.sum()), str(batch), dtype=object))
    nt = np.vstack(controls).astype(np.float64)
    nt_batch = np.concatenate(control_batch)
    if not len(nt):
        raise ValueError("TVN needs control cells; none are marked")
    skipped, d = _fit_control_stage(model, nt, nt_batch, components=components,
                                    whiten_epsilon=whiten_epsilon, coral_ridge=coral_ridge)
    model.info = {"mode": "streamed", "columns_kept": model.columns.tolist(),
                  "pca_components": int(model.pca.n_components_),
                  "pca_sample": int(sample_size),
                  "seed": int(seed), "axes": int(d), "coral_skipped": skipped}
    return model


def _fit_control_stage(model: "TVNModel", nt: np.ndarray, nt_batch: np.ndarray, *,
                       components: Components, whiten_epsilon: float,
                       coral_ridge: float) -> Tuple[list, int]:
    """Steps 4 and 5 of the streamed fit, from the control cells' first-PCA
    embedding: fills ``model``'s control centre, control PCA, whitening and
    CORAL, and returns the batches CORAL skipped and the axis count."""

    mean, scale = _column_mean_sd(nt, zero_sd="exact")
    model.control_mean, model.control_scale = mean.astype(nt.dtype), scale.astype(nt.dtype)
    if whiten_epsilon > 0:
        model.control_scale = np.sqrt(model.control_scale ** 2 + float(whiten_epsilon))
    nt = (nt - model.control_mean) / model.control_scale
    model.control_pca = _control_rotation(nt, components)
    nt = model.control_pca.transform(nt)
    names = np.unique(nt_batch)
    centres, spreads = batch_mean_sd(nt, np.arange(len(nt)), nt_batch, zero_sd="exact")
    for name in names:
        mean, spread = centres[name].astype(nt.dtype), spreads[name].astype(nt.dtype)
        scale = np.sqrt(spread ** 2 + float(whiten_epsilon)) if whiten_epsilon > 0 else spread
        model.batch_stats[str(name)] = (mean, scale)
    whitened = np.vstack([(nt[nt_batch == n] - model.batch_stats[str(n)][0])
                          / model.batch_stats[str(n)][1] for n in names])
    d = whitened.shape[1]
    ridge = float(coral_ridge) * np.eye(d)
    target = _matrix_power(np.cov(whitened, rowvar=False, ddof=1) + ridge, 0.5)
    skipped = []
    for name in names:
        v = (nt[nt_batch == name] - model.batch_stats[str(name)][0]) / model.batch_stats[str(name)][1]
        if len(v) < d:
            model.coral[str(name)] = None
            skipped.append(str(name))
            continue
        source = _matrix_power(np.cov(v, rowvar=False, ddof=1) + ridge, -0.5)
        if np.all(np.isfinite(source)):
            model.coral[str(name)] = source @ target
        else:
            model.coral[str(name)] = None
            skipped.append(str(name))
    return skipped, d


def tvn_profiles(cells: pd.DataFrame, embedding: np.ndarray, *, guide: str = "sgRNA",
                 gene: str = "gene", prefix: str = "PC_",
                 level: str = "guides") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Guide and gene profiles from per-cell TVN components.

    :param cells: one row per cell with the ``guide`` and ``gene`` columns,
        in the row order of ``embedding``.
    :param embedding: the TVN components, one row per cell.
    :param guide: the guide column.
    :param gene: the gene column.
    :param prefix: the component column prefix (``PC_0``, ``PC_1``, ...).
    :param level: ``'guides'`` or ``'cells'``, as in
        :func:`spacr.gene_measurement_compare.aggregate_genes`.
    :returns: ``(guides, genes)``: a guide is the median of its cells and a
        gene the median of its guides (or of its cells), as for robust z
        profiles.
    """
    from .gene_measurement_compare import aggregate_genes, aggregate_guides

    columns = [f"{prefix}{j}" for j in range(embedding.shape[1])]
    frame = pd.concat([cells[[guide, gene]].reset_index(drop=True),
                       pd.DataFrame(embedding, columns=columns)], axis=1)
    guides = aggregate_guides(frame, columns, guide=guide, gene=gene)
    return guides, aggregate_genes(guides, columns, level=level, cells=frame,
                                   gene=gene)


def gene_pair_cosines(profiles: pd.DataFrame, columns: Sequence[str],
                      key: str = "gene") -> pd.Series:
    """Cosine similarity of every pair of rows, keyed by the two names.

    :param profiles: one row per gene (or guide).
    :param columns: the profile columns.
    :param key: the name column.
    :returns: the upper-triangle cosines, indexed by ``(name_a, name_b)``
        in the table's row order. Two TVN fits can be compared by
        correlating the cosines they give for the same pairs.
    """
    x = profiles[list(columns)].to_numpy(float)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    upper = np.triu_indices(len(x), 1)
    names = profiles[key].to_numpy()
    index = pd.MultiIndex.from_arrays([names[upper[0]], names[upper[1]]])
    return pd.Series((x @ x.T)[upper], index=index)


def _tvn_setting(settings: Mapping[str, Any], key: str, name: str,
                 cast: Callable[[Any], Any]) -> Any:
    """One TVN option from its setting, or its default when unset.

    :param settings: the run settings.
    :param key: the setting, such as ``ops_tvn_seed``.
    :param name: the option's key in :data:`TVN_DEFAULTS`.
    :param cast: turns the setting's value into the option's type.
    :returns: the cast value, or the default for a missing or blank setting.
    """
    value = settings.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        return TVN_DEFAULTS[name]
    return cast(value)


def _tvn_components(value: Any) -> Union[int, float]:
    """The ``components`` option from a setting value.

    :param value: a number, or its text.
    :returns: an int count of components when at least 1, else the float
        share of variance to keep.
    """
    number = float(value)
    return int(number) if number >= 1 else number


def _read_well(well: Any, *, table_of: Mapping[Any, Tuple[int, np.ndarray]],
               cache: Dict[Any, np.ndarray], sources, read_columns,
               features: Sequence[str], rows: np.ndarray, offsets: np.ndarray,
               control: np.ndarray, use: np.ndarray
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One well's feature values for the streamed TVN, keeping one well cached.

    :param well: the well.
    :param table_of: per well, its cell table's index in ``sources`` and the
        mask of the design cells it holds.
    :param cache: holds the last well read; cleared before another is read.
    :param sources: ``(path, names, rows)`` per well's cell table.
    :param read_columns: ``read_columns(sources, columns)`` reads columns.
    :param features: the feature columns.
    :param rows: every design cell's row in the stacked tables.
    :param offsets: the first stacked row of each cell table, and the total.
    :param control: the control cells.
    :param use: the cells to profile.
    :returns: ``(values, control, use)`` for the well's design cells.
    """
    i, inside = table_of[well]
    if well not in cache:
        cache.clear()
        frame = read_columns([sources[i]], list(features))
        frame = frame.iloc[rows[inside] - offsets[i]]
        cache[well] = frame.to_numpy(np.float32)
        del frame
    return cache[well], control[inside], use[inside]


def tvn_options(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """TVN keyword arguments from ``ops_tvn_*`` settings.

    :param settings: read for ``ops_tvn_pca_sample``, ``ops_tvn_seed``,
        ``ops_tvn_components``, ``ops_tvn_whiten_epsilon`` and
        ``ops_well_statistics``.
    :returns: keyword arguments for :func:`tvn_in_memory`
        (``well_statistics`` is its alone; the streamed fit standardises
        each well itself); a missing or empty setting takes its
        default from :data:`TVN_DEFAULTS`.
    """
    return {"pca_sample": _tvn_setting(settings, "ops_tvn_pca_sample", "pca_sample", int),
            "seed": _tvn_setting(settings, "ops_tvn_seed", "seed", int),
            "components": _tvn_setting(settings, "ops_tvn_components", "components",
                                       _tvn_components),
            "whiten_epsilon": _tvn_setting(settings, "ops_tvn_whiten_epsilon",
                                           "whiten_epsilon", float),
            "well_statistics": _check_well_statistics(
                settings.get("ops_well_statistics") or "two_pass")}



#: Where the TVN can run: every cell at once, or one well at a time.
TVN_MODES = ("in_memory", "streamed")

#: The engines the aggregate phase's TVN tables can run on (``ops_tvn_engine``), the first the
#: default (item 1166b). ``'profiles'``: THE one TVN engine, :func:`cells_to_profiles` (the cell
#: PCA and :func:`tvn_on_controls`), the cells streamed by :func:`stream_store_wells`.
#: ``'legacy'``: the aggregate phase's engine before settings schema 1157
#: (:func:`_aggregate_tvn_legacy`: :func:`fit_tvn_streamed` or :func:`tvn_in_memory`), kept only so
#: older files replay their numbers.
TVN_ENGINES = ("profiles", "legacy")


def tvn_engine(settings: Mapping[str, Any]) -> str:
    """The aggregate phase's TVN engine (``ops_tvn_engine``; empty is ``'profiles'``).

    :param settings: the run's settings, read for ``ops_tvn_engine``.
    :returns: ``'profiles'`` or ``'legacy'`` (:data:`TVN_ENGINES`).
    :raises ValueError: for an unknown engine.
    """
    value = str(settings.get("ops_tvn_engine") or TVN_ENGINES[0]).strip().lower()
    if value not in TVN_ENGINES:
        raise ValueError(f"ops_tvn_engine must be one of {list(TVN_ENGINES)}; got {settings.get('ops_tvn_engine')!r}")
    return value


def _aggregate_tvn(sources, rows: np.ndarray, cells: pd.DataFrame, use: np.ndarray,
                   control: np.ndarray, features: Sequence[str],
                   settings: Mapping[str, Any], read_columns, block: int = 48,
                   fit: Optional[np.ndarray] = None
                   ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """TVN guide and gene tables for the OPS aggregate phase, on the engine ``ops_tvn_engine`` names.

    ``'profiles'`` (the default, item 1166b) runs :func:`_aggregate_tvn_profiles`, the one TVN
    engine every gene profile goes through; ``'legacy'`` runs :func:`_aggregate_tvn_legacy`, the
    engine before settings schema 1157, which files stamped before it replay. The arguments are
    those of :func:`_aggregate_tvn_legacy`; the profiles engine reads the cell tables by their paths
    (``sources``) and ignores ``read_columns`` and ``block``.

    :returns: ``(guides, genes, info)``; ``info["engine"]`` says which engine ran.
    """
    if tvn_engine(settings) == "legacy":
        if profile_pca_variance(settings) != TVN_DEFAULTS["pca_variance"]:
            raise ValueError(f"ops_profile_pca_variance {settings.get('ops_profile_pca_variance')!r} is an option "
                             "of the one TVN engine ('profiles'); the legacy engine (ops_tvn_engine='legacy') "
                             f"replays older files and keeps {TVN_DEFAULTS['pca_variance']}")
        if profile_pca_components(settings)["mode"] != "variance":
            raise ValueError(f"ops_profile_pca_components {settings.get('ops_profile_pca_components')!r} is an "
                             "option of the one TVN engine ('profiles'); the legacy engine "
                             "(ops_tvn_engine='legacy') replays older files and keeps the variance rule")
        guides, genes, info = _aggregate_tvn_legacy(sources, rows, cells, use, control, features, settings,
                                                    read_columns, block=block, fit=fit)
        return guides, genes, {**info, "engine": "legacy"}
    return _aggregate_tvn_profiles(sources, rows, cells, use, control, features, settings, fit=fit)


def _aggregate_tvn_profiles(sources, rows: np.ndarray, cells: pd.DataFrame, use: np.ndarray,
                            control: np.ndarray, features: Sequence[str], settings: Mapping[str, Any],
                            fit: Optional[np.ndarray] = None
                            ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """The aggregate phase's TVN tables from THE one TVN engine, :func:`cells_to_profiles` (item 1166b).

    The ``use`` cells are read from their cell tables by :func:`stream_store_wells` (keyed by
    ``site`` and ``label``, a block of rows at a time), cleaned over all wells together
    (``clean=True``: columns with 5 % or more missing dropped, the median filled in, constant
    columns dropped) and profiled by :func:`cells_to_profiles` with the run's profile recipe
    (:func:`resolve_profile_settings`), its whitening epsilon and per-well scaler: the same call,
    on the same cells and settings, as the profile phase's plate-wide clean. So the tables ARE what
    :func:`cells_to_profiles` gives for these cells (tests/test_one_tvn_engine_1166b.py checks the
    md5s).

    ``ops_tvn_mode`` ``'streamed'`` (the default) runs it out of core (item 1159): the wells and the
    embedding are ``.npy`` files in a new folder under ``ops_profile_scratch_dir`` (the system
    temporary folder when empty), deleted at the end; ``'in_memory'`` holds them in memory. The
    tables are identical either way. ``ops_nt_rows``, when set, chooses the non-targeting rows
    (``'barcode'`` or ``'pseudo'``) as the recipe's ``nt``; otherwise the recipe's
    ``ops_profile_nt_grouping`` does. Pseudo-genes are named ``<control_prefix>_pseudo_NN``
    (``cells_to_profiles`` ``pseudo_prefix``), so every control row keeps the control prefix
    the per-cell options and tests of the aggregate phase look for. A gene and a guide row aggregate as the recipe says
    (``ops_profile_aggregation``), and gene rows need more than ``ops_profile_min_cells`` cells.

    :param sources: ``(path, names, rows)`` per cell table (Parquet), in stacking order.
    :param rows: every design cell's row in the stacked tables.
    :param cells: the design cells: ``well``, ``site``, ``label``, ``sgRNA`` and ``gene``.
    :param use: the cells to profile.
    :param control: the control cells (from the design gene, before any ``ops_nt_rows`` renaming).
    :param features: the feature columns; those missing from a profiled table are left out
        (``info["features_missing"]``).
    :param settings: :func:`measure_tvn_settings`.
    :param fit: the cells the TVN is fitted on (``ops_tvn_fit_cells`` ``'interphase'``), or None: the
        control cells among them fit the TVN (``cells_to_profiles`` ``tvn_fit_column``), which is
        then applied to every ``use`` cell.
    :returns: ``(guides, genes, info)``; with ``_keep_embedding`` ``info`` also holds the profiled
        cells (``_cells``) and their TVN components (``_embedding``), row for row.
    :raises ValueError: for a recipe the plate-wide clean cannot follow (``knn`` impute, ``lof``),
        an unknown ``ops_nt_rows``, or cells without ``site`` and ``label``.
    """
    mode = str(settings.get("ops_tvn_mode") or "streamed").strip().lower()
    if mode not in TVN_MODES:
        raise ValueError(f"ops_tvn_mode must be one of {list(TVN_MODES)}; got {mode}")
    recipe = dict(settings.get("_profile_recipe") or resolve_profile_settings(settings)[0])
    nt_rows = str(settings.get("ops_nt_rows") or "").strip().lower()
    if nt_rows:
        if nt_rows not in ("barcode", "pseudo"):
            raise ValueError(f"ops_nt_rows must be barcode or pseudo; got {nt_rows!r}")
        recipe["nt"] = nt_rows
    for key, default in (("ops_tvn_pca_sample", PROFILE_PCA_SAMPLE), ("ops_tvn_seed", 0),
                         ("ops_tvn_components", None)):
        value = settings.get(key)
        if value is not None and value != "" and (default is None or float(value) != default):
            raise ValueError(f"{key} {value!r} is an option of the legacy TVN engine only: set "
                             f"ops_tvn_engine='legacy' to use it, or leave {key} at its default; the one TVN "
                             f"engine ('profiles') takes its PCA sample from the profile recipe "
                             f"(ops_profile_pca_sample) and keeps every TVN direction")
    if not _streams(recipe, "all", ()):
        raise ValueError("the aggregate phase's TVN tables clean every well's features together "
                         "(cells_to_profiles clean=True), which knn impute and the lof outlier filter cannot "
                         f"follow (recipe {settings.get('ops_profile_recipe') or 'rows'}: impute "
                         f"{recipe['impute']!r}, lof {recipe['lof']}): set ops_tvn_engine='legacy', or choose "
                         "a recipe without knn/lof (ops_profile_impute 'median', ops_profile_outlier_filter "
                         "'off'), or build these profiles in the profile phase (ops_profile_cells)")
    missing = [c for c in ("well", "site", "label", "sgRNA", "gene") if c not in cells]
    if missing:
        raise ValueError(f"the aggregate phase's TVN tables need the cell columns {missing}")
    epsilon = settings.get("ops_tvn_whiten_epsilon")
    epsilon = float(TVN_DEFAULTS["whiten_epsilon"] if epsilon is None or epsilon == "" else epsilon)
    prefix = str(settings.get("ops_control_prefix") or "nontargeting")
    min_cells = settings.get("ops_profile_min_cells")
    min_cells = 10 if min_cells is None or min_cells == "" else int(min_cells)
    well_statistics = _check_well_statistics(settings.get("ops_well_statistics") or "two_pass")
    order = np.argsort(rows, kind="stable")
    rows = np.asarray(rows)[order]
    use = np.asarray(use, bool)[order]
    control = np.asarray(control, bool)[order][use]
    fitted = None if fit is None else np.asarray(fit, bool)[order][use]
    chosen = cells.iloc[order][use].reset_index(drop=True)
    rows = rows[use]
    offsets = np.cumsum([0] + [int(s[2]) for s in sources])
    table = np.searchsorted(offsets, rows, side="right") - 1
    wells = chosen["well"].astype(str).to_numpy()
    plate = str(settings.get("plate") or "plate")
    keys: Dict[Tuple[str, str], pd.DataFrame] = {}
    parts: Dict[Tuple[str, str], List[str]] = {}
    for well in pd.unique(wells):
        here = wells == well
        parts[(plate, str(well))] = [str(sources[i][0]) for i in np.unique(table[here])]
        frame = chosen.loc[here, ["site", "label", "sgRNA"]].reset_index(drop=True)
        frame["gene"] = np.where(control[here], prefix, chosen.loc[here, "gene"].astype(str).to_numpy())
        if fitted is not None:
            frame["_tvn_fit"] = fitted[here]
        keys[(plate, str(well))] = frame
    used = np.unique(table)
    present = [str(c) for c in features if all(c in sources[i][1] for i in used)]
    profiled = pd.concat([chosen[wells == w] for w in pd.unique(wells)], ignore_index=True)
    root = settings.get("ops_profile_scratch_dir") or None
    scratch = None
    if mode == "streamed":
        if root:
            os.makedirs(str(root), exist_ok=True)
        scratch = tempfile.mkdtemp(prefix="spacr_tvn_wells_", dir=root)
    try:
        values, metas, _loaded = stream_store_wells(
            parts, present, scratch, gene_column="gene", guide_column="sgRNA", control_prefix=prefix,
            keys=keys, key_columns=("site", "label"), nonfinite_to_nan=True)
        genes, guides, made = cells_to_profiles(
            values, metas, recipe, whiten_epsilon=epsilon, control_prefix=prefix,
            control_guides=sorted(set(chosen.loc[control, "sgRNA"].astype(str))), min_cells=min_cells,
            keep_cells=bool(settings.get("_keep_embedding")), well_statistics=well_statistics,
            out_of_core=mode == "streamed", scratch_dir=scratch, clean=True,
            clean_memory_gb=clean_memory_budget(settings),
            tvn_fit_column=None if fitted is None else "_tvn_fit", pseudo_prefix=f"{prefix}_pseudo_",
            pca_variance=profile_pca_variance(settings), pca_components=profile_pca_components(settings))
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
    kept = made.pop("kept_cells")
    info: Dict[str, Any] = {
        "engine": "profiles", "mode": mode, "cells": int(len(chosen)), "pcs": made["pcs"],
        "axes": made["tvn_dims"], "recipe": recipe, "whiten_epsilon": epsilon,
        "well_statistics": well_statistics, "min_cells": min_cells, "features": len(present),
        "features_missing": [str(c) for c in features if str(c) not in set(present)],
        "columns_kept": made["clean"]["columns_kept"], "runtime": made["runtime"], "pca": made["pca"]}
    if fitted is not None:
        info["fitted_cells"] = int(fitted.sum())
    if settings.get("_keep_embedding"):
        guides_of = sorted(set(chosen.loc[control, "sgRNA"].astype(str)))
        profiled["gene"] = _profile_rows(pd.concat(metas, ignore_index=True), recipe, prefix, guides_of,
                                         f"{prefix}_pseudo_")[1]
        info["_cells"] = profiled
        info["_embedding"] = kept[0]
    return guides, genes, info


def _aggregate_tvn_legacy(sources, rows: np.ndarray, cells: pd.DataFrame, use: np.ndarray,
                          control: np.ndarray, features: Sequence[str],
                          settings: Mapping[str, Any], read_columns, block: int = 48,
                          fit: Optional[np.ndarray] = None
                          ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """LEGACY: the aggregate phase's TVN engine before settings schema 1157 (``ops_tvn_engine`` ``'legacy'``).

    Kept, unchanged, only so a file stamped before 1157 replays its numbers (settings schema row
    1157). It is a second TVN implementation (its own column screen and fill, PCA sample and, when
    streamed, its own control stage, :func:`fit_tvn_streamed`), whose tables cannot be reproduced
    through :func:`cells_to_profiles`; new runs use :func:`_aggregate_tvn_profiles`.

    :param sources: ``(path, names, rows)`` per well's cell table, in the
        order ``read_columns`` stacks them.
    :param rows: every design cell's row in the stacked tables.
    :param cells: the design cells, with ``well``, ``sgRNA`` and ``gene``.
    :param use: the cells to profile (interphase cells when the run pools
        interphase only).
    :param control: the control cells.
    :param features: the feature columns.
    :param settings: read for ``ops_tvn_mode``, ``ops_aggregate_level`` and
        the ``ops_tvn_*`` options (:func:`tvn_options`); with
        ``_keep_embedding`` the returned info also holds the profiled cells
        (``_cells``) and their components (``_embedding``).
    :param read_columns: ``read_columns(sources, columns)`` reads columns.
    :param block: columns read at a time by the in-memory mode.
    :param fit: the cells the TVN is fitted on, a subset of ``use`` (the
        interphase cells for ``ops_tvn_fit_cells`` ``'interphase'``); the
        fit is then applied to every ``use`` cell, each well centred and
        scaled on its ``fit`` cells. None fits on the ``use`` cells.
        Streamed mode only.
    :returns: ``(guides, genes, info)``.
    :raises ValueError: for an unknown mode, or ``fit`` in the in-memory
        mode.

    The cells are taken in the order of the cell tables, well by well, so
    the PCA sample is the same whichever order the joins left them in.
    """
    mode = str(settings.get("ops_tvn_mode") or "streamed").strip().lower()
    if mode not in TVN_MODES:
        raise ValueError(f"ops_tvn_mode must be one of {list(TVN_MODES)}; got {mode}")
    options = tvn_options(settings)
    order = np.argsort(rows, kind="stable")
    rows, use, control = rows[order], np.asarray(use, bool)[order], np.asarray(control, bool)[order]
    fitted = use if fit is None else np.asarray(fit, bool)[order] & use
    cells = cells.iloc[order].reset_index(drop=True)
    wells = cells["well"].astype(str).to_numpy()
    offsets = np.cumsum([0] + [int(s[2]) for s in sources])
    if fit is not None and mode == "in_memory":
        raise ValueError("a TVN fitted on some cells and applied to more (ops_tvn_fit_cells) needs "
                         "ops_tvn_mode streamed")
    if mode == "in_memory":
        picked = rows[use]
        x = np.empty((len(picked), len(features)), np.float32)
        for start in range(0, len(features), block):
            names = list(features[start:start + block])
            x[:, start:start + len(names)] = read_columns(sources, names).to_numpy(
                np.float32)[picked]
        embedding, info = tvn_in_memory(x, wells[use], control[use], copy=False, **options)
        del x
    else:
        table_of = {}
        for i, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
            inside = (rows >= start) & (rows < stop)
            if inside.any():
                table_of[wells[inside][0]] = (i, inside)
        names = [w for w in pd.unique(wells) if w in table_of]
        cache: Dict[str, np.ndarray] = {}
        read = partial(_read_well, table_of=table_of, cache=cache, sources=sources,
                       read_columns=read_columns, features=features, rows=rows,
                       offsets=offsets, control=control, use=use)
        model = fit_tvn_streamed(
            names, partial(read, use=fitted),
            **{k: v for k, v in options.items() if k != "well_statistics"})
        parts = []
        for well in names:
            values, _c, keep = read(well)
            reference = None if fit is None else fitted[table_of[well][1]][keep]
            parts.append(model.transform(values[keep], well, reference))
        cache.clear()
        index = np.concatenate([np.flatnonzero(table_of[w][1] & use) for w in names])
        embedding = np.empty((int(use.sum()), parts[0].shape[1]), np.float32)
        position = np.empty(len(cells), np.int64)
        position[np.flatnonzero(use)] = np.arange(int(use.sum()))
        embedding[position[index]] = np.vstack(parts)
        info = model.info
    guides, genes = tvn_profiles(cells.loc[use], embedding,
                                 level=str(settings.get("ops_aggregate_level")
                                           or "guides"))
    info = {**info, "options": options, "cells": int(use.sum())}
    if fit is not None:
        info["fitted_cells"] = int(fitted.sum())
    if settings.get("_keep_embedding"):
        info["_cells"] = cells.loc[use].reset_index(drop=True)
        info["_embedding"] = embedding
    return guides, genes, info


#: The base of every profile recipe of :func:`profile_cell_tables`: no
#: outlier filter, median imputation, the per-well standardised PCA, gene =
#: median of its guides, non-targeting guides pooled four at a time into
#: pseudo-genes, spaCR's TVN axes. The rows (:data:`PROFILE_ROWS`) and the
#: named recipe (:data:`PROFILE_PRESETS`, :data:`PRESET_RECIPE`) set it;
#: the default named recipe is :data:`DEFAULT_PROFILE_RECIPE` (item 1166).
PROFILE_RECIPE: Dict[str, Any] = {"lof": 0, "impute": "median", "pca": "c0", "agg": "guide", "nt": "pseudo",
                                  "tvn": "spacr"}

#: The channels whose mean intensities the outlier filter looks at.
PROFILE_CHANNELS = ("dapi", "gfp", "a594", "af750")

_RECIPE_CHOICES = {"lof": (0, 1), "impute": ("median", "knn"), "pca": ("c0", "brieflow"),
                   "agg": ("guide", "gene", "gene_trim"), "nt": ("pseudo", "barcode"),
                   "tvn": ("spacr", "brieflow")}

#: The share of a gene's (or guide's) cells cut from each end by the
#: ``gene_trim`` aggregation before the mean is taken.
PROFILE_TRIM_FRACTION = 0.1

#: The recipe rows, each its own setting: ``setting -> (recipe key,
#: {setting value: recipe value})``. The first value of each is the
#: default (item 1166: ``ops_profile_pca_sample`` ``'pooled_seed0'`` and
#: ``ops_profile_aggregation`` ``'cell_to_gene_trim'``).
#: The TVN whitening epsilon (``ops_tvn_whiten_epsilon``) and the per-well
#: scaler (``ops_well_statistics``) are rows too, read where they always
#: were.
PROFILE_ROWS: Dict[str, Tuple[str, Dict[str, Any]]] = {
    "ops_profile_impute": ("impute", {"median": "median", "knn": "knn"}),
    "ops_profile_outlier_filter": ("lof", {"off": 0, "lof_1pct": 1}),
    "ops_profile_pca_sample": ("pca", {"pooled_seed0": "brieflow", "per_well": "c0"}),
    "ops_profile_nt_grouping": ("nt", {"pooled": "pseudo", "per_barcode": "barcode"}),
    "ops_profile_aggregation": ("agg", {"cell_to_gene_trim": "gene_trim", "guide_then_gene": "guide",
                                        "cell_to_gene": "gene"}),
}

#: Named profile recipes ``ops_profile_recipe`` also accepts: presets that
#: set recipe rows (:data:`PROFILE_ROWS`, ``ops_tvn_whiten_epsilon``,
#: ``ops_well_statistics``); a row the user set keeps its value
#: (:func:`spacr.settings.fill_preset`, item 1051).
#: ``brieflow_aggregate`` is Brieflow's aggregate recipe (2e41c7f
#: ``filter``, ``align``, ``aggregate`` with ``agg_method`` median): gaps
#: filled by five nearest neighbours, the 1 % intensity outliers dropped,
#: the PCA keeping 99 % of the variance fitted on 100,000 pooled cells
#: drawn with seed 0, every non-targeting guide its own row, a gene the
#: median of all of its cells, TVN with no whitening epsilon and each well
#: standardised by scikit-learn's ``StandardScaler`` (``'legacy'``).
#: ``cell_tvn_nt`` (item 1166, THE DEFAULT, :data:`DEFAULT_PROFILE_RECIPE`):
#: the cell-level PCA fitted on 100,000 pooled cells drawn with seed 0, then
#: TVN on the non-targeting cells with each well as its batch and no
#: whitening epsilon (Brieflow's cell-level TVN, its axes found as Brieflow
#: finds them), on spaCR's FULL feature set, then a gene the 10 % trimmed
#: mean of its cells and a guide the same of its cells
#: (``ops_profile_aggregation`` ``'cell_to_gene_trim'``): exactly the
#: recipe Paper measured at parity with Brieflow (pca and tvn
#: ``'brieflow'``, agg ``'gene_trim'``, nt ``'pseudo'``, epsilon 0). The
#: cells (interphase, ``ops_profile_cell_state``), imputation, outlier
#: filter and NT pseudo-genes stay at their rows' defaults. The 1167
#: attribution: TVN on the controls is what closed the gap to Brieflow;
#: spaCR's extra features help.
#: ``legacy_median`` (item 1166) is the default before settings schema
#: 1156: the per-well standardised PCA, TVN with whitening epsilon 3 and
#: spaCR's axes, guide then gene medians, and the aggregate phase's TVN
#: tables on the legacy engine (``ops_tvn_engine`` ``'legacy'``, item
#: 1166b). It gives the pre-1166 profiles and aggregate-phase TVN tables
#: value for value, and files stamped before 1156 replay it.
PROFILE_PRESETS: Dict[str, Dict[str, Any]] = {
    "brieflow_aggregate": {"ops_profile_impute": "knn", "ops_profile_outlier_filter": "lof_1pct",
                           "ops_profile_pca_sample": "pooled_seed0", "ops_profile_nt_grouping": "per_barcode",
                           "ops_profile_aggregation": "cell_to_gene", "ops_tvn_whiten_epsilon": 0.0,
                           "ops_well_statistics": "legacy"},
    "cell_tvn_nt": {"ops_profile_pca_sample": "pooled_seed0", "ops_profile_aggregation": "cell_to_gene_trim",
                    "ops_tvn_whiten_epsilon": 0.0},
    "legacy_median": {"ops_profile_impute": "median", "ops_profile_outlier_filter": "off",
                      "ops_profile_pca_sample": "per_well", "ops_profile_nt_grouping": "pooled",
                      "ops_profile_aggregation": "guide_then_gene", "ops_tvn_whiten_epsilon": 3.0,
                      "ops_well_statistics": "two_pass", "ops_tvn_engine": "legacy"},
}

#: The recipe keys a named recipe sets that no row setting holds: the TVN
#: axes (``tvn``; ``'brieflow'`` and ``'spacr'`` find the same axes and
#: differ only in rounding, so they have no row of their own).
PRESET_RECIPE: Dict[str, Dict[str, Any]] = {
    "brieflow_aggregate": {},
    "cell_tvn_nt": {"tvn": "brieflow"},
    "legacy_median": {"tvn": "spacr"},
}

#: The named recipe an empty ``ops_profile_recipe`` resolves to (item 1166;
#: ``'legacy_median'`` before settings schema 1156).
DEFAULT_PROFILE_RECIPE = "cell_tvn_nt"

#: The named recipe that replays the default before item 1166.
LEGACY_PROFILE_RECIPE = "legacy_median"


def _check_recipe(recipe: Mapping[str, Any]) -> Dict[str, Any]:
    """``recipe`` with every choice checked."""
    for key, choices in _RECIPE_CHOICES.items():
        if recipe[key] not in choices:
            raise ValueError(f"ops_profile_recipe[{key!r}] must be one of {list(choices)}; got {recipe[key]!r}")
    return dict(recipe)


def _profile_preset(settings: Mapping[str, Any]) -> Tuple[Optional[str], Dict[str, Any]]:
    """The preset ``ops_profile_recipe`` names.

    :param settings: the settings.
    :returns: ``(name, values)``; ``(None, {})`` for a recipe given as a mapping.
    """
    name = profile_recipe_name(settings.get("ops_profile_recipe"))
    return name, ({} if name is None else PROFILE_PRESETS[name])


def resolve_profile_settings(settings: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The profile recipe of a run and its settings with any preset filled in.

    THE one function every gene-profile builder resolves its recipe with
    (the profile phase, :func:`profile_cell_tables`, and the aggregate
    phase's TVN tables, :func:`measure_tvn_settings`; item 1166).
    A named ``ops_profile_recipe`` (:data:`PROFILE_PRESETS`) fills the row
    settings the user did not set (:func:`spacr.settings.fill_preset`) and
    sets its :data:`PRESET_RECIPE` keys; an empty one is
    :data:`DEFAULT_PROFILE_RECIPE` (``'cell_tvn_nt'``, item 1166); a
    ``settings`` mapping without a record of the user's keys is the user's
    as given (:func:`spacr.settings.record_explicit_keys`, item 1150), so a
    row given at its default keeps it; then
    each row setting of :data:`PROFILE_ROWS` (its default when absent) gives
    its recipe choice; a mapping ``ops_profile_recipe`` (the older form, any
    :data:`PROFILE_RECIPE` keys) overrides the rows it names.

    :param settings: the run's settings.
    :returns: ``(recipe, settings)``; ``settings`` is a copy.
    :raises ValueError: for an unknown preset, row value, key or choice.
    """
    from .ops_settings import OPS_DEFAULTS
    from .settings import fill_preset, record_explicit_keys

    out = record_explicit_keys(dict(settings or {}))
    value = out.get("ops_profile_recipe")
    named: Dict[str, Any] = {}
    name = profile_recipe_name(value)
    if name is not None:
        preset = PROFILE_PRESETS[name]
        fill_preset(out, preset, {k: OPS_DEFAULTS.get(k) for k in preset}, name)
        named = PRESET_RECIPE[name]
        value = None
    recipe = {**PROFILE_RECIPE, **named}
    for setting, (key, choices) in PROFILE_ROWS.items():
        chosen = out.get(setting)
        chosen = next(iter(choices)) if chosen is None or chosen == "" else str(chosen).strip().lower()
        if chosen not in choices:
            raise ValueError(f"{setting} must be one of {list(choices)}; got {out.get(setting)!r}")
        recipe[key] = choices[chosen]
    unknown = set(value or {}) - set(PROFILE_RECIPE)
    if unknown:
        raise ValueError(f"ops_profile_recipe has unknown keys {sorted(unknown)}; use {list(PROFILE_RECIPE)}")
    recipe.update(value or {})
    return _check_recipe(recipe), out


#: The settings the aggregate phase's TVN tables read (:func:`_aggregate_tvn`).
MEASURE_TVN_KEYS = ("ops_tvn_engine", "ops_tvn_mode", "ops_tvn_pca_sample", "ops_tvn_seed", "ops_tvn_components",
                    "ops_tvn_whiten_epsilon", "ops_well_statistics", "ops_aggregate_level", "ops_nt_rows",
                    "ops_control_prefix", "ops_profile_min_cells", "ops_profile_scratch_dir", "plate",
                    "ops_profile_pca_variance", "ops_profile_pca_components")


def measure_tvn_settings(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """The TVN settings of the aggregate phase's TVN tables, resolved through the profile recipe (item 1166).

    The measured gene tables (``ops_profile_normalisation`` ``'tvn'``,
    :func:`spacr.ops_engine._ph_aggregate`) and the profile phase
    (:func:`profile_cell_tables`) resolve the named recipe with the one
    function, :func:`resolve_profile_settings`, so the recipe's whitening
    epsilon and per-well scaler reach both: the default ``cell_tvn_nt``
    whitens with no epsilon, as Brieflow's TVN does; ``legacy_median`` keeps
    epsilon 3; a value the user set keeps it.

    The one TVN engine (item 1166b, ``ops_tvn_engine`` ``'profiles'``) also takes the resolved
    recipe itself (``_profile_recipe``: PCA sample, TVN axes, aggregation, NT grouping), so the
    aggregate phase's TVN tables are what :func:`cells_to_profiles` gives for the same cells and
    settings; ``legacy_median`` and files stamped before schema 1157 run the legacy engine.

    :param settings: the run's settings.

    :returns: the :data:`MEASURE_TVN_KEYS` settings, ``ops_profile_recipe``
        the named recipe resolved (None for a mapping) and ``_profile_recipe``
        the resolved recipe.
    """
    recipe, resolved = resolve_profile_settings(settings)
    out = {key: resolved.get(key) for key in MEASURE_TVN_KEYS}
    if "ops_profile_clean_memory_gb" in resolved:
        out["ops_profile_clean_memory_gb"] = resolved["ops_profile_clean_memory_gb"]
    out["ops_tvn_engine"] = tvn_engine(resolved)
    out["ops_profile_recipe"] = profile_recipe_name(resolved.get("ops_profile_recipe"))
    out["_profile_recipe"] = recipe
    return out


def profile_recipe_name(value: Any) -> Optional[str]:
    """The named recipe an ``ops_profile_recipe`` value selects, or None for a mapping.

    :param value: the setting: None or empty (:data:`DEFAULT_PROFILE_RECIPE`,
        item 1166), a :data:`PROFILE_PRESETS` name (any case, outer spaces
        ignored) or a mapping of :data:`PROFILE_RECIPE` keys (None: the
        older form, built on :data:`PROFILE_RECIPE` and the rows alone).
    :returns: the lower-case name, or None for a mapping.
    :raises ValueError: for an unknown name.
    """
    if isinstance(value, Mapping):
        return None
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_PROFILE_RECIPE
    name = str(value).strip().lower()
    if name not in PROFILE_PRESETS:
        raise ValueError(f"ops_profile_recipe {value!r} is not a named recipe; use {list(PROFILE_PRESETS)} "
                         f"or a mapping of {list(PROFILE_RECIPE)}")
    return name


def profile_recipe(value: Union[None, str, Mapping[str, Any]] = None) -> Dict[str, Any]:
    """A profile recipe with its defaults filled in and checked.

    :param value: the name of a :data:`PROFILE_PRESETS` recipe (its rows,
        every other row at its default; None is
        :data:`DEFAULT_PROFILE_RECIPE`), or any of the
        :data:`PROFILE_RECIPE` keys. ``lof`` 1 drops
        the 1 % of cells a local outlier factor finds on the mean
        intensities; ``impute`` ``'knn'`` fills gaps by five nearest
        neighbours, as Brieflow does; ``pca`` ``'brieflow'`` fits the PCA on
        100,000 cells standardised by well with Brieflow's sampling; ``agg``
        ``'gene'`` takes the median of all of a gene's cells, and
        ``'gene_trim'`` their 10 % trimmed mean
        (:data:`PROFILE_TRIM_FRACTION` cut from each end,
        ``scipy.stats.trim_mean``; guide rows then take the same trimmed
        mean of their cells); ``nt`` ``'barcode'`` keeps each non-targeting
        guide as its own row; ``tvn`` ``'brieflow'`` finds the TVN control
        axes as Brieflow does (:func:`tvn_on_controls` ``rotation``
        ``'brieflow'``), which the Hybrid profile needs to match Brieflow's
        recipe value for value.
    :returns: the recipe.
    :raises ValueError: for an unknown key or choice.
    """
    return resolve_profile_settings({"ops_profile_recipe": value})[0]


def _knn_impute(features: pd.DataFrame, batch_size: int = 1000, sample_size: int = 10000) -> pd.DataFrame:
    """Fill gaps by five nearest neighbours in batches, as Brieflow's filter does.

    Each batch of rows with a gap is imputed together with a random sample
    of complete rows (``np.random.seed(42)``), on the columns that have gaps.
    """
    from sklearn.impute import KNNImputer

    gaps = features.columns[features.isna().any()].tolist()
    if not gaps:
        return features
    for column in gaps:
        if pd.api.types.is_integer_dtype(features[column]):
            features[column] = features[column].astype("float64")
    has_gap = features[gaps].isna().any(axis=1).to_numpy()
    gap_rows, full_rows = np.flatnonzero(has_gap), np.flatnonzero(~has_gap)
    positions = [features.columns.get_loc(c) for c in gaps]
    np.random.seed(42)
    for start in range(0, len(gap_rows), batch_size):
        batch = gap_rows[start:start + batch_size]
        sample = np.random.choice(full_rows, size=min(sample_size, len(full_rows)), replace=False)
        values = KNNImputer(n_neighbors=5).fit_transform(
            features.iloc[np.concatenate([batch, sample]), positions].to_numpy())
        features.iloc[batch, positions] = values[:len(batch)]
    return features


#: The clipped fraction above which a rescued seam cell's features are biased
#: (item 1181, ``ops_rescue_bias_threshold``). PROVISIONAL: the paper
#: session's calibration on plate A well A1 (tools/clipped_rescue_bias_1139g.py)
#: put the copy-vs-copy median relative difference of the core features at
#: 0.0373, which real rescues exceed once more than 0.041 of the moved mask is
#: clipped (95 % CI 0.036 to 0.047, n = 2,077 real rescues; simulated clips
#: give 0.068); 65 % of the real rescues lie above it.
RESCUE_BIAS_THRESHOLD = 0.041
#: The per-cell columns :func:`rescue_biased` reads, when a table has them.
RESCUE_BIAS_COLUMNS = ("owner_status", "rescue_clipped_fraction", "rescue_unclipped", "rescue_biased")


def rescue_bias_threshold(settings: Mapping[str, Any]) -> float:
    """``ops_rescue_bias_threshold``, checked (item 1181); empty is :data:`RESCUE_BIAS_THRESHOLD`.

    :param settings: the OPS settings.
    :returns: the threshold, a fraction in [0, 1].
    :raises ValueError: for a value that is not a number in [0, 1].
    """
    value = settings.get("ops_rescue_bias_threshold")
    if value is None or (isinstance(value, str) and not value.strip()):
        return RESCUE_BIAS_THRESHOLD
    try:
        cut = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"ops_rescue_bias_threshold must be a number in [0, 1]; got {value!r}") from None
    if not 0.0 <= cut <= 1.0:
        raise ValueError(f"ops_rescue_bias_threshold must lie in [0, 1]; got {value!r}")
    return cut


def rescue_biased(cells: pd.DataFrame, settings: Mapping[str, Any]) -> np.ndarray:
    """THE ``rescue_biased`` flag of every row (item 1181): a rescue whose clipped mask biases its features.

    True where the cell was rescued (``owner_status`` ``'rescued'``; a table
    without ``owner_status`` counts a recorded ``rescue_clipped_fraction`` as
    a rescue), its ``rescue_clipped_fraction`` (1 - rescued area / source
    area) is above :func:`rescue_bias_threshold`, and it was not rescued with
    its whole mask instead (``rescue_unclipped``, ``ops_rescue_max_clipped``).
    False for every other cell, and for every row of a table without
    ``rescue_clipped_fraction``. The flag only marks cells; the demotion of
    ``ops_rescue_max_clipped`` is separate and unchanged.

    :param cells: rows with any of :data:`RESCUE_BIAS_COLUMNS`.
    :param settings: read for ``ops_rescue_bias_threshold``.
    :returns: a boolean array, one value per row.
    """
    n = len(cells)
    if "rescue_clipped_fraction" not in cells.columns:
        if "rescue_biased" in cells.columns:
            return cells["rescue_biased"].fillna(False).to_numpy(bool)
        return np.zeros(n, bool)
    fraction = pd.to_numeric(cells["rescue_clipped_fraction"], errors="coerce").to_numpy(np.float64)
    if "owner_status" in cells.columns:
        rescued = cells["owner_status"].astype(object).eq("rescued").to_numpy(bool)
    else:
        rescued = np.isfinite(fraction)
    with np.errstate(invalid="ignore"):
        biased = rescued & np.isfinite(fraction) & (fraction > rescue_bias_threshold(settings))
    if "rescue_unclipped" in cells.columns:
        biased &= ~cells["rescue_unclipped"].fillna(False).to_numpy(bool)
    return biased


def profile_rescue_keep(cells: pd.DataFrame, settings: Mapping[str, Any]) -> np.ndarray:
    """THE profile-aggregation filter of biased rescues (item 1181): which rows a profile may use.

    Every row unless ``ops_profile_include_biased_rescues`` is off (the
    default since settings schema 1158) and :func:`rescue_biased` flags it.
    Used by every path that reduces cells to guide and gene profiles: the
    OPS aggregate phase (robust z and TVN tables, :func:`spacr.ops_engine.
    _ph_aggregate`) and the profile phase (:func:`profile_cell_tables`, per
    well and plate-wide). Measure has no seam rescue, so its cells carry no
    rescue columns and this keeps them all. Genotype calls, the funnel, the
    aggregate's cell table and every cell count keep the flagged cells.

    :param cells: the cells, one row each, with the rescue columns where
        the table has them.
    :param settings: the OPS settings.
    :returns: a boolean array, True for the rows to profile.
    """
    if settings.get("ops_profile_include_biased_rescues"):
        return np.ones(len(cells), bool)
    return ~rescue_biased(cells, settings)


#: ``profile_excluded_reason`` of a guide or gene row whose every cell is a
#: biased rescue (item 1181): it is counted but has no profile.
ALL_RESCUES_BIASED = "all_rescues_biased"


def _with_rows(table: pd.DataFrame, rows: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    """``table`` with ``rows`` appended (missing columns NaN), in key order when ``table`` was."""
    if rows.empty:
        return table
    ordered = len(table) < 2 or table[keys].apply(tuple, axis=1).is_monotonic_increasing
    dtypes = table.dtypes
    rows = rows.reindex(columns=table.columns)
    for name in rows.columns:
        if rows[name].isna().all() and pd.api.types.is_float_dtype(dtypes[name]):
            rows[name] = rows[name].astype(dtypes[name])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = pd.concat([table, rows], ignore_index=True)
    for name in ("n_cells", "n_cells_profiled", "mitotic_cells", "n_guides", "n_guides_profiled"):
        if name in out and pd.api.types.is_integer_dtype(dtypes.get(name, np.int64)):
            out[name] = out[name].fillna(0).astype(dtypes[name])
    if ordered:
        out = out.sort_values(keys, kind="mergesort").reset_index(drop=True)
    return out


def profiled_counts(guides, genes, excluded):
    """Guide and gene tables whose counts include the biased rescues (item 1181).

    THE one count rule of the aggregate phase (robust z and TVN tables) and
    the profile phase. The profiles leave out the rescued cells flagged
    ``rescue_biased`` (:func:`profile_rescue_keep`), but the counts never
    depend on that: ``n_cells`` (and ``mitotic_cells``, a guide's
    ``mitotic_fraction``, a gene's ``mitotic_index``) count every pooled
    genotyped cell, as before item 1181, and the new ``n_cells_profiled``
    (and ``mitotic_fraction_profiled`` / ``mitotic_index_profiled``) the
    cells the profile averages. A gene's ``n_guides`` counts all its guides
    with genotyped cells, as before item 1181, and ``n_guides_profiled``
    those with a profile. A guide whose every cell was left out keeps
    its row (``n_cells_profiled`` 0, profile features NaN,
    ``profile_excluded_reason`` :data:`ALL_RESCUES_BIASED`), and so does a
    gene all of whose guides are such rows; a gene's ``n_cells`` sums all
    cells of all its guides. The tables are returned unchanged when
    ``excluded`` is None (no rescue columns, or
    ``ops_profile_include_biased_rescues`` on).

    :param guides: the guide table (``guide``, ``gene``, ``n_cells``, ...).
    :param genes: the gene table (``gene``, ``n_cells``, ...).
    :param excluded: the left-out cells' ``guide``, ``gene`` and ``mitotic``, or None.
    :returns: ``(guides, genes)``.
    """
    if excluded is None or guides is None or "guide" not in guides:
        return guides, genes
    lost = excluded.assign(guide=excluded["guide"].astype(str), mitotic=excluded["mitotic"].astype(bool))
    by_guide = lost.groupby("guide", sort=True)
    cells_of, mitotic_of = by_guide.size(), by_guide["mitotic"].sum()
    gene_of = by_guide["gene"].first()
    guides = guides.copy()
    keys = guides["guide"].astype(str)
    add = keys.map(cells_of).fillna(0).astype(np.int64).to_numpy()
    add_mitotic = keys.map(mitotic_of).fillna(0).astype(np.int64).to_numpy()
    at = guides.columns.get_loc("n_cells") + 1
    guides.insert(at, "n_cells_profiled", guides["n_cells"].to_numpy())
    guides["n_cells"] = guides["n_cells"].to_numpy() + add
    mitotic = "mitotic_cells" in guides
    if mitotic:
        at = guides.columns.get_loc("mitotic_fraction") + 1
        guides.insert(at, "mitotic_fraction_profiled", guides["mitotic_fraction"].to_numpy())
        guides["mitotic_cells"] = guides["mitotic_cells"].to_numpy() + add_mitotic
        guides["mitotic_fraction"] = guides["mitotic_cells"] / guides["n_cells"]
    guides["profile_excluded_reason"] = pd.Series([None] * len(guides), dtype=object)
    absent = [g for g in cells_of.index if g not in set(keys)]
    rows = pd.DataFrame({"guide": absent, "gene": gene_of.reindex(absent).to_numpy(),
                         "n_cells": cells_of.reindex(absent).to_numpy(np.int64),
                         "n_cells_profiled": np.zeros(len(absent), np.int64),
                         "profile_excluded_reason": ALL_RESCUES_BIASED})
    if mitotic:
        rows["mitotic_cells"] = mitotic_of.reindex(absent).to_numpy(np.int64)
        rows["mitotic_fraction"] = rows["mitotic_cells"] / rows["n_cells"]
    guides = _with_rows(guides, rows, [c for c in ("guide", "gene") if c in guides])
    if genes is None or "n_cells" not in genes:
        return guides, genes
    lost_of = pd.DataFrame({"guide": guides["guide"].astype(str).to_numpy(),
                            "gene": guides["gene"].to_numpy()})
    lost_of["cells"] = lost_of["guide"].map(cells_of).fillna(0).astype(np.int64)
    lost_of["mitotic"] = lost_of["guide"].map(mitotic_of).fillna(0).astype(np.int64)
    per_gene = lost_of.groupby("gene").agg(cells=("cells", "sum"), mitotic=("mitotic", "sum"),
                                           guides=("guide", "size"))
    genes = genes.copy()
    gene_add = genes["gene"].map(per_gene["cells"]).fillna(0).astype(np.int64).to_numpy()
    at = genes.columns.get_loc("n_cells") + 1
    genes.insert(at, "n_cells_profiled", genes["n_cells"].to_numpy())
    genes["n_cells"] = genes["n_cells"].to_numpy() + gene_add
    if "n_guides" in genes:
        at = genes.columns.get_loc("n_guides") + 1
        genes.insert(at, "n_guides_profiled", genes["n_guides"].to_numpy())
        genes["n_guides"] = genes["gene"].map(per_gene["guides"]).fillna(
            genes["n_guides"]).to_numpy().astype(genes["n_guides_profiled"].dtype)
    mitotic = "mitotic_cells" in genes
    if mitotic:
        at = genes.columns.get_loc("mitotic_index") + 1
        genes.insert(at, "mitotic_index_profiled", genes["mitotic_index"].to_numpy())
        genes["mitotic_cells"] = genes["mitotic_cells"].to_numpy() + genes[
            "gene"].map(per_gene["mitotic"]).fillna(0).astype(np.int64).to_numpy()
        genes["mitotic_index"] = genes["mitotic_cells"] / genes["n_cells"]
    genes["profile_excluded_reason"] = pd.Series([None] * len(genes), dtype=object)
    empty = guides.groupby("gene")["n_cells_profiled"].sum()
    absent = [g for g in empty.index[empty.to_numpy() == 0] if g not in set(genes["gene"])]
    rows = pd.DataFrame({"gene": absent, "n_cells": per_gene["cells"].reindex(absent).to_numpy(np.int64),
                         "n_cells_profiled": np.zeros(len(absent), np.int64),
                         "profile_excluded_reason": ALL_RESCUES_BIASED})
    if "n_guides" in genes:
        rows["n_guides"] = per_gene["guides"].reindex(absent).to_numpy(np.int64)
        rows["n_guides_profiled"] = np.zeros(len(absent), np.int64)
    if mitotic:
        rows["mitotic_cells"] = per_gene["mitotic"].reindex(absent).to_numpy(np.int64)
        rows["mitotic_index"] = rows["mitotic_cells"] / rows["n_cells"]
    genes = _with_rows(genes, rows, ["gene"])
    return guides, genes


#: The cell states a profile can be built from (item 914), the first being
#: what every profile before it used: interphase by the stored DNA rule.
CELL_STATES = ("interphase_rule", "interphase_classifier", "mitotic_classifier", "all")


def cell_states(value: Any) -> List[str]:
    """The cell states ``ops_profile_cell_state`` asks for, checked.

    :param value: one state, a comma-separated string or a list; empty is
        ``'interphase_rule'``.
    :returns: the states in the order given.
    :raises ValueError: for an unknown state.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return [CELL_STATES[0]]
    states = [v.strip() for v in value.split(",")] if isinstance(value, str) else [str(v).strip() for v in value]
    unknown = [v for v in states if v not in CELL_STATES]
    if unknown or not states:
        raise ValueError(f"ops_profile_cell_state must name states of {list(CELL_STATES)}; got {unknown or value}")
    return states


def _state_keep(cells: pd.DataFrame, state: str, classifier: Optional[Mapping[str, Any]]) -> np.ndarray:
    """Which cells of one whole well belong to ``state``.

    The classifier is applied to the whole well before any row is dropped,
    because it normalises each feature by the well (robust z).
    """
    if state == "interphase_rule":
        return ~cells["mitotic"].to_numpy(bool)
    if state == "all":
        return np.ones(len(cells), bool)
    if classifier is None:
        raise ValueError(f"cell state {state} needs ops_mitotic_model, the trained mitotic classifier")
    from .ops_mitotic import predict_mitotic

    called = predict_mitotic(classifier, cells, probability=True).to_numpy() >= float(classifier["threshold"])
    return called if state == "mitotic_classifier" else ~called


def _profile_well(path: str, plate: str, well: str, features: Sequence[str], recipe: Mapping[str, Any],
                  columns: Optional[List[str]], control_prefix: str, state: str = "interphase_rule",
                  classifier: Optional[Mapping[str, Any]] = None, nuisance: Sequence[str] = (),
                  phase: Optional[str] = None, settings: Optional[Mapping[str, Any]] = None,
                  left_out: Optional[List[pd.DataFrame]] = None
                  ) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """One well's cells of one state, filtered and imputed, ready for the PCA.

    Cells outside ``state`` are dropped (by default the mitotic cells of
    the stored DNA rule; a classifier state calls every cell of the well
    with ``classifier`` first); non-finite values become gaps; columns with
    5 % or more gaps and cells with 1 % or more are dropped (Brieflow's
    ``missing_values_filter``); remaining gaps are imputed; with ``lof``
    the outlier filter runs; the columns are aligned to the first well's.
    With ``phase`` only the cells whose ``cell_cycle_stage`` (the cell-cycle phase joined to
    the cell table) is that phase stay, after the state filter and before the covariates and
    the aggregation. A table with the seam-rescue columns
    (:data:`RESCUE_BIAS_COLUMNS`) also loses its biased rescues unless
    ``settings`` include them (:func:`profile_rescue_keep`, item 1181),
    after the gap filter (which sees every cell); their ``guide``, ``gene``
    and ``mitotic`` are appended to ``left_out`` for :func:`profiled_counts`.

    :returns: ``(meta, values, columns)``: ``meta`` has ``plate``, ``well``,
        ``gene_symbol_0`` (control genes suffixed with their guide),
        ``cell_barcode_0`` and ``batch_values`` (plate_well); with
        ``nuisance`` also the ``nz_*`` covariate columns of
        :func:`nuisance_covariates`, which follow every row filter.
    """
    from .tabular import read_table, table_columns

    wanted = ["well", "sgRNA", "gene", "mitotic"] + list(features)
    if nuisance:
        wanted += [c for c in nuisance_source_columns(table_columns(path, canonicalise=False), nuisance)
                   if c not in wanted]
    if phase and "cell_cycle_stage" not in wanted:
        wanted.append("cell_cycle_stage")
    if classifier is not None and state not in ("interphase_rule", "all"):
        wanted += [c for c in classifier["features"] if c not in wanted]
        group = classifier.get("normalise_by")
        if group and group not in wanted:
            wanted.append(group)
    rescue = [c for c in RESCUE_BIAS_COLUMNS if c in set(table_columns(path, canonicalise=False))
              and c not in wanted]
    cells = read_table(path, canonicalise=False, report=None, columns=wanted + rescue)
    keep = _state_keep(cells, state, classifier)
    if phase:
        keep = keep & (cells["cell_cycle_stage"].astype(str).to_numpy() == phase)
    profiled = (profile_rescue_keep(cells, settings or {}) if rescue else np.ones(len(cells), bool))[keep]
    covariates = nuisance_covariates(cells, nuisance)[keep].reset_index(drop=True) if nuisance else None
    mitotic = cells["mitotic"].astype(bool).to_numpy()[keep]
    cells = cells[keep][["well", "sgRNA", "gene"] + list(features)].reset_index(drop=True)
    meta = pd.DataFrame({"plate": plate, "well": well, "gene_symbol_0": cells.gene.astype(str),
                         "cell_barcode_0": cells.sgRNA.astype(str)})
    if covariates is not None:
        meta = pd.concat([meta, covariates], axis=1)
    x = cells[list(features)].astype(np.float32).replace([np.inf, -np.inf], np.nan)
    del cells
    if x.isna().any().any():
        x = x.drop(columns=x.columns[x.isna().mean() >= 0.05].tolist())
        whole = (x.isna().sum(axis=1) / x.shape[1] < 0.01).to_numpy()
        x, meta, profiled, mitotic = x.loc[whole], meta.loc[whole], profiled[whole], mitotic[whole]
    if not profiled.all():
        if left_out is not None:
            lost = _label_controls(meta.loc[~profiled, ["plate", "well", "gene_symbol_0", "cell_barcode_0"]]
                                   .copy(), control_prefix)
            left_out.append(pd.DataFrame({"guide": lost["cell_barcode_0"].to_numpy(),
                                          "gene": lost["gene_symbol_0"].to_numpy(),
                                          "mitotic": mitotic[~profiled]}))
        x, meta = x.loc[profiled], meta.loc[profiled]
    elif left_out is not None and rescue:
        left_out.append(pd.DataFrame({"guide": [], "gene": [], "mitotic": []}))
    if x.isna().any().any():
        if recipe["impute"] == "knn":
            x = _knn_impute(x)
    if recipe["impute"] == "median":
        x = x.fillna(x.median())
    if recipe["lof"]:
        from sklearn.neighbors import LocalOutlierFactor

        from .resource_log import _user_workers

        intensity = [c for c in features if any(c.endswith(f"_{ch}_mean_intensity") for ch in PROFILE_CHANNELS)]
        inlier = LocalOutlierFactor(contamination=0.01, n_jobs=_user_workers((settings or {}).get('n_workers'), 2)).fit_predict(x[[c for c in intensity if c in x]])
        meta, x = meta[inlier == 1], x[inlier == 1]
    meta, x = meta.reset_index(drop=True), x.reset_index(drop=True)
    if columns is not None:
        x = x.reindex(columns=columns)
        x = x.fillna(x.median()).fillna(0.0)
    return (_label_controls(meta, control_prefix), np.require(x.to_numpy(), requirements="W"),
            list(x.columns))


def _label_controls(meta: pd.DataFrame, control_prefix: str, batch: str = "plate_well") -> pd.DataFrame:
    """The cell labels :func:`cells_to_profiles` reads, finished in place.

    THE one place a profile loader (:func:`_profile_well`,
    :func:`stream_store_wells` through :func:`metas_from_keys`) finishes its
    labels: ``batch_values`` is ``plate_well`` (``batch='plate_well'``) or
    the well (``batch='well'``), and every control cell's ``gene_symbol_0``
    is ``<control_prefix>_<guide>``: a bare control gene (``nontargeting``)
    gets ``_<guide>`` appended, a gene that already is
    ``<control_prefix>_<its own guide>`` is left as it is (item 1159d:
    appending again made ``nontargeting_<g>_<g>``, whose guide ``<g>_<g>``
    is in no pseudo-gene, so every such cell was dropped as
    ``nontargeting_drop``).

    :param meta: ``plate``, ``well``, ``gene_symbol_0`` and ``cell_barcode_0``.
    :param control_prefix: the control gene prefix.
    :param batch: ``'plate_well'`` or ``'well'``.
    :returns: ``meta``.
    """
    if batch == "plate_well":
        meta["batch_values"] = meta["plate"].astype(str) + "_" + meta["well"].astype(str)
    elif batch == "well":
        meta["batch_values"] = meta["well"].astype(str)
    else:
        raise ValueError(f"batch must be 'plate_well' or 'well'; got {batch!r}")
    gene = meta["gene_symbol_0"].astype(str)
    guide = meta["cell_barcode_0"].astype(str)
    control = gene.str.startswith(control_prefix) & (gene != str(control_prefix) + "_" + guide)
    meta.loc[control, "gene_symbol_0"] = gene[control] + "_" + guide[control]
    return meta


def metas_from_keys(frame: pd.DataFrame, plate: Any, well: Any, *, gene_column: str = "gene",
                    guide_column: str = "sgRNA", batch_column: str = "well",
                    control_prefix: str = "nontargeting", carry: Sequence[str] = ()) -> pd.DataFrame:
    """The label table :func:`cells_to_profiles` reads for one well's cells: THE contract.

    Column by column (item 1159d), the labels Paper's s13c script builds:

    * ``plate`` and ``well``: the well's;
    * ``gene_symbol_0`` <- ``frame[gene_column]``; a control gene (starting
      with ``control_prefix``) is ``<control_prefix>_<guide>``: a bare
      ``nontargeting`` gets ``_<guide>`` appended, ``nontargeting_<guide>``
      (as a keys frame of the genotype join gives it) is kept as it is;
    * ``cell_barcode_0`` <- ``frame[guide_column]`` (the guide);
    * ``batch_values`` <- ``batch_column``: ``'well'`` (the default, s13c's
      batch: the well name), ``'plate_well'`` (``<plate>_<well>``, what
      :func:`profile_cell_tables` uses, so wells of different plates stay
      apart), or the name of a column of ``frame`` (its values as text);
    * every column of ``carry``, as it is in ``frame``.

    The control pool of :func:`cells_to_profiles` (``control_guides``) is then
    the sorted ``cell_barcode_0`` of the cells whose ``gene_symbol_0`` starts
    with ``control_prefix``.

    :param frame: one row per cell, in the order of the matrix rows.
    :param plate: the plate.
    :param well: the well.
    :param gene_column: the gene of each cell.
    :param guide_column: the guide of each cell.
    :param batch_column: ``'well'``, ``'plate_well'`` or a column of ``frame``.
    :param control_prefix: the control gene prefix.
    :param carry: further columns of ``frame`` to keep.
    :returns: the label table, one row per row of ``frame``.
    :raises ValueError: when ``batch_column`` names no column of ``frame``.
    """
    meta = pd.DataFrame({"plate": str(plate), "well": str(well),
                         "gene_symbol_0": frame[gene_column].astype(str).to_numpy(),
                         "cell_barcode_0": frame[guide_column].astype(str).to_numpy()})
    for c in carry:
        if c not in meta:
            meta[c] = frame[c].to_numpy()
    if batch_column in ("well", "plate_well"):
        _label_controls(meta, str(control_prefix), batch_column)
    else:
        if batch_column not in frame:
            raise ValueError(f"batch_column {batch_column!r} is neither 'well', 'plate_well' nor a column "
                             f"of the cells")
        _label_controls(meta, str(control_prefix), "well")
        meta["batch_values"] = frame[batch_column].astype(str).to_numpy()
    return meta


#: Rows :func:`stream_store_wells` converts at a time: the store's own row group
#: (``spacr.store._ROW_GROUP_ROWS``), so its working memory is rows x features x about 12 bytes
#: (8,192 rows x 2,701 features: about 270 MB) whatever the well's size.
STREAM_ROWS = 8192


def store_well_parts(project: Any, table: str = "cells", wells: Optional[Sequence[Any]] = None
                     ) -> Dict[Tuple[str, str], List[str]]:
    """The registered Parquet parts of every well of a spaCR store table, in the store's order.

    :param project: a store project folder (or an open :class:`spacr.store.Store`).
    :param table: the table (object class), for example ``'cells'``.
    :param wells: the wells to list, as ``(plate, well)`` pairs or well names (every plate);
        None lists every well of the table.
    :returns: ``{(plate, well): [absolute part paths]}``, ordered by plate, well and path as
        the store's own views read them.
    :raises ValueError: when the table has no registered parts, or a well asked for has none.
    """
    from . import store as spacr_store
    from .store_seal import unseal

    if isinstance(project, spacr_store.Store) and table in getattr(project, "_sealed", ()):
        project = project.project
    if not isinstance(project, spacr_store.Store):
        unseal(project, [table])
    opened = project if isinstance(project, spacr_store.Store) else spacr_store.open(project)
    try:
        files = [f for f in opened._files if f["table_name"] == table and f["kind"] == "parquet"]
        root = opened.project
    finally:
        if opened is not project:
            opened.close()
    if not files:
        raise ValueError(f"store {root}: no registered parquet parts of table {table!r}")
    parts: Dict[Tuple[str, str], List[str]] = {}
    for f in sorted(files, key=lambda f: (str(f["plate"]), str(f["well"]), str(f["path"]))):
        parts.setdefault((str(f["plate"]), str(f["well"])), []).append(os.path.join(root, f["path"]))
    if wells is None:
        return parts
    chosen: Dict[Tuple[str, str], List[str]] = {}
    for want in wells:
        found = [k for k in parts if (k == tuple(map(str, want)) if isinstance(want, (tuple, list))
                                      else k[1] == str(want))]
        if not found:
            raise ValueError(f"store {root}: table {table!r} has no part for well {want!r}")
        for key in found:
            chosen[key] = parts[key]
    return chosen


def _well_sources(source: Any, wells: Optional[Sequence[Any]], table: str) -> Dict[Tuple[str, str], List[str]]:
    """``{(plate, well): [parquet paths]}`` of a store project or of a mapping, narrowed to ``wells``."""
    if not isinstance(source, Mapping):
        return store_well_parts(source, table, wells)
    parts = {(str(k[0]), str(k[1])): list(v) for k, v in source.items()}
    if wells is None:
        return parts
    keep = {tuple(map(str, w)) if isinstance(w, (tuple, list)) else str(w) for w in wells}
    return {k: v for k, v in parts.items() if k in keep or k[1] in keep}


def store_feature_columns(source: Any, *, table: str = "cells", wells: Optional[Sequence[Any]] = None
                          ) -> List[str]:
    """The float per-cell feature columns every well has, in the first well's order.

    The columns of :func:`spacr.ops_engine._ph_feature_columns` (compartment-
    prefixed, no positions or labels) whose Parquet type is floating, taken
    from every part of every well; a column is kept when all parts of all
    wells have it as a float, in the order of the first well's first part
    (the order Paper's s13c script uses: the first well's columns, filtered to
    those present in all wells).

    :param source: a store project or ``{(plate, well): [parquet paths]}``.
    :param table: the store table read when ``source`` is a project.
    :param wells: the wells, as for :func:`store_well_parts`.
    :returns: the column names.
    :raises ValueError: when no well is found.
    """
    import pyarrow.parquet as pq
    import pyarrow.types as types

    from .ops_engine import _ph_feature_columns

    parts = _well_sources(source, wells, table)
    if not parts:
        raise ValueError("store_feature_columns: no well to read")
    order: Optional[List[str]] = None
    common: Optional[set] = None
    for paths in parts.values():
        for path in paths:
            schema = pq.ParquetFile(path).schema_arrow
            floats = [f.name for f in schema if types.is_floating(f.type)]
            names = _ph_feature_columns(floats)
            if order is None:
                order = names
            common = set(names) if common is None else common & set(names)
    found = [c for c in (order or []) if c in (common or set())]
    _refuse_mixed_definitions(parts, found)
    return found


def _without_left_out(columns: Sequence[str], settings: Mapping[str, Any]) -> Tuple[List[str], List[str]]:
    """``(used, left_out)``: the columns a profile is made from and those it leaves out (item 1296).

    THE one rule of ``ops_profile_left_out_features``: the aggregate phase,
    the profile phase, the fusion with an embedding, the S arms of the
    embedder evaluations, the live preview and Measure's
    ``coarse_granularity`` selection step all choose their columns here. Only
    a builder that chooses its columns itself calls it; a caller that names
    its features, and a stored model or profile, keeps them all.

    :param columns: the candidate feature columns.
    :param settings: read for ``ops_profile_left_out_features``: a list of
        name patterns (:func:`fnmatch.fnmatchcase`) or their
        comma-separated text. A mapping without the key takes the default;
        None or an empty value leaves nothing out.
    :returns: two lists, each in the order of ``columns``.
    :raises ValueError: when the patterns leave no column of several.
    """
    from fnmatch import fnmatchcase

    from .ops_engine import _ph_names
    from .ops_settings import OPS_DEFAULTS

    patterns = _ph_names(settings.get("ops_profile_left_out_features",
                                      OPS_DEFAULTS["ops_profile_left_out_features"]))
    used: List[str] = []
    left_out: List[str] = []
    for column in columns:
        (left_out if any(fnmatchcase(str(column), p) for p in patterns) else used).append(column)
    if left_out and not used:
        raise ValueError(f"ops_profile_left_out_features {patterns} leaves no feature column for the profiles")
    return used, left_out


def _refuse_mixed_definitions(parts: Mapping[Tuple[str, str], Sequence[str]], features: Sequence[str]) -> None:
    """Refuse wells whose cells were measured with different feature definitions of a column used (item 1279),
    or of which only some have empty values where a shifted channel has no image (item 1291).

    :param parts: ``{(plate, well): [parquet paths]}``; a file that names no
        definitions holds the first.
    :param features: the feature columns the wells are pooled in.
    :raises spacr.measurement_schema.MixedFeatureDefinitionsError: naming the
        files, their definitions and the columns.
    """
    import pyarrow.parquet as pq

    from .measurement_schema import _require_one_feature_definition
    from .ops_engine import _ph_cells_definitions, _ph_require_one_coverage_rule

    held = _ph_cells_definitions([(path, pq.ParquetFile(path).schema_arrow.names)
                                  for paths in parts.values() for path in paths])
    _require_one_feature_definition(
        {f"{plate} {well} ({os.path.basename(path)})": held[path]
         for (plate, well), paths in parts.items() for path in paths}, features)
    _ph_require_one_coverage_rule({
        f"{plate} {well}": (_run_of_table(paths[0]), well)
        for (plate, well), paths in parts.items() if paths}, features)


def _run_of_table(path: str) -> str:
    """The run folder of a run table or of a part of its store, whichever layout it has."""
    folder = os.path.dirname(os.path.abspath(path))
    parent = folder
    while os.path.basename(parent):
        if os.path.basename(parent) == "measurements":
            return os.path.dirname(parent)
        parent = os.path.dirname(parent)
    return folder


def stream_store_wells(source: Any, features: Sequence[str], scratch_dir: Optional[str], *,
                       wells: Optional[Sequence[Any]] = None, table: str = "cells",
                       gene_column: str = "gene", guide_column: str = "sgRNA",
                       control_prefix: str = "nontargeting",
                       keys: Optional[Mapping[Any, pd.DataFrame]] = None,
                       key_columns: Sequence[str] = ("site", "label"),
                       row_filter: Optional[Callable[[pd.DataFrame], Any]] = None,
                       filter_columns: Sequence[str] = (), nonfinite_to_nan: bool = False,
                       row_block: int = STREAM_ROWS, batch_column: str = "well", carry: Sequence[str] = ()
                       ) -> Tuple[List[np.ndarray], List[pd.DataFrame], Dict[str, Any]]:
    """Stream the cells of every well from Parquet into one float32 matrix per well.

    THE loader of the plate-wide-clean profile path (item 1159c), in memory
    and out of core: what :func:`cells_to_profiles` reads with
    ``clean=True``, and what :func:`profile_cell_tables` uses with
    ``ops_profile_clean_scope='plate'``. Per well, two reads of its parts:

    1. the narrow columns (``gene_column``, ``guide_column``,
       ``filter_columns`` and, with ``keys``, ``key_columns``), a block of
       rows at a time, kept for the whole well: they choose the cells and
       their order (cell labels only, no features);
    2. the feature columns, ``row_block`` rows at a time (``pyarrow``
       batches, buffered, so not even a large row group is read whole),
       cast to float32 (the cast ``DataFrame.to_numpy(numpy.float32)``
       makes) and SCATTERED into the chosen cells' rows of the output; with
       ``scratch_dir`` the output is ``<scratch_dir>/well_<i>.npy``, flushed
       and its pages released after every block.

    The cells are chosen in this order:

    * ``keys`` (optional): per well a DataFrame of ``key_columns`` (for
      example ``site`` and ``label`` of the genotype-matched cells); ONLY
      those cells are returned, in the key frame's row order. Its other
      columns (for example the gene and guide of the genotype join) are
      carried into the labels and override the part's columns of the same
      name. A key missing from the parts, or given twice, raises;
    * ``row_filter`` (optional) is called ONCE per well with the chosen
      cells' narrow columns (key-frame columns included, plus ``plate`` and
      ``well`` when absent) and returns True for
      the cells to keep, so it may use a statistic of the whole well (for
      example ``lambda f: ~mitotic_calls(f, dna=..., area=...).to_numpy()``
      with :func:`spacr.gene_measurement_compare.mitotic_calls`, which
      normalises by ``well``).

    The working memory is ``row_block`` x features x about 12 bytes plus
    the narrow columns of one well, whatever the size of the well; with
    ``scratch_dir`` no well's features are ever in memory. Reading the same
    rows whole (``spacr.store.read_frame``, the same selection,
    ``to_numpy(numpy.float32)``) gives the same bytes, so the profiles are
    bit-identical (tests/test_store_streaming_loader_1159c.py).

    :param source: a spaCR store project (its registered parts of
        ``table``, :func:`store_well_parts`), or a mapping ``{(plate, well):
        [parquet paths]}`` (for example one ``raw_<well>.parquet`` cell
        table per well).
    :param features: the feature columns, in the order of the matrix columns
        (:func:`store_feature_columns` gives the float features every well has).
    :param scratch_dir: the folder the ``.npy`` files are written to (created;
        the files are the caller's to delete), or None for in-memory arrays.
    :param wells: the wells, as for :func:`store_well_parts`; None takes all.
    :param table: the store table read when ``source`` is a project.
    :param gene_column: the gene of each cell.
    :param guide_column: the guide (barcode) of each cell.
    :param control_prefix: genes starting with it are controls; their
        ``gene_symbol_0`` gets the guide appended (:func:`_label_controls`).
    :param keys: ``{(plate, well) or well: DataFrame}`` of the cells to return, as above.
    :param key_columns: the columns that identify a cell within a well.
    :param row_filter: the whole-well filter, as above; None keeps every cell.
    :param filter_columns: further part columns ``row_filter`` reads.
    :param nonfinite_to_nan: write infinite values as NaN (the cell-table
        filter of :func:`_profile_well` does).
    :param row_block: rows converted at a time.
    :param batch_column: the TVN batch of each cell (``batch_values``):
        ``'well'`` (the default, s13c's), ``'plate_well'``, or a column of the
        key frame or the parts. The labels follow :func:`metas_from_keys`
        column by column; ``'well'`` refuses wells of the same name on
        different plates.
    :param carry: further part columns read with the labels and kept, as
        they are, in each well's label table (for example ``site`` and
        ``label``, which say which cell each row is; item 1200). With no
        ``features`` (an empty list) only these labels are read and every
        matrix has no column.
    :returns: ``(values, metas, record)``: one float32 matrix (a read-only
        memory map with ``scratch_dir``) and one label table (``plate``,
        ``well``, ``gene_symbol_0``, ``cell_barcode_0``, ``batch_values``
        and the key frame's other columns) per well with any cell kept, and
        ``record`` with ``wells``, ``cells`` (per well), ``features``,
        ``paths`` and ``empty_wells`` (wells left out because no cell was kept).
    :raises ValueError: when a part lacks a feature, label, filter or key
        column (all are named), keys are missing (counted) or repeated, a
        well of ``keys`` has no parts, or no well has a cell.
    """
    import pyarrow.parquet as pq

    parts = _well_sources(source, wells, table)
    features = [str(c) for c in features]
    key_columns = [str(c) for c in key_columns]
    if batch_column == "well" and len({w for _, w in parts}) < len(parts):
        raise ValueError("stream_store_wells: batch_column 'well' would join wells of the same name on "
                         "different plates into one batch; use batch_column='plate_well'")
    chosen_keys: Dict[Tuple[str, str], pd.DataFrame] = {}
    if keys is not None:
        for want, frame in keys.items():
            found = [k for k in parts if (k == tuple(map(str, want)) if isinstance(want, (tuple, list))
                                          else k[1] == str(want))]
            if len(found) != 1:
                raise ValueError(f"stream_store_wells: keys for well {want!r} match {len(found)} wells of the source")
            absent = [c for c in key_columns if c not in frame.columns]
            if absent:
                raise ValueError(f"stream_store_wells: the key frame of {want!r} has no column {absent}")
            chosen_keys[found[0]] = frame.reset_index(drop=True)
        parts = {k: v for k, v in parts.items() if k in chosen_keys}
    _refuse_mixed_definitions(parts, features)
    step = max(int(row_block), 1)

    def batches(path: str, columns: List[str]):
        """``path`` read ``step`` rows at a time, buffered (a row group is never read whole)."""
        handle = pq.ParquetFile(path, buffer_size=1 << 20, pre_buffer=False)
        return handle.iter_batches(batch_size=step, columns=columns, use_threads=False)

    if scratch_dir is not None:
        os.makedirs(scratch_dir, exist_ok=True)
    values: List[np.ndarray] = []
    metas: List[pd.DataFrame] = []
    record: Dict[str, Any] = {"wells": [], "cells": [], "features": len(features), "paths": [],
                              "empty_wells": []}
    for (plate, well), paths in parts.items():
        given = chosen_keys.get((plate, well))
        carried = [c for c in (given.columns if given is not None else []) if c not in key_columns]
        narrow = list(dict.fromkeys(
            ([c for c in (gene_column, guide_column) if c not in carried])
            + [c for c in filter_columns if c not in carried] + (key_columns if given is not None else [])
            + ([batch_column] if batch_column not in ("well", "plate_well", *carried) else [])
            + [str(c) for c in carry if c not in carried]))
        for path in paths:
            have = set(pq.ParquetFile(path).schema_arrow.names)
            missing = [c for c in narrow + features if c not in have]
            if missing:
                raise ValueError(f"stream_store_wells: {path} has no column {missing[:10]}"
                                 f"{' (and %d more)' % (len(missing) - 10) if len(missing) > 10 else ''}")
        blocks = [batch.to_pandas() for path in paths for batch in batches(path, narrow)]
        frame = (pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame(columns=narrow))
        del blocks
        rows_in = len(frame)
        if given is not None:
            frame["_row"] = np.arange(rows_in)
            if frame.duplicated(key_columns).any():
                raise ValueError(f"stream_store_wells: {plate} {well}: the parts repeat a key of {key_columns}")
            if given.duplicated(key_columns).any():
                raise ValueError(f"stream_store_wells: {plate} {well}: the key frame repeats "
                                 f"{int(given.duplicated(key_columns).sum())} keys")
            joined = given.merge(frame.drop(columns=[c for c in carried if c in frame]), on=key_columns,
                                 how="left", sort=False, validate="one_to_one")
            lost = int(joined["_row"].isna().sum())
            if lost:
                raise ValueError(f"stream_store_wells: {plate} {well}: {lost} of {len(given)} keys are not in "
                                 f"the parts")
            frame = joined
            source_rows = joined.pop("_row").to_numpy(np.int64)
        else:
            source_rows = np.arange(rows_in)
        if row_filter is not None:
            for name, value in (("plate", plate), ("well", well)):
                if name not in frame:
                    frame[name] = str(value)
            keep = np.asarray(row_filter(frame), bool)
            frame, source_rows = frame[keep].reset_index(drop=True), source_rows[keep]
        n = len(frame)
        if not n:
            record["empty_wells"].append([plate, well])
            continue
        position = np.full(rows_in, -1, np.int64)
        position[source_rows] = np.arange(n)
        target = None if scratch_dir is None else os.path.join(scratch_dir, f"well_{len(values):04d}.npy")
        out = (np.empty((n, len(features)), np.float32) if target is None else
               np.lib.format.open_memmap(target, mode="w+", dtype=np.float32, shape=(n, len(features))))
        read, written = (0, 0) if features else (rows_in, n)
        for path in (paths if features else []):
            for batch in batches(path, features):
                rows = batch.num_rows
                where = position[read:read + rows]
                read += rows
                take = where >= 0
                if not take.any():
                    continue
                block = np.empty((rows, len(features)), np.float32)
                for j, name in enumerate(features):
                    block[:, j] = batch.column(name).to_numpy(zero_copy_only=False)
                if not take.all():
                    block = block[take]
                if nonfinite_to_nan:
                    block[~np.isfinite(block)] = np.nan
                to = where[take]
                if len(to) and int(to[-1]) - int(to[0]) == len(to) - 1 and bool((np.diff(to) == 1).all()):
                    out[int(to[0]):int(to[-1]) + 1] = block
                else:
                    out[to] = block
                written += len(block)
                if target is not None:
                    out.flush()
                    _drop_pages(out)
                del batch, block
        if read != rows_in or written != n:
            raise ValueError(f"stream_store_wells: {plate} {well} changed while it was read")
        if target is not None:
            del out
            out = np.load(target, mmap_mode="r")
        values.append(out)
        metas.append(metas_from_keys(
            frame, plate, well, gene_column=gene_column, guide_column=guide_column, batch_column=batch_column,
            control_prefix=control_prefix,
            carry=list(dict.fromkeys([c for c in carried if c not in (gene_column, guide_column)]
                                     + [str(c) for c in carry]))))
        record["wells"].append([plate, well])
        record["cells"].append(n)
        record["paths"].append(target)
    if not values:
        raise ValueError("stream_store_wells: no well has a cell to profile")
    return values, metas, record


def _project_float32(pca, x: np.ndarray, rows: int = 50000) -> np.ndarray:
    """``pca.transform(x)`` in row chunks into a preallocated float32 array."""
    out = np.empty((len(x), pca.n_components_), dtype=np.float32)
    for start in range(0, len(x), rows):
        out[start:start + rows] = pca.transform(x[start:start + rows])
    return out


#: Cells the per-cell PCA of the profile path is fitted on (pooled for ``'brieflow'``, split by
#: well size for ``'c0'``).
PROFILE_PCA_SAMPLE = 100000


def profile_pca_variance(settings: Mapping[str, Any]) -> float:
    """The share of variance the per-cell PCA of the gene profiles keeps (``ops_profile_pca_variance``, item 1174).

    Read by :func:`_profile_embedding` (in memory and out of core, both
    PCA recipes), so by :func:`cells_to_profiles`, the profile phase and
    the aggregate phase's TVN tables on the one TVN engine. The legacy
    engine keeps :data:`TVN_DEFAULTS` ``pca_variance``.

    :param settings: read for ``ops_profile_pca_variance``; None or empty
        is its ``OPS_DEFAULTS`` value, 0.99.
    :returns: the share, a float strictly between 0 and 1.
    :raises ValueError: for a value outside (0, 1) or not a number.
    """
    from .ops_settings import OPS_DEFAULTS

    value = settings.get("ops_profile_pca_variance")
    if value is None or value == "":
        value = OPS_DEFAULTS["ops_profile_pca_variance"]
    try:
        share = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"ops_profile_pca_variance must be a number between 0 and 1; got {value!r}") from None
    if not 0 < share < 1:
        raise ValueError(f"ops_profile_pca_variance must be strictly between 0 and 1 (a share of the variance); "
                         f"got {value!r}")
    return share


#: How :func:`profile_pca_components` can choose the number of principal components (item 1205).
PCA_COMPONENT_MODES = ("variance", "fixed", "capped", "grid", "capped_grid")

#: Targeting genes :func:`guide_agreement` scores at most (a seeded sample of the genes with two or
#: more guides), so one grid step stays seconds long on a genome-wide screen.
GUIDE_AGREEMENT_GENES = 2000


def _whole_number(value: Any, what: str) -> int:
    """``value`` as a component count of 1 or more, refused with ``what`` in the message otherwise."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{what} must be a whole number of components; got {value!r}")
    try:
        number = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a whole number of components; got {value!r}") from None
    if not np.isfinite(number) or number != int(number) or number < 1:
        raise ValueError(f"{what} must be a whole number of components, 1 or more; got {value!r}")
    return int(number)


def profile_pca_components(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """How many components the per-cell PCA of the gene profiles keeps (``ops_profile_pca_components``, item 1205).

    THE one reading of the setting, for the profile phase, the aggregate
    phase TVN tables (one TVN engine) and
    :func:`spacr.ops_embedding_profiles.profile_from_embedding`; it is
    passed to :func:`cells_to_profiles` as ``pca_components``. The value
    can be:

    * empty (None, ``''`` or ``'variance'``, the default): keep
      ``ops_profile_pca_variance`` of the variance (:func:`profile_pca_variance`),
      the behaviour before item 1205;
    * a share between 0 and 1 (a float such as 0.95): keep that share of
      the variance;
    * a whole number K (126, or ``'126'``): keep exactly K components
      (fewer only when the PCA sample has fewer);
    * ``'up to K'`` (or ``'<=K'``): the variance rule, but at most K
      components;
    * two or more whole numbers (a list, or ``'64, 128, 256'``): profile at
      each count and keep the one whose guides agree best
      (:func:`guide_agreement`), the way a tuned grid chooses it;
    * ``'up to'`` two or more whole numbers (``'up to 64, 128, 256'``,
      ``'capped_grid'``): the variance rule while it needs no more than the
      largest count, else the grid of those counts, so only an input that
      needs many components (a wide embedding) is tuned.

    :param settings: read for ``ops_profile_pca_components`` and ``ops_profile_pca_variance``.
    :returns: ``{"mode", "k", "grid", "variance", "requested"}``: ``mode``
        one of :data:`PCA_COMPONENT_MODES`; ``k`` the count (``'fixed'``,
        ``'capped'``) or None; ``grid`` the sorted counts (``'grid'``) or
        None; ``variance`` the share the variance rule uses; ``requested``
        the value as given.
    :raises ValueError: for a value none of these forms reads.
    """
    value = settings.get("ops_profile_pca_components")
    share = profile_pca_variance(settings)
    if isinstance(value, Mapping) and value.get("mode") in PCA_COMPONENT_MODES:
        return {"mode": value["mode"], "k": value.get("k"), "grid": value.get("grid"),
                "variance": float(value.get("variance", share)), "requested": value.get("requested")}
    made = {"mode": "variance", "k": None, "grid": None, "variance": share, "requested": value}
    what = "ops_profile_pca_components"
    if value is None or (isinstance(value, str) and value.strip().lower() in ("", "variance")):
        return made
    capped = False
    if isinstance(value, str):
        text = value.strip().lower()
        for start in ("up to", "<="):
            if text.startswith(start):
                capped, value = True, text[len(start):]
                if "," not in value:
                    return {**made, "mode": "capped", "k": _whole_number(value, f"{what} ('up to K')")}
    if isinstance(value, (list, tuple, np.ndarray)) or (isinstance(value, str) and "," in value):
        items = value.split(",") if isinstance(value, str) else list(value)
        grid = sorted({_whole_number(item, f"{what} (each count of a grid)") for item in items if str(item).strip()})
        if len(grid) < 2:
            raise ValueError(f"{what} as a grid needs two or more different counts; got {value!r}")
        return {**made, "mode": "capped_grid" if capped else "grid", "grid": tuple(grid)}
    if isinstance(value, (float, np.floating)) and 0 < float(value) < 1:
        return {**made, "variance": float(value)}
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            raise ValueError(f"{what} must be empty, a share between 0 and 1, a whole number K, 'up to K' or "
                             f"a list of whole numbers; got {value!r}") from None
        if 0 < number < 1:
            return {**made, "variance": number}
    return {**made, "mode": "fixed", "k": _whole_number(value, what)}


def _pca_choice(pca_components: Any, pca_variance: Optional[float]) -> Dict[str, Any]:
    """The :func:`profile_pca_components` choice of an argument pair ``pca_components`` / ``pca_variance``."""
    return profile_pca_components({"ops_profile_pca_variance": pca_variance,
                                   "ops_profile_pca_components": pca_components})


def _fit_profile_pca(sample: np.ndarray, choice: Mapping[str, Any], record: Optional[Dict[str, Any]],
                     **options: Any):
    """THE per-cell PCA fit of the gene profiles, keeping the components ``choice`` asks for (item 1205).

    The ``'variance'``, ``'capped'`` and ``'capped_grid'`` modes fit
    ``PCA(n_components=share)`` exactly as before item 1205, so where the
    cap does not bite the output is unchanged bit for bit; past the cap
    they keep the first components of that fit: ``'capped'`` the smaller of
    ``k`` and the count of the variance rule, ``'capped_grid'`` the largest
    count of the grid (then compared as ``'grid'``). ``'fixed'`` and ``'grid'``
    fit every component with the same solver (scikit-learn chooses it the
    same way for no count as for a share) and keep ``k``, or the largest
    count of the grid (each count is then the first columns of that projection).

    :param sample: the centred and scaled cells the PCA is fitted on.
    :param choice: a :func:`profile_pca_components` result.
    :param record: None, or a dict filled with ``k``, ``variance_explained``
        (the share of the sample variance the kept components explain),
        ``variance_rule_k`` (the count the variance rule gives),
        ``components_available`` (None where the share was fitted),
        ``grid_used`` (whether the counts of a grid are to be compared) and
        ``_explained`` (the variance share of each kept component).
    :param options: further :class:`sklearn.decomposition.PCA` arguments (``random_state``).
    :returns: the fitted PCA, holding the kept components.
    """
    from sklearn.decomposition import PCA

    if choice["mode"] in ("variance", "capped", "capped_grid"):
        pca = PCA(n_components=choice["variance"], **options).fit(sample)
        rule = int(pca.n_components_)
        widest = max(choice["grid"] or (rule,))
        grid_used = choice["mode"] == "capped_grid" and rule > widest
        k = {"variance": rule, "capped": min(int(choice["k"] or rule), rule),
             "capped_grid": widest if grid_used else rule}[choice["mode"]]
        explained = np.asarray(pca.explained_variance_ratio_, np.float64)
        if k < rule:
            _keep_components(pca, k)
        available = None
    else:
        pca = PCA(n_components=None, **options).fit(sample)
        explained = np.asarray(pca.explained_variance_ratio_, np.float64)
        available = len(explained)
        rule = min(int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), choice["variance"],
                                       side="right") + 1), available)
        grid_used = choice["mode"] == "grid"
        k = max(1, min(int(choice["k"] if choice["mode"] == "fixed" else max(choice["grid"])), available))
        _keep_components(pca, k)
    if record is not None:
        record.update({"k": k, "variance_explained": float(explained[:k].sum()), "variance_rule_k": rule,
                       "components_available": available, "grid_used": grid_used, "_explained": explained[:k]})
    return pca


def _keep_components(pca, k: int) -> None:
    """Keep the first ``k`` components of a fitted PCA (its transform then gives those ``k`` columns)."""
    every = np.asarray(pca.explained_variance_)
    pca.noise_variance_ = float(every[k:].mean()) if k < len(every) else 0.0
    pca.components_ = np.ascontiguousarray(pca.components_[:k])
    pca.explained_variance_ = np.ascontiguousarray(every[:k])
    pca.explained_variance_ratio_ = np.ascontiguousarray(pca.explained_variance_ratio_[:k])
    pca.singular_values_ = np.ascontiguousarray(pca.singular_values_[:k])
    pca.n_components_ = k
    pca.n_components = k


def guide_agreement(guides: pd.DataFrame, pcs: Sequence[str], control_prefix: str = "nontargeting", *,
                    max_genes: int = GUIDE_AGREEMENT_GENES, seed: int = 0, block: int = 512) -> float:
    """How well two guides of one gene find each other among the guides of other genes (item 1205).

    For every guide of a targeting gene with two or more guides, the
    cosine to its sibling guides (their mean) is ranked against its
    cosines to the guides of every other gene; the score is the mean
    share of other-gene guides it beats (0.5 is chance, 1 is every sibling
    closer than every other gene). Ranks, not cosines, so the score is
    comparable across component counts, and no reference set (CORUM,
    STRING) is read, so a count chosen on it is not tuned on the pairs a
    benchmark scores. The criterion of the ``'grid'`` mode of
    :func:`profile_pca_components`.

    :param guides: guide rows with ``gene`` and the ``pcs`` columns.
    :param pcs: the profile columns.
    :param control_prefix: genes starting with it (and ``NTpseudo``) are left out.
    :param max_genes: at most this many genes are scored (a sample drawn with ``seed``).
    :param seed: the sample seed.
    :param block: guides compared at a time.
    :returns: the score, NaN when no gene has two scorable guides.
    """
    genes = guides["gene"].astype(str)
    rows = guides[pcs].to_numpy(np.float64)
    usable = (~genes.str.lower().str.startswith((str(control_prefix).lower(), "ntpseudo"))).to_numpy(copy=True)
    usable &= np.isfinite(rows).all(axis=1) & (np.linalg.norm(rows, axis=1) > 0)
    counts = genes[usable].value_counts()
    chosen = counts.index[counts >= 2].to_numpy()
    if len(chosen) > max_genes:
        chosen = np.random.default_rng(seed).choice(np.sort(chosen), max_genes, replace=False)
    keep = usable & genes.isin(set(chosen)).to_numpy()
    if not keep.any():
        return float("nan")
    names = genes[keep].to_numpy()
    unit = rows[keep] / np.linalg.norm(rows[keep], axis=1, keepdims=True)
    scores = np.empty(len(unit))
    for start in range(0, len(unit), block):
        similarity = unit[start:start + block] @ unit.T
        same = names[start:start + block, None] == names[None, :]
        own = np.zeros_like(same)
        own[np.arange(len(same)), np.arange(start, start + len(same))] = True
        sibling = same & ~own
        target = (similarity * sibling).sum(axis=1) / sibling.sum(axis=1)
        other = ~same
        scores[start:start + block] = ((similarity < target[:, None]) & other).sum(axis=1) / other.sum(axis=1)
    return float(scores.mean())


def profile_feature_weights(settings: Mapping[str, Any], columns: Sequence[str]
                            ) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
    """The per-column weights of ``ops_profile_feature_weights`` (item 1177), for reproducibility only.

    A mapping of feature family (a column-name prefix) to a weight. Every
    column takes the weight of the LONGEST prefix it starts with; a column
    no prefix matches keeps 1. :func:`_profile_embedding` multiplies each
    column by its weight after the per-well centre-scale and before the PCA
    (so before TVN), in every recipe, in memory and out of core. A weight
    of 0 removes a family from the embedding. It is off by default (None or
    an empty mapping), and then nothing is multiplied and the profiles are
    byte-identical to a run without the setting
    (tests/test_feature_family_weights_1177.py). It exists to reproduce a
    weighted profile, not to tune one.

    :param settings: read for ``ops_profile_feature_weights``: None, a
        mapping ``{prefix: weight}`` or its JSON text.
    :param columns: the feature columns, in the order of the values.
    :returns: ``(weights, record)``: None and None when off; else one float64
        weight per column and ``{"weights": {prefix: weight}, "columns":
        {prefix: matched column count}}``.
    :raises ValueError: for a weight that is negative or not finite, a
        mapping that is not one, or a prefix that matches no column.
    """
    import json

    value = settings.get("ops_profile_feature_weights")
    if isinstance(value, str):
        value = json.loads(value) if value.strip() else None
    if not value:
        return None, None
    if not isinstance(value, Mapping):
        raise ValueError(f"ops_profile_feature_weights must map a feature prefix to a weight; got {value!r}")
    weights: Dict[str, float] = {}
    for prefix, weight in value.items():
        try:
            number = float(weight)
        except (TypeError, ValueError):
            raise ValueError(f"ops_profile_feature_weights[{prefix!r}] must be a number; got {weight!r}") from None
        if not np.isfinite(number) or number < 0:
            raise ValueError(f"ops_profile_feature_weights[{prefix!r}] must be finite and 0 or more; got {weight!r}")
        weights[str(prefix)] = number
    names = [str(c) for c in columns]
    out = np.ones(len(names), np.float64)
    matched = {prefix: 0 for prefix in weights}
    by_length = sorted(weights, key=len, reverse=True)
    for j, name in enumerate(names):
        for prefix in by_length:
            if name.startswith(prefix):
                out[j] = weights[prefix]
                matched[prefix] += 1
                break
    unmatched = [prefix for prefix, n in matched.items() if n == 0]
    if unmatched:
        raise ValueError(f"ops_profile_feature_weights: no feature column starts with {unmatched}; a weight that "
                         f"matches nothing would be recorded but do nothing")
    return out, {"weights": weights, "columns": matched}


def _weighted(values: np.ndarray, weights: Optional[np.ndarray]) -> np.ndarray:
    """``values`` (centre-scaled rows) with every column multiplied by its weight, in place; unchanged for None."""
    if weights is None:
        return values
    values *= weights.astype(values.dtype, copy=False)
    return values

#: Rows centre-scaled and projected at a time by the out-of-core profile path (item 1159); the
#: same chunk the in-memory path projects with (:func:`_project_float32`).
PROFILE_PROJECT_ROWS = 50000

#: Rows the out-of-core path converts to float64 at a time while it centre-scales a block.
_SCALE_ROWS = 4096



#: The defaults of the optional label-free feature selection of the profile recipe (item 1183):
#: a feature is kept when its guide-replicate agreement is at least ``min_agreement`` and it
#: correlates at most ``max_correlation`` with every feature kept before it.
FEATURE_SELECTION_DEFAULTS = {"min_agreement": 0.2, "max_correlation": 0.9}


def profile_feature_selection(settings: Mapping[str, Any]) -> Optional[Dict[str, float]]:
    """The checked options of the optional feature selection (``ops_profile_feature_selection``, item 1183).

    :param settings: read for ``ops_profile_feature_selection`` (off by
        default), ``ops_profile_feature_selection_min_agreement`` and
        ``ops_profile_feature_selection_max_correlation`` (None or empty:
        :data:`FEATURE_SELECTION_DEFAULTS`).
    :returns: None when off; else ``{"min_agreement", "max_correlation"}``.
    :raises ValueError: for an agreement outside [-1, 1] or a correlation
        outside (0, 1].
    """
    if not settings.get("ops_profile_feature_selection"):
        return None
    out = {}
    for key, name in (("min_agreement", "ops_profile_feature_selection_min_agreement"),
                      ("max_correlation", "ops_profile_feature_selection_max_correlation")):
        value = settings.get(name)
        try:
            out[key] = float(FEATURE_SELECTION_DEFAULTS[key] if value is None or value == "" else value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number; got {value!r}") from None
    if not -1 <= out["min_agreement"] <= 1:
        raise ValueError(f"ops_profile_feature_selection_min_agreement must be between -1 and 1; "
                         f"got {out['min_agreement']!r}")
    if not 0 < out["max_correlation"] <= 1:
        raise ValueError(f"ops_profile_feature_selection_max_correlation must be above 0 and at most 1; "
                         f"got {out['max_correlation']!r}")
    return out


def _pearson_columns(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The Pearson correlation of every column of ``a`` with the same column of ``b`` (NaN for a constant one)."""
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    scale = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(scale > 0, (a * b).sum(axis=0) / np.where(scale > 0, scale, 1), np.nan)


def select_profile_features(values: Sequence[Any], metas: Sequence[pd.DataFrame], *,
                            min_agreement: float = FEATURE_SELECTION_DEFAULTS["min_agreement"],
                            max_correlation: float = FEATURE_SELECTION_DEFAULTS["max_correlation"],
                            control_prefix: str = "nontargeting", block: int = PROFILE_PROJECT_ROWS
                            ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Label-free feature selection: guide-replicate reproducibility, then redundancy (item 1183).

    Reads only the cells' values and their own guide and gene (no reference
    set, no known pairs, no hit list), so it cannot be tuned on what the
    profile metrics score.

    1. Every targeting guide's mean feature vector over its cells, summed a
       block of rows at a time over every well (memory maps are read, never
       held whole).
    2. Reproducibility: for every targeting gene with two or more guides,
       its guides in name order are split alternately into two halves and
       each half averaged; a feature's agreement is the Pearson correlation
       over genes of the two halves. A feature whose agreement is below
       ``min_agreement`` (or undefined: constant) is dropped.
    3. Redundancy: the reproducible features, most reproducible first (ties
       in column order), are kept unless their Pearson correlation over the
       targeting guide means with a feature already kept is above
       ``max_correlation`` in absolute value.

    :param values: one cells-by-features matrix per well (arrays or memory maps).
    :param metas: the cell labels of each well (``gene_symbol_0``, ``cell_barcode_0``).
    :param min_agreement: the agreement a kept feature reaches.
    :param max_correlation: the largest absolute correlation with a kept feature.
    :param control_prefix: cells of genes with this prefix are left out.
    :param block: rows read at a time.
    :returns: ``(keep, record)``: a boolean per column and ``{"min_agreement",
        "max_correlation", "genes", "guides", "agreement", "kept",
        "unreproducible", "redundant"}``, positions as column indices
        (``redundant`` maps a dropped column to the kept one it repeats).
    :raises ValueError: with fewer than three genes of two or more guides.
    """
    from scipy import sparse

    meta = pd.concat([m[["gene_symbol_0", "cell_barcode_0"]] for m in metas], ignore_index=True)
    gene = meta["gene_symbol_0"].astype(str).to_numpy()
    targeting = ~np.char.startswith(gene.astype(str), str(control_prefix))
    guide = meta["cell_barcode_0"].astype(str).to_numpy()
    codes, names = pd.factorize(pd.Series(np.where(targeting, guide, "")))
    names = np.asarray(names).astype(str)
    width = int(np.asarray(values[0][:0]).shape[1])
    sums = np.zeros((len(names), width), np.float64)
    counts = np.bincount(codes, minlength=len(names)).astype(np.float64)
    start = 0
    for x in values:
        x = _paged(x)
        n = len(x)
        for a in range(0, n, int(block)):
            rows = np.asarray(x[a:min(a + int(block), n)], np.float64)
            here = codes[start + a:start + a + len(rows)]
            sums += sparse.csr_matrix((np.ones(len(rows)), (here, np.arange(len(rows)))),
                                      shape=(len(names), len(rows))) @ rows
        start += n
    guide_gene = pd.Series(gene[targeting], index=guide[targeting]).groupby(level=0).first()
    used = names != ""
    means = sums[used] / counts[used, None]
    names = names[used]
    genes_of = guide_gene.reindex(names).to_numpy().astype(str)
    halves_a, halves_b = [], []
    for g in sorted(set(genes_of)):
        own = np.flatnonzero(genes_of == g)
        own = own[np.argsort(names[own], kind="stable")]
        if len(own) >= 2:
            halves_a.append(means[own[0::2]].mean(axis=0))
            halves_b.append(means[own[1::2]].mean(axis=0))
    if len(halves_a) < 3:
        raise ValueError(f"the feature selection needs at least three targeting genes with two or more guides; "
                         f"got {len(halves_a)}")
    agreement = _pearson_columns(np.vstack(halves_a), np.vstack(halves_b))
    reproducible = np.isfinite(agreement) & (agreement >= float(min_agreement))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(means, rowvar=False)
    corr = np.atleast_2d(corr)
    order = sorted(np.flatnonzero(reproducible), key=lambda j: (-agreement[j], j))
    kept: List[int] = []
    redundant: Dict[int, int] = {}
    for j in order:
        partner = next((k for k in kept if abs(corr[j, k]) > float(max_correlation)), None)
        if partner is None:
            kept.append(int(j))
        else:
            redundant[int(j)] = int(partner)
    keep = np.zeros(width, bool)
    keep[kept] = True
    return keep, {"min_agreement": float(min_agreement), "max_correlation": float(max_correlation),
                  "genes": len(halves_a), "guides": int(len(names)),
                  "agreement": [None if not np.isfinite(v) else round(float(v), 6) for v in agreement],
                  "kept": sorted(kept), "unreproducible": np.flatnonzero(~reproducible).tolist(),
                  "redundant": redundant}

def _profile_embedding(values: List[np.ndarray], metas: List[pd.DataFrame], recipe: Mapping[str, Any],
                       well_statistics: str = "two_pass", out_of_core: bool = False,
                       embedding_path: Optional[str] = None, pca_variance: Optional[float] = None,
                       column_weights: Optional[np.ndarray] = None,
                       pca_components: Optional[Mapping[str, Any]] = None,
                       record: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, int]:
    """The per-cell PCA of every well, fitted on a 100,000-cell sample.

    The PCA keeps ``pca_variance`` of the variance
    (:func:`profile_pca_variance`; None is the ``ops_profile_pca_variance``
    default, 0.99), in both recipes and on both paths (item 1174), or the
    components ``pca_components`` asks for (a :func:`profile_pca_components`
    result, item 1205; :func:`_fit_profile_pca` fits it and fills
    ``record``).
    ``column_weights`` (item 1177, :func:`profile_feature_weights`; None,
    the default, multiplies nothing) multiplies each centre-scaled column
    before the PCA fit and the projection, on both paths.

    ``'c0'`` standardises each well on its own cells and samples each well
    in proportion to its size (``default_rng(0)``; every cell when there
    are fewer than 100,000); ``'brieflow'`` samples
    the pooled cells with ``np.random.seed(0)`` and centres and scales by
    well, as Brieflow's aggregate does. Both recipes centre and scale
    ``values`` IN PLACE (no copy of a well is made): the caller must not
    reuse the arrays afterwards.

    With ``out_of_core`` (item 1159) ``values`` are read, never written
    (memory maps opened read-only are fine): the statistics are the same
    calls, and each block of :data:`PROFILE_PROJECT_ROWS` rows is
    centre-scaled into a temporary copy just before it is projected into
    one preallocated array, so the output is bit-identical and no well,
    and no second embedding, is held in memory. With ``embedding_path``
    that array is a float32 ``.npy`` memory map written there, so not even
    the embedding is.

    :returns: ``(components, n_components)``; single precision.
    """
    choice = _pca_choice(pca_components, pca_variance)
    if out_of_core:
        return _profile_embedding_streamed(values, metas, recipe, well_statistics, embedding_path,
                                           choice["variance"], column_weights, choice, record)
    sizes = [len(m) for m in metas]
    if recipe["pca"] == "brieflow":
        np.random.seed(0)
        pick = np.sort(np.random.choice(sum(sizes), size=min(PROFILE_PCA_SAMPLE, sum(sizes)), replace=False))
        offsets = np.cumsum([0] + sizes)
        sample, sample_meta = [], []
        for i, x in enumerate(values):
            k = pick[(pick >= offsets[i]) & (pick < offsets[i + 1])] - offsets[i]
            sample.append(x[k])
            sample_meta.append(metas[i].iloc[k].reset_index(drop=True))
        batches = pd.concat(sample_meta, ignore_index=True)["batch_values"].to_numpy()
        pca = _fit_profile_pca(_weighted(_centerscale_by_batch(
            np.vstack(sample), batches, method=well_statistics), column_weights), choice, record)
        parts = [_project_float32(pca, _weighted(_centerscale_by_batch(
            x, m["batch_values"].to_numpy(), method=well_statistics), column_weights))
                 for x, m in zip(values, metas)]
    else:
        rng = np.random.default_rng(0)
        take = [min(s, int(round(PROFILE_PCA_SAMPLE * s / sum(sizes)))) for s in sizes]
        scaled = []
        for x in values:
            if not x.flags.writeable:
                x = np.array(x, copy=True)
            mu, sd = _column_mean_sd(x, zero_sd="exact", chunk=16384)
            x -= mu.astype(x.dtype, copy=False)
            x /= sd.astype(x.dtype, copy=False)
            scaled.append(_weighted(x.astype(np.float32, copy=False), column_weights))
        pca = _fit_profile_pca(np.vstack([z[rng.choice(len(z), k, replace=False)] for z, k in zip(scaled, take)]),
                               choice, record, random_state=0)
        parts = [_project_float32(pca, z) for z in scaled]
        del scaled
    return np.vstack(parts), int(pca.n_components_)


def _profile_embedding_streamed(values: Sequence[Any], metas: List[pd.DataFrame], recipe: Mapping[str, Any],
                                well_statistics: str, embedding_path: Optional[str] = None,
                                pca_variance: Optional[float] = None,
                                column_weights: Optional[np.ndarray] = None,
                                pca_components: Optional[Mapping[str, Any]] = None,
                                record: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, int]:
    """:func:`_profile_embedding` reading ``values`` (arrays or memory maps) without writing them.

    Every number is computed by the same call on the same values as the
    in-memory branch: the per-well statistics by :func:`batch_mean_sd`
    (``'brieflow'``, the call :func:`_centerscale_by_batch` makes) or
    :func:`_column_mean_sd` (``'c0'``), the centre-scale element by
    element, the PCA fit on the same sample, the projection in the same
    blocks of :data:`PROFILE_PROJECT_ROWS` rows.
    """
    if _check_well_statistics(well_statistics) == "legacy":
        raise ValueError("the out-of-core profile path needs well_statistics 'two_pass'; 'legacy' scales "
                         "the wells in place with scikit-learn")
    choice = _pca_choice(pca_components, pca_variance)
    sizes = [len(m) for m in metas]
    step = PROFILE_PROJECT_ROWS
    values = [_paged(v) for v in values]
    _phase("pca_stats")
    if recipe["pca"] == "brieflow":
        np.random.seed(0)
        pick = np.sort(np.random.choice(sum(sizes), size=min(PROFILE_PCA_SAMPLE, sum(sizes)), replace=False))
        offsets = np.cumsum([0] + sizes)
        stats = []
        for x, m in zip(values, metas):
            batches = m["batch_values"].to_numpy()
            stats.append((batches, *batch_mean_sd(x, np.arange(len(x)), batches, 16384)))

        def scaled(i: int, rows) -> np.ndarray:
            """Rows ``rows`` of well ``i``, centred and scaled as ``_centerscale_by_batch`` writes them."""
            x = np.array(values[i][rows])
            batches, mean, sd = stats[i]
            here = batches[rows]
            for batch in pd.unique(here):
                for take in _row_blocks(np.flatnonzero(here == batch), _SCALE_ROWS):
                    x[take] = ((x[take].astype(np.float64) - mean[batch]) / sd[batch]).astype(x.dtype, copy=False)
            return _weighted(x, column_weights)

        _phase("pca_fit")
        sample, sample_meta = [], []
        for i in range(len(values)):
            k = pick[(pick >= offsets[i]) & (pick < offsets[i + 1])] - offsets[i]
            sample.append(np.asarray(values[i][k]))
            sample_meta.append(metas[i].iloc[k].reset_index(drop=True))
        batches = pd.concat(sample_meta, ignore_index=True)["batch_values"].to_numpy()
        pca = _fit_profile_pca(_weighted(_centerscale_by_batch(np.vstack(sample), batches,
                                                               method=well_statistics),
                                         column_weights), choice, record)
        del sample
    else:
        rng = np.random.default_rng(0)
        take = [min(s, int(round(PROFILE_PCA_SAMPLE * s / sum(sizes)))) for s in sizes]
        stats = [tuple(v.astype(np.asarray(x[:0]).dtype, copy=False)
                       for v in _column_mean_sd(x, zero_sd="exact", chunk=16384)) for x in values]

        def scaled(i: int, rows) -> np.ndarray:
            """Rows ``rows`` of well ``i``, standardised as the in-memory ``'c0'`` branch writes them."""
            x = np.array(values[i][rows])
            for take in _row_blocks(np.arange(len(x)), _SCALE_ROWS):
                x[take] -= stats[i][0]
                x[take] /= stats[i][1]
            return _weighted(x.astype(np.float32, copy=False), column_weights)

        _phase("pca_fit")
        pca = _fit_profile_pca(
            np.vstack([scaled(i, rng.choice(len(values[i]), k, replace=False)) for i, k in enumerate(take)]),
            choice, record, random_state=0)
    _phase("projection")
    shape = (sum(sizes), int(pca.n_components_))
    out = (np.empty(shape, dtype=np.float32) if embedding_path is None else
           np.lib.format.open_memmap(embedding_path, mode="w+", dtype=np.float32, shape=shape))
    start = 0
    for i, n in enumerate(sizes):
        for a in range(0, n, step):
            out[start + a:start + min(a + step, n)] = pca.transform(scaled(i, slice(a, min(a + step, n))))
            _drop_pages(out)
        start += n
    return out, int(pca.n_components_)


class _PageDropping:
    """Read-only rows of a memory map that do not stay in the process's resident memory.

    Every read copies the rows and then tells the kernel the mapping's
    pages are not needed (``MADV_DONTNEED``; the file and the page cache
    keep them), so reading a whole well on disk does not raise the
    process's resident size (``ru_maxrss``) by the well's size. Values are
    unchanged. Used by the out-of-core profile path (item 1159).
    """

    def __init__(self, array: np.memmap):
        """Hold ``array`` and report its shape and dtype as its own."""
        self.array = array
        self.shape = array.shape
        self.dtype = array.dtype

    def __len__(self) -> int:
        """The number of rows of the mapped array."""
        return len(self.array)

    def __getitem__(self, key):
        """A copy of the rows at ``key``, with the mapped pages released."""
        out = np.array(self.array[key])
        _drop_pages(self.array)
        return out


def _drop_pages(array: Any) -> None:
    """Unmap the resident pages of a memory map (``MADV_DONTNEED``); the file keeps the data.

    Never for a copy-on-write map (mode ``'c'``), whose changes live only in those pages.
    """
    handle = getattr(array, "_mmap", None)
    if handle is not None and hasattr(handle, "madvise") and getattr(array, "mode", "c") != "c":
        import mmap

        try:
            handle.madvise(mmap.MADV_DONTNEED)
        except (OSError, ValueError, AttributeError):
            pass


def _paged(value: Any) -> Any:
    """``value`` wrapped in :class:`_PageDropping` when it is a memory map."""
    return _PageDropping(value) if isinstance(value, np.memmap) else value


#: The NaN share a feature column may have, over all cells of all wells, and still be kept by
#: :func:`clean_cell_features` (strictly below it).
CLEAN_MAX_NAN = 0.05

#: Feature columns :func:`clean_cell_features` holds for every cell at once (its column block):
#: ``'auto'`` takes as many as :func:`clean_column_width` fits in the memory budget.
CLEAN_COLUMN_BLOCK = "auto"

#: Bytes of working memory per cell and column a clean column block is budgeted at: the stacked
#: block (4 bytes in float32), the missing-value mask (1) and 4 more. Since item 1159c the block
#: is filled a bounded read at a time (:data:`CLEAN_READ_BYTES`) instead of from a list of every
#: well's columns, so the block costs about 5 bytes and the budget is a ceiling, not the use.
CLEAN_BYTES_PER_VALUE = 9

#: Memory kept free when the clean budget is taken from the available memory (GB), and the
#: share of the rest it may use.
CLEAN_MEMORY_MARGIN_GB = 8.0
CLEAN_MEMORY_SHARE = 0.5


def _available_memory_gb() -> float:
    """``MemAvailable`` of ``/proc/meminfo`` in GB; psutil or 8 GB where it cannot be read."""
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    try:
        import psutil

        return psutil.virtual_memory().available / 1024 ** 3
    except Exception:  # noqa: BLE001 - any failure falls back to a fixed guess
        return 8.0


def clean_column_width(cells: int, columns: int, memory_gb: Optional[float] = None,
                       itemsize: int = 4) -> Tuple[int, float]:
    """The column block :func:`clean_cell_features` uses with ``column_block='auto'``.

    The widest block whose working memory (``cells`` x width x
    :data:`CLEAN_BYTES_PER_VALUE` bytes, scaled to ``itemsize``) fits in
    ``memory_gb``, clamped to ``[1, columns]``. Without ``memory_gb`` the
    budget is :data:`CLEAN_MEMORY_SHARE` of the available memory minus
    :data:`CLEAN_MEMORY_MARGIN_GB`, at least 0.5 GB. The width changes only
    the memory and the number of passes, never the result.

    :param cells: rows of all wells together.
    :param columns: the columns to clean (those that passed the missing screen).
    :param memory_gb: the budget in GB, or None.
    :param itemsize: bytes per value of the working dtype.
    :returns: ``(width, budget_gb)``.
    """
    if memory_gb is None:
        memory_gb = max(0.5, CLEAN_MEMORY_SHARE * (_available_memory_gb() - CLEAN_MEMORY_MARGIN_GB))
    per_column = max(int(cells), 1) * (CLEAN_BYTES_PER_VALUE - 8 + 2 * int(itemsize))
    width = int(float(memory_gb) * 1024 ** 3 // per_column)
    return max(1, min(width, max(int(columns), 1))), float(memory_gb)

#: The default clean budget of the profile phase and the aggregate phase's TVN tables, in GB
#: (``ops_profile_clean_memory_gb``, item 1166b): bounded on a shared machine. The clean's
#: column width changes only the memory and the passes, never the result (item 1159b).
CLEAN_MEMORY_DEFAULT_GB = 8.0


def clean_memory_budget(settings: Mapping[str, Any]) -> Optional[float]:
    """The clean budget ``clean_cell_features`` gets (``ops_profile_clean_memory_gb``).

    THE one reading of the setting, for the profile phase and the aggregate phase's TVN tables.

    :param settings: the run's settings.
    :returns: the budget in GB: the setting, :data:`CLEAN_MEMORY_DEFAULT_GB` when it is absent,
        or None (the automatic budget, half the free memory less 8 GB) when it is None or empty.
    :raises ValueError: for a budget that is not a positive number.
    """
    if "ops_profile_clean_memory_gb" not in settings:
        return CLEAN_MEMORY_DEFAULT_GB
    value = settings["ops_profile_clean_memory_gb"]
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    budget = float(value)
    if not budget > 0:
        raise ValueError(f"ops_profile_clean_memory_gb must be a positive number of GB or None; got {value!r}")
    return budget


#: Rows :func:`clean_cell_features` reads at a time when it reads whole rows.
CLEAN_ROW_BLOCK = 65536

#: The most bytes one read of a column block's rows may hold before it is copied into the
#: stacked block (item 1159c), so the read never scales with a well.
CLEAN_READ_BYTES = 128 * 2 ** 20


def _stack_columns(values: Sequence[Any], shapes: Sequence[Tuple[int, int]], total: int, cols: np.ndarray,
                   dtype: Any, rows: int) -> np.ndarray:
    """Columns ``cols`` of every well, row-stacked in well order into one preallocated array.

    The same array ``numpy.vstack`` of each well's ``[:, cols]`` gives, but
    filled a bounded block of rows at a time (at most ``rows`` rows and
    :data:`CLEAN_READ_BYTES`), each read's mapped pages released as it is
    copied: no well's column block, and no list of them, is ever held
    beside the stacked block (item 1159c; before, a list of every well's
    block and the stack were held together, twice the block).
    """
    lo, hi = int(cols[0]), int(cols[-1]) + 1
    itemsize = np.dtype(dtype).itemsize
    step = max(1, min(int(rows), CLEAN_READ_BYTES // max((hi - lo) * max(itemsize, 4), 1)))
    out = np.empty((int(total), len(cols)), dtype)
    at = 0
    for v, (n, _) in zip(values, shapes):
        for a in range(0, n, step):
            part = np.asarray(v[a:a + step, lo:hi], dtype=dtype)[:, cols - lo]
            out[at:at + len(part)] = part
            at += len(part)
    return out


def clean_cell_features(values: Sequence[Any], *, columns: Optional[Sequence[str]] = None,
                        max_nan: float = CLEAN_MAX_NAN, out_dir: Optional[str] = None,
                        column_block: Union[int, str] = CLEAN_COLUMN_BLOCK, row_block: int = CLEAN_ROW_BLOCK,
                        dtype: Any = np.float32, rule: str = "s13c", memory_gb: Optional[float] = None
                        ) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Screen, impute and drop constant feature columns over the cells of every well together.

    The clean before :func:`cells_to_profiles`, in one implementation for
    the in-memory and the out-of-core path (item 1159). Over ALL cells of
    all wells:

    1. a column is kept when its share of missing values is below
       ``max_nan`` (counted a block of rows at a time; the counts are
       integers, so the order does not matter);
    2. a column block at a time (``column_block`` screened columns of
       every cell of every well stacked, wells in order), the missing
       values are filled with the column median and constant columns are
       dropped;
    3. the kept columns are written well by well, a block of rows at a
       time, filled, in ``dtype``.

    ``rule`` says what missing and constant mean:

    * ``'s13c'`` (the default) is the disk-backed script of the plate A
      reanalysis that the 1159 identity reference was made with: missing
      is NaN only (an infinite value counts as a value), the fill is
      ``numpy.nanmedian`` of the block, and a column is kept when the
      standard deviation of its filled column in ``dtype`` is above 0,
      taken one column at a time exactly as s13c writes it
      (``B[:, j].std()``; a column holding an infinite value gets a NaN SD
      and is dropped). A 1-D reduction over one column does not depend on
      how many columns the block holds, so the kept columns do not depend
      on ``column_block`` (``block.std(axis=0)`` would: numpy sums the
      columns of a float32 block in a width-dependent order). The
      ``numpy.nanmedian`` of a block is also taken column by column.
    * ``'finite'`` is stricter and has no summation order: missing is NaN
      or infinite, the fill is the median of the finite values, and a
      column is dropped when its finite values are all equal (its float64
      SD is then exactly 0).

    No full well is ever read at once, so the inputs can be on disk.

    :param values: one cells-by-features matrix per well, the same columns
        in every well: arrays, memory maps (``numpy.load(path,
        mmap_mode="r")``) or any reader with ``shape`` and 2-D slicing
        (``reader[rows, columns]`` with slices, as h5py and zarr arrays
        give). Never written.
    :param columns: the feature names, for the record.
    :param max_nan: the missing share a kept column must stay below.
    :param out_dir: None returns in-memory arrays; a folder writes every
        cleaned well to ``<out_dir>/clean_<i>.npy`` (``i`` the well's
        position, zero-padded) and returns them as read-only memory maps.
        The folder is created; the files are the caller's to delete.
    :param column_block: columns stacked at a time in step 2, or
        ``'auto'`` (the default) for the widest block that fits in
        ``memory_gb`` (:func:`clean_column_width`; all cells x width x
        about 9 bytes, so 2.2 million cells x 512 columns is about 10 GB).
        The width never changes the result (both the fill and the SD are
        taken one column at a time), only the memory and the passes: on a
        row-major file (a ``.npy`` per well), step 2 makes
        ``ceil(columns / width)`` passes and EACH ONE REREADS THE WHOLE
        FILE, because the columns of a block are spread over every page.
        Together with steps 1 and 3 the file is read ``2 + ceil(columns /
        width)`` times, so a wide block is what makes a large plate on a
        slow disk fast (1.66 million cells x 2,900 columns on a hard disk:
        about 6 minutes a pass).
    :param memory_gb: the budget of ``'auto'``; None takes half of the
        available memory less 8 GB (:func:`clean_column_width`).
    :param row_block: rows read at a time in steps 1 and 3, fewer when that
        many rows would hold more than :data:`CLEAN_READ_BYTES` (every read
        is then a bounded size whatever the plate; the result does not
        depend on it).
    :param dtype: the precision worked in and written; float32 is the
        precision the profile path works in.
    :param rule: ``'s13c'`` or ``'finite'``, as above.
    :returns: ``(cleaned, record)``: one matrix per well, and ``record``
        with ``cells``, ``columns_in``, ``columns_kept`` (positions in the
        input), ``column_names`` (when ``columns`` was given),
        ``dropped_missing``, ``dropped_constant``, ``max_nan``, ``rule``,
        ``column_block`` (the width used), ``column_passes`` (the passes of
        step 2), ``memory_gb`` (the ``'auto'`` budget, else None) and
        ``paths`` (the files, or None).
    :raises ValueError: for wells with different column counts, no cells
        or an unknown ``rule``.
    """
    if rule not in ("s13c", "finite"):
        raise ValueError(f"clean_cell_features rule must be 's13c' or 'finite'; got {rule!r}")
    gap_of = np.isnan if rule == "s13c" else (lambda x: ~np.isfinite(x))
    shapes = [tuple(int(n) for n in v.shape) for v in values]
    if not shapes or len({w for _, w in shapes}) != 1:
        raise ValueError("clean_cell_features needs one matrix per well with the same columns in every well")
    width, total = shapes[0][1], sum(n for n, _ in shapes)
    if not total:
        raise ValueError("clean_cell_features: the wells have no cells")
    rows = max(1, min(int(row_block), CLEAN_READ_BYTES // max(width * max(np.dtype(dtype).itemsize, 4), 1)))
    values = [_paged(v) for v in values]
    _phase("clean_missing")
    missing = np.zeros(width, np.int64)
    for v, (n, _) in zip(values, shapes):
        for a in range(0, n, rows):
            missing += gap_of(np.asarray(v[a:a + rows], dtype=dtype)).sum(0)
    screened = np.flatnonzero(missing / total < float(max_nan))
    budget = None
    if isinstance(column_block, str):
        if column_block != "auto":
            raise ValueError(f"column_block must be a number of columns or 'auto'; got {column_block!r}")
        block, budget = clean_column_width(total, len(screened), memory_gb, np.dtype(dtype).itemsize)
    else:
        block = max(int(column_block), 1)
    fill = np.zeros(len(screened), dtype)
    flat = np.zeros(len(screened), bool)
    _phase("clean_blocks")
    for s in range(0, len(screened), block):
        cols = screened[s:s + block]
        stacked = _stack_columns(values, shapes, total, cols, dtype, rows)
        if rule == "s13c":
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                median = np.nanmedian(stacked, axis=0)
                gap = np.isnan(stacked)
                stacked[gap] = np.broadcast_to(median, stacked.shape)[gap]
                spread = np.array([stacked[:, j].std() for j in range(stacked.shape[1])])
            fill[s:s + len(cols)] = median
            flat[s:s + len(cols)] = ~(spread > 0)
        else:
            for j in range(len(cols)):
                column = stacked[:, j]
                finite = column[np.isfinite(column)]
                if not finite.size:
                    flat[s + j] = True
                    continue
                fill[s + j] = np.median(finite)
                flat[s + j] = bool(finite.min() == finite.max())
        del stacked
    kept, fill = screened[~flat], fill[~flat]
    _phase("clean_write")
    paths: Optional[List[str]] = None
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        paths = [os.path.join(out_dir, f"clean_{i:04d}.npy") for i in range(len(values))]
    cleaned = []
    for i, (v, (n, _)) in enumerate(zip(values, shapes)):
        if paths is None:
            out = np.empty((n, len(kept)), dtype)
        else:
            out = np.lib.format.open_memmap(paths[i], mode="w+", dtype=dtype, shape=(n, len(kept)))
        for a in range(0, n, rows):
            x = np.asarray(v[a:a + rows], dtype=dtype)[:, kept]
            gap = gap_of(x)
            if gap.any():
                x[gap] = np.broadcast_to(fill, x.shape)[gap]
            out[a:a + len(x)] = x
            if paths is not None:
                out.flush()
                _drop_pages(out)
        if paths is not None:
            del out
            out = np.load(paths[i], mmap_mode="r")
        cleaned.append(out)
    record: Dict[str, Any] = {
        "cells": int(total), "columns_in": int(width), "columns_kept": kept.tolist(),
        "dropped_missing": int(width - len(screened)), "dropped_constant": int(flat.sum()),
        "max_nan": float(max_nan), "rule": rule, "column_block": int(block),
        "column_passes": int(-(-len(screened) // block)), "memory_gb": budget, "paths": paths}
    if columns is not None:
        record["column_names"] = [str(columns[j]) for j in kept]
    return cleaned, record


def nt_pseudo_genes(guides: Sequence[str], genes: Sequence[str], control_guides: Sequence[str], *,
                    size: int = 4, seed: int = 0, control_prefix: str = "nontargeting",
                    pseudo_prefix: str = "NTpseudo_") -> np.ndarray:
    """Pool non-targeting guides into pseudo-genes of ``size`` guides.

    The sorted control guides are permuted with ``default_rng(seed)`` and
    taken ``size`` at a time as ``NTpseudo_00``, ``NTpseudo_01``, ...; a
    control row whose guide is not listed becomes ``nontargeting_drop``.

    :param guides: the guide of every row.
    :param genes: the gene of every row.
    :param control_guides: every control guide of the screen.
    :param size: guides per pseudo-gene.
    :param seed: the permutation seed.
    :param control_prefix: the control gene prefix.
    :param pseudo_prefix: the start of every pseudo-gene name (the aggregate phase passes
        ``<control_prefix>_pseudo_``, item 1166b, so its control rows keep the control prefix).
    :returns: the gene names with control rows renamed.
    """
    pool = np.array(sorted(set(map(str, control_guides))))
    order = np.argsort(np.random.default_rng(seed).permutation(len(pool)))
    names = {g: "%s%02d" % (pseudo_prefix, k // size) for g, k in zip(pool, order)}
    return np.array([names.get(str(s), "nontargeting_drop") if str(g).startswith(control_prefix) else g
                     for s, g in zip(guides, genes)])


def _cell_tables(value: Any, plate: str, wells: Optional[Sequence[str]]) -> List[Tuple[str, str, str]]:
    """``(plate, well, path)`` of every stored cell table to profile."""
    import glob

    folders = value if isinstance(value, Mapping) else {plate or "A": value}
    out = []
    for name, folder in sorted(folders.items()):
        if not folder or not os.path.isdir(str(folder)):
            raise ValueError(f"ops_profile_cells: {folder!r} is not a folder of raw_<well>.parquet cell tables")
        found = {os.path.basename(p)[4:-8]: p for p in glob.glob(os.path.join(str(folder), "raw_*.parquet"))}
        chosen = sorted(found) if not wells else [str(w) for w in wells]
        missing = [w for w in chosen if w not in found]
        if missing or not chosen:
            raise ValueError(f"plate {name}: no stored cell table for wells {missing or 'any'} in {folder}")
        out += [(str(name), w, found[w]) for w in chosen]
    return out


#: The thread count the enclosing :func:`_pinned_blas` chose, as ``(count or None,)``; None outside of one (item 1275).
_BLAS_CHOICE: ContextVar[Optional[Tuple[Optional[int]]]] = ContextVar("spacr_blas_choice", default=None)


def _at_a_fixed_thread_count(function):
    """Run ``function`` at the caller's thread count, or at the OPS default when the caller chose none (item 1275).

    A PCA changes in its last bits with the number of BLAS threads, and a
    component can change its sign. The profile phases hold the number; a
    direct call did not. The number is ``info["blas_threads"]`` of the
    result, None when the caller asked for no limit.
    """
    @wraps(function)
    def call(*args, **kwargs):
        """Hold the thread count while ``function`` runs, and record it."""
        chosen = _BLAS_CHOICE.get()
        if chosen is not None:
            result = function(*args, **kwargs)
        else:
            chosen = (_blas_threads({}),)
            with _pinned_blas(True, chosen[0]):
                result = function(*args, **kwargs)
        result[2]["blas_threads"] = chosen[0]
        return result

    return call


@_at_a_fixed_thread_count
def cells_to_profiles(values: List[np.ndarray], metas: List[pd.DataFrame], recipe: Mapping[str, Any], *,
                      whiten_epsilon: float, control_prefix: str = "nontargeting",
                      control_guides: Sequence[str] = (), min_cells: int = 10, universe: Any = None,
                      keep_cells: bool = False, well_statistics: str = "two_pass",
                      guide_tvn: Optional[Mapping[str, Any]] = None, out_of_core: Optional[bool] = None,
                      scratch_dir: Optional[str] = None, clean: bool = False,
                      clean_max_nan: float = CLEAN_MAX_NAN, clean_rule: str = "s13c",
                      clean_column_block: Union[int, str] = CLEAN_COLUMN_BLOCK,
                      clean_memory_gb: Optional[float] = None, tvn_fit_column: Optional[str] = None,
                      pseudo_prefix: str = "NTpseudo_", pca_variance: Optional[float] = None,
                      column_weights: Optional[np.ndarray] = None,
                      feature_selection: Optional[Mapping[str, float]] = None,
                      column_blocks: Optional[Sequence[int]] = None, pca_components: Any = None,
                      pca_grid_score: Optional[Callable[[pd.DataFrame, pd.DataFrame], float]] = None
                      ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Gene and guide profiles from filtered per-cell features, one array per well.

    The middle of :func:`profile_cell_tables`, open to cells filtered
    elsewhere (for example the cell matrices Brieflow's filter step writes):
    the per-cell PCA (:func:`_profile_embedding`), TVN on the control cells
    with the well as batch (:func:`tvn_on_controls`; ``whiten_epsilon`` 0 is
    Brieflow's TVN at single precision, a positive value runs at double),
    then the guide and gene rows of the recipe's ``agg`` and ``nt`` choices
    (:func:`profile_recipe`), keeping genes with more than ``min_cells``
    cells.

    :param values: a list of one float array per well, cells by features,
        the same columns in every well. A ``'c0'`` recipe scales them in
        place (both recipes), and the list is emptied once the PCA has used them, to free
        the memory.
    :param metas: one table per well, row for row: ``gene_symbol_0``
        (control genes suffixed ``_<guide>``), ``cell_barcode_0`` and
        ``batch_values``.
    :param recipe: a :func:`profile_recipe`.
    :param whiten_epsilon: the TVN whitening epsilon.
    :param control_prefix: the control gene prefix.
    :param control_guides: every control guide of the screen; the
        ``'pseudo'`` NT rows pool them.
    :param min_cells: gene rows need more cells than this.
    :param universe: the gene list (a table with ``gene``, a JSON list or
        its path) the gene rows are put in the order of, followed by the
        control rows; guide rows of other genes are dropped. None keeps
        every gene in sorted order.
    :param keep_cells: also return the per-cell TVN components.
    :param well_statistics: ``'two_pass'`` or ``'legacy'`` per-well
        centre-scale (:func:`batch_mean_sd`).
    :param guide_tvn: None (the default) leaves the rows as the cell-level
        TVN made them. A mapping turns on the guide-level TVN
        (:func:`_guide_level_tvn`, item 1141d) with its ``whiten_epsilon``
        (a number, or None to choose it from data) and ``known_biology``
        (called with the targeting gene names, returns their
        :class:`spacr.cluster_search.KnownBiology` or None).
    :param out_of_core: run the large-plate path below. None (the
        default) runs it when any of ``values`` is not an in-memory array
        (a memory map or, with ``clean``, a reader).
    :param scratch_dir: where the out-of-core path writes the cleaned
        wells (``clean``) and the cells x PCs embedding (a float32 ``.npy``
        memory map, float64 while the TVN runs with ``whiten_epsilon``
        above 0), in new subfolders deleted at the end. None keeps the
        embedding in memory and writes the cleaned wells to the system
        temporary folder. Put it on a large local disk.
    :param clean: first run :func:`clean_cell_features` over all wells
        together (missing share below ``clean_max_nan``, median fill,
        constant columns dropped); its record is ``info["clean"]``.
    :param clean_max_nan: the missing share a kept column stays below.
    :param clean_rule: :func:`clean_cell_features` ``rule``.
    :param clean_column_block: :func:`clean_cell_features` ``column_block``
        (``'auto'``: as wide as ``clean_memory_gb`` allows).
    :param clean_memory_gb: :func:`clean_cell_features` ``memory_gb``.
    :param tvn_fit_column: None (the default) fits the TVN on every control cell. The name of a
        boolean column of ``metas`` fits it on the control cells marked True there (the TVN
        statistics, axes, whitening and CORAL), and applies it to every cell, as the aggregate
        phase's ``ops_tvn_fit_cells`` ``'interphase'`` does (item 1166b).
    :param pseudo_prefix: the start of the ``'pseudo'`` NT row names (:func:`nt_pseudo_genes`);
        the aggregate phase passes ``<control_prefix>_pseudo_`` so its control rows keep the
        control prefix every per-cell option looks for (item 1166b).
    :param pca_variance: the share of variance the per-cell PCA keeps
        (``ops_profile_pca_variance``, item 1174); None is its default, 0.99.
    :param column_weights: None (the default) weights nothing. One weight
        per column of ``values`` (before ``clean`` drops any; the kept ones
        are taken) multiplies each centre-scaled column before the PCA
        (``ops_profile_feature_weights``, item 1177,
        :func:`profile_feature_weights`).
    :param feature_selection: None (the default) selects nothing.
        ``{"min_agreement", "max_correlation"}`` (item 1183,
        :func:`profile_feature_selection`) runs
        :func:`select_profile_features` on the (cleaned) features and gives
        every column it drops weight 0 before the PCA (a zero column carries
        no variance, so it is left out of the PCA and the TVN);
        ``info["feature_selection"]`` then records it, with column positions
        in ``values``.
    :param column_blocks: None (the default) scales no block. The widths of
        consecutive column blocks of ``values`` (before ``clean``; they sum
        to its width), for example the measured features and an embedding
        side by side (item 1200). Each block's columns that the clean keeps
        get the weight :func:`block_scaling_weights` gives (1 over the
        square root of the block's kept columns), on top of
        ``column_weights``, so each block carries the same total variance
        into the PCA; ``info["column_blocks"]`` records it.
    :param pca_components: how many components the per-cell PCA keeps
        (item 1205): any value :func:`profile_pca_components` reads (None,
        the default, keeps ``pca_variance`` of the variance; a whole number
        K keeps K; ``'up to K'`` caps the variance rule at K; a list of
        counts profiles at each and keeps the best by ``pca_grid_score``),
        or its result.
    :param pca_grid_score: the grid criterion, called with ``(genes,
        guides)`` of each count and returning a number, higher better; None
        (the default) is :func:`guide_agreement` of the guide rows, which
        reads no reference set.
    :returns: ``(genes, guides, info)``: ``genes`` has ``gene``,
        ``n_cells`` and ``PC_*``; ``guides`` has ``guide``, ``gene``,
        ``n_cells`` and ``PC_*``; ``info`` has ``mode``
        (``'in_memory'`` or ``'out_of_core'``), ``embedding_on_disk``, ``cells``, ``pcs``,
        ``tvn_dims``, ``runtime``, ``pca`` (item 1205: ``mode``,
        ``requested``, ``k``, ``variance_explained``, ``variance_share``,
        ``variance_rule_k``, ``components_available`` and, for a grid,
        ``criterion`` and ``grid``, one ``{"k", "variance_explained",
        "score"}`` per count) and ``kept_cells`` (``(components,
        meta)`` or None), ``clean`` when it ran and ``guide_tvn`` when
        that stage ran.
    :raises TypeError: for a reader that is not an array without ``clean``.

    Large plates (out of core, item 1159)
    -------------------------------------
    A whole plate in memory costs the features (cells x columns x 4
    bytes), the embedding twice and the aggregation table on top: about
    55 GB for 2.2 million cells and 2,701 features. Pass every well as a
    float32 memory map instead (``numpy.load(path, mmap_mode="r")``, one
    ``.npy`` per well) and, when the features are not yet cleaned,
    ``clean=True``. Then nothing the size of the features is ever in
    memory and the inputs are never written:

    * :func:`clean_cell_features` screens, fills and drops columns a column
      block at a time and writes cleaned per-well memory maps to
      ``scratch_dir``;
    * the PCA is fitted on the same pooled 100,000-cell sample; every
      well is centre-scaled by its own statistics in blocks of
      :data:`PROFILE_PROJECT_ROWS` rows into a temporary copy and
      projected into one preallocated float32 embedding;
    * the TVN on the control cells (:func:`tvn_on_controls` with
      ``block``) works in place on that embedding, a block at a time;
    * the trimmed means read the embedding directly (no per-cell table).

    Without ``scratch_dir`` the peak is about the embedding (cells x PCs x
    4 bytes) plus the cell labels; with ``whiten_epsilon`` above 0 the TVN
    runs in float64 and the embedding counts twice. With ``scratch_dir``
    the embedding is a memory map in it, written and read a block of rows
    at a time with its pages released after each block, so the memory left
    is the PCA fit on the sample, the control rows (the TVN fits on them),
    the cell labels and one block: about 7 to 10 GB for 2.2 million cells,
    2,701 features and 1,213 PCs. That figure EXCLUDES the clean: with
    ``clean=True`` its budget ``clean_memory_gb`` comes on top while the
    clean runs (plate A, 1.66 million cells with ``clean_memory_gb=20``:
    25.7 GB peak). The output is bit-identical to the in-memory
    path given the same values (tests/test_out_of_core_profiles_1159.py
    checks equal content md5s). Every aggregation reads the embedding
    directly: the trimmed means since item 1159, the medians (``gene`` and
    ``guide``) since item 1175, one group at a time
    (:func:`_medians` with ``values``), byte-identical to the per-cell
    table's median (tests/test_streamed_median_1175.py), so no per-cell
    table is built out of core.
    """
    import time

    prefix, epsilon = str(control_prefix), float(whiten_epsilon)
    pca_variance = profile_pca_variance({"ops_profile_pca_variance": pca_variance})
    choice = _pca_choice(pca_components, pca_variance)
    in_memory = [isinstance(v, np.ndarray) and not isinstance(v, np.memmap) for v in values]
    streamed = (not all(in_memory)) if out_of_core is None else bool(out_of_core)
    if not clean and not all(isinstance(v, np.ndarray) for v in values):
        raise TypeError("cells_to_profiles reads arrays or memory maps; a reader needs clean=True")
    timing: Dict[str, Any] = {}
    started = time.time()
    disk = None
    if streamed and scratch_dir:
        os.makedirs(scratch_dir, exist_ok=True)
        disk = tempfile.mkdtemp(prefix="spacr_embedding_", dir=scratch_dir)
    try:
        return _cells_to_profiles_body(
            values, metas, recipe, epsilon, prefix, control_guides, min_cells, universe, keep_cells,
            well_statistics, guide_tvn, streamed, scratch_dir, clean, clean_max_nan, clean_rule,
            clean_column_block, clean_memory_gb, disk, timing, started, tvn_fit_column, pseudo_prefix,
            pca_variance, column_weights, feature_selection, column_blocks, choice, pca_grid_score)
    finally:
        if disk is not None:
            shutil.rmtree(disk, ignore_errors=True)


def _cells_to_profiles_body(values, metas, recipe, epsilon, prefix, control_guides, min_cells, universe,
                            keep_cells, well_statistics, guide_tvn, streamed, scratch_dir, clean, clean_max_nan,
                            clean_rule, clean_column_block, clean_memory_gb, disk, timing, started,
                            tvn_fit_column=None, pseudo_prefix="NTpseudo_", pca_variance=None, column_weights=None,
                            feature_selection=None, column_blocks=None, choice=None, grid_score=None):
    """:func:`cells_to_profiles` after its checks; ``disk`` holds the memory-mapped embedding (or is None)."""
    import time

    choice = _pca_choice(choice, pca_variance)
    fitted_pca: Dict[str, Any] = {}
    clean_record, scratch = None, None
    try:
        work = values
        if clean:
            if streamed:
                if scratch_dir:
                    os.makedirs(scratch_dir, exist_ok=True)
                scratch = tempfile.mkdtemp(prefix="spacr_profiles_", dir=scratch_dir or None)
            work, clean_record = clean_cell_features(values, max_nan=clean_max_nan, out_dir=scratch,
                                                     rule=clean_rule, column_block=clean_column_block,
                                                     memory_gb=clean_memory_gb)
            values.clear()
            timing["clean_s"] = round(time.time() - started, 1)
            started = time.time()
            if column_weights is not None:
                column_weights = np.asarray(column_weights, np.float64)[np.asarray(clean_record["columns_kept"], int)]
        if column_blocks is not None:
            scaled, timing["column_blocks"] = block_scaling_weights(
                column_blocks, None if clean_record is None else clean_record["columns_kept"])
            column_weights = scaled if column_weights is None else np.asarray(column_weights, np.float64) * scaled
        if feature_selection is not None:
            keep, selected = select_profile_features(work, metas, control_prefix=prefix,
                                                     block=PROFILE_PROJECT_ROWS, **feature_selection)
            if clean_record is not None:
                position = np.asarray(clean_record["columns_kept"], int)
                selected = {**selected, "kept": position[selected["kept"]].tolist(),
                            "unreproducible": position[selected["unreproducible"]].tolist(),
                            "redundant": {int(position[a]): int(position[b])
                                          for a, b in selected["redundant"].items()},
                            "agreement_columns": position.tolist()}
            timing["feature_selection"] = selected
            column_weights = keep.astype(np.float64) * (1.0 if column_weights is None else column_weights)
        embedding, n_components = _profile_embedding(
            work, metas, recipe, well_statistics, out_of_core=streamed,
            embedding_path=None if disk is None else os.path.join(disk, "embedding.npy"),
            pca_variance=pca_variance, column_weights=column_weights, pca_components=choice, record=fitted_pca)
        values.clear()
        del work
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
    explained = fitted_pca.pop("_explained")
    grid_used = fitted_pca.pop("grid_used")
    pca_record = {"mode": choice["mode"], "requested": _plain(choice["requested"]), **fitted_pca,
                  "variance_share": choice["variance"]}
    rows = (metas, recipe, epsilon, prefix, control_guides, min_cells, universe, keep_cells, guide_tvn, streamed,
            disk, timing, tvn_fit_column, pseudo_prefix)
    holder = [embedding]
    del embedding
    if not grid_used:
        genes, guides, made = _profiles_from_components(holder, *rows, started)
    else:
        genes, guides, made, pca_record = _profiles_on_a_grid(holder, rows, started, choice, explained,
                                                              pca_record, grid_score)
        n_components = pca_record["k"]
    made["pcs"] = n_components
    made["pca"] = pca_record
    guide_record = made.pop("guide_tvn", None)
    if clean_record is not None:
        made["clean"] = {**clean_record, "paths": None}
    if guide_record is not None:
        made["guide_tvn"] = guide_record
    if "feature_selection" in timing:
        made["feature_selection"] = timing.pop("feature_selection")
    if "column_blocks" in timing:
        made["column_blocks"] = timing.pop("column_blocks")
    return genes, guides, made


def _plain(value: Any) -> Any:
    """``value`` as JSON can hold it: a tuple or array as a list, a NumPy number as a Python one."""
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_plain(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


def _profiles_on_a_grid(holder, rows, started, choice, explained, pca_record, grid_score):
    """The ``'grid'`` mode of :func:`cells_to_profiles` (and ``'capped_grid'`` past its cap), the best count kept.

    Each count ``k`` (up to the components the PCA could give) profiles a
    copy of the first ``k`` columns of the embedding (``holder``, a list of
    one array, emptied here) through
    :func:`_profiles_from_components` (a memory map in the embedding's
    folder when it is on disk, deleted after); ``grid_score`` (or
    :func:`guide_agreement`) scores it, and the highest score wins, the
    smaller count on a tie.

    :returns: ``(genes, guides, made, pca_record)``; ``pca_record`` gains ``k``,
        ``variance_explained``, ``criterion`` and ``grid``.
    """
    import time

    prefix, disk = rows[3], rows[10]
    embedding = holder.pop()
    available = embedding.shape[1]
    counts = sorted({min(int(k), available) for k in choice["grid"]})
    best, steps = None, []
    for k in counts:
        genes, guides, made = _profiles_from_components([_first_columns(embedding, k, disk, f"grid{k}")], *rows,
                                                        started if best is None else time.time())
        if disk is not None:
            for name in (f"grid{k}.npy", f"grid{k}64.npy", f"grid{k}32.npy"):
                if os.path.exists(os.path.join(disk, name)):
                    os.remove(os.path.join(disk, name))
        pcs = [c for c in guides.columns if str(c).startswith("PC_")]
        score = float(grid_score(genes, guides) if grid_score is not None else guide_agreement(guides, pcs, prefix))
        steps.append({"k": int(k), "variance_explained": float(explained[:k].sum()),
                      "score": None if not np.isfinite(score) else round(score, 6)})
        if best is None or (np.isfinite(score) and not score <= best[0]):
            best = (score if np.isfinite(score) else -np.inf, k, genes, guides, made)
        else:
            del genes, guides, made
    _score, k, genes, guides, made = best
    del embedding
    record = {**pca_record, "k": int(k), "variance_explained": float(explained[:k].sum()),
              "criterion": "guide_agreement" if grid_score is None else getattr(grid_score, "__name__", "custom"),
              "grid": steps}
    return genes, guides, made, record


def _first_columns(embedding: np.ndarray, k: int, disk: Optional[str], stem: str) -> np.ndarray:
    """A copy of the first ``k`` columns of ``embedding``: in memory, or ``<stem>.npy`` in ``disk``."""
    if disk is None:
        return np.ascontiguousarray(embedding[:, :k])
    out = np.lib.format.open_memmap(os.path.join(disk, f"{stem}.npy"), mode="w+", dtype=embedding.dtype,
                                    shape=(len(embedding), k))
    for a in range(0, len(embedding), PROFILE_PROJECT_ROWS):
        out[a:a + PROFILE_PROJECT_ROWS] = embedding[a:a + PROFILE_PROJECT_ROWS, :k]
        _drop_pages(out)
    return out


def _profiles_from_components(holder, metas, recipe, epsilon, prefix, control_guides, min_cells, universe,
                              keep_cells, guide_tvn, streamed, disk, timing, tvn_fit_column, pseudo_prefix,
                              started, stem=None):
    """The TVN and the guide and gene rows of :func:`cells_to_profiles`, from the per-cell components.

    ``holder`` is a list of one array, the cells x components embedding (a
    float32 memory map in ``disk`` named ``<stem>.npy`` when it is on disk;
    ``stem`` None reads the name of the map, or ``embedding``); it is
    emptied here, so the array is freed as soon as the TVN replaces it.
    Returns ``(genes, guides, made)``, ``made`` without the records the
    caller adds.
    """
    import time

    from .tabular import read_table

    embedding = holder.pop()
    if stem is None:
        name = getattr(embedding, "filename", None)
        stem = os.path.splitext(os.path.basename(name))[0] if name else "embedding"
    block = PROFILE_PROJECT_ROWS if streamed else None
    _phase("labels")
    meta = pd.concat(metas, ignore_index=True)
    control = meta.gene_symbol_0.str.startswith(prefix).to_numpy()
    batches = meta.batch_values.to_numpy()
    fitted = control if tvn_fit_column is None else control & meta[tvn_fit_column].to_numpy(bool)
    rotation = "brieflow" if recipe.get("tvn") == "brieflow" else "eigh"
    if epsilon > 0:
        if disk is None:
            embedding = embedding.astype(np.float64)
        else:
            wide = np.lib.format.open_memmap(os.path.join(disk, f"{stem}64.npy"), mode="w+",
                                             dtype=np.float64, shape=embedding.shape)
            for a in range(0, len(embedding), block):
                wide[a:a + block] = embedding[a:a + block]
                _drop_pages(wide)
            del embedding
            os.remove(os.path.join(disk, f"{stem}.npy"))
            embedding = wide
        embedding = tvn_on_controls(embedding, fitted, batches, whiten_epsilon=epsilon,
                                    rotation=rotation, block=block)[0]
    else:
        embedding = tvn_on_controls(embedding, fitted, batches, whiten_epsilon=0.0, rotation=rotation,
                                    block=block)[0]
    timing["pca_tvn_s"] = round(time.time() - started, 1)
    started = time.time()
    _phase("aggregate")
    pcs = [f"PC_{j}" for j in range(embedding.shape[1])]
    guide, gene = _profile_rows(meta, recipe, prefix, control_guides, pseudo_prefix)
    kept_cells = None
    if streamed:
        if embedding.dtype != np.float32:
            if disk is None:
                embedding = embedding.astype(np.float32)
            else:
                narrow = np.lib.format.open_memmap(os.path.join(disk, f"{stem}32.npy"), mode="w+",
                                                   dtype=np.float32, shape=embedding.shape)
                for a in range(0, len(embedding), block):
                    narrow[a:a + block] = embedding[a:a + block]
                    _drop_pages(narrow)
                embedding = narrow
        if keep_cells:
            kept = [c for c in ("gene_symbol_0", "cell_barcode_0", "well") if c in meta]
            kept_cells = (np.array(embedding) if isinstance(embedding, np.memmap) else embedding,
                          meta[kept].reset_index(drop=True))
        used = gene != "nontargeting_drop"
        cells = pd.DataFrame({"guide": guide[used], "gene": gene[used]})
        statistic = partial(_trimmed_means if recipe["agg"] == "gene_trim" else _medians,
                            values=_paged(embedding), rows=np.flatnonzero(used))
    else:
        if keep_cells:
            kept = [c for c in ("gene_symbol_0", "cell_barcode_0", "well") if c in meta]
            kept_cells = (np.array(embedding, dtype=np.float32) if isinstance(embedding, np.memmap)
                          else embedding.astype(np.float32), meta[kept].reset_index(drop=True))
        cells = pd.DataFrame(np.array(embedding, dtype=np.float32) if isinstance(embedding, np.memmap)
                             else embedding.astype(np.float32), columns=pcs)
        cells["guide"], cells["gene"] = guide, gene
        cells = cells[cells.gene != "nontargeting_drop"]
        statistic = _trimmed_means if recipe["agg"] == "gene_trim" else _medians
    grouped = cells.groupby(["guide", "gene"])
    guides = statistic(grouped, cells, pcs)
    guides.insert(0, "n_cells", grouped.size())
    guides = guides.reset_index()
    if recipe["agg"] in ("gene", "gene_trim"):
        grouped = cells.groupby("gene")
        genes = statistic(grouped, cells, pcs)
        genes.insert(0, "n_cells", grouped.size())
    else:
        grouped = guides.groupby("gene")
        genes = grouped[pcs].median()
        genes.insert(0, "n_cells", grouped.n_cells.sum())
    genes = genes[genes.n_cells > min_cells].reset_index()
    guide_record = None
    if guide_tvn is not None:
        genes, guides, guide_record = _guide_level_tvn(genes, guides, pcs, recipe, prefix, guide_tvn)
    if universe:
        listed = (read_table(universe, canonicalise=False, report=None).gene.astype(str).tolist()
                  if isinstance(universe, str) and not universe.endswith(".json") else
                  _json_list(universe))
        have = set(genes.gene)
        is_control = genes.gene.str.lower().str.startswith((prefix.lower(), "ntpseudo"))
        order = [g for g in listed if g in have] + list(genes.gene[is_control])
        genes = genes.set_index("gene").loc[order].reset_index()
        guides = guides[guides.gene.isin(set(order))].reset_index(drop=True)
    timing["aggregate_s"] = round(time.time() - started, 1)
    _phase("done")
    made = {"mode": "out_of_core" if streamed else "in_memory", "cells": int(len(cells)), "pcs": None,
            "tvn_dims": int(embedding.shape[1]), "runtime": timing, "kept_cells": kept_cells,
            "embedding_on_disk": disk is not None}
    del embedding, cells
    if guide_record is not None:
        made["guide_tvn"] = guide_record
    return genes, guides, made


def block_scaling_weights(widths: Sequence[int], kept: Optional[Sequence[int]] = None
                          ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """The per-column weights that give every column block the same total variance (item 1200).

    The profile recipe centres and scales every column by well before the
    PCA, so each column then has variance 1 within each well. Multiplying
    the columns of a block of ``k`` kept columns by ``1 / sqrt(k)`` makes
    the block's variances sum to 1 within each well, whatever its width: a
    block of 900 measured features and a block of 768 embedding dimensions
    then weigh the same in the PCA, instead of in proportion to their
    widths. A block with no kept column gets no weight.

    :param widths: the widths of consecutive blocks, in column order.
    :param kept: the positions of the columns kept (the clean's
        ``columns_kept``), or None for every column.
    :returns: ``(weights, record)``: one float64 weight per kept column, and
        ``{"widths", "kept", "weights"}`` per block.
    :raises ValueError: for a width below 1, or a kept position outside the blocks.
    """
    widths = [int(w) for w in widths]
    if not widths or min(widths) < 1:
        raise ValueError(f"column_blocks must be widths of 1 or more; got {widths}")
    edges = np.cumsum([0] + widths)
    kept = np.arange(edges[-1]) if kept is None else np.asarray(kept, np.int64)
    if len(kept) and (kept.min() < 0 or kept.max() >= edges[-1]):
        raise ValueError(f"a kept column lies outside the {int(edges[-1])} columns of the blocks")
    block = np.searchsorted(edges, kept, side="right") - 1
    counts = np.bincount(block, minlength=len(widths))
    scale = np.zeros(len(widths), np.float64)
    scale[counts > 0] = 1.0 / np.sqrt(counts[counts > 0])
    return scale[block], {"widths": widths, "kept": counts.astype(int).tolist(),
                          "weights": [float(w) for w in scale]}


def _profile_rows(meta: pd.DataFrame, recipe: Mapping[str, Any], prefix: str,
                  control_guides: Sequence[str], pseudo_prefix: str = "NTpseudo_"
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """The guide row and gene row every cell of :func:`cells_to_profiles` is aggregated into.

    :param meta: the cell labels (``gene_symbol_0`` with control genes suffixed ``_<guide>``,
        ``cell_barcode_0``).
    :param recipe: a :func:`profile_recipe`; its ``nt`` names the control rows (``'pseudo'``:
        :func:`nt_pseudo_genes`, ``'barcode'``: ``<prefix>_<guide>``).
    :param prefix: the control gene prefix.
    :param control_guides: every control guide of the screen.
    :param pseudo_prefix: as in :func:`nt_pseudo_genes`.
    :returns: ``(guide, gene)``, one entry per cell.
    """
    control = meta.gene_symbol_0.str.startswith(prefix).to_numpy()
    guide = np.where(control, meta.gene_symbol_0.str.split("_", n=1).str[1], meta.cell_barcode_0).astype(str)
    gene = np.where(control, prefix, meta.gene_symbol_0).astype(str)
    if recipe["nt"] == "pseudo":
        gene = nt_pseudo_genes(guide, gene, sorted(control_guides), control_prefix=prefix,
                               pseudo_prefix=pseudo_prefix)
    else:
        gene = np.where(control, np.char.add(f"{prefix}_", guide), gene)
    return guide, gene


def _guide_level_tvn(genes: pd.DataFrame, guides: pd.DataFrame, pcs: Sequence[str], recipe: Mapping[str, Any],
                     prefix: str, options: Mapping[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Whiten the guide and gene rows on the non-targeting GUIDE rows (item 1141d).

    A second TVN on top of the cell-level one: the guide rows and the gene
    rows are whitened together by :func:`tvn_on_controls` (no batch,
    rotation ``'eigh'``), fitted on the control guide rows only, through
    :func:`spacr.ops_cluster_search.resolve_whitening` and its ``_whiten``,
    the one whitening the cluster search uses. With ``whiten_epsilon`` None
    the epsilon and the component cap are chosen from data by the
    ``criterion`` of ``options`` (item 1173, :data:`GUIDE_TVN_CRITERIA`):
    ``'guide_replicates'`` (the default) scores every candidate by how well
    two guides of the same targeting gene agree
    (:func:`spacr.ops_cluster_search.choose_whitening_by_replicates`) and
    reads no known biology, so the CORUM and STRING metrics of the profiles
    are not tuned on; ``'known_pairs'`` (settings before schema 1161) scores
    them on the CORUM and STRING pairs of the targeting gene rows
    (:func:`spacr.ops_cluster_search.choose_whitening`), the pairs the
    metrics later score, and falls back to the cell-level default without
    known biology. The record names the ``criterion`` used. With the
    ``'guide'`` aggregation a gene row is then the median of its whitened
    guide rows; otherwise the gene rows are the whitened rows themselves.

    :param genes: the gene rows (``gene``, ``n_cells``, ``pcs``).
    :param guides: the guide rows (``guide``, ``gene``, ``n_cells``, ``pcs``).
    :param pcs: the profile columns.
    :param recipe: a :func:`profile_recipe`.
    :param prefix: the control gene prefix.
    :param options: ``whiten_epsilon`` (None = choose), ``criterion``
        (``'guide_replicates'`` when missing), ``known_biology`` (a callable
        or None, called only by ``'known_pairs'``) and an optional ``seed``.
    :returns: ``(genes, guides, record)``; the profile columns are
        ``PC_0`` onwards, one per component kept. With fewer than two
        control guide rows the rows are returned unchanged and the record
        says why.
    """
    from . import ops_cluster_search as ocs
    from .ops_reference import CONTROL_PREFIXES, is_control

    prefixes = (prefix, *CONTROL_PREFIXES)
    reference_guides = is_control(guides.gene.astype(str), prefixes)
    control_genes = is_control(genes.gene.astype(str), prefixes)
    if int(reference_guides.sum()) < 2:
        return genes, guides, {"mode": "skipped", "control_guides": int(reference_guides.sum()),
                               "reason": "fewer than two control guide rows to fit the whitening on"}
    x = np.vstack([guides[list(pcs)].to_numpy(np.float64), genes[list(pcs)].to_numpy(np.float64)])
    reference = np.concatenate([reference_guides, np.zeros(len(genes), bool)])
    target = np.concatenate([np.zeros(len(guides), bool), ~control_genes])
    epsilon = options.get("whiten_epsilon")
    criterion = guide_tvn_criterion(options.get("criterion", GUIDE_TVN_CRITERIA[0]))
    seed = int(options.get("seed", 0))
    if epsilon is not None:
        record = ocs.resolve_whitening(x, reference, target, None, n_pc=len(pcs), epsilon=float(epsilon), seed=seed)
        record["criterion"] = "fixed"
    elif criterion == "guide_replicates":
        targeting_guides = np.concatenate([~reference_guides, np.zeros(len(genes), bool)])
        null_rows = np.concatenate([reference_guides, np.zeros(len(genes), bool)])
        record = ocs.resolve_whitening(x, reference, targeting_guides, None, n_pc=len(pcs), epsilon=None, seed=seed,
                                       groups=guides.gene.astype(str).to_numpy()[~reference_guides],
                                       null_rows=null_rows,
                                       null_groups=guides.gene.astype(str).to_numpy()[reference_guides])
        record["uses_scoring_references"] = False
    else:
        kb = None
        known = options.get("known_biology")
        if known is not None:
            kb = known(genes.gene.astype(str).to_numpy()[~control_genes])
        record = ocs.resolve_whitening(x, reference, target, kb, n_pc=len(pcs), epsilon=None, seed=seed)
        record["criterion"] = "known_pairs"
        record["uses_scoring_references"] = kb is not None
        if kb is not None:
            record["warning"] = GUIDE_TVN_LEAKAGE_WARNING
    record["control_guides"] = int(reference_guides.sum())
    logging.getLogger(__name__).info("guide-level TVN whitening: criterion %s, whiten_epsilon %g, %d components",
                                     record["criterion"], record["whiten_epsilon"], record["components"])
    w = ocs._whiten(x, reference, int(record["components"]), float(record["whiten_epsilon"]))
    out = [f"PC_{j}" for j in range(w.shape[1])]
    guides = pd.concat([guides.drop(columns=list(pcs)).reset_index(drop=True),
                        pd.DataFrame(w[:len(guides)], columns=out)], axis=1)
    if recipe["agg"] == "guide":
        medians = guides.groupby("gene")[out].median()
        whitened = medians.loc[genes.gene.astype(str)].to_numpy()
    else:
        whitened = w[len(guides):]
    genes = pd.concat([genes.drop(columns=list(pcs)).reset_index(drop=True),
                       pd.DataFrame(whitened, columns=out)], axis=1)
    return genes, guides, record


def _regress_profile_cells(values: List[np.ndarray], metas: List[pd.DataFrame], kinds: Sequence[str],
                           fit: str, control_prefix: str) -> Dict[str, Any]:
    """Run :func:`regress_nuisance` on the per-well cell arrays of a profile run, in place.

    :param values: one feature array per well.
    :param metas: the matching tables, with the ``nz_*`` covariates of :func:`_profile_well`.
    :param kinds: the sources from :func:`nuisance_kinds`.
    :param fit: ``'controls'`` or ``'all'``.
    :param control_prefix: the control gene prefix.
    :returns: the record kept in the run's ``info["nuisance"]``.
    """
    if fit not in ("controls", "all"):
        raise ValueError(f"ops_profile_nuisance_fit must be 'controls' or 'all'; got {fit!r}")
    names = [c for c in metas[0].columns if str(c).startswith(_NUISANCE_PREFIX)
             and c != f"{_NUISANCE_PREFIX}field"]
    if not names and "field" not in kinds:
        raise ValueError("ops_profile_nuisance needs the nz_* covariate columns in the cell metadata; "
                         "build the metadata with _profile_well(..., nuisance=...)")
    controls = [m.gene_symbol_0.str.startswith(control_prefix).to_numpy() for m in metas]
    used = controls if fit == "controls" else [np.ones(len(m), bool) for m in metas]
    made = regress_nuisance(
        values, [m[names].to_numpy(np.float64) for m in metas], used,
        [m[f"{_NUISANCE_PREFIX}field"].to_numpy() for m in metas] if "field" in kinds else None)
    return {"sources": list(kinds), "fit": fit, "covariate_names": names, "n_fit": made["n_fit"],
            "coefficients": made["coefficients"].tolist(), "covariate_mean": made["mean"].tolist(),
            "covariate_scale": made["scale"].tolist()}


@_at_a_fixed_thread_count
def profile_cell_tables(settings: Mapping[str, Any], report: Optional[Callable[[str], None]] = None,
                        state: str = "interphase_rule", classifier: Optional[Mapping[str, Any]] = None
                        ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Gene profiles from stored per-well cell tables, without any image step.

    The cells of every well are filtered and imputed (:func:`_profile_well`),
    embedded by a PCA keeping ``ops_profile_pca_variance`` of the variance
    (default 99 %, :func:`_profile_embedding`) or the components
    ``ops_profile_pca_components`` asks for (:func:`profile_pca_components`,
    recorded in ``info["pca"]``), normalised by TVN on the control cells
    with the well as batch (:func:`tvn_on_controls`, whitening epsilon
    ``ops_tvn_whiten_epsilon``; 0 is Brieflow's TVN and is computed at
    single precision as Brieflow does, a positive value at double), and
    reduced to guides (median of cells) and genes (median of guides, or of
    cells; with the ``gene_trim`` recipe both take the 10 % trimmed mean of
    their cells), keeping rows with more than ``ops_profile_min_cells``
    cells (:func:`cells_to_profiles`). A hits table can then keep only
    active genes and the control rows.

    :param settings: read for ``ops_profile_cells`` (a folder of
        ``raw_<well>.parquet`` tables with ``well``, ``sgRNA``, ``gene``,
        ``mitotic`` and feature columns, or ``{plate: folder}``),
        ``ops_profile_wells``, ``plate``, ``ops_profile_recipe``
        (a preset name or a mapping), the row settings of
        :data:`PROFILE_ROWS` (:func:`resolve_profile_settings`),
        ``ops_tvn_whiten_epsilon``, ``ops_well_statistics``,
        ``ops_profile_min_cells``, ``ops_profile_phase_filter`` (keep only the cells
        of one ``cell_cycle_stage``, for example ``"G1"``), ``ops_profile_active_filter``
        (``{"hits_table": path, "fdr": 0.05}``: genes with any ``*_fdr``
        column below ``fdr``), ``ops_profile_shrinkage`` (``'eb_nt'``:
        :func:`spacr.gene_measurement_compare.shrink_gene_profiles`, with
        ``ops_profile_shrinkage_prior_df``), ``ops_profile_weighting``
        (``'contrastive_wiener'``:
        :func:`spacr.gene_measurement_compare.contrastive_weighting`) and
        ``ops_control_prefix``, ``ops_profile_guide_tvn`` with
        ``ops_profile_guide_tvn_whiten_epsilon`` (:func:`guide_tvn_options`),
        ``ops_profile_clean_scope`` (item 1159c; :data:`CLEAN_SCOPES`):
        ``'well'`` (the default) filters and imputes every well on its own
        cells (:func:`_profile_well`); ``'plate'`` reads every well's cells
        of the state with :func:`stream_store_wells` and cleans them over ALL
        wells together (:func:`clean_cell_features`, rule ``'s13c'``:
        columns with 5 % or more missing over the plate dropped, the plate
        median filled in, constant columns dropped), the recipe of Paper's
        s13c script; ``'plate'`` refuses ``knn`` impute, ``lof``, a
        classifier state and nuisance covariates. And
        ``ops_profile_out_of_core`` with ``ops_profile_scratch_dir`` (item
        1159): the same scope runs with the wells as float32 ``.npy`` files
        in a new folder under the scratch folder (``'well'``: one well in
        memory at a time; ``'plate'``: streamed, never a whole well) and the
        embedding memory-mapped there, deleted at the end. The switch never
        changes the profiles: each scope is bit-identical in memory and out
        of core. ``info["mode"]``, ``info["loader"]`` (``'per_well'`` or
        ``'streamed'``) and ``info["clean_scope"]`` say what ran.
        Shrinkage and weighting run on every gene before the active-gene
        filter, as in the aggregate phase. ``ops_profile_feature_weights``
        (item 1177, off by default; :func:`profile_feature_weights`)
        multiplies each feature family's centre-scaled columns before the
        PCA, recorded as ``info["feature_weights"]`` only when set.
        ``ops_profile_left_out_features`` (item 1296) names the columns no
        profile is made from, listed in ``info["left_out_features"]``.
        ``ops_profile_feature_selection`` (item 1183, off by default;
        :func:`select_profile_features`, label-free) keeps the features whose
        guide-replicate agreement reaches
        ``ops_profile_feature_selection_min_agreement`` and that correlate
        at most ``ops_profile_feature_selection_max_correlation`` with a
        kept one; ``info["feature_selection"]`` (so ``runtime.json``) then
        names the kept and dropped features.
    :param report: called with progress lines.
    :param state: the cell state profiled (:data:`CELL_STATES`); each
        state goes through the whole recipe on its own, as Brieflow profiles
        interphase and mitotic cells.
    :param classifier: the mitotic classifier bundle the classifier states
        call cells with (:func:`spacr.ops_mitotic.load_mitotic_classifier`).
    :returns: ``(genes, guides, info)``: ``genes`` has ``gene``,
        ``n_cells`` and ``PC_*`` (``w_*`` once weighted); ``guides`` has
        ``guide``, ``gene``, ``n_cells`` and the same columns; ``info``
        counts cells and components, times each step and, when used,
        records the shrinkage or weighting.
    :raises ValueError: for a bad setting, a missing table, an unknown
        shrinkage or weighting, or both asked for at once.

    HOW EXACTLY A PROFILE REPEATS. On ONE machine at ONE thread count a
    re-run gives bit-identical tables. BETWEEN thread counts, or between
    machines, it is equal within a tolerance and not to the last bit: every
    value within 2e-3 relative, no value changing sign, and the order of the
    genes within each component unchanged (rank correlation at or above
    0.9999). The reason is the covariance, which a threaded matrix product
    sums in an order that depends on the number of threads; the float32
    projection and the per-gene means after it carry that difference a little
    further. The count the tables were made at is ``blas_threads`` of the
    result.
    """
    import time

    from .ops_engine import _ph_feature_columns
    from .tabular import read_table, table_columns

    shrinkage = str(settings.get("ops_profile_shrinkage") or "").strip().lower() or None
    weighting = str(settings.get("ops_profile_weighting") or "").strip().lower() or None
    if shrinkage not in (None, "eb_nt"):
        raise ValueError(f"ops_profile_shrinkage must be empty or eb_nt; got {shrinkage!r}")
    if weighting not in (None, "contrastive_wiener"):
        raise ValueError(f"ops_profile_weighting must be empty or contrastive_wiener; got {weighting!r}")
    if shrinkage and weighting:
        raise ValueError("ops_profile_weighting and ops_profile_shrinkage both remove what the control "
                         "guides explain; stacked, no direction is left, so choose one")
    say = report or (lambda text: None)
    recipe, settings = resolve_profile_settings(settings)
    prefix = str(settings.get("ops_control_prefix") or "nontargeting")
    epsilon = float(settings["ops_tvn_whiten_epsilon"])
    min_cells = int(settings.get("ops_profile_min_cells", 10))
    kinds = nuisance_kinds(settings.get("ops_profile_nuisance"))
    phase = str(settings.get("ops_profile_phase_filter") or "").strip() or None
    tables = _cell_tables(settings.get("ops_profile_cells"), str(settings.get("plate") or ""),
                          settings.get("ops_profile_wells"))
    features, unprofiled = _without_left_out(
        _ph_feature_columns(table_columns(tables[0][2], canonicalise=False)), settings)
    _refuse_mixed_definitions({(plate, well): [path] for plate, well, path in tables}, features)
    timing: Dict[str, Any] = {"plates": sorted({t[0] for t in tables})}
    started = time.time()
    out_of_core = bool(settings.get("ops_profile_out_of_core", False))
    scratch = None
    if out_of_core:
        root = settings.get("ops_profile_scratch_dir") or None
        if root:
            os.makedirs(str(root), exist_ok=True)
        scratch = tempfile.mkdtemp(prefix="spacr_profile_wells_", dir=root)
    scope = clean_scope(settings.get("ops_profile_clean_scope"))
    streamed = scope == "plate"
    if streamed and not _streams(recipe, state, kinds):
        raise ValueError("ops_profile_clean_scope 'plate' cleans every well's raw features together, which "
                         "knn impute, lof, a classifier cell state and nuisance covariates cannot follow (each "
                         "needs its well whole and filtered first); use ops_profile_clean_scope 'well'")
    try:
        metas, values, columns, control_guides = [], [], None, set()
        excluded: List[pd.DataFrame] = []
        for plate, well, path in tables:
            listed = read_table(path, canonicalise=False, report=None, columns=["sgRNA", "gene"])
            control_guides |= set(listed.sgRNA[listed.gene.astype(str).str.startswith(prefix)].astype(str))
            if streamed:
                left_out = _rescue_left_out(path, settings, state, classifier, phase)
                if left_out is not None:
                    excluded.append(left_out)
                continue
            meta, x, cols = _profile_well(path, plate, well, features, recipe, columns, prefix, state,
                                          classifier, nuisance=kinds, phase=phase, settings=settings,
                                          left_out=None if settings.get("ops_profile_include_biased_rescues")
                                          else excluded)
            columns = columns or cols
            metas.append(meta)
            if scratch is not None:
                stored = os.path.join(scratch, f"well_{len(values):04d}.npy")
                np.save(stored, x)
                del x
                x = np.load(stored, mmap_mode="r+")
            values.append(x)
            say(f"profile: {plate} {well}: {len(meta)} {state}{' ' + phase if phase else ''} cells")
        if streamed:
            filters = (["mitotic"] if state == "interphase_rule" else []) + (["cell_cycle_stage"] if phase else [])
            present = set.intersection(*(set(table_columns(path, canonicalise=False)) for _p, _w, path in tables))
            filters += [c for c in RESCUE_BIAS_COLUMNS if c in present]
            values, metas, loaded = stream_store_wells(
                {(plate, well): [path] for plate, well, path in tables}, features, scratch,
                control_prefix=prefix, row_filter=partial(_stream_keep, state=state, phase=phase,
                                                          settings=settings),
                filter_columns=filters, nonfinite_to_nan=True, batch_column="plate_well")
            columns = list(features)
            for (plate, well), n in zip(loaded["wells"], loaded["cells"]):
                say(f"profile: {plate} {well}: {n} {state}{' ' + phase if phase else ''} cells (streamed)")
        timing["load_and_filter_s"] = round(time.time() - started, 1)
        removed = removed_timing = None
        if kinds:
            started = time.time()
            removed = _regress_profile_cells(values, metas, kinds, str(settings.get("ops_profile_nuisance_fit")
                                                                      or "controls"), prefix)
            removed_timing = {"nuisance_s": round(time.time() - started, 1)}
        started = time.time()
        weights, weighted = profile_feature_weights(settings, list(features) if streamed else columns)
        selection = profile_feature_selection(settings)
        genes, guides, made = cells_to_profiles(
            values, metas, recipe, whiten_epsilon=epsilon, control_prefix=prefix, control_guides=control_guides,
            min_cells=min_cells, universe=settings.get("ops_profile_gene_universe"),
            keep_cells=bool(settings.get("ops_etest", False)),
            well_statistics=_check_well_statistics(settings.get("ops_well_statistics")),
            guide_tvn=guide_tvn_options(settings), out_of_core=True if out_of_core else None,
            scratch_dir=scratch, clean=streamed,
            clean_memory_gb=clean_memory_budget(settings) if streamed else None,
            pca_variance=profile_pca_variance(settings), column_weights=weights, feature_selection=selection,
            pca_components=profile_pca_components(settings))
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
    timing.update(made.pop("runtime"))
    guides, genes = profiled_counts(guides, genes, pd.concat(excluded, ignore_index=True) if excluded else None)
    if removed is not None:
        made["nuisance"] = removed
        timing.update(removed_timing)
    started = time.time()
    pcs = [c for c in genes.columns if str(c).startswith("PC_")]
    adjusted: Dict[str, Any] = {}
    if shrinkage:
        genes, guides, adjusted["shrinkage"] = _profile_shrink(genes, guides, pcs, prefix, settings)
    if weighting:
        genes, guides, adjusted["weighting"] = _profile_weight(genes, guides, pcs, prefix)
    active = settings.get("ops_profile_active_filter")
    if active:
        hits = read_table(active["hits_table"], canonicalise=False, report=None)
        fdr = [c for c in hits.columns if c.endswith("_fdr")]
        keep = set(hits.gene[(hits[fdr] < float(active.get("fdr", 0.05))).any(axis=1)])
        is_control = genes.gene.str.lower().str.startswith((prefix.lower(), "ntpseudo"))
        genes = genes[genes.gene.isin(keep) | is_control].reset_index(drop=True)
        is_control = guides.gene.str.lower().str.startswith((prefix.lower(), "ntpseudo"))
        guides = guides[guides.gene.isin(keep) | is_control].reset_index(drop=True)
    timing["aggregate_s"] = round(timing["aggregate_s"] + time.time() - started, 1)
    kept_cells = made.pop("kept_cells")
    info = {"kept_cells": kept_cells} if kept_cells is not None else {}
    info.update({**made, "features": len(made["clean"]["columns_kept"]) if streamed else len(columns),
                 "loader": "streamed" if streamed else "per_well", "clean_scope": scope, "recipe": recipe,
                 "tvn_whiten_epsilon": epsilon, "runtime": timing, **adjusted})
    if weighted is not None:
        info["feature_weights"] = weighted
    if unprofiled:
        info["left_out_features"] = unprofiled
    if "feature_selection" in info:
        names = list(features) if streamed else list(columns)
        record = info["feature_selection"]
        record["kept_features"] = [names[j] for j in record["kept"]]
        record["dropped_unreproducible"] = [names[j] for j in record["unreproducible"]]
        record["dropped_redundant"] = {names[a]: names[b] for a, b in record["redundant"].items()}
    if phase:
        info["phase_filter"] = {"phase": phase, "cells": int(sum(len(m) for m in metas)),
                                "cells_per_gene": genes.set_index("gene")["n_cells"].to_dict()}
    return genes, guides, info


#: Where :func:`profile_cell_tables` cleans the features (``ops_profile_clean_scope``), the
#: first being the default.
CLEAN_SCOPES = ("well", "plate")


def clean_scope(value: Any) -> str:
    """The checked ``ops_profile_clean_scope``: ``'well'`` (None or empty) or ``'plate'``.

    :param value: the setting's value.
    :returns: ``'well'`` or ``'plate'``.
    :raises ValueError: for any other value.
    """
    chosen = str(value or CLEAN_SCOPES[0]).strip().lower()
    if chosen not in CLEAN_SCOPES:
        raise ValueError(f"ops_profile_clean_scope must be one of {list(CLEAN_SCOPES)}; got {value!r}")
    return chosen


def _streams(recipe: Mapping[str, Any], state: str, kinds: Sequence[str]) -> bool:
    """Whether the plate-wide clean (:func:`stream_store_wells` then ``clean=True``) can run.

    Not when a step needs each well whole and filtered first: the ``knn``
    impute, the ``lof`` filter, a classifier cell state (normalised by the
    well) or nuisance covariates (regressed before the clean).
    """
    return (recipe["impute"] == "median" and not recipe["lof"] and not kinds
            and state in ("interphase_rule", "all"))


def _rescue_left_out(path: str, settings: Mapping[str, Any], state: str,
                     classifier: Optional[Mapping[str, Any]], phase: Optional[str]) -> Optional[pd.DataFrame]:
    """The ``guide`` and ``mitotic`` of one stored cell table's cells of ``state`` (and ``phase``) that
    :func:`profile_rescue_keep` leaves out (item 1181), for :func:`profiled_counts`; None when the table
    has no rescue columns or ``ops_profile_include_biased_rescues`` is on."""
    from .tabular import read_table, table_columns

    present = set(table_columns(path, canonicalise=False))
    rescue = [c for c in RESCUE_BIAS_COLUMNS if c in present]
    if not rescue or settings.get("ops_profile_include_biased_rescues"):
        return None
    wanted = ["sgRNA", "gene", "mitotic"] + rescue + (["cell_cycle_stage"] if phase else [])
    if classifier is not None and state not in ("interphase_rule", "all"):
        wanted += [c for c in classifier["features"] if c not in wanted]
        group = classifier.get("normalise_by")
        if group and group not in wanted:
            wanted.append(group)
    frame = read_table(path, canonicalise=False, report=None, columns=wanted)
    keep = _state_keep(frame, state, classifier)
    if phase:
        keep = keep & (frame["cell_cycle_stage"].astype(str).to_numpy() == phase)
    out = keep & ~profile_rescue_keep(frame, settings)
    gene = frame["gene"].astype(str).to_numpy()[out]
    guide = frame["sgRNA"].astype(str).to_numpy()[out]
    labels = _label_controls(pd.DataFrame({"plate": "", "well": "", "gene_symbol_0": gene,
                                           "cell_barcode_0": guide}), str(settings.get("ops_control_prefix")
                                                                          or "nontargeting"))
    return pd.DataFrame({"guide": guide, "gene": labels["gene_symbol_0"].to_numpy(),
                         "mitotic": frame["mitotic"].astype(bool).to_numpy()[out]})


def _stream_keep(frame: pd.DataFrame, *, state: str, phase: Optional[str],
                 settings: Optional[Mapping[str, Any]] = None) -> np.ndarray:
    """The cells of one well in ``state`` (and ``phase``), as :func:`_profile_well` keeps them.

    With ``settings``, biased seam rescues go too unless included
    (:func:`profile_rescue_keep`, item 1181).
    """
    keep = _state_keep(frame, state, None)
    if phase:
        keep = keep & (frame["cell_cycle_stage"].astype(str).to_numpy() == phase)
    if settings is not None:
        keep = keep & profile_rescue_keep(frame, settings)
    return keep


#: The criteria the automatic guide-level whitening epsilon can be chosen on
#: (``ops_profile_guide_tvn_tuning``, item 1173): ``'guide_replicates'``
#: (the default since settings schema 1161) is label-free, same-gene guide
#: agreement; ``'known_pairs'`` (files stamped before) is the CORUM and
#: STRING pairs the profile metrics score, kept only to reproduce them.
GUIDE_TVN_CRITERIA = ("guide_replicates", "known_pairs")

#: The warning of a guide-level whitening tuned on the scoring references.
GUIDE_TVN_LEAKAGE_WARNING = (
    "ops_profile_guide_tvn_tuning 'known_pairs' chooses the guide-level whitening epsilon on the CORUM and STRING "
    "pairs that the profile metrics (recall, pair AUROC, co-clustering) later score: those metrics are then "
    "optimistically biased. Use 'guide_replicates' (the default, label-free) or a fixed number for an unbiased "
    "evaluation; 'known_pairs' is kept to reproduce runs saved before settings schema 1161.")


def guide_tvn_criterion(value: Any) -> str:
    """``ops_profile_guide_tvn_tuning`` checked: one of :data:`GUIDE_TVN_CRITERIA`; empty is the first.

    :param value: the setting value.
    :raises ValueError: for any other value, including a reference name or pair file (tuning on a scoring
        reference is ``'known_pairs'``, which warns).
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return GUIDE_TVN_CRITERIA[0]
    text = str(value).strip().lower()
    if text not in GUIDE_TVN_CRITERIA:
        raise ValueError(f"ops_profile_guide_tvn_tuning must be one of {', '.join(GUIDE_TVN_CRITERIA)}; got "
                         f"{value!r}. The epsilon is never tuned on a reference set the profiles are scored on "
                         f"(item 1173)")
    return text


def guide_tvn_options(settings: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The guide-level TVN options of :func:`cells_to_profiles` from the settings, or None when it is off.

    :param settings: read for ``ops_profile_guide_tvn`` (off by default),
        ``ops_profile_guide_tvn_whiten_epsilon`` (``'auto'`` by default:
        chosen from data), ``ops_profile_guide_tvn_tuning`` (the criterion
        of ``'auto'``, :func:`guide_tvn_criterion`: ``'guide_replicates'``
        by default, same-gene guide agreement, no known biology read;
        ``'known_pairs'``, the CORUM and STRING pairs of the reference
        folder through :func:`spacr.ops_cluster_search.build_known_biology`,
        warns with :data:`GUIDE_TVN_LEAKAGE_WARNING`) and
        ``ops_cluster_search_seed``.
    :returns: None, or ``whiten_epsilon``, ``criterion``, ``known_biology``
        (None unless the criterion is ``'known_pairs'`` and the epsilon is
        chosen) and ``seed``.
    """
    from . import ops_cluster_search as ocs
    from .ops_settings import OPS_DEFAULTS

    if not settings.get("ops_profile_guide_tvn"):
        return None
    epsilon = ocs.whiten_setting({"ops_profile_guide_tvn_whiten_epsilon":
                                  settings.get("ops_profile_guide_tvn_whiten_epsilon", "auto")},
                                 "ops_profile_guide_tvn_whiten_epsilon")
    criterion = guide_tvn_criterion(settings.get("ops_profile_guide_tvn_tuning",
                                                 OPS_DEFAULTS["ops_profile_guide_tvn_tuning"]))

    def known_biology(names):
        """The known biology of the targeting genes, or None when the references are not there."""
        try:
            return ocs.build_known_biology(names, {"ops_cluster_search_references":
                                                   OPS_DEFAULTS["ops_cluster_search_references"], **settings})
        except ValueError:
            return None
    leaky = epsilon is None and criterion == "known_pairs"
    if leaky:
        warnings.warn(GUIDE_TVN_LEAKAGE_WARNING, UserWarning, stacklevel=2)
        logging.getLogger(__name__).warning(GUIDE_TVN_LEAKAGE_WARNING)
    return {"whiten_epsilon": epsilon, "criterion": criterion, "known_biology": known_biology if leaky else None,
            "seed": int(settings.get("ops_cluster_search_seed") or 0)}


def _medians(grouped, cells: pd.DataFrame, pcs: Sequence[str], *,
             values: Optional[np.ndarray] = None, rows: Optional[np.ndarray] = None) -> pd.DataFrame:
    """The median of every group's cells.

    Without ``values`` this is ``grouped[pcs].median()`` of the per-cell
    table. With ``values`` (the out-of-core path, item 1175) no per-cell
    table exists: each group's rows are read from ``values`` one group at a
    time and reduced as pandas reduces them (in float64, gaps skipped, the
    mean of the two middle values for an even count, the result cast back
    to the values' precision), so the output is byte-identical to the
    per-cell table's median (tests/test_streamed_median_1175.py) while the
    memory held is one group, not the embedding.

    :param values: the cells' values when they are not columns of
        ``cells`` (one C-ordered array or a page-dropping memory map).
    :param rows: the row of ``values`` of every row of ``cells`` (None:
        the same row).
    """
    if values is None:
        return grouped[list(pcs)].median()
    index = grouped.size().index
    positions = grouped.indices
    out = np.zeros((len(index), len(pcs)), values.dtype)
    for row, key in enumerate(index):
        take = positions[key] if rows is None else rows[positions[key]]
        block = np.asarray(values[take], dtype=np.float64)
        if np.isnan(block).any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[row] = np.nanmedian(block, axis=0)
        else:
            out[row] = np.median(block, axis=0)
    return pd.DataFrame(out, index=index, columns=list(pcs))


def _trimmed_means(grouped, cells: pd.DataFrame, pcs: Sequence[str], *,
                   values: Optional[np.ndarray] = None, rows: Optional[np.ndarray] = None) -> pd.DataFrame:
    """The 10 % trimmed mean of every group's cells, at the cells' precision.

    Each group's cells are taken in table order and reduced with
    ``scipy.stats.trim_mean`` (:data:`PROFILE_TRIM_FRACTION` from each end),
    as the Design D aggregation does, so the result matches it value for
    value.

    :param values: the cells' values when they are not columns of
        ``cells`` (the out-of-core path of item 1159 keeps the embedding as
        one C-ordered array, the layout ``cells[pcs].to_numpy()`` has, and
        groups a table of labels only).
    :param rows: the row of ``values`` of every row of ``cells`` (None:
        the same row).
    """
    from scipy.stats import trim_mean

    if values is None:
        values = cells[list(pcs)].to_numpy()
    index = grouped.size().index
    positions = grouped.indices
    out = np.zeros((len(index), len(pcs)), values.dtype)
    for row, key in enumerate(index):
        take = positions[key] if rows is None else rows[positions[key]]
        out[row] = trim_mean(values[take], PROFILE_TRIM_FRACTION, axis=0)
    return pd.DataFrame(out, index=index, columns=list(pcs))


def _json_list(value: Any) -> List[str]:
    """A list given inline or as the path of a JSON list."""
    import json

    if isinstance(value, str):
        with open(value, encoding="utf-8") as handle:
            value = json.load(handle)
    return [str(v) for v in value]


def _keep_cells(folder: str, embedding: np.ndarray, meta: pd.DataFrame) -> None:
    """Write the per-cell aligned embedding the etest phase reads (item 917).

    :param folder: the profile run folder.
    :param embedding: cells by TVN dimensions, single precision.
    :param meta: ``gene_symbol_0``, ``cell_barcode_0`` and ``well`` when
        present, one row per cell.
    """
    from .tabular import write_table

    os.makedirs(folder, exist_ok=True)
    np.save(os.path.join(folder, "cells_E.npy"), embedding)
    write_table(meta, os.path.join(folder, "cells_meta.parquet"), canonicalise=False)


def _profile_shrink(genes: pd.DataFrame, guides: pd.DataFrame, pcs: Sequence[str], prefix: str,
                    settings: Mapping[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Shrink the gene profiles toward the controls by their guides' reliability (item 902).

    :param genes: the gene rows, ``gene``, ``n_cells`` and ``pcs``.
    :param guides: the guide rows, ``guide``, ``gene``, ``n_cells`` and ``pcs``.
    :param pcs: the profile columns.
    :param prefix: the control gene prefix.
    :param settings: read for ``ops_profile_shrinkage_prior_df`` (4 when empty).
    :returns: ``(genes, guides, record)``: the shrunk gene rows in the order
        of ``genes``, the guide rows unchanged, and the shrinkage parameters
        with the median shrink factor.
    """
    from .gene_measurement_compare import shrink_gene_profiles

    prior = settings.get("ops_profile_shrinkage_prior_df")
    prior = 4.0 if prior is None else float(prior)
    shrunk, factor, params = shrink_gene_profiles(guides, pcs, control_prefix=prefix, prior_df=prior)
    out = genes[["gene", "n_cells"]].merge(shrunk[["gene", *pcs]], on="gene", how="inner")
    return out, guides, {**params, "median_factor": float(factor.median())}


def _profile_weight(genes: pd.DataFrame, guides: pd.DataFrame, pcs: Sequence[str], prefix: str
                    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Weight the gene and guide profiles by signal over guide noise (item 907).

    :param genes: the gene rows, ``gene``, ``n_cells`` and ``pcs``.
    :param guides: the guide rows, ``guide``, ``gene``, ``n_cells`` and ``pcs``.
    :param pcs: the profile columns.
    :param prefix: the control gene prefix.
    :returns: ``(genes, guides, record)``: both tables in the weighted space
        (``w_*`` columns, only the directions with a weight above 0, as the
        harness keeps them) and the directions kept, ``kbar`` and the
        number of control guides.
    :raises ValueError: when fewer than two directions rise above the noise.
    """
    from .gene_measurement_compare import contrastive_weighting

    weighted_genes, weighted_guides, info = contrastive_weighting(genes, guides, pcs, control_prefix=prefix)
    record = {"directions_kept": int(info["directions_kept"]), "kbar": float(info["kbar"]),
              "nt_guides": int(info["nt_guides"])}
    return weighted_genes, weighted_guides, record


def _profile_covariates(settings: Mapping[str, Any], guides: pd.DataFrame) -> Dict[str, float]:
    """Cells per guide of every gene: from ``ops_eval_covariates`` or the guide table."""
    from .tabular import read_table

    path = settings.get("ops_eval_covariates")
    if path:
        table = read_table(path, canonicalise=False, report=None)
        return dict(zip(table.gene, table.cells_per_guide.astype(float)))
    grouped = guides.groupby("gene").n_cells
    return (grouped.sum() / grouped.size()).astype(float).to_dict()


#: The environment variables that set the thread count of the BLAS and
#: OpenMP libraries numpy, scipy and scikit-learn load.
_BLAS_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                          "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def _blas_threads(settings: Mapping[str, Any]) -> int:
    """The thread count ``ops_blas_threads`` asks for, its default when unset."""
    from .ops_settings import OPS_DEFAULTS

    value = settings.get("ops_blas_threads")
    value = OPS_DEFAULTS["ops_blas_threads"] if value is None else int(value)
    if value < 1:
        raise ValueError(f"ops_blas_threads must be at least 1; got {value}")
    return value


@contextmanager
def _pinned_blas(pin: bool, threads: int = 1):
    """Hold the BLAS and OpenMP thread pools at ``threads`` threads while the block runs.

    A matrix product summed over several threads adds in an order that
    depends on the thread count, so the last bits of a PCA or a covariance
    change with it; a fixed count fixes them, and a result is reproduced
    exactly only at the count it was made with. threadpoolctl limits the
    pools already loaded; without it the thread-count variables are set,
    which only reaches libraries loaded afterwards. Both are restored on
    exit.

    :param pin: False leaves every pool as it is.
    :param threads: the thread count (``ops_blas_threads``).
    :returns: a context manager that yields ``"threadpoolctl"``,
        ``"environment"`` or None (nothing pinned).
    """
    held = _BLAS_CHOICE.set((int(threads) if pin else None,))
    try:
        with _limited_blas(pin, threads) as how:
            yield how
    finally:
        _BLAS_CHOICE.reset(held)


@contextmanager
def _limited_blas(pin: bool, threads: int):
    """The limits of :func:`_pinned_blas`, without the record of the choice."""
    if not pin:
        yield None
        return
    threads = int(threads)
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        threadpool_limits = None
    if threadpool_limits is not None:
        with threadpool_limits(limits=threads):
            yield "threadpoolctl"
        return
    saved = {name: os.environ.get(name) for name in _BLAS_THREAD_VARIABLES}
    try:
        for name in _BLAS_THREAD_VARIABLES:
            os.environ[name] = str(threads)
        yield "environment"
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


#: Why a cluster_sweep's implicit consensus was
#: skipped and how to get it: the ``consensus_skipped`` record of the run
#: summary (item 1189). The run has no guide rows to redraw.
CONSENSUS_SKIPPED_NO_GUIDES = {
    "reason": "no ops_consensus_guides for ready rows (ops_cluster_rows) and no profile guide table; "
              "the output is the single-run sweep alone",
    "fix": "give ops_consensus_guides (a table with gene, n_cells and the rows' columns) or run the profile "
           "phase first; the phase cluster_sweep_only makes the sweep-only run explicit"}


def run_profile_phases(settings: Mapping[str, Any], phases: Sequence[str] = ("profile", "evaluate"),
                       report: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """The OPS profile path: stored cell tables -> gene profiles -> metrics.

    ``profile`` runs :func:`profile_cell_tables` and writes ``genes.parquet``
    and ``guides.parquet``; ``evaluate`` embeds the gene rows with more than
    ``ops_profile_min_cells`` cells (:func:`spacr.ops_reference.gene_space_rows`:
    :func:`spacr.ops_reference.embed_gene_profiles`, or the weighted ``w_*``
    rows as they are, the space the clustering phases use) and writes ``metrics.csv`` (:func:`spacr.ops_reference.evaluate_gene_profiles`),
    ``metrics.extra.csv`` (:func:`spacr.ops_reference.specificity_metrics`)
    and ``per_gene.csv.gz``. Everything goes to
    ``<dst_root>/ops_profile/<ops_profile_run>``, with ``runtime.json``
    holding the settings, counts and seconds per step.

    :param settings: the OPS settings; missing keys take the defaults of
        :func:`spacr.ops_settings.ops_defaults`. Read here: ``dst_root``,
        ``ops_profile_run`` (the plates when empty), ``ops_profile_similarity``
        (empty, ``'cosine'`` or ``'gene_cosine'``), ``ops_profile_min_cells``, ``ops_reference_dir``,
        ``ops_eval_covariates`` (a table with ``gene`` and
        ``cells_per_guide``; the guide table's own cells per guide when
        empty), ``ops_deterministic_blas`` (True holds the BLAS and OpenMP
        pools at ``ops_blas_threads`` threads, so a re-run of the same
        settings file gives bit-identical tables), the ``ops_eval_*``
        settings and those of
        :func:`profile_cell_tables`.
    :param phases: ``"profile"``, ``"evaluate"`` or both, and the alpha
        ``"etest"`` (item 917, :func:`spacr.gene_measurement_compare.etest_phase`;
        with ``ops_etest`` on, the profile phase keeps the first cell state's
        per-cell embedding as ``cells_E.npy`` and ``cells_meta.parquet``) and
        ``"cluster_sweep"`` (item 916,
        :func:`spacr.ops_clusters.cluster_sweep_phase`), ``"cluster_search"``
        (item 1123, :func:`spacr.ops_cluster_search.cluster_search_phase`), ``"cluster_consensus"``
        (item 928, :func:`spacr.ops_clusters.cluster_consensus_phase`; also
        after ``"cluster_sweep"``, the default since item 1189;
        ``"cluster_sweep_only"`` leaves it out. That implicit consensus is skipped, with
        :data:`CONSENSUS_SKIPPED_NO_GUIDES` as ``consensus_skipped`` in
        ``info`` and ``runtime.json``, a progress line and a logged warning,
        when there are no guide rows, while a named
        ``"cluster_consensus"`` still raises) and
        ``"cluster_bench_test"`` (item 929,
        :func:`spacr.ops_clusters.cluster_bench_test_phase`) and
        ``"cluster_maxproj"`` (item 992,
        :func:`spacr.ops_maxproj.cluster_maxproj_phase`), which run after
        them under the same BLAS pin, and ``"voyager3"`` (item 973,
        :func:`spacr.voyager3.run_voyager3`, the clusters' biological roles
        from UniProt facts through the user's AI provider), last.
    :param report: called with progress lines.
    :returns: ``{"folder", "outputs", "info"}``.
    :raises ValueError: for a missing ``dst_root``, an unknown similarity,
        or an ``evaluate`` with no profile table to read.
    """
    import json
    import logging
    import time

    from . import ops_reference
    from .ops_settings import ops_defaults, with_sweep_phases
    from .tabular import read_table, write_table

    settings = ops_defaults(dict(settings))
    asked, phases = tuple(phases), with_sweep_phases(settings, phases)
    say = report or (lambda text: None)
    if not settings.get("dst_root"):
        raise ValueError("the profile phases need dst_root, the folder their results go to")
    if str(settings.get("ops_profile_similarity") or "cosine") not in ("cosine", "gene_cosine"):
        raise ValueError("the profile phases compare gene profiles by cosine: ops_profile_similarity must be "
                         f"empty, cosine or gene_cosine; got {settings['ops_profile_similarity']!r}")
    cells = settings.get("ops_profile_cells")
    if settings.get("ops_profile_run"):
        run = str(settings["ops_profile_run"])
    elif isinstance(cells, Mapping):
        run = "".join(sorted(map(str, cells)))
    else:
        run = str(settings.get("plate") or "A")
    folder = os.path.join(str(settings["dst_root"]), "ops_profile", run)
    os.makedirs(folder, exist_ok=True)
    outputs: Dict[str, str] = {}
    info: Dict[str, Any] = {}
    states = cell_states(settings.get("ops_profile_cell_state"))
    classifier = None
    if settings.get("ops_mitotic_model") and (
            any(s != "interphase_rule" and s != "all" for s in states)
            or settings.get("ops_mitotic_index_test")):
        from .ops_mitotic import load_mitotic_classifier

        classifier = load_mitotic_classifier(str(settings["ops_mitotic_model"]))
    by_state: Dict[str, Any] = {}
    pin = bool(settings.get("ops_deterministic_blas", True))
    with _pinned_blas(pin, _blas_threads(settings)) as pinned:
        if settings.get("ops_mitotic_index_test") and "profile" in phases:
            outputs.update(_mitotic_index_outputs(settings, classifier, folder, say))
        for number, state in enumerate(states):
            suffix = "" if states == ["interphase_rule"] else f"_{state}"
            info = _profile_state(settings, phases, state, classifier, folder, suffix, run, outputs, say)
            kept_cells = info.pop("kept_cells", None)
            if kept_cells is not None and number == 0:
                _keep_cells(folder, *kept_cells)
            by_state[state] = info
        info = by_state[states[0]] if len(states) == 1 else {"states": by_state}
        if "etest" in phases:
            from .gene_measurement_compare import etest_phase

            info["etest"] = etest_phase(settings, folder, str(settings["dst_root"]), report=say)
            outputs.update(info["etest"]["outputs"])
        if "cluster_sweep" in phases:
            from .ops_clusters import cluster_sweep_phase

            first = "" if states == ["interphase_rule"] else f"_{states[0]}"
            genes_path = os.path.join(folder, f"genes{first}.parquet")
            gene_rows = (read_table(genes_path, canonicalise=False, report=None)
                         if os.path.isfile(genes_path) else None)
            info["cluster_sweep"] = cluster_sweep_phase(settings, gene_rows, str(settings["dst_root"]),
                                                        report=say)
            outputs.update(info["cluster_sweep"]["outputs"])
        if "cluster_search" in phases:
            from .ops_cluster_search import cluster_search_phase

            first = "" if states == ["interphase_rule"] else f"_{states[0]}"
            tables = [os.path.join(folder, f"{kind}{first}.parquet") for kind in ("genes", "guides")]
            gene_rows, guide_rows = (read_table(path, canonicalise=False, report=None)
                                     if os.path.isfile(path) else None for path in tables)
            info["cluster_search"] = cluster_search_phase(settings, gene_rows, guide_rows,
                                                          str(settings["dst_root"]), report=say)
            outputs.update(info["cluster_search"]["outputs"])
        consensus = "cluster_consensus" in phases
        if consensus or "cluster_bench_test" in phases:
            from .ops_clusters import cluster_bench_test_phase, cluster_consensus_phase

            first = "" if states == ["interphase_rule"] else f"_{states[0]}"
            tables = [os.path.join(folder, f"{kind}{first}.parquet") for kind in ("genes", "guides")]
            gene_rows, guide_rows = (read_table(path, canonicalise=False, report=None)
                                     if os.path.isfile(path) else None for path in tables)
            if (consensus and "cluster_consensus" not in asked and guide_rows is None
                    and not settings.get("ops_consensus_guides")):
                consensus = False
                info["consensus_skipped"] = dict(CONSENSUS_SKIPPED_NO_GUIDES)
                line = (f"cluster_consensus skipped: {CONSENSUS_SKIPPED_NO_GUIDES['reason']}. "
                        f"To get it: {CONSENSUS_SKIPPED_NO_GUIDES['fix']}")
                say(line)
                logging.getLogger(__name__).warning(line)
            for phase, run_phase, wanted in (("cluster_consensus", cluster_consensus_phase, consensus),
                                             ("cluster_bench_test", cluster_bench_test_phase,
                                              "cluster_bench_test" in phases)):
                if wanted:
                    info[phase] = run_phase(settings, gene_rows, guide_rows, str(settings["dst_root"]), report=say)
                    outputs.update(info[phase]["outputs"])
        if "cluster_maxproj" in phases:
            from .ops_maxproj import cluster_maxproj_phase

            first = "" if states == ["interphase_rule"] else f"_{states[0]}"
            tables = [os.path.join(folder, f"{kind}{first}.parquet") for kind in ("genes", "guides")]
            gene_rows, guide_rows = (read_table(path, canonicalise=False, report=None)
                                     if os.path.isfile(path) else None for path in tables)
            info["cluster_maxproj"] = cluster_maxproj_phase(settings, gene_rows, guide_rows,
                                                            str(settings["dst_root"]), report=say)
            outputs.update(info["cluster_maxproj"]["outputs"])
        if "voyager3" in phases:
            from .voyager3 import run_voyager3

            info["voyager3"] = run_voyager3(settings, report=say)
            outputs.update({f"voyager3_{key}": path for key, path in info["voyager3"]["outputs"].items()})
    info["blas_threads"] = pinned
    info["blas_thread_count"] = _blas_threads(settings) if pinned else None
    extra = (("ops_mitotic_", "ops_guide_efficacy") if states != ["interphase_rule"]
             or settings.get("ops_mitotic_index_test") else ())
    recorded = ("ops_profile_", "ops_eval_", "ops_reference_") + extra + tuple(
        prefix for phase, prefix in (("cluster_sweep", "ops_cluster_"), ("cluster_search", "ops_cluster_search_"),
                                     ("etest", "ops_etest"),
                                     ("etest", "ops_power_"), ("cluster_consensus", "ops_cluster_"),
                                     ("cluster_consensus", "ops_consensus_"),
                                     ("cluster_bench_test", "ops_cluster_"),
                                     ("cluster_bench_test", "ops_consensus_"),
                                     ("cluster_bench_test", "ops_bench_")) if phase in phases) + (
        ("ops_voyager3_",) if "voyager3" in info else ()) + (
        ("ops_maxproj_",) if "cluster_maxproj" in info else ())
    keys = sorted(k for k in settings if k.startswith(recorded)
                  or k in ("ops_tvn_whiten_epsilon", "ops_well_statistics", "plate", "ops_control_prefix", "ops_deterministic_blas",
                           "ops_blas_threads"))
    record = {"settings": {k: settings[k] for k in keys}, "phases": list(phases), "outputs": outputs, **info}
    with open(os.path.join(folder, "runtime.json"), "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=1, default=str)
    return {"folder": folder, "outputs": outputs, "info": info}


def _mitotic_index_outputs(settings: Mapping[str, Any], classifier: Optional[Mapping[str, Any]], folder: str,
                           say: Callable[[str], None]) -> Dict[str, str]:
    """Call every genotyped cell and test each gene's mitotic index (item 914).

    :returns: the paths of ``mitotic_index_per_gene.csv``,
        ``mitotic_index_nt_guides.csv`` and ``mitotic_index_summary.json``.
    """
    import json

    from .ops_mitotic import mitotic_index_table, predict_mitotic, published_mitotic_index
    from .tabular import read_table, write_table

    if classifier is None:
        raise ValueError("ops_mitotic_index_test needs ops_mitotic_model, the trained mitotic classifier")
    prefix = str(settings.get("ops_control_prefix") or "nontargeting")
    calls = []
    for _plate, _well, path in _cell_tables(settings.get("ops_profile_cells"), str(settings.get("plate") or ""),
                                            settings.get("ops_profile_wells")):
        wanted = ["well", "sgRNA", "gene", "mitotic"] + [c for c in classifier["features"]
                                                         if c not in ("well", "sgRNA", "gene", "mitotic")]
        cells = read_table(path, canonicalise=False, report=None, columns=wanted)
        p = predict_mitotic(classifier, cells, probability=True).to_numpy()
        calls.append(pd.DataFrame({"sgRNA": cells.sgRNA.astype(str), "gene": cells.gene.astype(str),
                                   "rule": cells.mitotic.to_numpy(bool),
                                   "clf": p >= float(classifier["threshold"])}))
    calls = pd.concat(calls)
    reference = settings.get("ops_mitotic_index_reference")
    if reference:
        reference = published_mitotic_index(read_table(reference, canonicalise=False, report=None))
    genes, guides, summary = mitotic_index_table(
        calls, reference=reference if reference is not None and len(reference) else None,
        min_cells=int(settings.get("ops_mitotic_index_min_cells") or 50), control_prefix=prefix)
    out = {"mitotic_index_per_gene.csv": write_table(genes.reset_index(), os.path.join(
               folder, "mitotic_index_per_gene.csv"), canonicalise=False),
           "mitotic_index_nt_guides.csv": write_table(guides.reset_index(), os.path.join(
               folder, "mitotic_index_nt_guides.csv"), canonicalise=False)}
    path = os.path.join(folder, "mitotic_index_summary.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    out["mitotic_index_summary.json"] = path
    say(f"mitotic index: {summary['genes_q05']} of {summary['genes']} genes at q < 0.05")
    return out


def _profile_state(settings: Mapping[str, Any], phases: Sequence[str], state: str,
                   classifier: Optional[Mapping[str, Any]], folder: str, suffix: str, run: str,
                   outputs: Dict[str, str], say: Callable[[str], None]) -> Dict[str, Any]:
    """The profile and evaluate phases of one cell state, outputs suffixed by it.

    With ``ops_profile_weighting`` and ``ops_guide_efficacy`` both set, the
    final rows ``Z/|Z| + M/|M|`` (:func:`spacr.gene_measurement_compare.guide_efficacy_profiles`)
    are also written as ``rows<suffix>.npz`` (``names``, ``pcs``).
    """
    import time

    from . import ops_reference
    from .tabular import read_table, write_table

    info: Dict[str, Any] = {}
    genes_path = os.path.join(folder, f"genes{suffix}.parquet")
    guides_path = os.path.join(folder, f"guides{suffix}.parquet")
    if "profile" in phases:
        genes, guides, info = profile_cell_tables(settings, report=say, state=state, classifier=classifier)
        outputs[f"genes{suffix}"] = write_table(genes, genes_path, canonicalise=False)
        outputs[f"guides{suffix}"] = write_table(guides, guides_path, canonicalise=False)
        efficacy = str(settings.get("ops_guide_efficacy") or "").strip().lower() or None
        if efficacy:
            if "weighting" not in info:
                raise ValueError("ops_guide_efficacy runs in the weighted space; set ops_profile_weighting "
                                 "to contrastive_wiener")
            from .gene_measurement_compare import guide_efficacy_profiles

            rows, _efficacy = guide_efficacy_profiles(
                genes, guides, iters=int(settings.get("ops_guide_efficacy_iters") or 20),
                emax=float(settings.get("ops_guide_efficacy_emax") or 1.0))
            path = os.path.join(folder, f"rows{suffix}.npz")
            np.savez(path, names=rows.gene.to_numpy().astype(str),
                     pcs=rows[[c for c in rows.columns if c.startswith("w_")]].to_numpy(np.float32))
            outputs[f"rows{suffix}"] = path
        say(f"profile {run} {state}: {len(genes)} genes, {len(guides)} guides from {info['cells']} cells")
    if "evaluate" in phases:
        if not os.path.isfile(genes_path):
            raise ValueError(f"evaluate needs the profile table {genes_path}; run the profile phase first")
        started = time.time()
        genes = read_table(genes_path, canonicalise=False, report=None)
        guides = read_table(guides_path, canonicalise=False, report=None)
        genes = genes[genes.n_cells > int(settings["ops_profile_min_cells"])]
        columns = [c for c in genes.columns if c.startswith(("PC_", "w_"))]
        names = genes.gene.to_numpy()
        pcs = ops_reference.gene_space_rows(genes[columns].to_numpy(float), columns)
        fitness = _profile_covariates(settings, guides)
        reference_dir = settings.get("ops_reference_dir")
        metrics, per_gene = ops_reference.evaluate_gene_profiles(
            names, pcs, fitness, reference_dir, settings, arm=run,
            null_cache=os.path.join(str(settings["dst_root"]), "ops_profile", "null_cache"))
        extra = ops_reference.specificity_metrics(names, pcs, fitness, reference_dir, settings, arm=run)
        for name, table in ((f"metrics{suffix}.csv", metrics), (f"metrics{suffix}.extra.csv", extra),
                            (f"per_gene{suffix}.csv.gz", per_gene)):
            outputs[name] = write_table(table, os.path.join(folder, name), canonicalise=False)
        info.setdefault("runtime", {})["metrics_s"] = round(time.time() - started, 1)
        info["references"] = ops_reference.reference_record(
            sorted({r for r in per_gene.reference.unique()}), reference_dir)
        say(f"evaluate {run}: {int(metrics.genes.iloc[0])} genes scored")
    return info
