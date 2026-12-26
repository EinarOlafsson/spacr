"""Decode in-situ sequencing barcodes out of an image stack.

Purpose and scope
=================
Optical pooled screening reads the guide barcode OUT OF THE IMAGES. Each
sequencing cycle stains four channels, one per base, and a spot's base in that
cycle is whichever channel is brightest -- once the channels have been put on
a common scale. Read one base per cycle at the same spot and the cycles spell
the barcode.

:mod:`spacr.sequencing` is NOT the back half of this and must not be pointed
at it. That module decodes FASTQ reads from an NGS run; there is no FASTQ here
and no sequencer, only pixels.

Rationale for each step
=======================
Three of these carry nearly all of the correctness risk, and all three are
counter-intuitive enough that implementing them from a description of the
pipeline rather than from a working one produces something that runs and is
wrong:

* **A read is not a bright spot.** It is a spot whose base CHANGES between
  cycles. So the location estimate is the standard deviation ACROSS CYCLES,
  averaged over channels -- a spot bright in every cycle is a piece of dirt or
  an autofluorescent blob and contributes no variance.

* **The brightest raw channel is not the base.** Every channel has its own
  gain and background, and on a real plate both drift from cycle to cycle,
  so the raw argmax is biased toward whichever channel is brightest overall.
  Each cycle's channels are divided by their median over the reads first.
  Unmixing the dyes' bleed-through is available on top of that; on the first
  real plate it lowered the library match.

* **An ambiguous read is worse than a missing one.** Error correction against
  the guide library only ever corrects to a UNIQUE closest match. A read that
  is equally close to two barcodes is discarded, because a wrongly assigned
  guide silently corrupts a screen's results while a dropped one only costs
  statistical power.

The method here follows brieflow (Cheeseman lab; github.com/cheeseman-lab/
brieflow, MIT, Copyright 2025 Massachusetts Institute of Technology), whose
source was read for the three points above rather than reconstructed from its
stage names.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from .ops_settings import OPS_DEFAULTS
from .point_ownership import OUTSIDE_EVERY_CELL

#: The four bases, in the channel order the stack is expected to carry.
BASES = ("G", "T", "A", "C")


_SCORE_BAND_VALUES = 2 ** 22

#: The filters a read passes through, in pixels: the sigma of the -LoG, how
#: far apart two spot peaks lie (:func:`find_peaks`), the side of the local
#: minimum a peak is measured against and the half-width of the window its
#: intensity is the maximum of.
_SPOT_LOG_SIGMA = 1.0
_SPOT_PEAK_DISTANCE = 2
_SPOT_MINIMUM_SIZE = 5
_READ_WINDOW = 1


def _read_reach(sigma: float = _SPOT_LOG_SIGMA) -> int:
    """How far from a read the pixels lie that its position, strength and bases depend on.

    :param sigma: the sigma of the -LoG; :mod:`scipy.ndimage` cuts its
        kernel at 4 sigma.
    :returns: the reach in pixels, 6 at the default sigma: 4 for the filter
        and 2 for the peak and minimum windows laid over it.
    """
    windows = max(_SPOT_PEAK_DISTANCE, _SPOT_MINIMUM_SIZE // 2, _READ_WINDOW)
    return max(int(4.0 * float(sigma) + 0.5) + windows, _RAW_READ_RADIUS)


def _border_box(edge, height: int, width: int) -> Tuple[int, int, int, int]:
    """The part of a field reads are taken from, as ``(y0, y1, x0, x1)``, ends excluded.

    :param edge: one width in pixels cut from all four sides, or the box itself.
    :param height: the field's rows.
    :param width: the field's columns.
    :returns: the box.
    """
    if np.ndim(edge) == 0:
        return int(edge), int(height) - int(edge), int(edge), int(width) - int(edge)
    y0, y1, x0, x1 = (int(v) for v in edge)
    return y0, y1, x0, x1


def _in_box(ys: np.ndarray, xs: np.ndarray, box: Sequence[int]) -> np.ndarray:
    """Which positions lie in a box from :func:`_border_box`.

    :param ys: the rows.
    :param xs: the columns.
    :param box: ``(y0, y1, x0, x1)``, ends excluded.
    :returns: one boolean per position.
    """
    y0, y1, x0, x1 = box
    return (ys >= y0) & (ys < y1) & (xs >= x0) & (xs < x1)


def estimate_read_locations(stack: np.ndarray) -> np.ndarray:
    """Return a map of likely read positions, scored by variance across cycles.

    A sequencing spot changes colour from cycle to cycle, which is exactly
    what a constant piece of debris does not do. Taking the standard deviation
    over the CYCLE axis and then the mean over channels therefore scores
    "something here changed" rather than "something here is bright", and the
    brightest object in a field is very often not a read.

    With a single cycle there is no cycle-to-cycle variance to measure, so the
    standard deviation is taken across channels instead -- a spot that is one
    colour rather than grey. That is a weaker signal and a one-cycle
    experiment is a weaker experiment; it is supported because the alternative
    is failing on a legitimate input.

    The map is built a band of rows at a time, ``_SCORE_BAND_VALUES`` stack
    values (16 MB) per band, so the deviations from the mean are held for
    one band rather than for the whole stack; each pixel
    is reduced over the same cycles and channels in the same order either
    way, so the values do not depend on the band.

    :param stack: ``(cycles, channels, Y, X)`` intensities.
    :returns: a ``(Y, X)`` float32 map, high where a read is likely.
    :raises ValueError: if ``stack`` is not four-dimensional.
    """
    array = np.asarray(stack, dtype=np.float32)
    if array.ndim != 4:
        raise ValueError(
            f"stack must be (cycles, channels, Y, X); got shape {array.shape}"
        )
    cycles, channels, height, width = array.shape
    score = np.empty((height, width), np.float32)
    band = max(1, _SCORE_BAND_VALUES // max(1, cycles * channels * width))
    for top in range(0, height, band):
        part = array[:, :, top:top + band]
        if cycles == 1:
            score[top:top + band] = part[0].std(axis=0)
        else:
            score[top:top + band] = part.std(axis=0).mean(axis=0)
    return score


def find_peaks(score: np.ndarray, *, min_distance: int = 3,
               threshold: Optional[float] = None,
               gpu: bool = True) -> np.ndarray:
    """Local maxima of ``score``, as an ``(N, 2)`` array of ``(y, x)``.

    A plain "is this pixel the largest in its window" test returns a clump of
    neighbouring pixels for one spot, so the window maximum is compared for
    EQUALITY with the pixel and ties are broken by taking the first -- which
    is what makes one spot yield one peak.

    :param score: the map from :func:`estimate_read_locations`.
    :param min_distance: half-width of the suppression window, in pixels. Two
        reads closer than this cannot both be found, which is a property of
        the optics rather than of this function.
    :param threshold: ignore maxima below this. ``None`` keeps every local
        maximum and leaves the decision to the caller, which is the right
        default because the useful cutoff depends on the stain.
    :param gpu: let the windowed maximum run on the card where there is a
        usable one. It is a max-pool, which is the single most expensive
        step in the decode chain on a well-sized field and the operation a
        GPU exists for. The result is identical either way -- see
        `tests/test_the_ops_primitives_agree_on_every_backend.py`.
    :returns: peak coordinates, strongest first.
    """
    ys, xs, heights = _local_maxima(score, min_distance, threshold=threshold, gpu=gpu)
    order = np.argsort(heights)[::-1]
    return np.stack([ys[order], xs[order]], axis=1).astype(np.int64)


def _local_maxima(score: np.ndarray, min_distance: int, *, threshold: Optional[float] = None,
                  gpu: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The peaks of :func:`find_peaks` row by row, before they are put in order of strength.

    :param score: as for :func:`find_peaks`.
    :param min_distance: as for :func:`find_peaks`.
    :param threshold: as for :func:`find_peaks`.
    :param gpu: as for :func:`find_peaks`.
    :returns: ``(ys, xs, heights)``: the rows, the columns and the scores there.
    """
    from .ops_accel import maximum_filter

    field = np.asarray(score, dtype=np.float32)
    local_max = maximum_filter(field, 2 * int(min_distance) + 1, gpu=gpu)
    hits = (field == local_max) & (field > 0)
    if threshold is not None:
        hits &= field >= float(threshold)
    ys, xs = np.nonzero(hits)
    return ys, xs, field[ys, xs]


def extract_bases(stack: np.ndarray, peaks: np.ndarray, *,
                  window: int = 1) -> np.ndarray:
    """Per-cycle, per-channel intensity at each peak.

    The maximum over a small window is taken rather than the single pixel,
    because the cycles are registered to within a pixel or so and reading the
    exact centre would sample the shoulder of the spot in whichever cycle
    drifted. A window of one -- a 3x3 -- is enough for that and small enough
    not to swallow a neighbour.

    :param stack: ``(cycles, channels, Y, X)`` intensities.
    :param peaks: ``(N, 2)`` array of ``(y, x)`` from :func:`find_peaks`.
    :param window: half-width of the sampling window, in pixels.
    :returns: ``(N, cycles, channels)`` float32 intensities.
    """
    array = np.asarray(stack, dtype=np.float32)
    n_cycles, n_channels, height, width = array.shape
    coords = np.asarray(peaks, dtype=np.int64).reshape(-1, 2)
    if not len(coords):
        return np.zeros((0, n_cycles, n_channels), np.float32)
    out = None
    for dy in range(-window, window + 1):
        ys = np.clip(coords[:, 0] + dy, 0, height - 1)
        for dx in range(-window, window + 1):
            found = array[:, :, ys, np.clip(coords[:, 1] + dx, 0, width - 1)]
            out = found if out is None else np.maximum(out, found, out=out)
    return np.ascontiguousarray(out.transpose(2, 0, 1))


#: The read modes of ``ops_read_mode`` (item 952), the first being the
#: default: ``log`` reads the -LoG(1 px) stack's 3 x 3 maximum and calls it
#: after the per-cycle median normalisation; ``raw`` reads the unfiltered
#: stack's maximum over a disk of :data:`_RAW_READ_RADIUS` px and calls the
#: brightest channel as it is; ``auto`` chooses one of the two per well from
#: decoy calls.
_READ_MODES = ("log", "raw", "auto")

#: The radius, in pixels, of the disk a raw read takes its maximum over:
#: PERISCOPE's read (item 952, BMC edge ablation round 3).
_RAW_READ_RADIUS = 3


def _read_mode_setting(settings) -> str:
    """The ``ops_read_mode`` of a run's settings, checked.

    :param settings: the run's settings.
    :returns: one of :data:`_READ_MODES`; empty, missing or ``'None'`` is
        ``log``, the OPS barcode decode's default (the spacer-prefix decode
        has its own, :func:`spacr.ops_prefix._prefix_read_mode`).
    :raises ValueError: for any other value.
    """
    value = settings.get("ops_read_mode") if settings is not None else None
    mode = str(value or _READ_MODES[0]).strip().lower()
    if mode == "none":
        mode = _READ_MODES[0]
    if mode not in _READ_MODES:
        raise ValueError(f"ops_read_mode must be one of {list(_READ_MODES)}; "
                         f"got {value!r}")
    return mode


def _reflected(index: np.ndarray, size: int) -> np.ndarray:
    """Pixel indices mirrored back into ``[0, size)`` as SciPy's 'reflect' mode does.

    :param index: indices at most one radius outside the axis.
    :param size: the axis length.
    :returns: ``-1`` -> ``0``, ``size`` -> ``size - 1``, and so on.
    """
    index = np.where(index < 0, -index - 1, index)
    return np.where(index >= size, 2 * size - 1 - index, index)


def _read_values(stack: np.ndarray, filtered: Optional[np.ndarray],
                 peaks: np.ndarray, mode: str, *,
                 radius: int = _RAW_READ_RADIUS) -> np.ndarray:
    """The per-cycle, per-channel intensity a read is called from (item 952).

    :param stack: ``(cycles, channels, Y, X)`` unfiltered intensities; read
        in ``raw`` mode only.
    :param filtered: the same stack after the -LoG(1 px) filter, clipped at
        0; read in ``log`` mode only.
    :param peaks: ``(N, 2)`` ``(y, x)`` spot positions.
    :param mode: ``log`` (:func:`extract_bases` on ``filtered``, a 3 x 3
        maximum) or ``raw`` (the maximum of ``stack`` over the disk of
        ``radius`` px around each peak, the pixels past the border mirrored
        as :func:`scipy.ndimage.maximum_filter` mirrors them).
    :param radius: the raw disk's radius.
    :returns: ``(N, cycles, channels)`` float32.
    :raises ValueError: for another mode.
    """
    if mode == "log":
        return extract_bases(filtered, peaks, window=1)
    if mode != "raw":
        raise ValueError(f"a read is taken in 'log' or 'raw' mode; got {mode!r}")
    array = np.asarray(stack)
    n_cycles, n_channels, height, width = array.shape
    coords = np.asarray(peaks, dtype=np.int64).reshape(-1, 2)
    if not len(coords):
        return np.zeros((0, n_cycles, n_channels), np.float32)
    reach = int(radius)
    dy, dx = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    disk = dy ** 2 + dx ** 2 <= reach * reach
    out = np.full((n_cycles, n_channels, len(coords)), -np.inf, np.float32)
    for oy, ox in zip(dy[disk], dx[disk]):
        ys = _reflected(coords[:, 0] + oy, height)
        xs = _reflected(coords[:, 1] + ox, width)
        np.maximum(out, array[:, :, ys, xs], out=out)
    return np.ascontiguousarray(out.transpose(2, 0, 1))


def _raw_called_bases(values: np.ndarray, bases: Sequence[str] = BASES
                      ) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """:func:`called_bases` of a raw read: the brightest channel, as it is.

    :param values: ``(N, cycles, channels)`` from :func:`_read_values` in
        ``raw`` mode.
    :param bases: the letter for each channel, in channel order.
    :returns: :func:`called_bases`'s ``(data, barcodes, margin)`` with no
        per-cycle median normalisation, no unmixing and no library
        calibration.
    """
    return called_bases(values, bases=tuple(bases), compensate=False,
                        normalise=False, gpu=False)


def compensate_crosstalk(values: np.ndarray, *,
                         method: str = "percentile",
                         percentile: float = 95.0,
                         gpu: bool = True) -> np.ndarray:
    """Correct base intensities for dye bleed-through between channels.

    Without correction the raw argmax is biased: each dye emits into its
    neighbours' channels, so a channel that is bright overall wins
    comparisons it should lose, and the bias is systematic rather than noise:
    it mis-calls the same base everywhere.

    The correction is fitted FROM THE DATA rather than from a calibration
    file, because it depends on the stain, the filters and the exposure --
    which are properties of the run, not of the instrument. For each channel,
    the spots where that channel dominates are found, and their mean vector
    becomes that channel's axis; the matrix of those axes, inverted, maps
    observed intensity back onto base identity.

    :param values: ``(N, cycles, channels)`` from :func:`extract_bases`.
    :param method: ``"percentile"`` takes spots above ``percentile`` in a
        channel; ``"median"`` takes spots where the channel is the argmax.
        Percentile is the more robust of the two when one base is rare, which
        is the case a median call gets wrong. ``"argmax_median"`` is
        brieflow's ``transform_medians``: each channel is first divided by
        its median over the spots, each channel's axis is the MEDIAN of the
        spots where it is the argmax, and the axes are scaled to sum to one
        rather than to unit length, which keeps the corrected channels on
        the scale the argmax compares. On 116 fields of the Funk et al. 2022
        plates, after the per-cycle normalisation, it raised the library-exact
        read rate from 0.558 to 0.574 and lowered the decoy match rate.
    :param percentile: the cutoff for ``"percentile"``.
    :param gpu: let the unmixing multiply run on the card. One tiny matrix
        applied to every spot of every cycle is a large multiply by a small
        operand, which is the shape that goes to a card well.
    :returns: corrected intensities, same shape.
    :raises ValueError: on an unknown ``method``.
    """
    if method not in ("percentile", "median", "argmax_median"):
        raise ValueError(f"unknown method {method!r}")
    data = np.asarray(values, dtype=np.float32)
    n_channels = data.shape[-1]
    flat = data.reshape(-1, n_channels)
    if flat.shape[0] < n_channels:
        return data
    if method == "argmax_median":
        return _argmax_median_unmix(flat).reshape(data.shape)

    axes = np.zeros((n_channels, n_channels), np.float32)
    for channel in range(n_channels):
        if method == "percentile":
            cut = np.percentile(flat[:, channel], percentile)
            chosen = flat[flat[:, channel] >= cut]
        else:
            chosen = flat[flat.argmax(axis=1) == channel]
        if chosen.shape[0] == 0:
            axes[channel, channel] = 1.0
            continue
        vector = chosen.mean(axis=0)
        norm = float(np.linalg.norm(vector))
        axes[channel] = vector / norm if norm > 0 else np.eye(
            n_channels, dtype=np.float32)[channel]

    try:
        correction = np.linalg.inv(axes)
    except np.linalg.LinAlgError:
        return data
    from .ops_accel import matmul

    return matmul(flat, correction, gpu=gpu).reshape(
        data.shape).astype(np.float32)


def _argmax_median_unmix(flat: np.ndarray) -> np.ndarray:
    """Brieflow's median crosstalk transform on ``(N, channels)`` rows.

    :param flat: finite intensities, one row per spot and cycle.
    :returns: the corrected rows, float32; the input unchanged when the
        axes cannot be inverted.
    """
    x = flat.astype(np.float64)
    median = np.median(x, axis=0)
    median[~(median > 0)] = 1.0
    x = x / median
    n_channels = x.shape[1]
    winner = x.argmax(axis=1)
    axes = np.empty((n_channels, n_channels))
    for channel in range(n_channels):
        chosen = x[winner == channel]
        axes[:, channel] = (np.median(chosen, axis=0) if len(chosen)
                            else np.eye(n_channels)[channel])
    total = axes.sum(axis=0)
    total[~(total > 0)] = 1.0
    try:
        unmix = np.linalg.inv(axes / total)
    except np.linalg.LinAlgError:
        return flat.astype(np.float32)
    return (x @ unmix.T).astype(np.float32)


#: Below this many reads a median across them is not a floor, so the
#: per-cycle normalisation is skipped and the raw brightest channel stands.
#:
#: The median of one channel in one cycle is that channel's floor only while
#: fewer than half the reads carry that base. A field of the real plate holds
#: about ten thousand reads from a 20,445-guide library, so no base comes near
#: half. A handful of cells does: a synthetic field of 7 nuclei, three reads
#: each, had base A in cycle 1 for 5 of the 7, the median of A was A's own
#: on-level, and dividing by it swapped A and T in a third of the reads. Reads
#: come several to a cell, so 200 reads is some 60 cells, where a base holding
#: half of one cycle is a binomial tail of about one in a million.
_MIN_READS_TO_NORMALISE = 200


def _median_normalised(data: np.ndarray) -> np.ndarray:
    """Divide each cycle's channels by their median over the reads.

    :param data: ``(N, cycles, channels)`` float32, NaN where a cycle was not
        measured.
    :returns: the normalised copy; returned unchanged when there are too few
        reads for a median to mean anything.

    372 PART 14-L measured this against the percentile compensation on the
    first real plate (well A1, 105 fields): 0.773 library-exact against
    0.581, and 0.779 against 0.593 over all 333 fields. The median across
    reads of one channel in one cycle is dominated by reads whose base is
    something else, so it estimates that channel's floor, and dividing by it
    removes the cycle-to-cycle gain drift that made the raw calls lean
    toward C.
    """
    if data.shape[0] < _MIN_READS_TO_NORMALISE:
        return data
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(data, axis=0, keepdims=True)
    median = np.where(np.isfinite(median) & (median > 0), median, 1.0)
    return (data / median).astype(np.float32)


def call_reads(values: np.ndarray, *, bases: Sequence[str] = BASES,
               compensate: bool = False,
               method: str = "percentile",
               normalise: bool = True,
               gpu: bool = True) -> Tuple[List[str], np.ndarray]:
    """Turn per-cycle intensities into a barcode string and a quality per read.

    Quality is the margin between the winning channel and the runner-up,
    divided by their sum, per cycle -- 0 when two bases are equally likely and
    1 when the call is unambiguous. Reported per read as the MINIMUM over
    cycles, because a barcode is only as trustworthy as its worst base.

    A cycle that was not measured is called ``N``. Where a read's values for
    one cycle are NaN -- the cycle's file could not be read, or its
    registration was refused -- that letter is ``N`` and the quality is taken
    over the cycles that were measured, so one lost cycle costs one base of
    each read and not the read.

    :param values: ``(N, cycles, channels)`` from :func:`extract_bases`.
    :param bases: the letter for each channel, in channel order.
    :param compensate: undo cross-talk with :func:`compensate_crosstalk`
        after normalising. Off by default: on the first real plate it
        lowered the library match.
    :param method: passed to :func:`compensate_crosstalk`.
    :param normalise: divide each cycle's channels by their median over the
        reads first, which removes the per-channel gain and background drift
        between cycles. Skipped when there are too few reads for a median.
    :param gpu: let the compensation's multiply run on the card. False keeps
        the whole call on the CPU.
    :returns: ``(barcodes, quality)`` -- one string and one float per read.
    """
    _data, barcodes, margin = called_bases(
        values, bases=bases, compensate=compensate, method=method,
        normalise=normalise, gpu=gpu)
    if not barcodes:
        return [], np.zeros((0,), np.float32)
    worst = np.where(np.isnan(margin), np.inf, margin).min(axis=1)
    return barcodes, np.where(np.isfinite(worst), worst, 0.0).astype(np.float32)


def called_bases(values: np.ndarray, *, bases: Sequence[str] = BASES,
                 compensate: bool = False,
                 method: str = "percentile",
                 normalise: bool = True,
                 gpu: bool = True) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """The intensities a call was made on, the barcode, and the margin per cycle.

    :func:`call_reads` is this, with the per-cycle margins reduced to their
    minimum. The three pieces are separated because the ``ops_reads`` table of
    372's storage contract is one row per read PER CYCLE -- base, quality and
    the per-channel intensity -- and a caller that only gets the barcode and
    one number per read has to redo the normalisation to write it. Redoing it
    is what makes a stored intensity disagree with the call beside it.

    :param values: ``(N, cycles, channels)`` from :func:`extract_bases`.
    :param bases: the letter for each channel, in channel order.
    :param compensate: undo cross-talk after normalising.
    :param method: passed to :func:`compensate_crosstalk`.
    :param normalise: divide each cycle's channels by their median over the
        reads first.
    :param gpu: let the compensation's multiply run on the card.
    :returns: ``(data, barcodes, margin)`` -- ``(N, cycles, channels)``
        float32 intensities AFTER normalisation and any compensation, so
        they are the numbers the winner was picked from rather than the raw
        ones; one barcode string per read; and ``(N, cycles)`` float32
        margins, NaN for a cycle that was not measured and whose letter is
        therefore ``N``.
    """
    data = np.asarray(values, dtype=np.float32)
    if data.size == 0:
        return (np.zeros((0, 0, 0), np.float32), [],
                np.zeros((0, 0), np.float32))
    if normalise:
        data = _median_normalised(data)
    measured = np.isfinite(data).all(axis=-1)
    n_reads, n_cycles, n_channels = data.shape
    if compensate:
        flat = data.reshape(-1, n_channels)
        rows = measured.reshape(-1)
        corrected = np.full_like(flat, np.nan)
        if rows.any():
            corrected[rows] = compensate_crosstalk(
                flat[rows][:, None, :], method=method,
                gpu=gpu).reshape(-1, n_channels)
        data = corrected.reshape(data.shape)

    filled = np.where(np.isfinite(data), data, 0.0).astype(np.float32)
    ordered = np.sort(filled, axis=-1)
    best, second = ordered[..., -1], ordered[..., -2]
    total = best + second
    with np.errstate(divide="ignore", invalid="ignore"):
        per_cycle = np.where(total > 0, (best - second) / total, 0.0)
    margin = np.where(measured, per_cycle, np.nan).astype(np.float32)

    winners = np.where(measured, filled.argmax(axis=-1), n_channels)
    letters = np.asarray([ord(str(letter)) for letter in bases] + [ord("N")],
                         dtype=np.uint8)
    codes = np.ascontiguousarray(letters[winners])
    barcodes = [code.decode("ascii")
                for code in codes.view(f"S{n_cycles}").reshape(n_reads)]
    return data, barcodes, margin


def _library_index(library: Sequence[str]):
    """Index a guide library for exact, one-mismatch and one-N lookups.

    :param library: the guide barcodes.
    :returns: ``(known, masked, arrays)`` -- the set of barcodes, a map from
        ``(position, barcode with that position removed)`` to the barcodes
        sharing it, and ``length -> (barcodes, uint8 array)`` for the rare
        read that needs a full comparison.

    ONE PASS OVER THE LIBRARY, NOT ONE PER READ. Two barcodes of one length
    differ at most at position ``i`` exactly when they agree once ``i`` is
    removed, so every candidate at distance one is found by eleven lookups
    rather than by comparing the read with 20,445 guides in Python -- which
    cost seconds per few hundred reads and a whole well's barcodes would
    have taken hours.
    """
    known = set(library)
    masked: Dict[Tuple[int, str], List[str]] = {}
    grouped: Dict[int, List[str]] = {}
    for entry in known:
        grouped.setdefault(len(entry), []).append(entry)
        for position in range(len(entry)):
            key = (position, entry[:position] + entry[position + 1:])
            masked.setdefault(key, []).append(entry)
    arrays = {}
    for length, entries in grouped.items():
        entries = sorted(entries)
        arrays[length] = (entries, np.frombuffer(
            "".join(entries).encode("ascii"), dtype=np.uint8).reshape(
                len(entries), length))
    return known, masked, arrays


def _closest_by_comparison(read: str, arrays, max_distance: int
                           ) -> Optional[str]:
    """The unique closest barcode by full comparison, N counting as unknown.

    :param read: the called read.
    :param arrays: from :func:`_library_index`.
    :param max_distance: the largest distance corrected.
    :returns: the barcode, or None when none is close enough or two tie.
    """
    found = arrays.get(len(read))
    if found is None:
        return None
    entries, table = found
    letters = np.frombuffer(read.encode("ascii"), dtype=np.uint8)
    distance = ((table != letters) & (letters != ord("N"))).sum(axis=1)
    best = int(distance.min())
    if best > max_distance or int((distance == best).sum()) > 1:
        return None
    return entries[int(np.argmin(distance))]


def correct_to_library(barcodes: Sequence[str], library: Sequence[str], *,
                       max_distance: int = 1) -> List[Optional[str]]:
    """Correct each read to its unique closest library barcode, or ``None``.

    A read equally close to two library barcodes returns ``None`` rather
    than one of them: a misassigned guide moves a cell's phenotype onto the
    wrong perturbation and silently corrupts every statistic downstream,
    while a dropped read only costs statistical power.

    An exact match short-circuits, so a clean run pays nothing for this.

    An ``N`` is a base that was not measured, not a mismatch. It matches any
    letter and is not counted against ``max_distance``; the uniqueness rule
    still applies, so a read whose lost base is the only thing separating two
    guides maps to neither.

    :param barcodes: the called reads.
    :param library: the guide barcodes the screen actually contains.
    :param max_distance: the largest Hamming distance that may be corrected.
    :returns: one entry per read -- the library barcode, or None.
    """
    known, masked, arrays = _library_index(library)
    out: List[Optional[str]] = []
    for read in barcodes:
        if read in known:
            out.append(read)
            continue
        unknown = [i for i, letter in enumerate(read) if letter == "N"]
        if not unknown and max_distance >= 1:
            candidates = set()
            for position in range(len(read)):
                candidates.update(masked.get(
                    (position, read[:position] + read[position + 1:]), ()))
            if len(candidates) == 1:
                out.append(candidates.pop())
                continue
            if candidates or max_distance == 1:
                out.append(None)
                continue
        elif len(unknown) == 1:
            position = unknown[0]
            candidates = set(masked.get(
                (position, read[:position] + read[position + 1:]), ()))
            if len(candidates) == 1:
                out.append(candidates.pop())
                continue
            if candidates or max_distance == 0:
                out.append(None)
                continue
        elif not unknown:
            out.append(None)
            continue
        out.append(_closest_by_comparison(read, arrays, max_distance))
    return out


def assign_reads_to_cells(peaks: np.ndarray, barcodes: Sequence[str],
                          labels: np.ndarray, *,
                          quality: Optional[np.ndarray] = None,
                          min_reads: int = 2,
                          min_fraction: float = 0.6) -> Dict[int, dict]:
    """Give each segmented cell the barcode its reads agree on.

    A cell contains several spots and they will not all decode identically:
    an out-of-focus spot, a spot shared with a neighbour, and a genuine second
    perturbation all look the same at this stage. So a cell is assigned only
    when its reads AGREE -- ``min_fraction`` of at least ``min_reads`` must
    carry the same barcode -- and is otherwise left unassigned.

    The defaults (``min_reads=2``, ``min_fraction=0.6``) are conservative. A
    single read cannot be checked against anything, and a single mis-called
    base would silently hand a cell the wrong perturbation. A cell with no
    barcode costs statistical power; a cell with the WRONG barcode moves a real
    phenotype onto another guide's average and is not recoverable downstream,
    because nothing later can tell it happened.

    Reads landing on label 0 -- background, between cells -- are discarded
    rather than attached to the nearest cell. A read that segmentation did not
    place inside anything is a read whose owner is unknown.

    :param peaks: ``(N, 2)`` ``(y, x)`` read positions.
    :param barcodes: one called barcode per read.
    :param labels: the segmentation, as an integer label image where 0 is
        background.
    :param quality: optional per-read quality from :func:`call_reads`; when
        given it is averaged over the reads that agreed.
    :param min_reads: how many reads a cell needs before it may be assigned.
    :param min_fraction: what share of them must agree.
    :returns: ``{label: {"barcode", "reads", "agreeing", "fraction",
        "quality"}}`` for every cell that met the bar.
    """
    from .point_ownership import cell_candidates

    coords = np.asarray(peaks, dtype=np.int64).reshape(-1, 2)
    _, index = cell_candidates(coords, np.asarray(labels))
    per_cell: Dict[int, List[int]] = {}
    for row, cell in enumerate(index[:, 0].tolist()):
        if cell >= 0:
            per_cell.setdefault(cell + 1, []).append(row)

    return _vote(per_cell, barcodes, quality, min_reads=min_reads,
                 min_fraction=min_fraction)


def _vote(per_owner: Dict[int, List[int]], barcodes: Sequence[str],
          quality: Optional[np.ndarray], *, min_reads: int,
          min_fraction: float) -> Dict[int, dict]:
    """The agreement rule shared by cells and plate objects.

    :param per_owner: ``owner -> indices of its reads``.
    :param barcodes: one called barcode per read.
    :param quality: optional per-read quality.
    :param min_reads: how many reads an owner needs.
    :param min_fraction: what share of them must agree.
    :returns: ``{owner: {"barcode", "reads", "agreeing", "fraction",
        "quality"}}`` for every owner that met the bar.
    """
    out: Dict[int, dict] = {}
    for owner, indices in per_owner.items():
        if len(indices) < min_reads:
            continue
        counts: Dict[str, int] = {}
        for i in indices:
            counts[barcodes[i]] = counts.get(barcodes[i], 0) + 1
        best = max(counts, key=counts.get)
        agreeing = counts[best]
        fraction = agreeing / len(indices)
        if fraction < min_fraction:
            continue
        if sum(1 for value in counts.values() if value == agreeing) > 1:
            continue
        mean_quality = None
        if quality is not None:
            agreed = [float(quality[i]) for i in indices
                      if barcodes[i] == best]
            mean_quality = float(np.mean(agreed)) if agreed else None
        out[owner] = {
            "barcode": best,
            "reads": len(indices),
            "agreeing": agreeing,
            "fraction": float(fraction),
            "quality": mean_quality,
        }
    return out


def attribute_reads(peaks: np.ndarray, centroids: np.ndarray,
                    areas: np.ndarray, *, footprint: float = 10.0,
                    tie: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Give each detected read to the object whose boundary is nearest.

    Reads are detected over the whole field first and attributed here, so a
    footprint that is too tight shows up as reads with no owner rather than
    staying invisible. The boundary is each object's equivalent disc, the
    circle of its area about its centroid, and a read whose two nearest
    boundaries lie within ``tie`` of each other is given to neither and
    flagged.

    :param peaks: ``(N, 2)`` read positions ``(y, x)``.
    :param centroids: ``(M, 2)`` object centroids ``(y, x)``, in the same
        frame as ``peaks``.
    :param areas: ``(M,)`` object areas in pixels.
    :param footprint: how far beyond an object's boundary a read may lie and
        still be its read, in pixels. On the first real plate 98 % of spots
        lay within 10 px of a nucleus and 67 % within 3 px.
    :param tie: how close the two nearest boundaries may be before a read is
        refused as ambiguous, in pixels.
    :returns: ``(owner, ambiguous)`` -- the index into ``centroids`` of each
        read's owner, or -1, and whether each read was refused as ambiguous.
    """
    from .point_ownership import point_owners

    points = np.asarray(peaks, dtype=float).reshape(-1, 2)
    centres = np.asarray(centroids, dtype=float).reshape(-1, 2)
    if points.shape[0] == 0 or centres.shape[0] == 0:
        return (np.full(points.shape[0], -1, dtype=np.int64),
                np.zeros(points.shape[0], dtype=bool))
    owners = point_owners(points, centroids=centres, areas=areas, footprint=float(footprint),
                          tie=float(tie), search="reach")
    return owners["owner"].astype(np.int64), owners["ambiguous"]


def assign_reads_to_objects(owners: np.ndarray, barcodes: Sequence[str], *,
                            quality: Optional[np.ndarray] = None,
                            min_reads: int = 2,
                            min_fraction: float = 0.6) -> Dict[int, dict]:
    """Give each plate object the barcode its attributed reads agree on.

    The same rule as :func:`assign_reads_to_cells` -- at least ``min_reads``
    reads, ``min_fraction`` of them carrying one barcode, and no tie for first
    -- keyed by the object id each read was attributed to rather than by the
    label a read lands on. That is what lets reads collected from several
    fields vote once for the object they belong to.

    :param owners: one object id per read; 0 or a negative id means the read
        has no owner and is ignored.
    :param barcodes: one called barcode per read.
    :param quality: optional per-read quality from :func:`call_reads`.
    :param min_reads: how many reads an object needs before it may be
        assigned.
    :param min_fraction: what share of them must agree.
    :returns: ``{object_id: {"barcode", "reads", "agreeing", "fraction",
        "quality"}}`` for every object that met the bar.
    """
    ids = np.asarray(owners).reshape(-1)
    if ids.shape[0] != len(barcodes):
        raise ValueError(
            f"{ids.shape[0]} owners for {len(barcodes)} barcodes; every read "
            "needs exactly one owner entry, or the votes land on the wrong "
            "objects")
    per_owner: Dict[int, List[int]] = {}
    for index in np.flatnonzero(ids > 0):
        per_owner.setdefault(int(ids[index]), []).append(int(index))
    return _vote(per_owner, barcodes, quality, min_reads=min_reads,
                 min_fraction=min_fraction)


def decoy_library(library: Sequence[str], k: int = 4,
                  seed: int = 1) -> List[str]:
    """Base-shuffled decoy barcodes, ``k`` per guide, for a decoy FDR.

    Each decoy is a permutation of one guide's letters, so it keeps that
    guide's base composition, and it is accepted only when it lies at least
    two edits from every guide and every decoy taken before it -- the same
    separation the library was designed with. Matched alongside the real
    library, a decoy call is a call that cannot be true, and ``k`` decoys per
    guide measure a rare false match ``k`` times as precisely.

    :param library: the guide barcodes; duplicates are dropped and the rest
        sorted, so the decoys do not depend on the order they were listed in.
    :param k: decoys per guide.
    :param seed: the shuffle's seed. 1 is the seed of the decode-yield study
        (item 873), whose decoy FDRs this reproduces.
    :returns: the decoys, guide by guide and round by round. A guide whose 200
        shuffles all collide gets none in that round.
    """
    guides = sorted(set(str(entry) for entry in library))
    rng = np.random.default_rng(seed)
    taken = set(guides)
    masked = set()
    for entry in guides:
        for i in range(len(entry)):
            masked.add((i, entry[:i] + entry[i + 1:]))
    out: List[str] = []
    for _ in range(int(k)):
        for entry in guides:
            for _ in range(200):
                candidate = "".join(rng.permutation(list(entry)))
                if candidate in taken or any(
                        (i, candidate[:i] + candidate[i + 1:]) in masked
                        for i in range(len(candidate))):
                    continue
                out.append(candidate)
                taken.add(candidate)
                for i in range(len(candidate)):
                    masked.add((i, candidate[:i] + candidate[i + 1:]))
                break
    return out


#: The SpCas9 guide scaffolds in common use, from the first base after the
#: spacer: the original one (lentiGuide-Puro, lentiCRISPR), the F+E one with the
#: longer hairpin of Chen et al. 2013, and the one of Dang et al. 2015 whose
#: fourth T is a C (``ops_guide_scaffolds``, item 1267).
GUIDE_SCAFFOLDS = tuple(OPS_DEFAULTS["ops_guide_scaffolds"])

#: The end of the human U6 promoter, up to the base before the spacer
#: (``ops_guide_upstream``, item 1267).
GUIDE_UPSTREAM = str(OPS_DEFAULTS["ops_guide_upstream"])


class _DecoyRule(NamedTuple):
    """Which decoys and never-barcode controls are not used, and what k counts (item 1267).

    A barcode is left out when it is, or is one substitution from, a stretch of
    ``upstream`` joined to one of ``scaffolds``, or when it holds one letter more
    than ``max_run`` times in a row.

    :param scaffolds: the constant sequences after the spacer; empty for none.
    :param upstream: the vector sequence before the spacer; empty for none.
    :param max_run: the longest run of one letter allowed; 0 allows any.
    :param multiplicity: ``'built'`` counts the decoys that were built per
        guide, ``'asked'`` takes the number asked for.
    """

    scaffolds: Tuple[str, ...] = GUIDE_SCAFFOLDS
    upstream: str = GUIDE_UPSTREAM
    max_run: int = OPS_DEFAULTS["ops_decoy_max_run"]
    multiplicity: str = OPS_DEFAULTS["ops_decoy_multiplicity"]

    @property
    def filters(self) -> bool:
        """Whether the rule leaves any barcode out."""
        return bool(self.scaffolds or self.upstream or self.max_run > 0)


#: The shortest barcode compared with the constant sequences. Of the possible
#: barcodes of 8 bases 5 % lie within one substitution of them, of 7 bases 17 %
#: and of 6 bases 46 %, so a match of a shorter one says little.
_CONSTANT_MIN_LENGTH = 8

#: The rule of a run made before item 1267: no decoy is left out, k is the number asked for.
NO_DECOY_RULE = _DecoyRule((), "", 0, "asked")


@lru_cache(maxsize=16)
def _constant_barcodes(scaffolds: Tuple[str, ...], upstream: str,
                       positions: Tuple[int, ...]) -> frozenset:
    """Every barcode a read of the constant sequence can give, with up to one substitution.

    :param scaffolds: the sequences after the spacer.
    :param upstream: the sequence before the spacer.
    :param positions: the cycles a barcode is read from, counted from 0.
    :returns: the barcodes, one letter per position.
    """
    out = set()
    span = positions[-1] + 1
    for scaffold in scaffolds or ("",):
        text = upstream + scaffold
        for start in range(len(text) - span + 1):
            entry = "".join(text[start + p] for p in positions)
            out.add(entry)
            out.update(entry[:i] + base + entry[i + 1:]
                       for i in range(len(entry)) for base in "ACGT")
    return frozenset(out)


def _barcodes_left_out(barcodes: Sequence[str], rule: _DecoyRule,
                      positions: Optional[Sequence[int]] = None) -> List[str]:
    """The barcodes a :class:`_DecoyRule` leaves out, in the order given (item 1267).

    The rule reads the sequence only, never a call count: leaving a decoy out
    because it was called often would make the false-call rate too low.

    :param barcodes: decoys or never-barcode controls.
    :param rule: the rule.
    :param positions: the cycles the barcodes are read from, in order, when a
        cycle is skipped; None for consecutive cycles.
    :returns: the barcodes left out. A barcode under
        :data:`_CONSTANT_MIN_LENGTH` bases is judged by its letter runs only.
    """
    if not rule.filters:
        return []
    first = min(positions) if positions else 0
    kept = tuple(int(p) - int(first) for p in positions) if positions else None
    out = []
    for entry in barcodes:
        constant = (_constant_barcodes(rule.scaffolds, rule.upstream,
                                       kept or tuple(range(len(entry))))
                    if len(entry) >= _CONSTANT_MIN_LENGTH else ())
        if entry in constant or (rule.max_run > 0 and any(
                base * (rule.max_run + 1) in entry for base in "ACGT")):
            out.append(entry)
    return out


def _decoys_per_guide(asked: int, built: int, used: int, guides: int, multiplicity: str):
    """The decoy multiplicity k of the false-call rate (items 1267 and 1268).

    :param asked: decoys asked for per guide.
    :param built: decoys that could be built.
    :param used: decoys left after the :class:`_DecoyRule`.
    :param guides: guides, or prefixes, they were built for.
    :param multiplicity: ``'built'`` or ``'asked'`` (:class:`_DecoyRule`).
    :returns: ``used / guides`` under ``'built'`` and ``asked * used / built``
        under ``'asked'``; ``asked`` itself when every decoy asked for was
        built and used.
    """
    if not built or not guides:
        return asked
    if used == built and (multiplicity == "asked" or built == asked * guides):
        return asked
    return used / guides if multiplicity == "built" else asked * used / built


def _matched_decoys(library: Sequence[str], k: int, seed: int, rule: _DecoyRule,
                   positions: Optional[Sequence[int]] = None):
    """The decoys a decode matches, the ones left out and the multiplicity k (item 1267).

    :param library: the guide barcodes.
    :param k: decoys asked for per guide.
    :param seed: the seed of :func:`decoy_library`, which draws them.
    :param rule: which decoys are left out and what k counts.
    :param positions: see :func:`_barcodes_left_out`.
    :returns: ``(decoys, left_out, multiplicity)``; the decoys keep the order
        of :func:`decoy_library`, so under :data:`NO_DECOY_RULE` they are its
        result and the multiplicity is ``k``.
    :raises ValueError: when the rule leaves out every decoy built.
    """
    built = decoy_library(library, k=k, seed=seed)
    left_out = _barcodes_left_out(built, rule, positions)
    dropped = set(left_out)
    used = [entry for entry in built if entry not in dropped] if dropped else built
    if built and not used:
        raise ValueError("ops_decoy_max_run and ops_guide_scaffolds leave out every decoy "
                         f"({len(built)} built); raise ops_decoy_max_run or shorten the scaffolds")
    return used, left_out, _decoys_per_guide(
        k, len(built), len(used), len({str(entry) for entry in library}), rule.multiplicity)


def _packed_letters(entries: Sequence[str], letters: np.ndarray) -> np.ndarray:
    """Equal-length strings as the integer columns a deletion signature is built from.

    :param entries: strings of one length.
    :param letters: the sorted distinct byte values both sides of a comparison use.
    :returns: ``(entries, length)`` uint64, the rank of each letter plus one.
    """
    table = np.frombuffer("".join(entries).encode("ascii"), np.uint8)
    return (np.searchsorted(letters, table) + 1).astype(np.uint64).reshape(len(entries), -1)


@lru_cache(maxsize=8)
def _barcode_distance_profiles(guides: Tuple[str, ...], barcodes: Tuple[str, ...]) -> np.ndarray:
    """Count barcodes one, two and three substitutions from each sorted guide.

    One-, two- and three-deletion signatures count the distances without
    constructing the guide-by-barcode distance matrix. One signature
    position set is held at a time, as one sorted array of integers with the
    deleted letters left out (item 1224), or of strings when a barcode does not
    fit in 64 bits. A pair at distance h contributes
    ``choose(length - h, d - h)`` signatures of order d; subtracting the
    lower-distance terms therefore gives exact Hamming counts.

    :param guides: sorted unique guide strings, including mixed lengths.
    :param barcodes: sorted unique strings whose distances are counted.
    :returns: read-only int64 ``(guides, 3)`` array, columns distances 1–3;
        exact matches, including a guide itself, are excluded.
    """
    from itertools import combinations

    known = set(barcodes)
    result = np.zeros((len(guides), 3), np.int64)
    for length in sorted({len(guide) for guide in guides}):
        indices = [i for i, guide in enumerate(guides) if len(guide) == length]
        sources = [guides[i] for i in indices]
        targets = sorted(entry for entry in known if len(entry) == length)
        if not targets:
            continue
        exact = np.array([guide in known for guide in sources], np.int64)
        sums = np.zeros((len(sources), 3), np.int64)
        if length:
            letters = np.unique(np.frombuffer("".join((*sources, *targets)).encode("ascii"), np.uint8))
            bits = len(letters).bit_length()
            wide = bits * length > 64
            sides = [_packed_letters(entries, letters) for entries in (targets, sources)]
            if not wide:
                shifts = np.arange(length, dtype=np.uint64) * np.uint64(bits)
                sides = [side << shifts for side in sides]
                whole = [np.bitwise_or.reduce(side, axis=1) for side in sides]
            for order in (1, 2, 3):
                for positions in combinations(range(length), order):
                    if wide:
                        keep = [p for p in range(length) if p not in positions]
                        if not keep:
                            sums[:, order - 1] += len(targets)
                            continue
                        found, asked = (np.ascontiguousarray(side[:, keep].astype(np.uint8))
                                        .view(f"S{len(keep)}").ravel() for side in sides)
                    else:
                        found, asked = (code ^ np.bitwise_or.reduce(side[:, list(positions)], axis=1)
                                        for code, side in zip(whole, sides))
                    found = np.sort(found)
                    sums[:, order - 1] += (np.searchsorted(found, asked, side="right")
                                           - np.searchsorted(found, asked, side="left"))
        first = sums[:, 0] - length * exact
        second = sums[:, 1] - math.comb(length, 2) * exact - max(length - 1, 0) * first
        third = (sums[:, 2] - math.comb(length, 3) * exact
                 - math.comb(max(length - 1, 0), 2) * first - max(length - 2, 0) * second)
        result[indices] = np.column_stack((first, second, third))
    result.setflags(write=False)
    return result


@lru_cache(maxsize=8)
def _never_barcodes_cached(guides, distance, k, seed, excluded):
    """Generate and profile immutable controls in per-guide reference acceptance order.

    :param guides: sorted unique real guide strings.
    :param distance: nearest-guide Hamming distance, one or two.
    :param k: maximum accepted controls per guide.
    :param seed: the shared NumPy generator seed.
    :param excluded: previously occupied control strings.
    :returns: cached control strings and exact per-guide opportunity arrays.
    """
    known, guide_mask, _ = _library_index(guides)
    occupied, blocked_mask, _ = _library_index(excluded)
    blocked_mask = set(blocked_mask)
    taken = known | occupied
    rng = np.random.default_rng(seed)
    output = []
    for guide in guides:
        if len(guide) < distance:
            continue
        accepted = 0
        used_positions = set()
        for _ in range(200):
            if accepted >= k:
                break
            if distance == 1:
                free = [position for position in range(len(guide)) if position not in used_positions]
                if not free:
                    break
                changed = [int(rng.choice(free))]
            else:
                changed = list(rng.choice(len(guide), 2, replace=False))
            letters = list(guide)
            for position in changed:
                letters[position] = rng.choice([base for base in 'ACGT' if base != guide[position]])
            candidate = ''.join(letters)
            if candidate in taken:
                continue
            slots = [(position, candidate[:position] + candidate[position + 1:])
                     for position in range(len(candidate))]
            near = {entry for slot in slots for entry in guide_mask.get(slot, ())}
            if (distance == 1 and near != {guide}) or (distance == 2 and near):
                continue
            if any(slot in blocked_mask for slot in slots):
                continue
            output.append(candidate)
            taken.add(candidate)
            blocked_mask.update(slots)
            if distance == 1:
                used_positions.add(changed[0])
            accepted += 1
    barcodes = tuple(output)
    return {'barcodes': barcodes, 'guides': guides, 'distance': distance, 'k': k, 'seed': seed,
            'm_d': _barcode_distance_profiles(guides, tuple(sorted(barcodes))),
            'library_m_d': _barcode_distance_profiles(guides, guides)}


def never_barcodes(library, *, distance, k=4, seed=1, exclude=()):
    """Substitution-built barcodes that no cell in the guide library should carry.

    Distance-one controls have exactly one nearest guide and use a different
    substituted position for each accepted control of that guide.
    Distance-two controls have no guide at distance zero or one. Every
    control lies at least two substitutions from previously accepted and
    excluded controls. Sorted unique guides are visited in order, accepting
    up to k controls before moving to the next guide. One seeded generator
    makes up to 200 total attempts per guide, matching the reference order.
    The same builder serves full-barcode and sequenced-prefix calibration.

    :param library: real guide barcodes, using nonempty A/C/G/T strings.
        Duplicates and input order do not affect the result.
    :param distance: nearest-guide Hamming distance, 1 (N1) or 2 (N2).
    :param k: maximum controls per guide, default 4; zero gives an empty set.
    :param seed: nonnegative generator seed, default 1.
    :param exclude: controls already taken, such as matched decoys or N1.
    :returns: dict with ``barcodes`` in acceptance order, sorted ``guides``,
        ``distance``, ``k``, ``seed``, and read-only int64 ``m_d`` and
        ``library_m_d`` arrays. Both arrays have shape ``(guides, 3)``;
        columns count control or other-library barcodes at distances 1–3.
        Exact matches are excluded. Results are memoised per process.
    :raises ValueError: for an unsupported distance, negative or fractional
        k or seed, or a barcode containing letters outside A/C/G/T.
    """
    from .qt.i18n import tr

    if isinstance(distance, bool) or distance not in (1, 2):
        raise ValueError(tr('Never-barcode distance must be 1 or 2.'))
    if isinstance(k, bool) or int(k) != k or int(k) < 0:
        raise ValueError(tr('Never-barcode count must be a nonnegative integer.'))
    if isinstance(seed, bool) or int(seed) != seed or int(seed) < 0:
        raise ValueError(tr('Never-barcode seed must be a nonnegative integer.'))
    guides = tuple(sorted(set(str(entry) for entry in library)))
    excluded = tuple(sorted(set(str(entry) for entry in exclude)))
    if any(not entry or set(entry) - _ACGT for entry in (*guides, *excluded)):
        raise ValueError(tr('Never-barcode libraries must contain nonempty DNA strings using A, C, G and T.'))
    return dict(_never_barcodes_cached(guides, int(distance), int(k), int(seed), excluded))


@lru_cache(maxsize=8)
def _ruled_never_barcodes(guides: Tuple[str, ...], distance: int, k: int, seed: int,
                          rule: _DecoyRule = NO_DECOY_RULE,
                          positions: Optional[Tuple[int, ...]] = None) -> Dict[str, Any]:
    """:func:`never_barcodes` without the controls a :class:`_DecoyRule` leaves out (item 1267).

    :param guides: the guide barcodes.
    :param distance: nearest-guide distance, 1 or 2.
    :param k: maximum controls per guide.
    :param seed: the generator seed.
    :param rule: the rule; its barcodes are dropped after the draw.
    :param positions: see :func:`_barcodes_left_out`.
    :returns: the dict of :func:`never_barcodes`, its ``m_d`` counted again,
        with ``left_out``, the number dropped.
    """
    found = never_barcodes(guides, distance=distance, k=k, seed=seed)
    left_out = set(_barcodes_left_out(found['barcodes'], rule, positions))
    if left_out:
        kept = tuple(entry for entry in found['barcodes'] if entry not in left_out)
        found.update(barcodes=kept,
                     m_d=_barcode_distance_profiles(found['guides'], tuple(sorted(kept))))
    return {**found, 'left_out': len(left_out)}


#: The letters of a read the one-mismatch lookup of :class:`LibraryMatcher` covers.
_ACGT = frozenset("ACGT")


class LibraryMatcher:
    """The unique closest barcode within a distance, with ``N`` as a wildcard.

    One matcher holds the guides and, for a decoy FDR, the decoys, so a read
    is matched against both under one uniqueness rule: a read equally close
    to a guide and a decoy maps to neither.

    :param entries: the barcodes to match against.
    :param callable_entries: the barcodes a read may be called as; None
        makes every entry callable. A read that matches an entry outside it
        is reported by :meth:`match_detail` as ``collision`` (the entry is
        known, but several guides share it), and :meth:`match` gives it no
        barcode. Item 1108: the spacer-prefix whitelist keeps its colliding
        keys in the index so a read near one is not matched to another key.
    """

    def __init__(self, entries: Sequence[str], callable_entries: Optional[Any] = None):
        """Index the barcodes.

        :param entries: the barcodes; duplicates are dropped.
        :param callable_entries: the callable barcodes, or None for all.
        """
        self.callable_entries = (None if callable_entries is None
                                 else frozenset(str(entry) for entry in callable_entries))
        self._detail: Dict[Tuple[str, int], Tuple[Optional[str], int, str]] = {}
        self.entries = sorted(set(str(entry) for entry in entries))
        width = len(self.entries[0]) if self.entries else 0
        self.width = width
        self.table = (np.frombuffer("".join(self.entries).encode("ascii"),
                                    dtype=np.uint8).reshape(len(self.entries), width)
                      if self.entries else np.zeros((0, 0), np.uint8))
        self.known = {entry: i for i, entry in enumerate(self.entries)}
        self.cache: Dict[Tuple[str, int], Tuple[Optional[str], int]] = {}
        self._letters: Optional[str] = None
        self._packed: Any = None

    def match(self, read: str, max_distance: int) -> Tuple[Optional[str], int]:
        """Match one read.

        :param read: the called read; ``N`` is a base that was not measured
            and matches any letter without counting as a mismatch.
        :param max_distance: the most mismatches accepted.
        :returns: ``(barcode, distance)``, or ``(None, -1)`` when no barcode
            is close enough, two tie for closest, or the closest is a
            ``collision`` (an entry outside ``callable_entries``).
        """
        key = (read, max_distance)
        found = self.cache.get(key)
        if found is not None:
            return found
        target, distance, status = self.match_detail(read, max_distance)
        result: Tuple[Optional[str], int] = ((target, distance)
                                             if status in ("exact", "corrected")
                                             else (None, -1))
        self.cache[key] = result
        return result

    def match_detail(self, read: str, max_distance: int) -> Tuple[Optional[str], int, str]:
        """Match one read and say how it matched (item 1108), the one matcher.

        :param read: the called read, as for :meth:`match`.
        :param max_distance: the most mismatches accepted.
        :returns: ``(barcode, distance, status)``. ``exact`` and ``corrected``
            carry the unique closest callable barcode and its distance;
            ``collision`` the unique closest entry that is not callable;
            ``ambiguous`` no barcode and the tied distance; ``out_of_library``
            no barcode and -1.
        """
        key = (read, max_distance)
        found = self._detail.get(key)
        if found is not None:
            return found
        result = self._resolve(read, max_distance)
        self._detail[key] = result
        return result

    def _entry_status(self, entry: str, distance: int) -> Tuple[Optional[str], int, str]:
        """The detail of a unique closest entry.

        :param entry: the barcode.
        :param distance: its distance from the read.
        :returns: ``(entry, distance, status)``.
        """
        if self.callable_entries is not None and entry not in self.callable_entries:
            return entry, distance, "collision"
        return entry, distance, ("exact" if distance == 0 else "corrected")

    def _resolve(self, read: str, max_distance: int) -> Tuple[Optional[str], int, str]:
        """The uncached :meth:`match_detail`.

        :param read: the called read.
        :param max_distance: the most mismatches accepted.
        :returns: ``(barcode, distance, status)``.
        """
        if read in self.known:
            return self._entry_status(read, 0)
        if (max_distance == 0 and "N" not in read) or len(read) != self.width \
                or not self.entries:
            return None, -1, "out_of_library"
        if max_distance == 1 and _ACGT.issuperset(read):
            near = self._one_mismatch(read)
            if not near:
                return None, -1, "out_of_library"
            if len(near) > 1:
                return None, 1, "ambiguous"
            return self._entry_status(near[0], 1)
        distance = self._scan_distance(read)
        best = int(distance.min())
        if best > max_distance:
            return None, -1, "out_of_library"
        if int((distance == best).sum()) > 1:
            return None, best, "ambiguous"
        return self._entry_status(self.entries[int(distance.argmin())], best)

    def closest(self, read: str) -> Tuple[int, List[str]]:
        """The smallest distance to the entries and every entry at it.

        :param read: the called read, as long as the barcodes.
        :returns: ``(distance, entries)``; ``(-1, [])`` for no entries or a
            read of another length.
        """
        if not self.entries or len(read) != self.width:
            return -1, []
        distance = self._scan_distance(read)
        best = int(distance.min())
        return best, [self.entries[i] for i in np.flatnonzero(distance == best)]

    def _scan_distance(self, read: str) -> np.ndarray:
        """The mismatches of a read against every barcode.

        Item 1041: the same counts as comparing the read letter by letter with
        every barcode (an ``N`` in the read counts as no mismatch, any other
        letter as a mismatch against every barcode), taken on barcodes packed
        two bits per base when they are all A, C, G and T and short enough
        for one word, which is several times faster for a large library.

        :param read: the called read, as long as the barcodes.
        :returns: ``(len(entries),)`` integer counts.
        """
        packed = self._packed
        if packed is None:
            packed = False
            if hasattr(np, "bitwise_count") and self.width <= 32 and not (set("".join(self.entries)) - _ACGT):
                shifts = np.arange(self.width, dtype=np.uint64) * np.uint64(2)
                codes = np.zeros(len(self.entries), np.uint64)
                lookup = np.zeros(256, np.uint64)
                for code, base in enumerate("ACGT"):
                    lookup[ord(base)] = code
                for column in range(self.width):
                    codes |= lookup[self.table[:, column]] << shifts[column]
                packed = (codes, shifts, lookup)
            self._packed = packed
        if packed is False:
            letters = np.frombuffer(read.encode("ascii"), dtype=np.uint8)
            return ((self.table != letters) & (letters != ord("N"))).sum(1)
        codes, shifts, lookup = packed
        letters = np.frombuffer(read.encode("ascii"), dtype=np.uint8)
        known = np.isin(letters, np.frombuffer(b"ACGT", dtype=np.uint8))
        other = int(((letters != ord("N")) & ~known).sum())
        word = np.bitwise_or.reduce(lookup[letters] << shifts) if known.any() \
            else np.uint64(0)
        mask = np.bitwise_or.reduce(np.uint64(1) << shifts[known]) if known.any() \
            else np.uint64(0)
        difference = codes ^ word
        difference = (difference | (difference >> np.uint64(1))) & mask
        return np.bitwise_count(difference).astype(np.int64) + other

    def _one_mismatch(self, read: str) -> List[str]:
        """Up to two barcodes exactly one substitution from a read that is no barcode.

        Each single substitution of the read is looked up among the barcodes,
        so the answer is the scan's (item 932). Nothing is indexed ahead: a list
        of every neighbour of every barcode took 20 s and 1.5 GB for each
        whitelist of 400,000 spacer prefixes (item 1224).

        :param read: the called read, as long as the barcodes.
        :returns: no barcode, the only one, or the first two found.
        """
        if self._letters is None:
            self._letters = "".join(sorted(set("".join(self.entries))))
        near: List[str] = []
        for position, own in enumerate(read):
            before, after = read[:position], read[position + 1:]
            for base in self._letters:
                if base != own and before + base + after in self.known:
                    near.append(before + base + after)
                    if len(near) > 1:
                        return near
        return near


def _argmax_median_unmix64(values: np.ndarray) -> np.ndarray:
    """Brieflow's median crosstalk transform, kept in float64.

    :param values: ``(N, cycles, channels)``; a row with any non-finite
        channel stays NaN.
    :returns: the unmixed intensities, float64, same shape. The library
        calibration fits its per-cycle axes on these, so they are not
        rounded to float32 first.
    """
    data = np.asarray(values)
    flat = data.reshape(-1, data.shape[-1]).astype(np.float64)
    ok = np.isfinite(flat).all(1)
    rows = flat[ok]
    median = np.median(rows, axis=0)
    median[~(median > 0)] = 1
    rows = rows / median
    axes = []
    for channel in range(rows.shape[1]):
        chosen = rows[rows.argmax(1) == channel]
        axes.append(np.median(chosen, axis=0) if len(chosen)
                    else np.eye(rows.shape[1])[channel])
    axes = np.array(axes).T
    axes = axes / axes.sum(0)
    try:
        unmix = np.linalg.inv(axes)
    except np.linalg.LinAlgError:
        unmix = np.eye(rows.shape[1])
    out = np.full_like(flat, np.nan)
    out[ok] = unmix.dot(rows.T).T
    return out.reshape(data.shape)


def library_calibrated_bases(values: np.ndarray, library: Sequence[str], *,
                             bases: Sequence[str] = BASES, passes: int = 2,
                             min_labels: int = 30, masked: Optional[dict] = None
                             ) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Call bases with per-cycle axes learnt from the reads the library names.

    The reads are first normalised per cycle and unmixed with brieflow's
    median transform. Then, for each read and cycle, the read is matched on
    its OTHER cycles; when exactly one guide fits, that guide names the true
    base at the masked cycle without looking at it. Per cycle, the median
    intensity of the reads labelled with each base is that base's axis; the
    four axes, scaled to sum to one, are inverted and every read of the cycle
    is unmixed with them. Labels come from the real library only, so a decoy
    library matched later stays an independent false-match control. This is
    the "S1b" calibration of the decode-yield study (item 873).

    :param values: ``(N, cycles, channels)`` from :func:`extract_bases`.
    :param library: the guide barcodes.
    :param bases: the letter for each channel, in channel order.
    :param passes: how often the labels are re-derived from the last calls.
    :param min_labels: the fewest labelled reads per base a cycle needs; a
        cycle short of it keeps the median transform.
    :param masked: the library's masked index from :func:`_library_index`,
        when the caller keeps one; None builds it.
    :returns: ``(data, barcodes, margin)`` as :func:`called_bases` returns
        them.
    """
    data = np.asarray(values, dtype=np.float32)
    if data.size == 0:
        return called_bases(data, bases=bases, gpu=False)
    letters = "".join(str(b) for b in bases)
    first, _, _ = called_bases(data, bases=bases, normalise=True, gpu=False)
    first = _argmax_median_unmix64(first)
    _, calls, _ = called_bases(first, bases=bases, normalise=False, gpu=False)
    n_reads, n_cycles, n_channels = first.shape
    if masked is None:
        _, masked, _ = _library_index(library)
    unmixed = first.copy()
    for _ in range(int(passes)):
        labels = np.full((n_reads, n_cycles), -1, np.int8)
        for i, read in enumerate(calls):
            for c in range(n_cycles):
                candidates = masked.get((c, read[:c] + read[c + 1:]))
                if candidates and len(candidates) == 1:
                    labels[i, c] = letters.index(candidates[0][c])
        unmixed = first.copy()
        for c in range(n_cycles):
            cycle = first[:, c]
            ok = np.isfinite(cycle).all(1)
            axes = np.eye(n_channels)
            usable = True
            for k in range(n_channels):
                chosen = ok & (labels[:, c] == k)
                if chosen.sum() < min_labels:
                    usable = False
                    break
                axes[:, k] = np.median(cycle[chosen], axis=0)
            if not usable:
                continue
            axes = axes / axes.sum(0)
            try:
                weights = np.linalg.inv(axes)
            except np.linalg.LinAlgError:
                continue
            unmixed[ok, c] = cycle[ok] @ weights.T
        _, calls, _ = called_bases(unmixed, bases=bases, normalise=False,
                                   gpu=False)
    return called_bases(unmixed, bases=bases, normalise=False, gpu=False)


def runner_up_consistent(data_row: np.ndarray, margin_row: np.ndarray,
                         read: str, guide: str, max_margin: float, *,
                         bases: Sequence[str] = BASES) -> bool:
    """Whether a one-mismatch read may count for its guide.

    Every mismatched cycle must be one whose call was uncertain -- its margin
    below ``max_margin`` -- and whose RUNNER-UP channel is the guide's base,
    so the guide is what the read would have said had that cycle tipped the
    other way. An ``N`` is not a mismatch.

    :param data_row: ``(cycles, channels)``, the intensities the read was
        called from.
    :param margin_row: ``(cycles,)``, the per-cycle margins.
    :param read: the called read.
    :param guide: the guide it matched.
    :param max_margin: the largest margin a mismatched cycle may carry.
    :param bases: the letter for each channel, in channel order.
    :returns: True when every mismatch passes.
    """
    letters = "".join(str(b) for b in bases)
    for position, (called, wanted) in enumerate(zip(read, guide)):
        if called == wanted or called == "N":
            continue
        order = np.argsort(np.nan_to_num(data_row[position], nan=-np.inf))[::-1]
        if letters[order[1]] != wanted or not (margin_row[position] < max_margin):
            return False
    return True


def nearest_boundaries(points: np.ndarray, centroids: np.ndarray,
                       areas: np.ndarray, *, neighbours: int = 8
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """The two nearest object boundaries of each point, and their objects.

    :func:`spacr.point_ownership.disc_candidates`, the one implementation
    (item 1060a), under its name of item 873.

    :param points: ``(N, 2)`` positions ``(y, x)``.
    :param centroids: ``(M, 2)`` object centroids in the same frame.
    :param areas: ``(M,)`` object areas in pixels.
    :param neighbours: how many nearest centroids are ranked.
    :returns: ``(gap, index)`` -- ``(N, 2)`` float64 gaps, ``inf`` where
        there is no second object, and ``(N, 2)`` indices into
        ``centroids``, -1 where there is none.
    """
    from .point_ownership import disc_candidates

    return disc_candidates(points, centroids, areas, neighbours=neighbours)


#: The first gap of a point outside every cell under the cell-mask read
#: assignment (item 1025), :data:`spacr.point_ownership.OUTSIDE_EVERY_CELL`.
_OUTSIDE_EVERY_CELL = OUTSIDE_EVERY_CELL


def _cell_mask_boundaries(points: np.ndarray, cells: np.ndarray
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """:func:`nearest_boundaries` under ``ops_read_assignment`` 'cell_mask' (item 1025).

    :func:`spacr.point_ownership.cell_candidates`, the one implementation
    (item 1060a), under its name of item 1025.

    :param points: ``(N, 2)`` positions ``(y, x)``, rounded to the pixel.
    :param cells: a label image in the frame of the points; label ``k``
        gives index ``k - 1``.
    :returns: ``(gap, index)`` shaped as :func:`nearest_boundaries` returns
        them, float64 and int64.
    """
    from .point_ownership import cell_candidates

    return cell_candidates(points, cells)


def _cell_neighbours(cells: np.ndarray) -> Dict[int, set]:
    """The cells that touch, as :func:`_disc_neighbours` gives the nuclei (item 1025).

    Under ``ops_read_assignment`` 'cell_mask' the neighbours of the read
    neighbour discount and of the pixel bleed gate are the cells that
    share an edge or a corner: two labels on 8-connected pixels.

    :param cells: a label image, 0 the background.
    :returns: label -> the labels of the cells it touches.
    """
    cells = np.asarray(cells)
    out: Dict[int, set] = {}
    if cells.ndim != 2 or cells.size == 0:
        return out
    pairs = []
    for a, b in ((cells[:, :-1], cells[:, 1:]), (cells[:-1, :], cells[1:, :]),
                 (cells[:-1, :-1], cells[1:, 1:]), (cells[:-1, 1:], cells[1:, :-1])):
        touch = (a != b) & (a > 0) & (b > 0)
        if touch.any():
            pairs.append(np.column_stack([a[touch], b[touch]]).astype(np.int64))
    if not pairs:
        return out
    for i, j in np.unique(np.sort(np.concatenate(pairs), axis=1), axis=0).tolist():
        out.setdefault(int(i), set()).add(int(j))
        out.setdefault(int(j), set()).add(int(i))
    return out


def _distance_term(gap: float, decay_px: float, interior_px: float,
                   min_weight: float) -> float:
    """One read's distance term in the guide vote (item 988).

    :param gap: the read's distance to its object's boundary in pixels; a
        negative gap (inside the object's disc) counts as 0.
    :param decay_px: the decay length.
    :param interior_px: the distance with full weight.
    :param min_weight: the smallest term.
    :returns: ``max(exp(-(g - interior_px) / decay_px), min_weight)``, with
        ``g - interior_px`` floored at 0.
    """
    excess = max(max(float(gap), 0.0) - float(interior_px), 0.0)
    return max(math.exp(-excess / float(decay_px)), float(min_weight))


def neighbour_bleed_flags(cell, barcode, reads, neighbours) -> np.ndarray:
    """Identify minority barcode groups that match a top barcode in a neighbouring cell.

    Every top barcode tied by read count is retained. A group is flagged only
    when its read count is strictly below the maximum in the same cell and
    its barcode is a top barcode in a supplied neighbouring cell. The input
    groups and neighbour pairs may be in any order. Inputs are not changed.

    :param cell: one integer cell identifier per unique cell/barcode group.
    :param barcode: one barcode identifier per group, as strings or codes.
    :param reads: the exact plus corrected read count of every group.
    :param neighbours: integer cell/neighbour pairs with shape ``(P, 2)``;
        include both orders for an undirected relation, or None for no pairs.
    :returns: one boolean flag per input group, in the original group order.
    :raises ValueError: when group arrays or nonempty pairs have inconsistent shapes.
    """
    cells = np.asarray(cell, np.int64)
    barcodes = np.asarray(barcode)
    counts = np.asarray(reads)
    if cells.ndim != 1 or barcodes.shape != cells.shape or counts.shape != cells.shape:
        raise ValueError("neighbour bleed needs one cell, barcode and read count per group")
    flags = np.zeros(len(cells), bool)
    if neighbours is None:
        return flags
    pairs = np.asarray(neighbours, np.int64)
    if not pairs.size:
        return flags
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("neighbour bleed pairs must have shape pairs by two")
    if not len(cells):
        return flags
    from pandas import DataFrame, MultiIndex

    owners, inverse = np.unique(cells, return_inverse=True)
    most = np.zeros(len(owners), dtype=counts.dtype)
    np.maximum.at(most, inverse, counts)
    top = counts == most[inverse]
    minority = counts < most[inverse]
    if not minority.any():
        return flags
    tops = DataFrame({"neighbour": cells[top], "barcode": barcodes[top]})
    incoming = DataFrame({"cell": pairs[:, 0], "neighbour": pairs[:, 1]}).merge(tops, on="neighbour")
    candidates = MultiIndex.from_arrays([incoming["cell"], incoming["barcode"]])
    groups = MultiIndex.from_arrays([cells, barcodes])
    return minority & groups.isin(candidates)


def _bleed_flagged(votes, exact, corrected, neighbours: Mapping[int, Any]):
    """The (object, guide) groups the shared bleed flags mark.

    :param votes: object to guide to summed vote.
    :param exact: object to guide to exact read count.
    :param corrected: object to guide to corrected read count.
    :param neighbours: object to neighbouring object identifiers.
    :returns: ``(object, guide)`` pairs of the flagged groups, in tally order.
    """
    groups = [(owner, guide) for owner, tally in votes.items() for guide in tally]
    cells = np.array([owner for owner, guide in groups], np.int64)
    barcodes = np.array([guide for owner, guide in groups])
    reads = np.array([exact[owner].get(guide, 0) + corrected[owner].get(guide, 0)
                      for owner, guide in groups])
    pairs = np.array([(owner, int(other)) for owner in votes
                      for other in neighbours.get(owner, ())], np.int64).reshape(-1, 2)
    flags = neighbour_bleed_flags(cells, barcodes, reads, pairs)
    return [group for group, flagged in zip(groups, flags) if flagged]


def _discount_neighbour_bleed(votes, exact, corrected, neighbours: Mapping[int, Any],
                              discount: float) -> None:
    """Apply the shared bleed flags to existing full-barcode vote tallies in place.

    :param votes: object to guide to summed vote, changed in place.
    :param exact: object to guide to exact read count.
    :param corrected: object to guide to corrected read count.
    :param neighbours: object to neighbouring object identifiers.
    :param discount: factor multiplied into each flagged guide vote.
    """
    for owner, guide in _bleed_flagged(votes, exact, corrected, neighbours):
        votes[owner][guide] *= discount


def _disc_neighbours(ids: np.ndarray, centroids: np.ndarray, areas: np.ndarray,
                    reach: float) -> Dict[int, set]:
    """The objects whose equal-area discs come within ``reach`` of each other (item 988).

    :param ids: one id per object.
    :param centroids: ``(M, 2)`` object centroids.
    :param areas: ``(M,)`` object areas in pixels.
    :param reach: the largest gap between two disc edges, in pixels
        (``ops_read_neighbour_reach``).
    :returns: object id -> the ids of its neighbours.
    """
    from scipy.spatial import cKDTree

    ids = np.asarray(ids, np.int64).reshape(-1)
    centres = np.asarray(centroids, float).reshape(-1, 2)
    radius = np.sqrt(np.maximum(np.asarray(areas, float).reshape(-1), 0) / np.pi)
    out: Dict[int, set] = {}
    if len(ids) < 2:
        return out
    span = 2.0 * float(radius.max()) + float(reach)
    for i, j in cKDTree(centres).query_pairs(r=span):
        if np.hypot(*(centres[i] - centres[j])) - radius[i] - radius[j] <= reach:
            out.setdefault(int(ids[i]), set()).add(int(ids[j]))
            out.setdefault(int(ids[j]), set()).add(int(ids[i]))
    return out


def vote_mapped_reads(objects: np.ndarray, barcodes: Sequence[str],
                      quality: np.ndarray, data: np.ndarray,
                      margin: np.ndarray, matcher: LibraryMatcher, *,
                      max_distance: int = 0,
                      runner_up_margin: Optional[float] = None,
                      quality_weighted: bool = False,
                      weight_floor: float = 0.05,
                      min_fraction: float = 0.6,
                      single_read_quality: float = 0.03,
                      impute_missing: bool = True,
                      strength: Optional[np.ndarray] = None,
                      evidence: Optional[dict] = None,
                      bases: Sequence[str] = BASES,
                      gaps: Optional[np.ndarray] = None,
                      distance_weight: str = "off",
                      decay_px: float = 4.0,
                      interior_px: float = 0.0,
                      min_weight: float = 0.05,
                      neighbours: Optional[Mapping[int, Any]] = None,
                      neighbour_discount: float = 1.0) -> Dict[int, dict]:
    """Each object's guide from its reads, matched to the library first.

    Every read is matched (:class:`LibraryMatcher`); a read at distance one
    or more counts only when ``runner_up_margin`` is given and
    :func:`runner_up_consistent` passes. The matched reads vote, each with
    weight one, or with ``min(1, quality) + weight_floor`` when
    ``quality_weighted``. An object takes the top guide when it holds at
    least ``min_fraction`` of the votes with no tie, and, when one read is
    all that supports it, that read's quality reaches
    ``single_read_quality``.

    :param objects: one object id per read.
    :param barcodes: one called barcode per read.
    :param quality: one quality per read, the worst cycle's margin.
    :param data: ``(N, cycles, channels)``, the intensities called from.
    :param margin: ``(N, cycles)``, the per-cycle margins.
    :param matcher: the guides, and any decoys, to match against.
    :param max_distance: the most mismatches a read may carry.
    :param runner_up_margin: the runner-up rule's margin, or None to count
        every match within ``max_distance``.
    :param quality_weighted: weight votes by read quality.
    :param weight_floor: added to every quality weight.
    :param min_fraction: the share of the votes the guide must hold.
    :param single_read_quality: the quality a one-read guide needs.
    :param impute_missing: let an ``N`` -- a cycle that was not measured --
        match any base; False leaves such reads unmatched.
    :param strength: one spot strength per read, for the evidence; None
        records none.
    :param evidence: a dict filled with the per-object, per-guide tallies
        behind every vote -- ``votes``, ``exact``, ``corrected``, ``best``,
        ``qualities``, ``strength`` and ``matched`` -- for objects assigned
        or not; None keeps none.
    :param bases: the letter for each channel, in channel order.
    :param gaps: one distance per read, in pixels, from the read to its
        object's boundary, 0 inside (item 988). Only read when
        ``distance_weight`` is on.
    :param distance_weight: ``ops_read_distance_weight`` (item 988, alpha).
        ``'off'`` keeps the weights above. ``'decay'`` multiplies each
        read's weight by its distance term, and ``'distance_only'`` uses
        the distance term alone. The distance term is 1 up to
        ``interior_px`` and ``exp(-(g - interior_px) / decay_px)`` beyond
        it, at least ``min_weight``. A one-read guide then needs its
        quality times its distance term to reach ``single_read_quality``.
    :param decay_px: the decay length in pixels
        (``ops_read_distance_decay_px``).
    :param interior_px: the distance with full weight
        (``ops_read_distance_interior_px``).
    :param min_weight: the smallest distance term
        (``ops_read_distance_min_weight``).
    :param neighbours: object -> the objects whose boundaries come within
        the footprint of it, for the neighbour discount; None for none.
    :param neighbour_discount: ``ops_read_neighbour_discount`` (item 988). A guide with strictly fewer reads in the object than its
        top guide has its vote multiplied by this when it is a top guide
        of a neighbour, by reads with ties kept. 1 is off.
    :returns: ``{object: {"guide", "fraction", "n_support", "n_exact",
        "n_corrected", "n_matched", "n_guides", "vote_top", "vote_total",
        "runner_margin", "quality", "barcode"}}``; ``barcode`` is the
        commonest raw read behind the guide, ``runner_margin`` the top vote
        minus the second over the total.
    """
    if distance_weight not in ("off", "decay", "distance_only"):
        raise ValueError("ops_read_distance_weight must be 'off', 'decay' or "
                         f"'distance_only'; got {distance_weight!r}")
    if distance_weight != "off" and gaps is None:
        raise ValueError("ops_read_distance_weight needs each read's distance")
    kept: List[int] = []
    targets: List[str] = []
    distances: List[int] = []
    for i, (owner, read) in enumerate(zip(objects, barcodes)):
        if not impute_missing and "N" in read:
            continue
        guide, distance = matcher.match(read, max_distance if max_distance else 0)
        if guide is None:
            continue
        if distance > 0 and runner_up_margin is not None and not runner_up_consistent(
                data[i], margin[i], read, guide, runner_up_margin, bases=bases):
            continue
        kept.append(i)
        targets.append(guide)
        distances.append(distance)
    return vote_matched_reads(
        [int(objects[i]) for i in kept], targets, distances,
        [quality[i] for i in kept], min_fraction=min_fraction,
        single_read_quality=single_read_quality, quality_weighted=quality_weighted,
        weight_floor=weight_floor,
        gaps=None if gaps is None else [gaps[i] for i in kept],
        distance_weight=distance_weight, decay_px=decay_px, interior_px=interior_px,
        min_weight=min_weight, neighbours=neighbours, neighbour_discount=neighbour_discount,
        strength=None if strength is None else [strength[i] for i in kept],
        raw=[barcodes[i] for i in kept], evidence=evidence)


#: The rankings :func:`vote_matched_reads` takes a guide's place from
#: (``ops_call_sort``, item 961): the summed vote, the mean read quality, or
#: the brightest read's spot strength.
RANK_BY = ("votes", "quality", "strength")


def vote_matched_reads(objects: Sequence[int], targets: Sequence[str],
                       distances: Sequence[int], quality: Sequence[float], *,
                       min_fraction: float = 0.6, single_read_quality: float = 0.03,
                       minority_min_reads: int = 0, rank_by: str = "votes",
                       quality_weighted: bool = False, weight_floor: float = 0.05,
                       gaps: Optional[Sequence[float]] = None,
                       distance_weight: str = "off", decay_px: float = 4.0,
                       interior_px: float = 0.0, min_weight: float = 0.05,
                       neighbours: Optional[Mapping[int, Any]] = None,
                       neighbour_discount: float = 1.0, drop_neighbour_bleed: bool = False,
                       strength: Optional[Sequence[float]] = None,
                       raw: Optional[Sequence[str]] = None,
                       evidence: Optional[dict] = None, extras: bool = False,
                       min_support: int = 0, array: Optional[bool] = None
                       ) -> Dict[int, dict]:
    """The one vote: each object's guide from its matched reads (item 1108).

    The reads are already matched, one per entry of ``objects``, ``targets``
    and ``distances`` (a read that matched nothing is not passed). Both
    decodes vote here: the barcode decode through :func:`vote_mapped_reads`,
    which matches first, and the spacer-prefix decode through its cell
    table. Each read votes with weight one, or ``min(1, quality) +
    weight_floor`` when ``quality_weighted``, times the distance term when
    ``distance_weight`` is on. An object takes the top target when it holds
    at least ``min_fraction`` of the votes with no tie, and, when one read is
    all that supports it, that read's quality (times its distance term)
    reaches ``single_read_quality``.

    :param objects: one object id per read.
    :param targets: the matched barcode of each read.
    :param distances: the read's distance from its target; 0 is exact.
    :param quality: one quality per read.
    :param min_fraction: the share of the votes the target must hold.
    :param single_read_quality: the quality a one-read target needs.
    :param minority_min_reads: from 2 up, a target with fewer reads than this
        leaves the vote when another target of the object has strictly more
        reads; tied targets stay (item 967). 0 and 1 change nothing.
    :param rank_by: ``'votes'`` ranks targets by their summed vote and a tie
        for the top refuses the call; ``'quality'`` and ``'strength'`` rank
        them by the mean read quality or the brightest spot strength
        (``strength`` needed), a tie of scores refusing the call (item 961).
    :param quality_weighted: weight votes by read quality.
    :param weight_floor: added to every quality weight.
    :param gaps: one distance per read for the distance term: the distance
        to the object's boundary on the barcode path, the nucleus distance
        on the prefix path. Read only with ``distance_weight`` on.
    :param distance_weight: ``'off'``, ``'decay'`` or ``'distance_only'``
        (see :func:`vote_mapped_reads`).
    :param decay_px: the decay length in pixels.
    :param interior_px: the distance with full weight.
    :param min_weight: the smallest distance term.
    :param neighbours: object -> the objects it touches, for the discount.
    :param neighbour_discount: a target with strictly fewer reads than its
        object's top, and a top of a neighbour, has its vote multiplied by
        this; 1 is off.
    :param drop_neighbour_bleed: leave such a target out of the vote instead
        of discounting it (the recipe's bleed filter, item 1013).
    :param strength: one spot strength per read.
    :param raw: one raw read per read, for the ``barcode`` of a call; the
        target when None.
    :param evidence: a dict filled with the tallies behind every vote:
        ``votes``, ``exact``, ``corrected``, ``best``, ``qualities``,
        ``strength`` and ``matched``.
    :param min_support: a call needs at least this many reads behind its target
        (0 and 1 change nothing); the fdr sweep's ``min_reads`` (item 1127).
    :param array: True votes through :func:`vote_matched_arrays`, False through
        the loop; None takes the array form from :data:`ARRAY_VOTE_MIN_READS`
        reads when no ``evidence`` is asked for. Calls and counts are the same.
    :param extras: with ``evidence``, also fill ``ranked`` (object -> targets,
        best first), ``dropped`` (object -> targets left out by the minority
        rule or the bleed filter), ``flagged`` (targets the neighbour
        discount weighed down), ``distance_votes`` (the summed distance
        terms) and ``gaps`` (the reads' gaps), which the spacer-prefix cell
        table reports.
    :returns: ``{object: {"guide", "fraction", "n_support", "n_exact",
        "n_corrected", "n_matched", "n_guides", "vote_top", "vote_total",
        "runner_margin", "quality", "barcode"}}`` for the called objects.
    :raises ValueError: for an unknown ranking or distance weight, a distance
        weight without ``gaps``, or ``rank_by`` ``'strength'`` without
        ``strength``.
    """
    from collections import Counter, defaultdict

    if distance_weight not in ("off", "decay", "distance_only"):
        raise ValueError("ops_read_distance_weight must be 'off', 'decay' or "
                         f"'distance_only'; got {distance_weight!r}")
    if rank_by not in RANK_BY:
        raise ValueError(f"rank_by must be one of {list(RANK_BY)}; got {rank_by!r}")
    decay = distance_weight != "off"
    if decay and gaps is None:
        raise ValueError("ops_read_distance_weight needs each read's distance")
    if rank_by == "strength" and strength is None:
        raise ValueError("rank_by 'strength' needs each read's spot strength")
    if array is None:
        array = evidence is None and len(objects) >= ARRAY_VOTE_MIN_READS
    if array:
        if evidence is not None:
            raise ValueError("the array vote keeps no evidence; pass array=False")
        return vote_matched_arrays(
            objects, targets, distances, quality, min_fraction=min_fraction,
            single_read_quality=single_read_quality, min_support=min_support,
            minority_min_reads=minority_min_reads, rank_by=rank_by,
            quality_weighted=quality_weighted, weight_floor=weight_floor, gaps=gaps,
            distance_weight=distance_weight, decay_px=decay_px, interior_px=interior_px,
            min_weight=min_weight, neighbours=neighbours, neighbour_discount=neighbour_discount,
            drop_neighbour_bleed=drop_neighbour_bleed, strength=strength, raw=raw).calls()
    votes: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    exact: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    corrected: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    best: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    raw_reads: Dict[int, Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    qualities: Dict[int, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    brightest: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    terms: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    read_gaps: Dict[int, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    matched: Counter = Counter()
    full = evidence is not None
    extra = bool(full and extras)
    keep_quality = (full and not extras) or rank_by == "quality"
    for i, (owner, guide, distance) in enumerate(zip(objects, targets, distances)):
        owner = int(owner)
        if distance > 0:
            corrected[owner][guide] += 1
        else:
            exact[owner][guide] += 1
        weight = (float(min(1.0, max(quality[i], 0.0)) + weight_floor)
                  if quality_weighted and distance_weight != "distance_only" else 1.0)
        floor_quality = quality[i]
        if decay:
            term = _distance_term(float(gaps[i]), decay_px, interior_px, min_weight)
            weight *= term
            floor_quality = quality[i] * term
            if extra:
                terms[owner][guide] += term
        votes[owner][guide] += weight
        best[owner][guide] = max(best[owner][guide], floor_quality)
        raw_reads[owner][guide][raw[i] if raw is not None else guide] += 1
        matched[owner] += 1
        if keep_quality:
            qualities[owner][guide].append(float(quality[i]))
        if extra and gaps is not None:
            read_gaps[owner][guide].append(float(gaps[i]))
        if ((full and not extras) or rank_by == "strength") and strength is not None:
            brightest[owner][guide] = max(brightest[owner][guide], float(strength[i]))
    dropped: Dict[int, set] = defaultdict(set)
    if int(minority_min_reads or 0) > 1 or (drop_neighbour_bleed
                                            and float(neighbour_discount) != 1.0):
        leave = {}
        if int(minority_min_reads or 0) > 1:
            for owner, tally in votes.items():
                reads = {g: exact[owner].get(g, 0) + corrected[owner].get(g, 0) for g in tally}
                most = max(reads.values())
                for g, n in reads.items():
                    if n < int(minority_min_reads) and n < most:
                        leave.setdefault(owner, set()).add(g)
        if drop_neighbour_bleed and float(neighbour_discount) != 1.0:
            for owner, g in _bleed_flagged(votes, exact, corrected, neighbours or {}):
                leave.setdefault(owner, set()).add(g)
        for owner, names in leave.items():
            dropped[owner] |= names
    flagged: Dict[int, set] = defaultdict(set)
    if float(neighbour_discount) != 1.0 and not drop_neighbour_bleed:
        if extra:
            for owner, g in _bleed_flagged(votes, exact, corrected, neighbours or {}):
                flagged[owner].add(g)
        _discount_neighbour_bleed(votes, exact, corrected, neighbours or {},
                                  float(neighbour_discount))
    for owner, names in dropped.items():
        for g in names:
            votes[owner].pop(g, None)
    for owner in [o for o, tally in votes.items() if not tally]:
        del votes[owner]
    if evidence is not None:
        evidence.update({"votes": votes, "exact": exact, "corrected": corrected,
                         "best": best, "qualities": qualities,
                         "strength": brightest, "matched": matched})
        if extra:
            evidence.update({"dropped": dropped, "flagged": flagged,
                             "distance_votes": terms, "gaps": read_gaps, "ranked": {}})
    out: Dict[int, dict] = {}
    for owner, tally in votes.items():
        if rank_by == "votes":
            ranked = sorted(tally.items(), key=lambda kv: -kv[1])
            scores = [v for _, v in ranked]
        else:
            if rank_by == "quality":
                score = {g: float(np.mean(qualities[owner][g])) for g in tally}
            else:
                score = {g: float(brightest[owner][g]) for g in tally}
            ranked = sorted(tally.items(), key=lambda kv: (-score[kv[0]],
                            -(exact[owner].get(kv[0], 0) + corrected[owner].get(kv[0], 0)),
                            kv[0]))
            scores = [score[g] for g, _ in ranked]
        if extra:
            evidence["ranked"][owner] = [g for g, _ in ranked]
        guide, top = ranked[0]
        total = sum(tally.values())
        if len(ranked) > 1 and scores[1] == scores[0]:
            continue
        if not total > 0 or top / total < min_fraction:
            continue
        support = exact[owner].get(guide, 0) + corrected[owner].get(guide, 0)
        if support == 1 and best[owner][guide] < single_read_quality:
            continue
        if support < int(min_support or 0):
            continue
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        out[owner] = {"guide": guide, "fraction": float(top / total),
                      "n_support": int(support),
                      "n_exact": int(exact[owner].get(guide, 0)),
                      "n_corrected": int(corrected[owner].get(guide, 0)),
                      "n_matched": int(matched[owner]),
                      "n_guides": len(ranked), "vote_top": float(top),
                      "vote_total": float(total),
                      "runner_margin": float((top - second) / total),
                      "quality": float(best[owner][guide]),
                      "barcode": raw_reads[owner][guide].most_common(1)[0][0]}
    return out


#: From this many matched reads :func:`vote_matched_reads` (without evidence)
#: votes through :func:`vote_matched_arrays`; below it the loop is as quick and
#: the two give the same calls (item 1127).
ARRAY_VOTE_MIN_READS = 256


def group_matched_reads(objects: Sequence[int], targets: Sequence[str],
                        distances: Sequence[int], raw: Optional[Sequence[str]] = None
                        ) -> Dict[str, Any]:
    """Group matched reads by (object, target) once, for many votes of the same reads (item 1127).

    :param objects: one object id per read.
    :param targets: the matched barcode of each read.
    :param distances: each read's distance from its target; 0 is exact.
    :param raw: each read's raw barcode, for the ``barcode`` of a call.
    :returns: the grouping :func:`vote_matched_arrays` takes as ``groups``.
    """
    obj = np.asarray(objects, np.int64).reshape(-1)
    names, t_code = np.unique(np.asarray(targets, dtype=object).astype(str), return_inverse=True)
    owners, o_code = np.unique(obj, return_inverse=True)
    width = max(len(names), 1)
    key, first, group = np.unique(o_code.astype(np.int64) * width + t_code,
                                  return_index=True, return_inverse=True)
    group = group.reshape(-1)
    corrected = np.asarray(distances).reshape(-1) > 0
    size = len(key)
    return {"n": len(obj), "owners": owners, "names": names, "group": group,
            "size": size, "g_owner": key // width, "g_target": key % width,
            "first": first, "appearance": np.argsort(first, kind="stable"),
            "n_exact": np.bincount(group[~corrected], minlength=size),
            "n_corrected": np.bincount(group[corrected], minlength=size),
            "n_matched": np.bincount(o_code, minlength=len(owners)),
            "raw": None if raw is None else np.asarray(raw, dtype=object).astype(str)}


def _python_sum(owner: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    """``sum(values)`` of each owner, in the order given, as Python's ``sum`` adds floats.

    From Python 3.12 ``sum`` of floats is compensated (Neumaier), so the total
    of a loop vote differs in the last digit from a plain running sum; this
    takes the same steps for every owner at once.

    :param owner: the owner index (below ``n``) of each value.
    :param values: the float values.
    :param n: the number of owners.
    :returns: ``n`` totals.
    """
    import sys

    if sys.version_info < (3, 12) or not len(values):
        return np.bincount(owner, weights=values, minlength=n).astype(np.float64)
    by_owner = np.argsort(owner, kind="stable")
    sorted_owner = owner[by_owner]
    first = np.searchsorted(sorted_owner, np.arange(n), side="left")
    rank = np.empty(len(owner), np.int64)
    rank[by_owner] = np.arange(len(owner)) - first[sorted_owner]
    total, comp = np.zeros(n), np.zeros(n)
    for r in range(int(rank.max()) + 1):
        at = np.flatnonzero(rank == r)
        o, x = owner[at], values[at]
        f = total[o]
        t = f + x
        comp[o] += np.where(np.abs(f) >= np.abs(x), (f - t) + x, (x - t) + f)
        total[o] = t
    return np.where((comp != 0) & np.isfinite(comp), total + comp, total)


#: Whether a float32 scalar plus a Python float stays float32, as the loop
#: vote's scalar arithmetic does under NumPy 2 (NEP 50). NumPy 1.x promotes
#: it to float64, so there :func:`vote_matched_arrays` widens float32
#: qualities first and adds up the same floats as the loop (item 1127).
_SCALARS_STAY_FLOAT32 = (np.float32(1) + 1.0).dtype == np.float32


def _quality_weights(q: np.ndarray, floor: float) -> np.ndarray:
    """``float(min(1.0, max(q, 0.0)) + floor)`` of the loop vote, for an array.

    :param q: the qualities; a float32 array keeps float32 arithmetic where the
        loop's scalars do.
    :param floor: ``weight_floor``.
    :returns: float64 weights.
    """
    wide = q.astype(np.float64)
    x = np.where(0.0 > wide, 0.0, wide)
    y = np.where(x < 1.0, x, 1.0)
    out = y + floor
    if q.dtype != np.float64:
        small = (wide >= 0.0) & (wide < 1.0)
        out = np.where(small, (q + floor).astype(np.float64), out)
    return out


class ArrayVote:
    """The outcome of :func:`vote_matched_arrays`: every voting object, its call or none (item 1127).

    :ivar owners: the objects with a vote left, ascending.
    :ivar called: True where the object has a call.
    :ivar guide: the target of each object's top group, as an index into ``names``.
    :ivar top: the top vote; ``total`` the vote total; ``second`` the runner-up vote.
    :ivar share: the largest vote over the total, for the top-share refusal.
    """

    def __init__(self, **fields: Any) -> None:
        """Keep the arrays.

        :param fields: the arrays and the grouping.
        """
        self.__dict__.update(fields)

    def short_share(self, floor: float) -> frozenset:
        """The objects whose largest vote is below ``floor`` of their total.

        :param floor: the share, already lowered by the tolerance.
        :returns: the object ids.
        """
        return frozenset(self.owners[self.share < floor].tolist())

    def calls(self, keep: Optional[np.ndarray] = None) -> Dict[int, dict]:
        """The calls as :func:`vote_matched_reads` returns them.

        :param keep: a boolean per object that further restricts the calls; None keeps all.
        :returns: object -> call dict, in ascending object order.
        """
        take = self.called if keep is None else self.called & keep
        at = np.flatnonzero(take)
        out: Dict[int, dict] = {}
        barcode = self.barcode(at)
        for k, i in enumerate(at.tolist()):
            out[int(self.owners[i])] = {
                "guide": str(self.names[self.guide[i]]), "fraction": float(self.top[i] / self.total[i]),
                "n_support": int(self.support[i]), "n_exact": int(self.n_exact[i]),
                "n_corrected": int(self.n_corrected[i]), "n_matched": int(self.n_matched[i]),
                "n_guides": int(self.n_guides[i]), "vote_top": float(self.top[i]),
                "vote_total": float(self.total[i]),
                "runner_margin": float((self.top[i] - self.second[i]) / self.total[i]),
                "quality": float(self.best[i]), "barcode": barcode[k]}
        return out

    def barcode(self, at: np.ndarray) -> List[str]:
        """The commonest raw read behind each chosen call (first seen wins a tie).

        :param at: indices into ``owners``.
        :returns: one barcode per index.
        """
        g = self.grouping
        if g["raw"] is None or not len(at):
            return [str(self.names[self.guide[i]]) for i in at]
        picked = np.full(g["size"], -1, np.int64)
        picked[self.group_of[at]] = np.arange(len(at))
        reads = np.flatnonzero(picked[g["group"]] >= 0)
        raw_names, raw_code = np.unique(g["raw"][reads], return_inverse=True)
        key = g["group"][reads].astype(np.int64) * len(raw_names) + raw_code
        pair, first, count = np.unique(key, return_index=True, return_counts=True)
        order = np.lexsort((first, -count, pair // len(raw_names)))
        head = order[np.r_[True, (pair[order] // len(raw_names))[1:]
                           != (pair[order] // len(raw_names))[:-1]]]
        by_group = {int(p // len(raw_names)): str(raw_names[p % len(raw_names)])
                    for p in pair[head]}
        return [by_group[int(self.group_of[i])] for i in at]


def vote_matched_arrays(objects: Sequence[int], targets: Sequence[str],
                        distances: Sequence[int], quality: Sequence[float], *,
                        min_fraction: float = 0.6, single_read_quality: float = 0.03,
                        min_support: int = 0, minority_min_reads: int = 0,
                        rank_by: str = "votes", quality_weighted: bool = False,
                        weight_floor: float = 0.05, gaps: Optional[Sequence[float]] = None,
                        distance_weight: str = "off", decay_px: float = 4.0,
                        interior_px: float = 0.0, min_weight: float = 0.05,
                        neighbours: Optional[Mapping[int, Any]] = None,
                        neighbour_discount: float = 1.0, drop_neighbour_bleed: bool = False,
                        strength: Optional[Sequence[float]] = None,
                        raw: Optional[Sequence[str]] = None,
                        groups: Optional[Dict[str, Any]] = None) -> ArrayVote:
    """The vote of :func:`vote_matched_reads` in array form, with the same calls and counts (item 1127).

    Reads are grouped by (object, target) once and everything after is
    vectorised; sums are taken in read order (``numpy.bincount``) so every vote
    is the float the loop adds up, and the distance term uses ``math.exp``.
    No evidence tallies are kept: use :func:`vote_matched_reads` with
    ``evidence`` for those. The parameters are those of
    :func:`vote_matched_reads` plus:

    :param min_support: a call needs at least this many reads behind its target
        (0 and 1 change nothing); the fdr sweep's ``min_reads``.
    :param groups: from :func:`group_matched_reads` of the same reads, to vote
        many times (weights, discounts) without grouping again; ``objects``,
        ``targets``, ``distances`` and ``raw`` are then only read for length.
    :param objects: one object id per read.
    :param targets: the matched barcode of each read.
    :param distances: the read's distance from its target; 0 is exact.
    :param quality: one quality per read.
    :returns: an :class:`ArrayVote`.
    :raises ValueError: as :func:`vote_matched_reads`.
    """
    if distance_weight not in ("off", "decay", "distance_only"):
        raise ValueError("ops_read_distance_weight must be 'off', 'decay' or "
                         f"'distance_only'; got {distance_weight!r}")
    if rank_by not in RANK_BY:
        raise ValueError(f"rank_by must be one of {list(RANK_BY)}; got {rank_by!r}")
    decay = distance_weight != "off"
    if decay and gaps is None:
        raise ValueError("ops_read_distance_weight needs each read's distance")
    if rank_by == "strength" and strength is None:
        raise ValueError("rank_by 'strength' needs each read's spot strength")
    g = groups if groups is not None else group_matched_reads(objects, targets, distances, raw)
    size, n_owner = g["size"], len(g["owners"])
    if not g["n"]:
        none = np.zeros(0)
        return ArrayVote(owners=np.zeros(0, np.int64), called=np.zeros(0, bool),
                         guide=np.zeros(0, np.int64), top=none, total=none, second=none,
                         share=none, support=np.zeros(0, np.int64), n_exact=np.zeros(0, np.int64),
                         n_corrected=np.zeros(0, np.int64), n_matched=np.zeros(0, np.int64),
                         n_guides=np.zeros(0, np.int64), best=none, names=g["names"],
                         grouping=g, group_of=np.zeros(0, np.int64))
    group = g["group"]
    q = np.asarray(quality)
    if q.dtype.kind != "f" or q.dtype == np.float16 or not _SCALARS_STAY_FLOAT32:
        q = q.astype(np.float64)
    q = q.reshape(-1)
    weight = (_quality_weights(q, float(weight_floor))
              if quality_weighted and distance_weight != "distance_only"
              else np.ones(len(q)))
    floor_quality = q
    if decay:
        gap = np.asarray(gaps, np.float64).reshape(-1)
        excess = np.maximum(np.maximum(gap, 0.0) - float(interior_px), 0.0)
        unique, back = np.unique(excess, return_inverse=True)
        term = np.maximum(np.array([math.exp(-float(x) / float(decay_px)) for x in unique],
                                   np.float64), float(min_weight))[back.reshape(-1)]
        weight = weight * term
        floor_quality = q * term.astype(q.dtype)
    votes = np.bincount(group, weights=weight, minlength=size).astype(np.float64)
    fq = np.where(np.isnan(floor_quality), 0.0, floor_quality)
    best = np.zeros(size, q.dtype)
    np.maximum.at(best, group, fq)
    n_reads = g["n_exact"] + g["n_corrected"]
    g_owner = g["g_owner"]
    alive = np.ones(size, bool)
    use_minority = int(minority_min_reads or 0) > 1
    use_bleed = float(neighbour_discount) != 1.0
    if use_minority or (drop_neighbour_bleed and use_bleed) or use_bleed:
        flags = None
        if use_bleed:
            pairs = np.array([(int(owner), int(other)) for owner in g["owners"].tolist()
                              for other in (neighbours or {}).get(int(owner), ())],
                             np.int64).reshape(-1, 2)
            flags = neighbour_bleed_flags(g["owners"][g_owner], g["g_target"], n_reads, pairs)
        if use_minority:
            most = np.zeros(n_owner, n_reads.dtype)
            np.maximum.at(most, g_owner, n_reads)
            alive &= ~((n_reads < int(minority_min_reads)) & (n_reads < most[g_owner]))
        if use_bleed and drop_neighbour_bleed:
            alive &= ~flags
        elif use_bleed:
            votes = np.where(flags, votes * float(neighbour_discount), votes)
    kept = np.flatnonzero(alive)
    ow = g_owner[kept]
    starts = np.flatnonzero(np.r_[True, ow[1:] != ow[:-1]]) if len(kept) else np.zeros(0, np.int64)
    sizes = np.diff(np.r_[starts, len(kept)])
    v = votes[kept]
    order = g["appearance"]
    in_order = order[alive[order]]
    total_all = _python_sum(g_owner[in_order], votes[in_order], n_owner)
    total = total_all[ow[starts]]
    vmax = np.maximum.reduceat(v, starts) if len(v) else np.zeros(0)
    n_k, best_k = n_reads[kept], best[kept]
    if rank_by == "votes":
        score = v
    elif rank_by == "quality":
        by_read = np.argsort(group, kind="stable")
        counts = np.bincount(group, minlength=size)
        edges = np.r_[0, np.cumsum(counts)[:-1]]
        sums = np.add.reduceat(q.astype(np.float64)[by_read], edges)
        score = (sums / counts)[kept]
    else:
        peak = np.zeros(size, np.float64)
        s = np.asarray(strength, np.float64).reshape(-1)
        np.maximum.at(peak, group, np.where(np.isnan(s), 0.0, s))
        score = peak[kept]
    if rank_by == "votes":
        rank = np.lexsort((-v, ow))
    else:
        rank = np.lexsort((g["g_target"][kept], -n_k, -score, ow))
    head = rank[starts]
    second_at = np.minimum(starts + 1, max(len(kept) - 1, 0))
    has_second = sizes > 1
    second_row = rank[second_at] if len(kept) else second_at
    tie = has_second & (score[second_row] == score[head])
    top = v[head]
    second = np.where(has_second, v[second_row], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = top / total
        share = vmax / total
    support = n_k[head]
    srq = np.asarray(single_read_quality, dtype=np.float64).astype(q.dtype)
    called = (~tie) & (total > 0) & ~(fraction < float(min_fraction))
    called &= ~((support == 1) & (best_k[head] < srq))
    if int(min_support or 0) > 1:
        called &= support >= int(min_support)
    guide_row = kept[head]
    return ArrayVote(owners=g["owners"][ow[starts]], called=called, guide=g["g_target"][guide_row],
                     top=top, total=total, second=second, share=share, support=support,
                     n_exact=g["n_exact"][guide_row], n_corrected=g["n_corrected"][guide_row],
                     n_matched=g["n_matched"][ow[starts]], n_guides=sizes,
                     best=best_k[head].astype(np.float64), names=g["names"], grouping=g,
                     group_of=guide_row)


def vote_pixels(objects: np.ndarray, barcodes: Sequence[str],
                quality: np.ndarray, matcher: LibraryMatcher, *,
                min_quality: float = 0.1, min_pixels: int = 2,
                min_fraction: float = 0.6,
                neighbours: Optional[Mapping[int, Any]] = None,
                neighbour_discount: float = 1.0) -> Dict[int, dict]:
    """Each object's guide from its bright pixels, for objects no read named.

    Pixels are called like reads but are not independent -- the pixels of one
    spot repeat its call -- so the rule counts pixels, not reads: an object
    takes the top exact guide when at least ``min_pixels`` pixels of quality
    ``min_quality`` or better name it, it holds ``min_fraction`` of them, and
    no other guide ties it. This is the "N3" pixel fallback of the
    decode-yield study (item 873).

    :param objects: one object id per pixel.
    :param barcodes: one called barcode per pixel.
    :param quality: one quality per pixel.
    :param matcher: the guides, and any decoys, to match against exactly.
    :param min_quality: the weakest pixel that votes.
    :param min_pixels: the fewest agreeing pixels.
    :param min_fraction: the share of the matched pixels the guide must hold.
    :param neighbours: object -> the objects whose discs come within the
        neighbour reach of it, for the neighbour discount (item 1044).
    :param neighbour_discount: ``ops_read_neighbour_discount`` applied to
        the pixel tallies as :func:`vote_mapped_reads` applies it to the
        read tallies (:func:`_discount_neighbour_bleed`, pixels counted in
        place of reads): a guide with strictly fewer pixels in the object
        than its top guide, which is a top guide of a neighbour, has its
        vote multiplied by this. The share and the tie are then read off
        the discounted votes; ``n_pixels`` stays the count. 1 is off, the
        rule before item 1044.
    :returns: ``{object: {"guide", "n_pixels", "n_matched", "fraction",
        "runner_margin", "barcode"}}``.
    """
    from collections import Counter, defaultdict

    votes: Dict[int, Counter] = defaultdict(Counter)
    raw: Dict[int, Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for owner, read, q in zip(objects, barcodes, quality):
        if q < min_quality:
            continue
        guide, _ = matcher.match(read, 0)
        if guide is not None:
            votes[int(owner)][guide] += 1
            raw[int(owner)][guide][read] += 1
    if float(neighbour_discount) != 1.0:
        return _discounted_pixel_calls(votes, raw, neighbours or {},
                                       float(neighbour_discount),
                                       min_pixels=min_pixels, min_fraction=min_fraction)
    out: Dict[int, dict] = {}
    for owner, tally in votes.items():
        (guide, n), *rest = tally.most_common()
        total = sum(tally.values())
        if n >= min_pixels and not (rest and rest[0][1] == n) \
                and n / total >= min_fraction:
            out[owner] = {"guide": guide, "n_pixels": int(n),
                          "n_matched": int(total), "fraction": float(n / total),
                          "runner_margin": float(
                              (n - (rest[0][1] if rest else 0)) / total),
                          "barcode": raw[owner][guide].most_common(1)[0][0]}
    return out


def _discounted_pixel_calls(votes, raw, neighbours: Mapping[int, Any], discount: float,
                            *, min_pixels: int, min_fraction: float) -> Dict[int, dict]:
    """The pixel calls of :func:`vote_pixels` under the neighbour discount (item 1044).

    :param votes: object -> guide -> matched pixel count.
    :param raw: object -> guide -> raw barcode counts.
    :param neighbours: object -> its neighbours.
    :param discount: the factor a neighbour's top guide takes where it is a
        minority guide (:func:`_discount_neighbour_bleed`).
    :param min_pixels: the fewest agreeing pixels.
    :param min_fraction: the share of the discounted vote the guide must hold.
    :returns: as :func:`vote_pixels`.
    """
    from collections import defaultdict

    weighted = {owner: defaultdict(float, {g: float(n) for g, n in tally.items()})
                for owner, tally in votes.items()}
    counts = {owner: dict(tally) for owner, tally in votes.items()}
    _discount_neighbour_bleed(weighted, counts, defaultdict(dict), neighbours, discount)
    out: Dict[int, dict] = {}
    for owner, tally in weighted.items():
        ranked = sorted(tally.items(), key=lambda kv: -kv[1])
        guide, top = ranked[0]
        total = sum(tally.values())
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        n = int(votes[owner][guide])
        if n >= min_pixels and not (len(ranked) > 1 and second == top) \
                and top / total >= min_fraction:
            out[owner] = {"guide": guide, "n_pixels": n,
                          "n_matched": int(sum(votes[owner].values())),
                          "fraction": float(top / total),
                          "runner_margin": float((top - second) / total),
                          "barcode": raw[owner][guide].most_common(1)[0][0]}
    return out
