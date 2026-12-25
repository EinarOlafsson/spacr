"""One well, one cycle, from a folder of tiles to a table of positions.

:mod:`spacr.ops_layout` says which tiles touch, :mod:`spacr.ops_register` says
how far apart a touching pair is, :mod:`spacr.ops_solve` says where each tile
ends up, and this runs the three of them over a well and reports what happened.

The output is coordinates, not pixels. A well of this acquisition is 26,855 x
26,865 px, enough to exhaust a machine's memory; the transform table is a few
kilobytes and every later phase reads through it. A canvas, if anybody wants
one, is rendered from this at whatever downsample suits the screen.

It reports three numbers, not two. An early end-to-end run of this pipeline
reported

    333 of 333 placed    residual median 0.2 px    canvas 35,374 x 35,367

and was wrong: the driver negated the correlation's shift, the unwrap then
chose the representative one period out, identically in every edge of a
direction, and the well came out one pitch per column too large in both axes.
Every edge still agreed with every other edge, so the residual was perfect and
the count was perfect. A uniform error is invisible to a residual. Only the
canvas said otherwise, and only because 21 columns of a known pitch has an
arithmetic answer -- 20 x 1267 + 1480 = 26,820 -- to check it against.

So :meth:`StitchedWell.summary` gives the count, the residual and the canvas in
one line, and :attr:`StitchedWell.expected_canvas` carries what the layout says
the canvas should be, because a number with nothing to compare it to is not a
check.

Typical use::

    from spacr.ops_stitch import stitch_well

    well = stitch_well(read_tile, overlap=213, tolerance=4)
    print(well.summary())
    positions = well.placements          # site -> (y, x), in well pixels
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from .ops_layout import WellLayout, round_well_layout

LOG = logging.getLogger(__name__)

__all__ = ["StitchedWell", "stitch_well"]


@dataclass
class StitchedWell:
    """Result of one well's stitch: positions, registrations and geometry.

    :ivar placements: ``site -> (y, x)`` in well pixels, from the solve.
    :ivar edges: ``(a, b) -> Registration`` for every pair the layout proposed,
        accepted or not. A refused pair is a fact about the acquisition and
        belongs in `ops_geometry`, not in a debug log.
    :ivar tile_shape: ``(height, width)`` of one tile.
    :ivar layout: the well model the pairs came from.
    :ivar overlap: the overlap in pixels the run was told to expect, or
        None when it was not told.
    :ivar edge_axes: ``(a, b) -> 'vertical' | 'horizontal'``, the tile axis
        each pair is separated along (item 1214).
    :ivar rejected_edges: the accepted pairs the robust solve left without
        influence (item 1249); empty under the plain solve.
    """

    placements: Dict[int, Tuple[float, float]]
    edges: Dict[Tuple[int, int], object]
    tile_shape: Tuple[int, int]
    layout: WellLayout
    overlap: Optional[int] = None
    edge_axes: Dict[Tuple[int, int], str] = field(default_factory=dict)
    _residuals: Optional[np.ndarray] = field(default=None, repr=False)
    rejected_edges: Tuple[Tuple[int, int], ...] = ()

    @property
    def placed(self) -> int:
        """How many tiles got a position."""
        return len(self.placements)

    @property
    def accepted(self) -> int:
        """How many proposed pairs registered."""
        return sum(1 for one in self.edges.values()
                   if getattr(one, "accepted", True))

    @property
    def proposed(self) -> int:
        """How many pairs the layout offered."""
        return len(self.edges)

    @property
    def residuals(self) -> np.ndarray:
        """Per-edge disagreement between the solve and the measurement.

        The distance, in pixels, between where an accepted edge said its two
        tiles sit relative to each other and where the solve put them.
        Sub-pixel across a well is what says the geometry closed.
        """
        if self._residuals is None:
            self._residuals = self._measure_residuals()
        return self._residuals

    def _measure_residuals(self) -> np.ndarray:
        """How far each accepted edge's measurement is from the solve.

        Only an edge that registered and whose two tiles both got a
        position can contribute, so this is shorter than the edge list
        whenever a pair was rejected or a tile went unplaced, and empty
        when none of them survived -- which is not the same answer as a
        disagreement of zero, and is left as an empty array so it cannot
        be read as one.

        :returns: one distance in pixels per contributing edge, between
            the shift that edge measured and the shift the placements
            imply.
        """
        found = []
        for (a, b), one in self.edges.items():
            if not getattr(one, "accepted", True):
                continue
            if a not in self.placements or b not in self.placements:
                continue
            dy, dx = getattr(one, "shift", one)
            ay, ax = self.placements[a]
            by, bx = self.placements[b]
            found.append(float(np.hypot((by - ay) - dy, (bx - ax) - dx)))
        return np.asarray(found, dtype=float)

    @property
    def seam_residuals(self) -> np.ndarray:
        """Each seam's measured offset from the placement, along and across.

        Item 1214. :attr:`residuals` compares each edge's shift with the
        solve that was fitted to those shifts, so a bias shared by every
        edge of an axis is invisible to it. This compares the placement with
        the shift at which the two tiles' overlapping pixels agree
        (``overlap_dy`` and ``overlap_dx`` of the registration,
        :func:`spacr.ops_register.overlap_shift`), a measurement the strip
        phase correlation does not use. Only accepted pairs whose two tiles
        were placed and whose overlap was measured contribute.

        :returns: ``(n, 2)`` pixels, measured minus placed: column 0 along
            the pair's tile axis (rows for ``'vertical'``, columns for
            ``'horizontal'``), column 1 across it.
        """
        found = []
        for (a, b), one in self.edges.items():
            if not getattr(one, "accepted", True):
                continue
            if a not in self.placements or b not in self.placements:
                continue
            seen_y = getattr(one, "overlap_dy", None)
            seen_x = getattr(one, "overlap_dx", None)
            if seen_y is None or seen_x is None:
                continue
            ay, ax = self.placements[a]
            by, bx = self.placements[b]
            off_y = float(seen_y) - (by - ay)
            off_x = float(seen_x) - (bx - ax)
            if self.edge_axes.get((a, b)) == "vertical":
                found.append((off_y, off_x))
            else:
                found.append((off_x, off_y))
        return np.asarray(found, dtype=float).reshape(-1, 2)

    def seam_statistic(self) -> Dict[str, Optional[float]]:
        """The measured seam residual of the well, summarised (item 1214).

        :returns: ``seams`` (how many were measured), ``median_px`` and
            ``p95_px`` of the distance between measured and placed offset,
            and the signed ``along_mean_px``, ``along_sd_px``,
            ``across_mean_px`` and ``across_sd_px`` of
            :attr:`seam_residuals`. The values are None when no seam was
            measured.
        """
        seams = self.seam_residuals
        out: Dict[str, Optional[float]] = {"seams": int(seams.shape[0])}
        keys = ("median_px", "p95_px", "along_mean_px", "along_sd_px",
                "across_mean_px", "across_sd_px")
        if not seams.shape[0]:
            out.update({key: None for key in keys})
            return out
        distance = np.hypot(seams[:, 0], seams[:, 1])
        values = (np.median(distance), np.percentile(distance, 95),
                  seams[:, 0].mean(), seams[:, 0].std(),
                  seams[:, 1].mean(), seams[:, 1].std())
        out.update({key: round(float(value), 3)
                    for key, value in zip(keys, values)})
        return out

    @property
    def canvas(self) -> Tuple[int, int]:
        """``(height, width)`` the placed tiles span, in pixels."""
        if not self.placements:
            return (0, 0)
        ys = [y for y, _x in self.placements.values()]
        xs = [x for _y, x in self.placements.values()]
        height, width = self.tile_shape
        return (int(round(max(ys) - min(ys) + height)),
                int(round(max(xs) - min(xs) + width)))

    @property
    def expected_canvas(self) -> Tuple[int, int]:
        """What the layout says the canvas should be.

        This check catches a uniform placement error that residuals miss.
        Columns minus one pitches plus one tile, and the same down the tallest
        column. A measured canvas with nothing to compare it to is a number,
        not a check.
        """
        height, width = self.tile_shape
        pitch_y = height - (self.overlap or 0)
        pitch_x = width - (self.overlap or 0)
        columns = sum(1 for one in self.layout.heights if one)
        rows = max(self.layout.heights) if self.layout.heights else 0
        return (int(max(0, rows - 1) * pitch_y + height),
                int(max(0, columns - 1) * pitch_x + width))

    def summary(self) -> str:
        """Return the placed count, both residuals and canvas on one line.

        The fit residual is :attr:`residuals`; the measured seam residual is
        :meth:`seam_statistic` (item 1214).
        """
        residuals = self.residuals
        if residuals.size:
            middle = float(np.median(residuals))
            worst = float(residuals.max())
            residual = (f"fit residual median {middle:.2f} px  "
                        f"max {worst:.2f} px")
        else:
            residual = "fit residual n/a (no accepted edge placed both tiles)"
        seams = self.seam_statistic()
        if seams["seams"]:
            measured = (f"measured seam residual median {seams['median_px']:.2f} px  "
                        f"p95 {seams['p95_px']:.2f} px  along mean "
                        f"{seams['along_mean_px']:+.2f} px  across mean "
                        f"{seams['across_mean_px']:+.2f} px")
        else:
            measured = "measured seam residual n/a (no seam measured)"
        canvas = self.canvas
        expected = self.expected_canvas
        return (f"{self.placed} of {self.layout.site_count} placed  "
                f"{self.accepted}/{self.proposed} edges  {residual}  "
                f"{measured}  "
                f"canvas {canvas[0]:,} x {canvas[1]:,} "
                f"(layout says {expected[0]:,} x {expected[1]:,})")

    def canvas_agrees(self, tolerance: float = 0.01) -> bool:
        """Whether the measured canvas matches the layout's arithmetic.

        :param tolerance: allowed fractional difference on either axis.
            One per cent, because the layout's number is exact and the
            stitch's is not: it carries the real stage's skew.
        :returns: True when both axes agree within ``tolerance``.
        """
        measured, expected = self.canvas, self.expected_canvas
        for got, want in zip(measured, expected):
            if want <= 0:
                return False
            if abs(got - want) / want > tolerance:
                return False
        return True


def stitch_well(tiles, layout: Optional[WellLayout] = None, *,
                overlap: Optional[int] = None,
                tolerance: Optional[int] = None,
                skew: Optional[int] = None,
                gpu: bool = True,
                sites: Optional[Sequence[int]] = None,
                edge_workers: int = 1,
                subpixel: bool = False,
                measure_seams: bool = True,
                robust: bool = False,
                **kwargs) -> StitchedWell:
    """Register a well's tiles against each other and solve their positions.

    One well at a time, and one tile pair at a time within it. With a
    callable ``tiles``, this function need not hold the whole well in memory.
    The caller decides what to cache and what to re-read; its cache may still
    retain tile arrays.

    :param tiles: ``site -> 2-D array``, or a callable taking a site.
    :param layout: the well model. None fits the circle to ``sites`` or,
        failing that, to the measured 333-field well.
    :param overlap: the raster's overlap in pixels. Given, it sets the
        registration's expectation and the layout's canvas arithmetic;
        omitted, both fall back to weaker answers, so pass it.
    :param tolerance: how far along the raster an edge may land from the
        layout's prediction and still be accepted. This is the acceptance the
        real well used -- 624 of 624 -- and without it the peak ratio decides,
        which on a real plate it cannot.
    :param skew: how far across it may. The stage's skew is real and constant
        -- 9 px on the measured plate -- so it is a separate number from the
        tolerance. None takes `spacr.ops_register.SKEW_PX`.
    :param gpu: passed through to the registration.
    :param sites: which sites to place. None uses every site the layout
        holds.
    :param edge_workers: how many worker processes register the edges
        (item 936). 1, the default, registers them one after another in this
        process. More cuts each pair's two overlap strips here and registers
        them in that many processes, on the CPU, with the same edges,
        acceptances and placements; on well A1 of Funk et al. 2022 three
        workers cut the placement wall time about three-fold at the same
        CPU time. Workers start ten seconds apart, as every spaCR process
        pool does, so the gain shows only on wells that take longer than
        that.
    :param subpixel: solve on each accepted pair's overlap measurement
        (:func:`spacr.ops_register.overlap_shift`, a fraction of a pixel)
        instead of the strip phase correlation's whole-pixel shift (item
        1214, ``ops_stitch_subpixel``). False, the default, is the solve
        before item 1214.
    :param measure_seams: measure each accepted pair's overlap even when
        ``subpixel`` is False, so :meth:`StitchedWell.seam_statistic` can
        report the measured seam residual. It does not change a placement.
    :param robust: solve without the influence of an accepted edge that
        disagrees with the others (:func:`spacr.ops_solve.solve_placements`,
        item 1249, ``ops_stitch_robust_solve``). False, the default, is the
        plain least-squares solve.
    :param kwargs: passed to :func:`spacr.ops_register.register_edge`.
    :returns: the stitch, its edges and its residuals.
    :raises ValueError: when the well holds no tiles at all, which is a
        caller error rather than an empty result.
    """
    from .ops_register import Registration, register_edge
    from .ops_solve import solve_placements

    if layout is None:
        layout = (round_well_layout(len(sites)) if sites is not None
                  else round_well_layout())
    every_site = list(sites) if sites is not None else list(
        range(layout.site_count))
    if not every_site:
        raise ValueError("a well with no sites cannot be stitched")

    read: Callable = tiles if callable(tiles) else tiles.__getitem__
    first = np.asarray(read(every_site[0]))
    if first.ndim != 2:
        raise ValueError(
            f"a tile is a 2-D field; site {every_site[0]} is {first.shape}. "
            "Pick the DAPI plane before stitching -- the geometry is solved "
            "on one channel and PART 10 says which.")
    tile_shape = (int(first.shape[0]), int(first.shape[1]))

    known = set(every_site)
    edges: Dict[Tuple[int, int], object] = {}
    jobs = [(a, b, axis) for a, b, axis in layout.pairs()
            if a in known and b in known]
    kwargs = dict(kwargs, refine=bool(subpixel),
                  measure=bool(measure_seams or subpixel))
    if int(edge_workers or 1) > 1 and len(jobs) > 1:
        options = dict(kwargs, expected_overlap=overlap, tolerance=tolerance,
                       gpu=False, **({} if skew is None else {"skew": skew}))
        edges = _parallel_edges(read, jobs, int(edge_workers), options)
        jobs = []
    for a, b, axis in jobs:
        try:
            edges[(a, b)] = register_edge(
                read(a), read(b), axis, expected_overlap=overlap,
                tolerance=tolerance, gpu=gpu,
                **({} if skew is None else {"skew": skew}), **kwargs)
        except Exception:                                # noqa: BLE001
            LOG.debug("could not register the pair %s-%s", a, b,
                      exc_info=True)
            edges[(a, b)] = Registration(dy=0, dx=0, peak_ratio=0.0,
                                         accepted=False, backend="none")

    accepted = {pair: one.shift for pair, one in edges.items()
                if getattr(one, "accepted", True)}
    rejected: list = []
    placements = solve_placements(accepted, every_site, robust=bool(robust),
                                  rejected=rejected)
    return StitchedWell(placements=placements, edges=edges,
                        tile_shape=tile_shape, layout=layout,
                        overlap=overlap,
                        edge_axes={(a, b): axis for a, b, axis in layout.pairs()
                                   if a in known and b in known},
                        rejected_edges=tuple(rejected))


def _failed_edge():
    """The registration recorded for a pair that could not be registered."""
    from .ops_register import Registration

    return Registration(dy=0, dx=0, peak_ratio=0.0, accepted=False,
                        backend="none")


def _edge_task(task):
    """Register one pair's strips in a worker process (item 936).

    :param task: ``(pair, strip_first, strip_second, axis, extent, options)``
        as :func:`_parallel_edges` cut them.
    :returns: ``(pair, registration)``; a pair that raises is recorded as
        refused, as the serial loop of :func:`stitch_well` records it.
    """
    from .ops_register import _register_strips

    pair, strip_first, strip_second, axis, extent, options = task
    try:
        return pair, _register_strips(strip_first, strip_second, axis,
                                      extent, **options)
    except Exception:                                    # noqa: BLE001
        LOG.debug("could not register the pair %s-%s", *pair, exc_info=True)
        return pair, _failed_edge()


def _parallel_edges(read: Callable, jobs, workers: int,
                    options: Dict[str, object]) -> Dict[Tuple[int, int], object]:
    """Register ``jobs`` in ``workers`` processes, in the layout's order.

    Only the two overlap strips of a pair travel to a worker, cut here
    exactly as :func:`spacr.ops_register.register_edge` cuts them, and at
    most four tasks per worker wait at once, so the well's tiles are never
    all copied into the queue.

    :param read: ``site -> 2-D tile``.
    :param jobs: ``(a, b, axis)`` per pair.
    :param workers: how many processes.
    :param options: the keywords of
        :func:`spacr.ops_register._register_strips`.
    :returns: ``(a, b) -> registration`` in the order of ``jobs``.
    """
    import multiprocessing

    from .ops_register import STRIP_FRACTION
    from .resource_log import _parallel_process_executor

    fraction = options.pop("overlap_fraction", STRIP_FRACTION)
    found: Dict[Tuple[int, int], object] = {}

    context = multiprocessing.get_context("spawn")
    pending = []
    with _parallel_process_executor(workers, mp_context=context) as pool:
        for task in _edge_strips(read, jobs, fraction, options, found):
            pending.append(pool.submit(_edge_task, task))
            if len(pending) >= 4 * workers:
                pair, registration = pending.pop(0).result()
                found[pair] = registration
        for future in pending:
            pair, registration = future.result()
            found[pair] = registration
    return {(a, b): found[(a, b)] for a, b, _axis in jobs}


def _edge_strips(read: Callable, jobs, fraction: float, options, found):
    """Cut each pair's two overlap strips for :func:`_parallel_edges`.

    :param read: ``site -> 2-D tile``.
    :param jobs: ``(a, b, axis)`` per pair.
    :param fraction: the share of the tile a strip takes.
    :param options: the keywords each task carries.
    :param found: where a pair that cannot be cut is recorded as refused.
    :returns: an iterator of :func:`_edge_task` tasks.
    """
    from .ops_register import _edge_band

    for a, b, axis in jobs:
        try:
            first = np.asarray(read(a))
            second = np.asarray(read(b))
            if (axis not in ("vertical", "horizontal")
                    or first.shape != second.shape or first.ndim != 2):
                raise ValueError(f"pair {a}-{b} cannot be registered")
            down = axis == "vertical"
            extent = first.shape[0] if down else first.shape[1]
            band = _edge_band(extent, fraction)
            if down:
                strips = (np.ascontiguousarray(first[-band:, :]),
                          np.ascontiguousarray(second[:band, :]))
            else:
                strips = (np.ascontiguousarray(first[:, -band:]),
                          np.ascontiguousarray(second[:, :band]))
        except Exception:                                # noqa: BLE001
            LOG.debug("could not read the pair %s-%s", a, b, exc_info=True)
            found[(a, b)] = _failed_edge()
            continue
        yield ((a, b), strips[0], strips[1], axis, extent, options)
