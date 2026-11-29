"""Which object owns a point: one implementation for reads, pixels and spots (item 1060a).

Purpose
=======
Every module of spaCR that hands a point -- a sequencing read, a pixel of
the decode fallback, a spot in a cell -- to the object it belongs to does it
here, so a read is owned by the same object in the decode, in the reads table
and in a measurement (AGENTS.md rule 43, one operation, one implementation).

The rule has two steps:

1. **The candidates of each point.** Under the nucleus reach these are the
   two nearest nucleus boundaries, each nucleus taken as its equivalent disc
   (the circle of its area about its centroid): :func:`disc_candidates`, or
   :func:`reach_candidates` for the reads table, which ranks every disc within
   reach. Under a cell mask the candidate is the cell the point lies in:
   :func:`cell_candidates`. Both give ``(gap, index)`` in one layout.
2. **The owner.** :func:`ownership_of` turns the gaps into ``near``,
   ``ambiguous`` and ``own``: near when the first gap is at most the
   footprint, ambiguous when the runner-up lies less than the tie farther,
   owned when near, owned by the field and not ambiguous (unless the
   territory rule gives ties to the nearest).

:func:`point_owners` runs both steps in one call and keeps every candidate,
so a caller that weighs the owners of a read itself (the genotype caller of
item 1060, step B) can read the distances to the nearest and second-nearest
nucleus and the cell label of each read from the same table the decode uses.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

#: The first gap of a point outside every cell under the cell-mask read
#: assignment (``ops_read_assignment`` 'cell_mask', item 1025): finite, so
#: its distance to the runner-up (none, ``inf``) is ``inf`` rather than
#: undefined, and far beyond any footprint, reach or pixel radius.
OUTSIDE_EVERY_CELL = 1e30

#: How many nearest centroids :func:`disc_candidates` ranks by gap.
NEIGHBOURS = 8

#: The candidate searches :func:`point_owners` may run on the nucleus discs:
#: ``nearest`` ranks the :data:`NEIGHBOURS` nearest centroids (the decode),
#: ``reach`` ranks every disc whose centroid lies within the largest radius
#: plus the footprint (the reads table).
SEARCHES = ("nearest", "reach")


def disc_radii(areas: np.ndarray) -> np.ndarray:
    """The radius of the equivalent disc of each object.

    :param areas: ``(M,)`` object areas in pixels; a negative area counts as 0.
    :returns: ``(M,)`` float64 radii.
    """
    return np.sqrt(np.maximum(np.asarray(areas, dtype=float).reshape(-1), 0) / np.pi)


def disc_candidates(points: np.ndarray, centroids: np.ndarray,
                    areas: np.ndarray, *, neighbours: int = NEIGHBOURS
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """The two nearest object boundaries of each point, and their objects.

    Each object boundary is its equivalent disc. The ``neighbours`` nearest
    centroids are ranked by the gap from the point to their boundary, so the
    rule that gives a read to the nearest boundary can also see how close the
    runner-up came, which is what the territory rule and a tie test read.

    :param points: ``(N, 2)`` positions ``(y, x)``.
    :param centroids: ``(M, 2)`` object centroids in the same frame.
    :param areas: ``(M,)`` object areas in pixels.
    :param neighbours: how many nearest centroids are ranked.
    :returns: ``(gap, index)`` -- ``(N, 2)`` float64 gaps, ``inf`` where
        there is no second object, and ``(N, 2)`` indices into
        ``centroids``, -1 where there is none.
    """
    from scipy.spatial import cKDTree

    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    centres = np.asarray(centroids, dtype=float).reshape(-1, 2)
    radius = disc_radii(areas)
    n = len(pts)
    gap = np.full((n, 2), np.inf)
    index = np.full((n, 2), -1, np.int64)
    if n and len(centres):
        k = min(int(neighbours), len(centres))
        distance, near = cKDTree(centres).query(pts, k=k)
        distance, near = distance.reshape(n, k), near.reshape(n, k)
        gaps = distance - radius[near]
        order = np.argsort(gaps, axis=1, kind="stable")
        gaps = np.take_along_axis(gaps, order, 1)
        near = np.take_along_axis(near, order, 1)
        gap[:, :min(2, k)] = gaps[:, :2]
        index[:, :min(2, k)] = near[:, :2]
    return gap, index


def reach_candidates(points: np.ndarray, centroids: np.ndarray, areas: np.ndarray,
                     *, footprint: float) -> Tuple[np.ndarray, np.ndarray]:
    """The two nearest object boundaries of each point among the discs within reach.

    The search of the reads table (:func:`spacr.ops_sbs.attribute_reads`):
    every centroid within the largest radius plus ``footprint`` of the point
    is ranked by its gap, so no disc that could own the point is missed
    however large it is; a disc beyond that reach is not a runner-up.

    :param points: ``(N, 2)`` positions ``(y, x)``.
    :param centroids: ``(M, 2)`` object centroids in the same frame.
    :param areas: ``(M,)`` object areas in pixels.
    :param footprint: how far beyond a boundary a point may lie, in pixels.
    :returns: ``(gap, index)`` shaped as :func:`disc_candidates` returns
        them; ``inf`` and -1 where fewer discs lie within reach.
    """
    from scipy.spatial import cKDTree

    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    centres = np.asarray(centroids, dtype=float).reshape(-1, 2)
    radius = disc_radii(areas)
    gap = np.full((pts.shape[0], 2), np.inf)
    index = np.full((pts.shape[0], 2), -1, np.int64)
    if pts.shape[0] == 0 or centres.shape[0] == 0:
        return gap, index
    tree = cKDTree(centres)
    reach = float(radius.max()) + float(footprint)
    for row, found in enumerate(tree.query_ball_point(pts, r=reach)):
        if not found:
            continue
        found = np.asarray(found, dtype=np.int64)
        gaps = np.hypot(centres[found, 0] - pts[row, 0],
                        centres[found, 1] - pts[row, 1]) - radius[found]
        order = np.argsort(gaps, kind="stable")[:2]
        gap[row, :order.size] = gaps[order]
        index[row, :order.size] = found[order]
    return gap, index


def cell_candidates(points: np.ndarray, cells: np.ndarray
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """:func:`disc_candidates` under a cell mask (``ops_read_assignment`` 'cell_mask', item 1025).

    The one label lookup of the cell-mask read assignment, for the reads and
    for the fallback pixels, live and in a cache replay, and for the spots of
    a cell. A point inside a cell has a first gap of -1 (inside), the label
    of the cell as its object and no runner-up (gap ``inf``, index -1), so no
    tie can refuse it. A point outside every cell, or outside the image, has
    no object and a first gap of :data:`OUTSIDE_EVERY_CELL`. Given to
    :func:`ownership_of`, such gaps make every point the property of the cell
    it lies in, and of no other.

    :param points: ``(N, 2)`` positions ``(y, x)``, rounded to the pixel.
    :param cells: a label image in the frame of the points; label ``k`` gives
        index ``k - 1``, so the cells of a decode task (label ``i + 1`` for object
        ``i``) give the object index of the task, and stored cells whose
        values are the object ids give ``id - 1``.
    :returns: ``(gap, index)`` shaped as :func:`disc_candidates` returns
        them, float64 and int64.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    cells = np.asarray(cells)
    gap = np.full((len(pts), 2), np.inf)
    gap[:, 0] = OUTSIDE_EVERY_CELL
    index = np.full((len(pts), 2), -1, np.int64)
    if len(pts):
        y = np.rint(pts[:, 0]).astype(np.int64)
        x = np.rint(pts[:, 1]).astype(np.int64)
        inside = (y >= 0) & (y < cells.shape[0]) & (x >= 0) & (x < cells.shape[1])
        label = np.zeros(len(pts), np.int64)
        label[inside] = cells[y[inside], x[inside]]
        hit = label > 0
        gap[hit, 0] = -1.0
        index[hit, 0] = label[hit] - 1
    return gap, index


def cell_ids(points: np.ndarray, cells: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The gaps and object ids of points under stored cell labels (item 1025).

    :param points: ``(N, 2)`` positions ``(y, x)``.
    :param cells: a label image whose values are the object ids.
    :returns: ``(gap, ids)``, both ``(N, 2)``, from :func:`cell_candidates`;
        an id is -1 where the point has no object.
    """
    gap, index = cell_candidates(np.asarray(points, float).reshape(-1, 2), np.asarray(cells))
    return gap, np.where(index >= 0, index + 1, -1).astype(np.int64)


def ownership_of(gap: np.ndarray, owned_first: np.ndarray, rule: Mapping[str, Any],
                 footprint: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which points -- reads, fallback pixels, spots -- the rule gives to their nearest object.

    The one assignment rule (items 1044, 1060a): a point is near its nearest
    object when its gap to that object boundary is at most ``footprint``;
    it is ambiguous when the runner-up boundary is less than ``rule['tie']``
    farther; and it is owned when it is near, the field owns the object, and
    it is not ambiguous unless the territory rule
    (``ops_assign_by_cell_territory``) gives ties to the nearest. Under a cell
    mask the gaps are those of the cell (-1 inside, :data:`OUTSIDE_EVERY_CELL`
    outside, no runner-up), so the point takes its cell label.

    :param gap: ``(N, 2)`` gaps to the nearest and the runner-up boundary.
    :param owned_first: ``(N,)`` whether the field owns the nearest object.
    :param rule: read for ``tie`` and ``territory``.
    :param footprint: how far beyond a boundary a point may lie, in pixels.
    :returns: ``(near, ambiguous, own)``, three ``(N,)`` boolean arrays.
    """
    near = gap[:, 0] <= footprint
    ambiguous = near & ((gap[:, 1] - gap[:, 0]) < rule["tie"])
    own = near & owned_first & (bool(rule["territory"]) | ~ambiguous)
    return near, ambiguous, own


def point_owners(points: np.ndarray, *, footprint: float, centroids: Optional[np.ndarray] = None,
                 areas: Optional[np.ndarray] = None, cells: Optional[np.ndarray] = None,
                 owned: Optional[np.ndarray] = None, tie: float = 1.0, territory: bool = False,
                 search: str = "nearest", neighbours: int = NEIGHBOURS) -> Dict[str, np.ndarray]:
    """The candidates and the owner of every point, in one table.

    The assignment follows the cell mask when ``cells`` is given and the
    nucleus discs otherwise; the other is still reported when both are given,
    so a caller can weigh them itself.

    :param points: ``(N, 2)`` positions ``(y, x)``.
    :param footprint: how far beyond a boundary a point may lie, in pixels.
    :param centroids: ``(M, 2)`` nucleus centroids, with ``areas``.
    :param areas: ``(M,)`` nucleus areas in pixels.
    :param cells: a label image in the frame of the points, label ``k`` for
        object index ``k - 1``.
    :param owned: ``(M,)`` whether the field owns each object; None owns all.
    :param tie: the tie rule, in pixels.
    :param territory: give ties to the nearest object.
    :param search: one of :data:`SEARCHES`, for the discs.
    :param neighbours: the centroids ``nearest`` ranks.
    :returns: ``gap`` and ``index`` (``(N, 2)``, the candidates the owner is
        chosen from), ``near``, ``ambiguous``, ``own`` (``(N,)`` booleans,
        :func:`ownership_of`) and ``owner`` (``(N,)`` the object index of an
        owned point, else -1); with discs also ``disc_gap`` and
        ``disc_index`` (the nearest and the second-nearest nucleus), with
        cells ``cell_index`` (``(N,)`` the cell each point lies in, -1 for
        none).
    :raises ValueError: for an unknown ``search``, or neither discs nor cells.
    """
    if search not in SEARCHES:
        raise ValueError(f"search must be one of {list(SEARCHES)}; got {search!r}")
    if cells is None and centroids is None:
        raise ValueError("point_owners needs nucleus centroids and areas, cell labels, or both")
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    out: Dict[str, np.ndarray] = {}
    if centroids is not None:
        if search == "reach":
            disc_gap, disc_index = reach_candidates(pts, centroids, areas, footprint=footprint)
        else:
            disc_gap, disc_index = disc_candidates(pts, centroids, areas, neighbours=neighbours)
        out.update({"disc_gap": disc_gap, "disc_index": disc_index})
    if cells is not None:
        gap, index = cell_candidates(pts, cells)
        out["cell_index"] = index[:, 0]
    else:
        gap, index = out["disc_gap"], out["disc_index"]
    first = index[:, 0]
    if owned is None:
        owned_first = first >= 0
    else:
        owned_first = np.zeros(len(first), dtype=bool)
        hit = first >= 0
        owned_first[hit] = np.asarray(owned, dtype=bool)[first[hit]]
    near, ambiguous, own = ownership_of(gap, owned_first,
                                        {"tie": tie, "territory": territory}, footprint)
    out.update({"gap": gap, "index": index, "near": near, "ambiguous": ambiguous,
                "own": own, "owner": np.where(own, first, -1)})
    return out


#: Why :func:`ring_admission` refused a ring read (item 1061), in the order
#: the rules are applied: the runner-up nucleus lies within the margin
#: (``margin``), the cell label at the read is another object or none
#: (``cell_label``), the core of the object holds a read (``core``), the
#: guide is the called guide of the runner-up nucleus (``bleed``), the object
#: has more admitted ring reads than allowed (``too_many``).
RING_REASONS = ("margin", "cell_label", "core", "bleed", "too_many")


def ring_admission(gap: np.ndarray, first: np.ndarray, second: np.ndarray,
                   owned_first: np.ndarray, exact: np.ndarray, core_owned: np.ndarray, *,
                   min_px: float, max_px: float, margin: float, max_reads: int,
                   labels: Optional[np.ndarray] = None,
                   label_owned: Optional[np.ndarray] = None, core_empty: bool = True,
                   guides: Optional[np.ndarray] = None,
                   called: Optional[Mapping[int, str]] = None,
                   strength: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Which ring reads the ring owner rule gives to their nearest nucleus (item 1061, ring_owner).

    A ring read is an exact read of a nucleus the field owns that lies
    beyond the core, ``min_px < gap0 <= max_px``, and that the core rule
    (:func:`ownership_of`) did not give to it. It is admitted when all hold:

    1. the runner-up nucleus boundary lies at least ``margin`` farther
       (``gap1 - gap0 >= margin``; no runner-up counts as 1e9 px away);
    2. with ``labels``, the cell label at the read is that nucleus and the
       field owns that cell (``label_owned``);
    3. with ``core_empty``, the nucleus has no exact read of a nucleus the
       field owns within ``min_px``;
    4. with ``called``, the guide of the read is not the called guide of the
       runner-up nucleus (the bleed gate);
    5. of the reads of a nucleus that pass 1 to 4, the ``max_reads``
       strongest are kept (by ``strength``, the earlier read first on a tie);
       the others are refused as ``too_many``.

    The distances are the candidates of :func:`point_owners`; nothing is
    measured again here.

    :param gap: ``(N, 2)`` gaps to the nearest and the runner-up nucleus.
    :param first: ``(N,)`` the nearest nucleus of each read (an id), -1 for none.
    :param second: ``(N,)`` the runner-up nucleus, -1 for none.
    :param owned_first: ``(N,)`` whether the field owns the nearest nucleus.
    :param exact: ``(N,)`` whether the read is an exact library or decoy barcode.
    :param core_owned: ``(N,)`` the owned reads of the core rule.
    :param min_px: the outer edge of the core; ring reads lie beyond it.
    :param max_px: the outer edge of the ring.
    :param margin: the least extra distance to the runner-up nucleus.
    :param max_reads: the most admitted ring reads a nucleus may have.
    :param labels: ``(N,)`` the cell id at each read (:func:`cell_ids`), or
        None to skip rule 2.
    :param label_owned: ``(N,)`` whether the field owns the cell at each
        read; None takes every labelled cell as owned.
    :param core_empty: apply rule 3.
    :param guides: ``(N,)`` the barcode of each read, for rule 4.
    :param called: nucleus id -> its called guide, for rule 4; None skips it.
    :param strength: ``(N,)`` the spot strength of each read, for rule 5;
        None keeps the first reads.
    :returns: ``admitted`` (``(N,)`` booleans), ``ring`` (``(N,)`` the ring
        reads) and ``refused`` (reason of :data:`RING_REASONS` -> reads).
    """
    gap = np.asarray(gap, dtype=float).reshape(-1, 2)
    first = np.asarray(first, np.int64).reshape(-1)
    second = np.asarray(second, np.int64).reshape(-1)
    exact = np.asarray(exact, bool).reshape(-1)
    core_owned = np.asarray(core_owned, bool).reshape(-1)
    ring = (exact & np.asarray(owned_first, bool).reshape(-1) & (first >= 0) & ~core_owned
            & (gap[:, 0] > float(min_px)) & (gap[:, 0] <= float(max_px)))
    keep = ring.copy()
    refused: Dict[str, int] = {}

    def refuse(reason, fails):
        """Count the kept reads ``fails`` refuses under ``reason`` and drop them."""
        refused[reason] = int((keep & fails).sum())
        return keep & ~fails

    second_gap = np.where(np.isfinite(gap[:, 1]), gap[:, 1], 1e9)
    keep = refuse("margin", (second_gap - gap[:, 0]) < float(margin))
    if labels is not None:
        labels = np.asarray(labels, np.int64).reshape(-1)
        mine = labels == first
        if label_owned is not None:
            mine &= np.asarray(label_owned, bool).reshape(-1)
        keep = refuse("cell_label", ~mine)
    if core_empty:
        cored = np.unique(first[np.asarray(owned_first, bool).reshape(-1) & exact
                                & (gap[:, 0] <= float(min_px)) & (first >= 0)])
        keep = refuse("core", np.isin(first, cored))
    if called is not None:
        twin = np.array([called.get(int(s)) == g if s >= 0 else False
                         for s, g in zip(second.tolist(), list(guides))], bool) \
            if len(second) else np.zeros(0, bool)
        keep = refuse("bleed", twin)
    strength = (np.zeros(len(first)) if strength is None
                else np.asarray(strength, dtype=float).reshape(-1))
    rows = np.flatnonzero(keep)
    order = rows[np.lexsort((rows, -strength[rows], first[rows]))]
    owner = first[order]
    starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]]) if len(order) \
        else np.zeros(0, np.int64)
    rank = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    extra = np.zeros(len(first), bool)
    extra[order[rank >= int(max_reads)]] = True
    keep = refuse("too_many", extra)
    return {"admitted": keep, "ring": ring, "refused": refused}
