"""Absolute tile positions from the pairwise displacements one well produced.

:mod:`spacr.ops_layout` determines which tiles touch,
:mod:`spacr.ops_register` measures how far apart a touching pair is, and
this module computes where every tile ends up. It is kept separate from both
because ``ops_layout`` is pure geometry that imports only :mod:`math` and
should stay importable anywhere, and ``ops_register`` handles only two tiles
and one shift at a time.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple


def _displacement(value) -> Tuple[float, float]:
    """Read ``(dy, dx)`` from a tuple or from a :class:`Registration`.

    Accepting both keeps the caller free to pass what
    :func:`spacr.ops_register.register_pairs` returns without unpacking it
    first, and keeps this module testable without importing that one.

    :param value: a ``(dy, dx)`` pair, or anything carrying ``.shift``.
    :returns: the displacement as two floats.
    """
    shift = getattr(value, "shift", value)
    dy, dx = shift
    return (float(dy), float(dx))


#: An edge counts as wrong in the robust solve when it misses the positions the
#: other edges agree on by more than this many pixels. The largest fit residual
#: measured over nine Funk wells was 1.34 px.
ROBUST_EDGE_PX = 2.0

#: The residual, in pixels, above which the robust solve starts to reduce the
#: weight of an edge, and its number of reweighted solves.
_ROBUST_KNEE_PX = 0.25
_ROBUST_ROUNDS = 50

#: The weight a wrong edge keeps. It moves no other edge measurably, and an
#: edge that is the only link of a tile still places it.
_ROBUST_REJECTED_WEIGHT = 1e-4


def solve_placements(edges: Dict[Tuple[int, int], Tuple[float, float]],
                      sites: List[int], robust: bool = False,
                      rejected: Optional[List[Tuple[int, int]]] = None,
                      ) -> Dict[int, Tuple[float, float]]:
    """Absolute tile positions from the pairwise displacements.

    Positions come from a least-squares solve, not a walk along the edges.
    Chaining placements from a seed gives every tile the accumulated error
    of whatever path reached it, and on a round well the paths are long;
    solving all the edges at once spreads the residual instead and gives one
    answer no matter which tile is called the origin.

    The origin is pinned to the lowest-numbered site of each connected
    component, so a well that registers in two pieces still returns both
    rather than failing -- the caller can see the components in the
    result and say so.

    :param edges: ``(a, b) -> (dy, dx)``, b's position minus a's.
    :param sites: every site to place, including any with no edge.
    :param robust: find the edges that disagree with the rest and solve
        without their influence (item 1249). The edges are solved again with
        weights that fall as the residual grows; an edge then more than
        :data:`ROBUST_EDGE_PX` from the solved positions is wrong, and the
        plain least-squares solve of the others gives the positions. A corner
        tile has two edges, and when one is wrong the measurements do not say
        which: both share the error. Without a
        wrong edge the result is the plain solve, bit for bit. False, the
        default, is the plain solve of every edge.
    :param rejected: a list the wrong edges are appended to, in edge order.
    :returns: ``site -> (y, x)`` in pixels, one component pinned at the
        origin and the others pinned at their own lowest site.
    """
    import numpy as _np

    order = {site: index for index, site in enumerate(sorted(sites))}
    count = len(order)
    if not count:
        return {}
    parent = list(range(count))

    def find(node: int) -> int:
        """The representative of ``node``'s component, path-compressed.

        :param node: a tile index.
        :returns: the index that stands for its connected component.

        Halving as it walks -- ``parent[node] = parent[parent[node]]`` --
        so a long chain costs its length once rather than on every later
        lookup. The components are what decide where the pins go, and a
        component that is found twice under two names puts two pins in
        one place and leaves another with none.
        """
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for (left, right) in edges:
        if left in order and right in order:
            a, b = find(order[left]), find(order[right])
            if a != b:
                parent[a] = b
    pins = {}
    for site, index in sorted(order.items()):
        root = find(index)
        pins.setdefault(root, index)

    rows = len(edges) + len(pins)
    design = _np.zeros((rows, count), dtype=_np.float64)
    target = _np.zeros((rows, 2), dtype=_np.float64)
    for row, ((left, right), value) in enumerate(edges.items()):
        dy, dx = _displacement(value)
        design[row, order[left]] = -1.0
        design[row, order[right]] = 1.0
        target[row] = (dy, dx)
    for offset, index in enumerate(sorted(pins.values())):
        design[len(edges) + offset, index] = 1.0
    try:
        from threadpoolctl import threadpool_limits
        pinned = threadpool_limits(limits=1, user_api="blas")
    except ImportError:
        import contextlib
        pinned = contextlib.nullcontext()
    with pinned:
        solution, *_ = _np.linalg.lstsq(design, target, rcond=None)
        if robust and edges:
            wrong = _wrong_edges(design, target, solution, len(edges))
            if wrong.any():
                scale = _np.ones(rows, dtype=_np.float64)
                scale[:len(edges)][wrong] = _ROBUST_REJECTED_WEIGHT
                solution, *_ = _np.linalg.lstsq(design * scale[:, None],
                                                target * scale[:, None], rcond=None)
                if rejected is not None:
                    rejected.extend(pair for pair, bad in zip(edges, wrong) if bad)
    return {site: (float(solution[index, 0]), float(solution[index, 1]))
            for site, index in order.items()}


def _wrong_edges(design, target, solution, count: int):
    """The edges that disagree with the positions the other edges agree on.

    :param design: the solve's matrix, the edge rows first and the pins last.
    :param target: its right-hand side, ``(rows, 2)``.
    :param solution: the plain least-squares positions, the starting point.
    :param count: how many rows are edges.
    :returns: a boolean array over the edges. The residual is the larger of
        the row and column difference, in pixels.
    """
    import numpy as _np

    scale = _np.ones(len(design), dtype=_np.float64)
    for _ in range(_ROBUST_ROUNDS):
        off = _np.abs(design[:count] @ solution - target[:count]).max(axis=1)
        scale[:count] = _np.sqrt(_ROBUST_KNEE_PX / _np.maximum(off, _ROBUST_KNEE_PX))
        moved, *_ = _np.linalg.lstsq(design * scale[:, None], target * scale[:, None],
                                     rcond=None)
        change = float(_np.abs(moved - solution).max())
        solution = moved
        if change < 1e-3:
            break
    off = _np.abs(design[:count] @ solution - target[:count]).max(axis=1)
    return off > ROBUST_EDGE_PX
