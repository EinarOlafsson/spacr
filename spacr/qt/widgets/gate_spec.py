"""Gates — a shape drawn on a plot, which *is* a filter.

This is how the people who use spaCR already think about their data, because it
is how flow cytometry has worked for forty years: draw a threshold on a
histogram, draw a polygon round the cloud on a two-parameter scatter, name it,
and everything downstream is about the cells inside it. What makes it a gate
rather than a lasso is that it is a **predicate**, not a list of objects:

* it can be **re-applied to another dataset** — the next plate, the re-run, the
  replicate — and still mean the same thing;
* it can be **saved** and read back;
* it can be **sequenced** — gate on gate on gate — and the hierarchy is what
  carries the reasoning ("of the single cells, the live ones, of those the
  infected ones"), together with the percentage at each step that says whether
  the reasoning survived contact with the data.

That is exactly the distinction :mod:`spacr.selection` draws between a *filter*
and a *selection*, so a gate produces the first: :meth:`GateSet.filter_for`
returns a :class:`spacr.selection.DataFilter`, and every linked view honours it
the moment it is published. Nothing in the views needs to know what a gate is.

The clause
----------

:class:`GateClause` is duck-typed onto ``DataFilter`` the way
:class:`~spacr.selection.RangeFilter` and
:class:`~spacr.selection.CategoryFilter` are — a ``column`` attribute, a
``mask(frame)`` and a ``describe()``. Its ``column`` is ``"gate:<name>"``,
which makes ``DataFilter.add``'s replace-by-column rule do the right thing: a
re-drawn gate of the same name **replaces** its older self instead of stacking
two versions of the same shape.

A whole chain becomes ONE clause rather than one per gate, and that is
load-bearing rather than tidy: ``singlets`` might be ``area >= 100`` and its
child ``big`` might be ``area <= 500``, and as two range clauses on ``area``
the second would replace the first and silently widen the population.

Threshold and rectangle gates can *also* hand back genuine
:class:`~spacr.selection.RangeFilter` clauses (:meth:`Gate.range_filters`), for
a caller that wants the gate to appear in the Local Data Filter as ordinary
per-column controls the user can then nudge.

Geometry
--------

Point-in-polygon is the even–odd ray-casting rule, vectorised. A row whose x or
y is missing is **outside every gate** — not "unknown", not silently kept. An
object with no measurement is not an object inside the region, and letting it
through would put objects with no value into a population the user defined by
value; the same rule :class:`~spacr.selection.RangeFilter` applies to NaN.

Percentages
-----------
:meth:`GateSet.stats` reports, per gate, the count, the percentage **of its
parent** and the percentage of the whole table. Both, always: 90% of a parent
that is itself 2% of the table is 1.8% of the objects, and a hierarchy that
prints only one of the two numbers is the standard way a gating strategy
flatters itself.

No Qt in here — pure numpy and pandas, like :mod:`spacr.selection` and
:mod:`spacr.qt.widgets.graph_spec`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ...selection import DataFilter, RangeFilter
from ..i18n import tr

__all__ = [
    "GateError", "EditableVolumeGate", "VolumeAnchor",
    "THRESHOLD", "RECTANGLE", "POLYGON", "CYLINDER", "PRISM", "COMPOSITE",
    "COMPOSITE_OPS", "GATE_KINDS", "CylinderGate", "PrismGate",
    "VIEW_LASSO", "ViewGate",
    "CompositeGate", "BoxGate", "EllipseGate", "PolygonGate", "RectGate",
    "ThresholdGate", "Gate",
    "Gate", "ThresholdGate", "RectGate", "PolygonGate",
    "gate_from_dict", "GateClause", "GateStats", "GateSet",
    "points_in_polygon",
]


class GateError(ValueError):
    """A gate that cannot mean anything, with the reason in the message.

    Raised where the gate is *built* rather than where it is applied: a gate
    with two vertices, a parent that does not exist or a name already taken
    would otherwise fail somewhere downstream, long after the drag that caused
    it.
    """


THRESHOLD = "threshold"
RECTANGLE = "rectangle"
POLYGON = "polygon"
ELLIPSE = "ellipse"
#: Click a point and let the data decide the shape. Not a drag: the user
#: picks a seed and the gate grows to fit the population around it.
WAND = "wand"
#: A box in three measurements -- what a gate is in the volume.
BOX = "box"
#: An oval drawn on one plane of the volume and extended along the third.
CYLINDER = "cylinder"
#: A polygon drawn on one plane of the volume and extended along the third.
PRISM = "prism"
#: A shape drawn on the 3D view at any orientation and extended straight
#: through the volume along the line of sight -- a projected lasso.
VIEW_LASSO = "view_lasso"
#: Other gates combined: union, intersection or difference.
COMPOSITE = "composite"

#: How a composite gate combines its operands.
COMPOSITE_OPS: Tuple[str, ...] = ("union", "intersect", "subtract")

#: Every shape a gate can be, in the order the tool buttons list them.
GATE_KINDS: Tuple[str, ...] = (THRESHOLD, RECTANGLE, POLYGON, ELLIPSE,
                              WAND, BOX, CYLINDER, PRISM, VIEW_LASSO,
                              COMPOSITE)


def _clean_name(name: str) -> str:
    """Validate and strip a gate's name.

    :param name: the proposed name.
    :returns: it, stripped.
    :raises GateError: if it is empty. The name is what makes a gate
        re-appliable and what the hierarchy is read by; an unnamed region is
        a lasso.
    """
    text = str(name).strip()
    if not text:
        raise GateError(
            "a gate needs a name. The name is what makes it re-appliable and "
            "what the hierarchy is read by; an unnamed region is a lasso")
    return text


def _ordered(low: Optional[float], high: Optional[float]
             ) -> Tuple[Optional[float], Optional[float]]:
    """``(low, high)``, swapped if the user dragged right to left."""
    if low is None or high is None:
        return low, high
    lo, hi = float(low), float(high)
    return (lo, hi) if lo <= hi else (hi, lo)


def _shift_bound(value: Optional[float], delta: float) -> Optional[float]:
    """Move one bound, leaving an open end open.

    ``None`` means "unbounded on this side", and adding to it would turn an
    open gate into a closed one the user never drew.
    """
    return None if value is None else float(value) + float(delta)


def _midpoint(low: Optional[float], high: Optional[float]) -> Optional[float]:
    """The centre of one axis of a gate, or ``None`` if it has no centre.

    An open end has no midpoint: a gate bounded only below extends to
    infinity, so averaging its one finite bound with nothing would report a
    centre that sits on the edge of the region rather than in it. Both bounds
    are required, for the same reason :func:`_shift_bound` refuses to close an
    open end.

    Called by :meth:`GateSpec.centre`, which referenced it before it was
    written -- every call raised ``NameError``.
    """
    if low is None or high is None:
        return None
    return (float(low) + float(high)) / 2.0


def _scale_bound(value: Optional[float], anchor: Optional[float],
                 factor: float) -> Optional[float]:
    """Scale one bound about ``anchor``. An open end stays open."""
    if value is None or anchor is None:
        return value
    return float(anchor) + (float(value) - float(anchor)) * float(factor)


def _check_factor(factor: float) -> None:
    """A resize factor has to be positive.

    Zero collapses the gate to a point and a negative one turns it inside
    out; both would be accepted silently by the arithmetic and would leave
    the user with a gate selecting nothing, or the complement of what they
    drew.
    """
    if float(factor) <= 0:
        raise GateError(
            f"a resize factor must be positive; got {factor!r}. Zero "
            f"collapses the gate and a negative value turns it inside out.")


def _numeric(frame: pd.DataFrame, column: str, what: str) -> np.ndarray:
    """Read one column of a table as floats, for a gate to test against.

    :param frame: the table.
    :param column: the column to read.
    :param what: which gate is asking, named in the error.
    :returns: the values, with anything unparseable as NaN.
    :raises GateError: if the table has no such column -- a gate drawn on
        one dataset only re-applies to a table carrying the same
        measurements.
    """
    if column not in frame.columns:
        raise GateError(
            f"{what} names column {column!r}, which this table does not have. "
            f"A gate drawn on one dataset only re-applies to a table that "
            f"carries the same measurements")
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)


def points_in_polygon(x: np.ndarray, y: np.ndarray,
                      vertices: Sequence[Tuple[float, float]]) -> np.ndarray:
    """Even–odd ray casting, vectorised over every point at once.

    :param x: x coordinates of the points to test.
    :param y: y coordinates aligned with ``x``; a point with either
        coordinate non-finite is outside.
    :param vertices: the polygon, closed implicitly — the last vertex joins the
        first, so a caller does not have to repeat it (and repeating it is
        harmless).
    :returns: a boolean array. A point with a non-finite coordinate is
        **outside**, always.
    """
    px = np.asarray([float(v[0]) for v in vertices], dtype=float)
    py = np.asarray([float(v[1]) for v in vertices], dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    inside = np.zeros(x.shape, dtype=bool)
    count = len(px)
    previous = count - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        for current in range(count):
            xi, yi = px[current], py[current]
            xj, yj = px[previous], py[previous]
            straddles = (yi > y) != (yj > y)
            crossing = (xj - xi) * (y - yi) / (yj - yi) + xi
            inside ^= straddles & (x < crossing)
            previous = current
    return inside & np.isfinite(x) & np.isfinite(y)



#: The visible axis limits: ``(x_low, x_high, y_low, y_high)``. Handles need
#: them only to place anchors on sides a gate leaves unbounded.
View = Tuple[float, float, float, float]


@dataclass(frozen=True)
class Handle:
    """One draggable anchor on a gate.

    ``role`` is what the anchor MEANS, not where it is: "x_low", "vertex:3",
    "x_low,y_high". Position is derived from the gate and the view and is
    therefore never stored -- a handle that remembered a coordinate would go
    stale the moment the gate moved.
    """

    x: float
    y: float
    role: str
    #: Corner handles change two bounds at once; side handles change one.
    #: The canvas draws them differently so the user can tell before pulling.
    corner: bool = False


def _with_bounds(gate, names: Tuple[str, str], low: Optional[float],
                 high: Optional[float]):
    """``gate`` with one pair of bounds replaced, put in order.

    :param gate: a gate dataclass.
    :param names: its fields for the lower and the upper bound.
    :param low: lower bound, or ``None`` to leave that side open.
    :param high: upper bound, or ``None`` to leave that side open.
    """
    low, high = _ordered(low, high)
    return replace(gate, **{names[0]: low, names[1]: high})


def _side_names(gate, axes: str, column: str) -> Optional[Tuple[str, str]]:
    """The two bound fields of the axis that shows ``column``, or ``None``.

    :param gate: a gate with an ``x_column`` field and so on.
    :param axes: its axes, ``"xy"`` or ``"xyz"``.
    :param column: the measurement column.
    """
    return {getattr(gate, f"{axis}_column"): (f"{axis}_low", f"{axis}_high")
            for axis in axes}.get(column)


@dataclass(frozen=True)
class Gate:
    """Base of the three gate shapes. Frozen: a gate is a value.

    :param name: unique within a :class:`GateSet`, and the thing the hierarchy
        and the filter clause are read by.
    :param parent: the gate this one is drawn *inside*, by name, or ``None``
        for a root gate. Sequential gating is this field and nothing else.
    """

    name: str
    parent: Optional[str] = None

    def __post_init__(self) -> None:
        """Normalise the name and parent, and reject a gate that parents itself.

        Gates nest: a child gate is evaluated only on the rows its parent already
        kept. A gate that names itself as parent would need its own result before
        it could be computed, so it is rejected here rather than looping later.

        :raises GateError: if ``parent`` equals ``name``.
        """
        object.__setattr__(self, "name", _clean_name(self.name))
        parent = self.parent
        object.__setattr__(self, "parent",
                           str(parent).strip() if parent else None)
        if self.parent == self.name:
            raise GateError(
                f"gate {self.name!r} is its own parent; a gate is drawn inside "
                f"another one, not inside itself")

    @property
    def kind(self) -> str:
        """
        The shape's tag, as it appears in a saved gate set.

        The string a `from_dict` dispatches on, so it is part of the FILE
        FORMAT and cannot be renamed to read better without migrating every
        saved set.

        :returns: the shape tag.
        """
        raise NotImplementedError

    @property
    def columns(self) -> Tuple[str, ...]:
        """
        Which measured columns this gate reads.

        What lets a gate be validated against a table before it is applied,
        so a set saved on one experiment says which of its columns are
        missing here rather than raising part-way through a mask.

        :returns: the column names, in axis order.
        """
        raise NotImplementedError

    def mask(self, frame: pd.DataFrame) -> np.ndarray:
        """Which rows of ``frame`` fall inside this gate.

        :param frame: the measurements to test.
        :returns: a boolean array, one entry per row.
        """
        raise NotImplementedError

    def range_filters(self) -> Tuple[RangeFilter, ...]:
        """This gate as ordinary per-column range clauses, where it is one.

        Empty for a polygon, which is not a conjunction of ranges and must not
        pretend to be — a bounding box would quietly include the corners.
        """
        return ()

    def thresholds(self) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        """Return editable per-column thresholds represented by this gate.

        Thresholds are derived from :meth:`range_filters`, so shapes that are
        not conjunctions of independent ranges expose only their genuine range
        constraints. A polygon returns no thresholds, while a cylinder exposes
        its normal-axis bounds rather than bounds for its elliptical section.
        This method is distinct from :meth:`PolygonGate.bounds`, which returns
        a geometric bounding box.

        :returns: Mapping of column names to ``(low, high)`` bounds.
        """
        return {clause.column: (clause.low, clause.high)
                for clause in self.range_filters()}

    def with_threshold(self, column: str, low: Optional[float],
                    high: Optional[float]) -> "Gate":
        """Return this gate with ``column`` bounded to ``low..high``.

        :param column: the measurement column to bound. The base class bounds
            none, so it always raises :class:`GateError`; shapes with bounds
            override it.
        :param low: lower bound, or ``None`` for an open side.
        :param high: upper bound, or ``None`` for an open side.
        :raises GateError: when this gate has no bound on ``column``. A gate
            that silently ignored the edit would leave the panel showing a
            number the gate does not honour.
        """
        raise GateError(
            f"{self.kind} gate {self.name!r} has no bound on {column!r}; it "
            f"can be given "
            + (", ".join(self.thresholds()) or "no thresholds at all"))

    def describe(self) -> str:
        """
        This gate in one line, for a person reading the hierarchy.

        SAYS THE NUMBERS, not just the shape. "Region on x x y" is true of
        every polygon ever drawn; what a reader needs is which region.

        :returns: a one-line description.
        """
        raise NotImplementedError

    def to_dict(self) -> Dict[str, Any]:
        """
        This gate as plain data, for the saved set.

        :returns: a JSON-safe dict carrying `kind`, `name`, `parent` and
            whatever the shape needs to be rebuilt.
        """
        raise NotImplementedError

    def with_parent(self, parent: Optional[str]) -> "Gate":
        """A copy of this gate drawn inside ``parent``.

        A COPY, because a gate is a value: mutating one that a set already
        holds would change a hierarchy without the set knowing.

        :param parent: the enclosing gate's name, or None for a root gate.
        :returns: the reparented copy.
        """
        return replace(self, parent=parent)

    def rename(self, name: str) -> "Gate":
        """A copy of this gate under a new name.

        The caller is responsible for the name being unique in its set; a
        gate does not know what else the set holds.

        :param name: the new name.
        :returns: the renamed copy.
        """
        return replace(self, name=name)


    def translated(self, dx: float, dy: float) -> "Gate":
        """Return this gate moved by ``(dx, dy)`` in DATA units.

        Data units, not pixels: a gate is a statement about measurements,
        and moving it by pixels would mean it drifted whenever the axes
        rescaled.

        :param dx: shift along the gate's x measurement.
        :param dy: shift along its y measurement. Ignored by a one-column
            gate, which has no y.
        """
        raise NotImplementedError

    def scaled(self, factor: float, *,
               about: Optional[Tuple[float, float]] = None) -> "Gate":
        """Return this gate grown or shrunk about a fixed point.

        :param factor: >1 grows, <1 shrinks.
        :param about: the point held fixed; the gate's own centre by
            default, which is what "pull to expand" means when the user has
            not grabbed a particular edge.
        :raises GateError: a non-positive factor, which would invert or
            collapse the shape rather than resize it.
        """
        raise NotImplementedError

    def centre(self) -> Tuple[Optional[float], Optional[float]]:
        """The gate's middle in data units, for the default resize anchor.

        ``None`` on an axis the gate does not bound -- an open-ended
        threshold has no centre along its own column, and pretending it does
        would move it somewhere arbitrary on the first drag.
        """
        raise NotImplementedError


    def handles(self, view: "View") -> Tuple["Handle", ...]:
        """The draggable anchor points, in data units.

        :param view: the visible axis limits, used ONLY to place handles on
            sides the gate does not bound. An unbounded side is at infinity
            and cannot be drawn or grabbed there; putting its handle at the
            edge of the view lets the user pull a bound onto a gate that
            never had one.
        :returns: the anchors. Empty when the gate has nothing to pull.
        """
        return ()

    def with_handle(self, role: str, x: float, y: float) -> "Gate":
        """Return this gate with the ``role`` anchor moved to ``(x, y)``.

        :param role: a role from :meth:`handles`.
        :param x: the new position along the gate's x measurement.
        :param y: along its y measurement.
        :returns: a new gate, or ``self`` when the drag would collapse the
            shape. Refusing beats raising here: this runs on mouse-release,
            and a gate that snaps back is a clear "that is too small" while
            a traceback out of an event handler is not.
        :raises GateError: a role this gate does not have, which is a bug in
            the caller rather than something the user did.
        """
        raise GateError(f"{type(self).__name__} has no handle {role!r}")


@dataclass(frozen=True)
class ThresholdGate(Gate):
    """A cut on one column — the line dragged across a histogram.

    ``None`` on a bound means unbounded on that side, which is what a threshold
    dragged to the edge should mean rather than "exclude everything". At least
    one bound is required: a gate with neither is the whole population, and
    naming that is a way to lose track of it.

    :param name: unique name by which the hierarchy and filter identify this
        gate.
    :param parent: name of the gate containing this one, or ``None`` for a
        root gate.
    :param column: measurement column on which to apply the threshold.
    :param low: inclusive lower bound, or ``None`` when the gate is unbounded
        below.
    :param high: inclusive upper bound, or ``None`` when the gate is unbounded
        above.
    """

    column: str = ""
    low: Optional[float] = None
    high: Optional[float] = None

    def __post_init__(self) -> None:
        """Normalise the column and bounds, and reject a cut that cuts nothing.

        ``low`` and ``high`` are swapped into order if they arrive the wrong way
        round, which is what happens when a line is dragged past its partner.

        :raises GateError: if ``column`` is blank, or if both bounds are ``None``
            -- an unbounded threshold selects every row, so it is a mis-drag
            rather than a gate.
        """
        super().__post_init__()
        if not str(self.column).strip():
            raise GateError(
                f"threshold gate {self.name!r} has no column; a cut has to be "
                f"a cut on something")
        object.__setattr__(self, "column", str(self.column).strip())
        low, high = _ordered(self.low, self.high)
        object.__setattr__(self, "low", None if low is None else float(low))
        object.__setattr__(self, "high", None if high is None else float(high))
        if self.low is None and self.high is None:
            raise GateError(
                f"threshold gate {self.name!r} has neither a low nor a high "
                f"bound, so it selects everything. Drag a line, or delete it")

    @property
    def kind(self) -> str:
        """The tag a saved threshold gate carries.

        :returns: the shape tag.
        """
        return THRESHOLD

    @property
    def columns(self) -> Tuple[str, ...]:
        """The one column this gate reads: the column it cuts.

        :returns: the column names, in axis order.
        """
        return (self.column,)

    def mask(self, frame: pd.DataFrame) -> np.ndarray:
        """Select finite values that lie within the inclusive bounds.

        :param frame: measurement table containing this gate's column.
        :returns: boolean mask aligned row-for-row with ``frame``.
        """
        values = _numeric(frame, self.column, f"gate {self.name!r}")
        keep = np.isfinite(values)
        if self.low is not None:
            keep &= values >= self.low
        if self.high is not None:
            keep &= values <= self.high
        return keep

    def range_filters(self) -> Tuple[RangeFilter, ...]:
        """The cut, as the one range filter a query can push down.

        :returns: a single filter on this gate's column.
        """
        return (RangeFilter(self.column, low=self.low, high=self.high),)

    def describe(self) -> str:
        """The cut with its bound(s), spelled for whichever side is open.

        An unbounded side is written as a one-sided inequality rather than as
        a made-up limit, because that is what dragging a threshold to the
        edge means.

        :returns: a one-line description.
        """
        if self.low is None:
            return f"{self.column} ≤ {self.high:g}"
        if self.high is None:
            return f"{self.column} ≥ {self.low:g}"
        return f"{self.low:g} ≤ {self.column} ≤ {self.high:g}"

    def to_dict(self) -> Dict[str, Any]:
        """This gate as plain data, including every coordinate
        needed to rebuild the shape.

        :returns: a JSON-safe dict.
        """
        return {"kind": THRESHOLD, "name": self.name, "parent": self.parent,
                "column": self.column, "low": self.low, "high": self.high}

    def with_threshold(self, column: str, low: Optional[float],
                    high: Optional[float]) -> "ThresholdGate":
        """Return this gate with replacement bounds on its column.

        :param column: measurement column whose bounds are being changed; a
            different column is rejected because this gate cannot represent
            it.
        :param low: inclusive lower bound, or ``None`` for an open lower end.
        :param high: inclusive upper bound, or ``None`` for an open upper end.
        """
        if column != self.column:
            return super().with_threshold(column, low, high)
        low, high = _ordered(low, high)
        return replace(self, low=low, high=high)

    def translated(self, dx: float, dy: float) -> "ThresholdGate":
        """``dy`` is ignored: a threshold is a cut on ONE column, so it has
        no second axis to move along.

        :param dx: displacement to add to each finite threshold bound.
        :param dy: vertical displacement, ignored by this one-column gate.
        """
        return replace(self, low=_shift_bound(self.low, dx),
                       high=_shift_bound(self.high, dx))

    def centre(self) -> Tuple[Optional[float], Optional[float]]:
        """The midpoint of the cut, or ``None`` when it is open-ended.

        REPORTED, NOT INVENTED. An open-ended cut has no middle, and a
        made-up one would send the first resize somewhere arbitrary.

        :returns: ``(x, y)``, either of which may be None.
        """
        if self.low is None or self.high is None:
            return None, None
        return (float(self.low) + float(self.high)) / 2.0, None

    def handles(self, view: "View") -> Tuple["Handle", ...]:
        """One anchor per bound, at the middle of the view's height.

        An unbounded side gets no handle. A threshold with no upper bound is
        open to infinity, and an anchor at the edge of the view would look
        like a bound the gate does not have -- the user would drag it and
        discover they had just invented one.

        :param view: visible ``(x_low, x_high, y_low, y_high)`` limits used to
            place each bound handle vertically.
        :returns: one handle for every finite bound.
        """
        _x0, _x1, y0, y1 = view
        mid = (float(y0) + float(y1)) / 2.0
        out = []
        if self.low is not None:
            out.append(Handle(float(self.low), mid, "low"))
        if self.high is not None:
            out.append(Handle(float(self.high), mid, "high"))
        return tuple(out)

    def with_handle(self, role: str, x: float, y: float) -> "ThresholdGate":
        """Return the threshold after dragging one of its bound handles.

        :param role: ``"low"`` or ``"high"`` for the bound being moved.
        :param x: new bound value in the threshold column's data units.
        :param y: vertical handle coordinate, ignored by this one-column gate.
        :raises GateError: when ``role`` names no threshold handle.
        """
        if role not in ("low", "high"):
            raise GateError(f"threshold gate has no handle {role!r}")
        low, high = self.low, self.high
        if role == "low":
            low = float(x)
        else:
            high = float(x)
        if low is not None and high is not None and low > high:
            low, high = high, low
        return replace(self, low=low, high=high)

    def scaled(self, factor: float, *,
               about: Optional[Tuple[float, float]] = None) -> "ThresholdGate":
        """Return this threshold resized about a horizontal anchor.

        :param factor: positive scale factor; values above one move every
            finite bound away from the anchor.
        :param about: point whose first coordinate stays fixed, or ``None`` to
            use the threshold's finite centre. A half-open threshold has no
            finite centre and is returned unchanged when this is ``None``.
        :raises GateError: when ``factor`` is not positive.
        """
        _check_factor(factor)
        anchor = about[0] if about is not None else self.centre()[0]
        if anchor is None:
            return self
        return replace(self, low=_scale_bound(self.low, anchor, factor),
                       high=_scale_bound(self.high, anchor, factor))


@dataclass(frozen=True)
class RectGate(Gate):
    """A rectangle on a two-parameter scatter — the quadrant gate.

    Kept as its own shape rather than as a four-vertex polygon so it can hand
    back real :class:`~spacr.selection.RangeFilter` clauses, which a rectangle
    genuinely is and a polygon genuinely is not.

    :param name: unique name by which the hierarchy and filter identify this
        gate.
    :param parent: name of the gate containing this one, or ``None`` for a
        root gate.
    :param x_column: measurement shown on the horizontal axis.
    :param y_column: distinct measurement shown on the vertical axis.
    :param x_low: inclusive horizontal lower bound, or ``None`` when open.
    :param x_high: inclusive horizontal upper bound, or ``None`` when open.
    :param y_low: inclusive vertical lower bound, or ``None`` when open.
    :param y_high: inclusive vertical upper bound, or ``None`` when open.
    """

    x_column: str = ""
    y_column: str = ""
    x_low: Optional[float] = None
    x_high: Optional[float] = None
    y_low: Optional[float] = None
    y_high: Optional[float] = None

    def __post_init__(self) -> None:
        """Normalise the two columns and the four bounds.

        Each ``low``/``high`` pair is swapped into order, so dragging a corner
        past its opposite still yields a rectangle.

        :raises GateError: if either column is blank, if both name the same
            measurement (every point would lie on the diagonal), or if all four
            bounds are ``None``.
        """
        super().__post_init__()
        for name in ("x_column", "y_column"):
            if not str(getattr(self, name)).strip():
                raise GateError(
                    f"rectangle gate {self.name!r} has no {name}; a rectangle "
                    f"is drawn on two measurements")
            object.__setattr__(self, name, str(getattr(self, name)).strip())
        if self.x_column == self.y_column:
            raise GateError(
                f"rectangle gate {self.name!r} is drawn on {self.x_column!r} "
                f"against itself; every point would be on the diagonal")
        for lo_name, hi_name in (("x_low", "x_high"), ("y_low", "y_high")):
            low, high = _ordered(getattr(self, lo_name), getattr(self, hi_name))
            object.__setattr__(self, lo_name,
                               None if low is None else float(low))
            object.__setattr__(self, hi_name,
                               None if high is None else float(high))
        if all(getattr(self, n) is None
               for n in ("x_low", "x_high", "y_low", "y_high")):
            raise GateError(
                f"rectangle gate {self.name!r} has no bounds at all, so it "
                f"selects everything")

    @property
    def kind(self) -> str:
        """The tag a saved rect gate carries.

        :returns: the shape tag.
        """
        return RECTANGLE

    @property
    def columns(self) -> Tuple[str, ...]:
        """The two columns this gate reads: its two axes.

        :returns: the column names, in axis order.
        """
        return (self.x_column, self.y_column)

    def mask(self, frame: pd.DataFrame) -> np.ndarray:
        """Select finite rows inside every bounded side of the rectangle.

        :param frame: measurement table containing both axis columns.
        :returns: boolean mask aligned row-for-row with ``frame``.
        """
        what = f"gate {self.name!r}"
        x = _numeric(frame, self.x_column, what)
        y = _numeric(frame, self.y_column, what)
        keep = np.isfinite(x) & np.isfinite(y)
        for values, low, high in ((x, self.x_low, self.x_high),
                                  (y, self.y_low, self.y_high)):
            if low is not None:
                keep &= values >= low
            if high is not None:
                keep &= values <= high
        return keep

    def range_filters(self) -> Tuple[RangeFilter, ...]:
        """The rectangle as two independent range filters, one per axis.

        A rectangle is exactly the shape that survives being pushed into a
        query, which is why it has this and the curved shapes do not.

        :returns: one filter per axis.
        """
        return (RangeFilter(self.x_column, low=self.x_low, high=self.x_high),
                RangeFilter(self.y_column, low=self.y_low, high=self.y_high))

    def describe(self) -> str:
        """The rectangle's extent on each axis.

        :returns: a one-line description.
        """
        def side(column, low, high):
            """One axis's bound as words, handling either side being open."""
            if low is None:
                return f"{column} ≤ {high:g}"
            if high is None:
                return f"{column} ≥ {low:g}"
            return f"{low:g} ≤ {column} ≤ {high:g}"
        return (f"{side(self.x_column, self.x_low, self.x_high)} and "
                f"{side(self.y_column, self.y_low, self.y_high)}")

    def to_dict(self) -> Dict[str, Any]:
        """This gate as plain data, including every coordinate
        needed to rebuild the shape.

        :returns: a JSON-safe dict.
        """
        return {"kind": RECTANGLE, "name": self.name, "parent": self.parent,
                "x_column": self.x_column, "y_column": self.y_column,
                "x_low": self.x_low, "x_high": self.x_high,
                "y_low": self.y_low, "y_high": self.y_high}

    def thresholds(self) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        """Both sides, whether or not they are currently set."""
        return {self.x_column: (self.x_low, self.x_high),
                self.y_column: (self.y_low, self.y_high)}

    def with_threshold(self, column: str, low: Optional[float],
                    high: Optional[float]) -> "RectGate":
        """Return this gate with replacement bounds on one axis.

        :param column: horizontal or vertical measurement column to change.
        :param low: inclusive lower bound, or ``None`` for an open lower side.
        :param high: inclusive upper bound, or ``None`` for an open upper side.
        :raises GateError: when ``column`` is not one of this rectangle's axes.
        """
        names = _side_names(self, "xy", column)
        return (super().with_threshold(column, low, high) if names is None
                else _with_bounds(self, names, low, high))

    def translated(self, dx: float, dy: float) -> "RectGate":
        """Return a copy shifted along both measurement axes.

        :param dx: displacement in horizontal-axis data units.
        :param dy: displacement in vertical-axis data units.
        """
        return replace(self,
                       x_low=_shift_bound(self.x_low, dx),
                       x_high=_shift_bound(self.x_high, dx),
                       y_low=_shift_bound(self.y_low, dy),
                       y_high=_shift_bound(self.y_high, dy))

    def centre(self) -> Tuple[Optional[float], Optional[float]]:
        """The rectangle's middle.

        :returns: ``(x, y)``.
        """
        def middle(low, high):
            """The midpoint of a bound, or ``None`` when either side is open.

            An open side has no midpoint, and inventing one would put a gate's
            centre somewhere the gate does not reach.
            """
            if low is None or high is None:
                return None
            return (float(low) + float(high)) / 2.0
        return middle(self.x_low, self.x_high), middle(self.y_low, self.y_high)

    def bounds_in(self, view: "View") -> Tuple[float, float, float, float]:
        """The corners as drawn: unbounded sides fall back to the view edge.

        A rectangle open on one side really does extend forever, so it is
        drawn to the edge of the axes. That edge is where its handle goes,
        and pulling it there gives the gate a bound it did not have -- which
        is the only way to close an open side without redrawing the gate.

        :param view: visible ``(x_low, x_high, y_low, y_high)`` axis limits.
        :returns: finite rectangle corners in the same four-value order.
        """
        vx0, vx1, vy0, vy1 = (float(v) for v in view)
        x0 = vx0 if self.x_low is None else float(self.x_low)
        x1 = vx1 if self.x_high is None else float(self.x_high)
        y0 = vy0 if self.y_low is None else float(self.y_low)
        y1 = vy1 if self.y_high is None else float(self.y_high)
        return x0, x1, y0, y1

    def handles(self, view: "View") -> Tuple["Handle", ...]:
        """Return four corner handles and four side midpoints.

        :param view: visible axis limits used for every unbounded side.
        :returns: eight handles whose roles identify the sides they move.
        """
        x0, x1, y0, y1 = self.bounds_in(view)
        xm, ym = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        return (
            Handle(x0, y0, "x_low,y_low", corner=True),
            Handle(x1, y0, "x_high,y_low", corner=True),
            Handle(x0, y1, "x_low,y_high", corner=True),
            Handle(x1, y1, "x_high,y_high", corner=True),
            Handle(x0, ym, "x_low"),
            Handle(x1, ym, "x_high"),
            Handle(xm, y0, "y_low"),
            Handle(xm, y1, "y_high"),
        )

    def with_handle(self, role: str, x: float, y: float) -> "RectGate":
        """Return the rectangle after dragging one side or corner handle.

        :param role: one of the four side names emitted by :meth:`handles`, or
            one horizontal and one vertical side joined by a comma for a
            corner.
        :param x: new horizontal coordinate used by any horizontal role.
        :param y: new vertical coordinate used by any vertical role.
        :raises GateError: when ``role`` names no rectangle handle.
        """
        role = str(role)
        allowed = {
            "x_low", "x_high", "y_low", "y_high",
            "x_low,y_low", "x_high,y_low",
            "x_low,y_high", "x_high,y_high",
        }
        if role not in allowed:
            raise GateError(f"rectangle gate has no handle {role!r}")
        parts = role.split(",")
        values = dict(x_low=self.x_low, x_high=self.x_high,
                      y_low=self.y_low, y_high=self.y_high)
        for part in parts:
            values[part] = float(x) if part.startswith("x_") else float(y)
        for lo, hi in (("x_low", "x_high"), ("y_low", "y_high")):
            a, b = values[lo], values[hi]
            if a is not None and b is not None and a > b:
                values[lo], values[hi] = b, a
        return replace(self, **values)

    def scaled(self, factor: float, *,
               about: Optional[Tuple[float, float]] = None) -> "RectGate":
        """Return this rectangle resized about a fixed data-space point.

        :param factor: positive scale factor; values above one grow the gate.
        :param about: point held fixed, or ``None`` to use the rectangle's
            finite centre independently on each axis. Without an explicit
            point, an axis lacking two finite bounds stays unchanged.
        :raises GateError: when ``factor`` is not positive.
        """
        _check_factor(factor)
        own = self.centre()
        ax = about[0] if about is not None else own[0]
        ay = about[1] if about is not None else own[1]
        return replace(
            self,
            x_low=_scale_bound(self.x_low, ax, factor),
            x_high=_scale_bound(self.x_high, ax, factor),
            y_low=_scale_bound(self.y_low, ay, factor),
            y_high=_scale_bound(self.y_high, ay, factor))


@dataclass(frozen=True)
class PolygonGate(Gate):
    """A closed region on a two-parameter scatter.

    The shape a real population needs: cell clouds are not rectangles, and
    approximating one with a bounding box is how the corner debris gets counted
    as cells.

    :param name: unique name within a :class:`GateSet`, by which the hierarchy
        and the filter clause identify this gate; surrounding whitespace is
        stripped and an empty name raises :class:`GateError`.
    """

    x_column: str = ""
    y_column: str = ""
    vertices: Tuple[Tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        """Normalise the columns and vertices, and reject a polygon with no area.

        A repeated closing vertex is accepted and dropped -- the polygon closes
        itself, and keeping the duplicate would leave an edge of length zero.
        The remaining vertices are checked with the shoelace formula: a zero area
        means they are collinear, which selects nothing and is almost always a
        slipped click.

        :raises GateError: if either column is blank, if both name the same
            measurement, if fewer than three vertices remain, or if the vertices
            enclose no area.
        """
        super().__post_init__()
        for name in ("x_column", "y_column"):
            if not str(getattr(self, name)).strip():
                raise GateError(
                    f"polygon gate {self.name!r} has no {name}; a polygon is "
                    f"drawn on two measurements")
            object.__setattr__(self, name, str(getattr(self, name)).strip())
        if self.x_column == self.y_column:
            raise GateError(
                f"polygon gate {self.name!r} is drawn on {self.x_column!r} "
                f"against itself")
        points = tuple((float(a), float(b)) for a, b in self.vertices)
        if len(points) > 1 and points[0] == points[-1]:
            points = points[:-1]
        if len(points) < 3:
            raise GateError(
                f"polygon gate {self.name!r} has {len(points)} vertices; a "
                f"region needs at least three. Click three points, then close "
                f"the shape")
        xs = np.array([p[0] for p in points], dtype=float)
        ys = np.array([p[1] for p in points], dtype=float)
        area = 0.5 * abs(float(np.dot(xs, np.roll(ys, -1))
                               - np.dot(ys, np.roll(xs, -1))))
        if not area > 0:
            raise GateError(
                f"polygon gate {self.name!r} has no area — its vertices are "
                f"all on one line, so nothing could ever be inside it")
        object.__setattr__(self, "vertices", points)

    @property
    def kind(self) -> str:
        """The tag a saved polygon gate carries.

        :returns: the shape tag.
        """
        return POLYGON

    @property
    def columns(self) -> Tuple[str, ...]:
        """The two columns this gate reads: its two axes.

        :returns: the column names, in axis order.
        """
        return (self.x_column, self.y_column)

    def mask(self, frame: pd.DataFrame) -> np.ndarray:
        """Which rows fall inside the drawn outline.

        :param frame: the measurements to test.
        :returns: a boolean array, one entry per row.
        """
        what = f"gate {self.name!r}"
        x = _numeric(frame, self.x_column, what)
        y = _numeric(frame, self.y_column, what)
        return points_in_polygon(x, y, self.vertices)

    def bounds(self) -> Tuple[float, float, float, float]:
        """``(x_low, x_high, y_low, y_high)`` — for drawing, never for masking."""
        xs = [v[0] for v in self.vertices]
        ys = [v[1] for v in self.vertices]
        return min(xs), max(xs), min(ys), max(ys)

    def describe(self) -> str:
        """The outline's vertex count and the axes it was drawn on.

        :returns: a one-line description.
        """
        return (f"{len(self.vertices)}-sided region on {self.x_column} × "
                f"{self.y_column}")

    def to_dict(self) -> Dict[str, Any]:
        """This gate as plain data, including every coordinate
        needed to rebuild the shape.

        :returns: a JSON-safe dict.
        """
        return {"kind": POLYGON, "name": self.name, "parent": self.parent,
                "x_column": self.x_column, "y_column": self.y_column,
                "vertices": [list(v) for v in self.vertices]}

    def translated(self, dx: float, dy: float) -> "PolygonGate":
        """A copy with every vertex moved by ``(dx, dy)``.

        :param dx: shift along the x axis.
        :param dy: shift along the y axis.
        :returns: the moved copy.
        """
        return replace(self, vertices=tuple(
            (float(x) + dx, float(y) + dy) for x, y in self.vertices))

    def centre(self) -> Tuple[Optional[float], Optional[float]]:
        """The vertex centroid.

        Not the area centroid: for dragging, the vertex mean is stable,
        cheap, and is what the user sees as the middle of the shape. The
        area centroid of a strongly concave polygon can sit outside it,
        which makes a resize look like it moved.
        """
        xs = [float(x) for x, _ in self.vertices]
        ys = [float(y) for _, y in self.vertices]
        return sum(xs) / len(xs), sum(ys) / len(ys)

    def scaled(self, factor: float, *,
               about: Optional[Tuple[float, float]] = None) -> "PolygonGate":
        """A copy grown or shrunk about a point.

        :param factor: multiplier; must be positive.
        :param about: the anchor, defaulting to the gate's own centre.
        :returns: the resized copy.
        """
        _check_factor(factor)
        anchor = about if about is not None else self.centre()
        ax, ay = float(anchor[0]), float(anchor[1])
        return replace(self, vertices=tuple(
            (ax + (float(x) - ax) * factor, ay + (float(y) - ay) * factor)
            for x, y in self.vertices))

    def handles(self, view: "View") -> Tuple["Handle", ...]:
        """One anchor per vertex. A polygon has no sides to pull that are not
        already two vertices, so there are no side handles.

        :param view: visible ``(x_low, x_high, y_low, y_high)`` axis limits;
            not used, because every handle sits on the shape itself.
        """
        return tuple(Handle(float(vx), float(vy), f"vertex:{i}", corner=True)
                     for i, (vx, vy) in enumerate(self.vertices))

    def with_handle(self, role: str, x: float, y: float) -> "PolygonGate":
        """A copy with one vertex moved to ``(x, y)``.

        :param role: which handle, spelled ``vertex:<index>``.
        :param x: the handle's new x.
        :param y: the handle's new y.
        :returns: the edited copy.
        """
        if not str(role).startswith("vertex:"):
            raise GateError(f"polygon gate has no handle {role!r}")
        try:
            index = int(str(role).split(":", 1)[1])
        except ValueError:
            raise GateError(f"polygon gate has no handle {role!r}") from None
        return self.with_vertex(index, float(x), float(y))

    def with_vertex(self, index: int, x: float, y: float) -> "PolygonGate":
        """Move ONE vertex -- the per-vertex drag handle.

        :param index: position of the vertex to move; negative values count
            from the end. An index outside the polygon raises
            :class:`GateError`.
        :param x: the vertex's new horizontal coordinate, in data units.
        :param y: the vertex's new vertical coordinate, in data units.
        :raises GateError: an index outside the polygon, which would
            otherwise silently move a different corner than the one grabbed.
        """
        if not (-len(self.vertices) <= index < len(self.vertices)):
            raise GateError(
                f"polygon {self.name!r} has {len(self.vertices)} vertices; "
                f"there is no vertex {index}")
        points = list(self.vertices)
        points[index] = (float(x), float(y))
        return replace(self, vertices=tuple(points))


@dataclass(frozen=True)
class EllipseGate(Gate):
    """An oval region — the shape a real population usually is.

    A cloud of cells is round-ish and a rectangle around it always takes
    corner debris with it. An ellipse is the cheapest shape that does not,
    and unlike a polygon it is defined by four numbers, so it can be dragged
    out in one gesture and resized without touching vertices.

    A circle is an ellipse with equal radii; there is no separate kind,
    because a "circle" that cannot be squashed is a shape the user has to
    delete and redraw the moment the axes are not comparable — and on a
    scatter of two different measurements they never are.

    :param name: unique name within a :class:`GateSet`, by which the hierarchy
        and the filter clause identify this gate; surrounding whitespace is
        stripped and an empty name raises :class:`GateError`.
    """

    x_column: str = ""
    y_column: str = ""
    x_centre: float = 0.0
    y_centre: float = 0.0
    x_radius: float = 0.0
    y_radius: float = 0.0

    def __post_init__(self) -> None:
        """Normalise the columns, centre and radii.

        :raises GateError: if either column is blank, if both name the same
            measurement, or if either radius is zero or negative -- such an
            ellipse selects nothing.
        """
        super().__post_init__()
        for name in ("x_column", "y_column"):
            if not str(getattr(self, name)).strip():
                raise GateError(
                    f"ellipse gate {self.name!r} has no {name}; an ellipse is "
                    f"drawn on two measurements")
            object.__setattr__(self, name, str(getattr(self, name)).strip())
        if self.x_column == self.y_column:
            raise GateError(
                f"ellipse gate {self.name!r} is drawn on {self.x_column!r} "
                f"against itself")
        for name in ("x_radius", "y_radius"):
            value = float(getattr(self, name))
            if value <= 0:
                raise GateError(
                    f"ellipse gate {self.name!r} has {name}={value!r}; a "
                    f"radius of zero or less selects nothing")
            object.__setattr__(self, name, value)
        for name in ("x_centre", "y_centre"):
            object.__setattr__(self, name, float(getattr(self, name)))

    @property
    def kind(self) -> str:
        """The tag a saved ellipse gate carries.

        :returns: the shape tag.
        """
        return ELLIPSE

    @property
    def columns(self) -> Tuple[str, ...]:
        """The two columns this gate reads: its two axes.

        :returns: the column names, in axis order.
        """
        return (self.x_column, self.y_column)

    def mask(self, frame: pd.DataFrame) -> np.ndarray:
        """Which rows fall inside the region.

        :param frame: the measurements to test.
        :returns: a boolean array, one entry per row.
        """
        x = _numeric(frame, self.x_column, f"ellipse gate {self.name!r}")
        y = _numeric(frame, self.y_column, f"ellipse gate {self.name!r}")
        dx = (x - self.x_centre) / self.x_radius
        dy = (y - self.y_centre) / self.y_radius
        with np.errstate(invalid="ignore"):
            inside = (dx * dx + dy * dy) <= 1.0
        return np.nan_to_num(inside, nan=False).astype(bool)

    def describe(self) -> str:
        """The oval's centre and radii on both axes.

        :returns: a one-line description.
        """
        return (f"{self.x_column}/{self.y_column} within "
                f"({self.x_centre:g}±{self.x_radius:g}, "
                f"{self.y_centre:g}±{self.y_radius:g})")

    def to_dict(self) -> Dict[str, Any]:
        """This gate as plain data, including every coordinate
        needed to rebuild the shape.

        :returns: a JSON-safe dict.
        """
        return {"kind": ELLIPSE, "name": self.name, "parent": self.parent,
                "x_column": self.x_column, "y_column": self.y_column,
                "x_centre": self.x_centre, "y_centre": self.y_centre,
                "x_radius": self.x_radius, "y_radius": self.y_radius}

    def translated(self, dx: float, dy: float) -> "EllipseGate":
        """A copy moved by ``(dx, dy)``.

        :param dx: shift along the x axis.
        :param dy: shift along the y axis.
        :returns: the moved copy.
        """
        return replace(self, x_centre=self.x_centre + float(dx),
                       y_centre=self.y_centre + float(dy))

    def centre(self) -> Tuple[Optional[float], Optional[float]]:
        """The region's middle.

        :returns: ``(x, y)``.
        """
        return self.x_centre, self.y_centre

    def handles(self, view: "View") -> Tuple["Handle", ...]:
        """Four on the axes of the oval, four on its bounding box.

        The axis handles change one radius, the corners change both. Corners
        are placed on the bounding box rather than on the curve because that
        is where the user reaches for them -- the curve at 45 degrees is
        inside the box and feels like a miss.

        :param view: visible ``(x_low, x_high, y_low, y_high)`` axis limits;
            not used, because every handle sits on the shape itself.
        """
        cx, cy = float(self.x_centre), float(self.y_centre)
        rx, ry = float(self.x_radius), float(self.y_radius)
        return (
            Handle(cx - rx, cy, "x_radius"),
            Handle(cx + rx, cy, "x_radius"),
            Handle(cx, cy - ry, "y_radius"),
            Handle(cx, cy + ry, "y_radius"),
            Handle(cx - rx, cy - ry, "x_radius,y_radius", corner=True),
            Handle(cx + rx, cy - ry, "x_radius,y_radius", corner=True),
            Handle(cx - rx, cy + ry, "x_radius,y_radius", corner=True),
            Handle(cx + rx, cy + ry, "x_radius,y_radius", corner=True),
        )

    def with_handle(self, role: str, x: float, y: float) -> "EllipseGate":
        """A copy with one or both radii dragged to ``(x, y)``.

        :param role: ``x_radius``, ``y_radius``, or both comma-separated.
        :param x: the handle's new x.
        :param y: the handle's new y.
        :returns: the resized copy.
        """
        parts = [p for p in str(role).split(",") if p]
        if not parts or any(p not in ("x_radius", "y_radius") for p in parts):
            raise GateError(f"ellipse gate has no handle {role!r}")
        rx, ry = float(self.x_radius), float(self.y_radius)
        if "x_radius" in parts:
            rx = abs(float(x) - float(self.x_centre))
        if "y_radius" in parts:
            ry = abs(float(y) - float(self.y_centre))
        if rx <= 0 or ry <= 0:
            return self
        return replace(self, x_radius=rx, y_radius=ry)

    def scaled(self, factor: float, *,
               about: Optional[Tuple[float, float]] = None) -> "EllipseGate":
        """A copy grown or shrunk about a point.

        :param factor: multiplier; must be positive.
        :param about: the anchor, defaulting to the gate's own centre.
        :returns: the resized copy.
        """
        _check_factor(factor)
        f = float(factor)
        if about is None:
            return replace(self, x_radius=self.x_radius * f,
                           y_radius=self.y_radius * f)
        ax, ay = float(about[0]), float(about[1])
        return replace(
            self,
            x_centre=ax + (self.x_centre - ax) * f,
            y_centre=ay + (self.y_centre - ay) * f,
            x_radius=self.x_radius * f, y_radius=self.y_radius * f)

    @classmethod
    def from_drag(cls, name: str, x_column: str, y_column: str,
                  x0: float, y0: float, x1: float, y1: float,
                  *, parent: Optional[str] = None) -> "EllipseGate":
        """Build the ellipse INSCRIBED in the dragged box.

        Inscribed rather than circumscribed, so the shape ends where the
        pointer did. A user who drags a box expects the shape to touch the
        corner they released at, not to extend past it.

        :param name: the new gate's name.
        :param x_column: measurement on the horizontal axis.
        :param y_column: measurement on the vertical axis.
        :param x0: horizontal coordinate where the drag started, in data units.
        :param y0: vertical coordinate where the drag started.
        :param x1: horizontal coordinate where the drag was released.
        :param y1: vertical coordinate where the drag was released. A drag with
            no extent on an axis gets a radius of ``1e-12`` there.
        """
        return cls(name=name, parent=parent,
                   x_column=x_column, y_column=y_column,
                   x_centre=(float(x0) + float(x1)) / 2.0,
                   y_centre=(float(y0) + float(y1)) / 2.0,
                   x_radius=abs(float(x1) - float(x0)) / 2.0 or 1e-12,
                   y_radius=abs(float(y1) - float(y0)) / 2.0 or 1e-12)


_GATE_CLASSES = {THRESHOLD: ThresholdGate, RECTANGLE: RectGate,
                 POLYGON: PolygonGate, ELLIPSE: EllipseGate}





class ClusterError(GateError):
    """Clustering cannot run, or produced nothing worth gating."""


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Return the hull vertices of ``points``, counter-clockwise.

    Andrew's monotone chain, written out rather than pulled from scipy: this
    module's contract is that importing it is cheap and Qt-free, and a
    scipy.spatial import at gate-drawing time costs more than thirty lines.

    :param points: ``(n, 2)`` array.
    :returns: ``(m, 2)`` array of hull vertices.
    """
    pts = np.unique(points, axis=0)
    if len(pts) <= 2:
        return pts
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]

    def _half(sequence):
        """One monotone half of the hull, by cross product.

        Points that turn the wrong way are popped, which is what leaves only the
        boundary -- run twice, upper and lower, it gives the whole hull.
        """
        out: List[np.ndarray] = []
        for point in sequence:
            while len(out) >= 2:
                (x1, y1), (x2, y2) = out[-2], out[-1]
                cross = ((x2 - x1) * (point[1] - y1)
                         - (y2 - y1) * (point[0] - x1))
                if cross > 0:
                    break
                out.pop()
            out.append(point)
        return out

    lower = _half(pts)
    upper = _half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


@dataclass(frozen=True)
class BoxGate(Gate):
    """A rectangular region in THREE measurements.

    What a gate is in the volume. It is not a polygon with depth bolted on:
    a shape dragged on a rotated projection has no well-defined extent along
    the axis pointing at the viewer, so any attempt to read one off invents a
    number. Three ranges say exactly what is meant and read the same from
    every angle.

    A box whose z range is unbounded is a RECTANGLE extended through the
    volume, which is what a 2D gate already is when seen in 3D -- so the two
    agree rather than being different answers to the same question.

    :param name: unique name within a :class:`GateSet`, by which the hierarchy
        and the filter clause identify this gate; surrounding whitespace is
        stripped and an empty name raises :class:`GateError`.
    """

    x_column: str = ""
    y_column: str = ""
    z_column: str = ""
    x_low: Optional[float] = None
    x_high: Optional[float] = None
    y_low: Optional[float] = None
    y_high: Optional[float] = None
    z_low: Optional[float] = None
    z_high: Optional[float] = None

    def __post_init__(self) -> None:
        """Normalise the three columns and swap any inverted bound pair.

        Unlike the 2-D gates this does not require a bound to be set: a box with
        open faces is a legitimate slab through the cube.

        :raises GateError: if any of the three columns is blank.
        """
        super().__post_init__()
        for name in ("x_column", "y_column", "z_column"):
            if not str(getattr(self, name)).strip():
                raise GateError(
                    f"box gate {self.name!r} has no {name}; a box is drawn on "
                    f"three measurements")
            object.__setattr__(self, name, str(getattr(self, name)).strip())
        for low, high in (("x_low", "x_high"), ("y_low", "y_high"),
                          ("z_low", "z_high")):
            a, b = getattr(self, low), getattr(self, high)
            if a is not None and b is not None and a > b:
                object.__setattr__(self, low, b)
                object.__setattr__(self, high, a)

    @property
    def kind(self) -> str:
        """The tag a saved box gate carries.

        :returns: the shape tag.
        """
        return BOX

    @property
    def columns(self) -> Tuple[str, ...]:
        """The three columns this gate reads: its three axes.

        :returns: the column names, in axis order.
        """
        return (self.x_column, self.y_column, self.z_column)

    def mask(self, frame: pd.DataFrame) -> np.ndarray:
        """Which rows fall inside the region.

        :param frame: the measurements to test.
        :returns: a boolean array, one entry per row.
        """
        what = f"gate {self.name!r}"
        keep = np.ones(len(frame), dtype=bool)
        for column, low, high in (
                (self.x_column, self.x_low, self.x_high),
                (self.y_column, self.y_low, self.y_high),
                (self.z_column, self.z_low, self.z_high)):
            values = _numeric(frame, column, what)
            keep &= np.isfinite(values)
            if low is not None:
                keep &= values >= low
            if high is not None:
                keep &= values <= high
        return keep

    def range_filters(self) -> Tuple[RangeFilter, ...]:
        """The box as three independent range filters, one per axis.

        A box is the three-dimensional shape that survives being pushed into
        a query; the curved solids beside it do not.

        :returns: one filter per bounded axis.
        """
        out = []
        for column, low, high in (
                (self.x_column, self.x_low, self.x_high),
                (self.y_column, self.y_low, self.y_high),
                (self.z_column, self.z_low, self.z_high)):
            if low is not None or high is not None:
                out.append(RangeFilter(column=column, low=low, high=high))
        return tuple(out)

    def describe(self) -> str:
        """Each of the three axes' bounds, with open sides said as such.

        :returns: a one-line description.
        """
        def side(column, low, high):
            """One axis's bound as words, handling either side being open."""
            if low is None and high is None:
                return f"any {column}"
            if low is None:
                return f"{column} ≤ {high:g}"
            if high is None:
                return f"{column} ≥ {low:g}"
            return f"{low:g} ≤ {column} ≤ {high:g}"
        return " and ".join(
            side(c, lo, hi) for c, lo, hi in (
                (self.x_column, self.x_low, self.x_high),
                (self.y_column, self.y_low, self.y_high),
                (self.z_column, self.z_low, self.z_high)))

    def to_dict(self) -> Dict[str, Any]:
        """This gate as plain data, including every coordinate
        needed to rebuild the shape.

        :returns: a JSON-safe dict.
        """
        return {"kind": BOX, "name": self.name, "parent": self.parent,
                "x_column": self.x_column, "y_column": self.y_column,
                "z_column": self.z_column,
                "x_low": self.x_low, "x_high": self.x_high,
                "y_low": self.y_low, "y_high": self.y_high,
                "z_low": self.z_low, "z_high": self.z_high}

    def translated(self, dx: float, dy: float) -> "BoxGate":
        """A copy moved by ``(dx, dy)``.

        :param dx: shift along the x axis.
        :param dy: shift along the y axis.
        :returns: the moved copy.
        """
        return replace(self,
                       x_low=_shift_bound(self.x_low, dx),
                       x_high=_shift_bound(self.x_high, dx),
                       y_low=_shift_bound(self.y_low, dy),
                       y_high=_shift_bound(self.y_high, dy))

    def centre(self) -> Tuple[Optional[float], Optional[float]]:
        """The region's middle.

        :returns: ``(x, y)``.
        """
        return (_midpoint(self.x_low, self.x_high),
                _midpoint(self.y_low, self.y_high))

    def scaled(self, factor: float, *,
               about: Optional[Tuple[float, float]] = None) -> "BoxGate":
        """A copy grown or shrunk about a point.

        :param factor: multiplier; must be positive.
        :param about: the anchor, defaulting to the gate's own centre.
        :returns: the resized copy.
        """
        _check_factor(factor)
        cx, cy = about if about is not None else self.centre()
        return replace(self,
                       x_low=_scale_bound(self.x_low, cx, factor),
                       x_high=_scale_bound(self.x_high, cx, factor),
                       y_low=_scale_bound(self.y_low, cy, factor),
                       y_high=_scale_bound(self.y_high, cy, factor))

    def thresholds(self) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        """All three sides, whether or not they are currently set."""
        return {self.x_column: (self.x_low, self.x_high),
                self.y_column: (self.y_low, self.y_high),
                self.z_column: (self.z_low, self.z_high)}

    def with_threshold(self, column: str, low: Optional[float],
                    high: Optional[float]) -> "BoxGate":
        """Any of the three sides, by name.

        :param column: one of the box's three columns; any other column raises
            :class:`GateError`.
        :param low: lower bound, or ``None`` to leave that side open. The two
            bounds are swapped if given in reverse.
        :param high: upper bound, or ``None`` to leave that side open.
        """
        names = _side_names(self, "xyz", column)
        return (super().with_threshold(column, low, high) if names is None
                else _with_bounds(self, names, low, high))

    def to_rect(self) -> "RectGate":
        """The box seen from the front: its x and y, ignoring depth.

        What the 2D editor shows and edits. Its handles, its drag and its
        outline then all work unchanged, and the depth the 2D view cannot
        express is retained rather than silently reset.
        """
        return RectGate(name=self.name, parent=self.parent,
                        x_column=self.x_column, y_column=self.y_column,
                        x_low=self.x_low, x_high=self.x_high,
                        y_low=self.y_low, y_high=self.y_high)

    def with_handle(self, role: str, x: float, y: float) -> "BoxGate":
        """Pulled by the flat view's anchors, and still a box.

        The 2D editor draws and grabs a box as :meth:`to_rect`, so the roles
        it offers are a RECTANGLE's -- ``'x_low,y_low'`` and the rest. The
        inherited :meth:`Gate.with_handle` knows nothing of them and refused
        every one with ``GateError: BoxGate has no handle 'x_low'``, which
        the canvas swallowed: the corners were drawn, they could be grabbed,
        and pulling them did nothing.

        Applying the pull to the front rectangle and taking its bounds keeps
        the depth this view cannot express, rather than replacing the box
        with the rectangle drawn for it and silently dropping the z range the
        user set in the volume.

        :param role: a handle role from :meth:`Gate.handles`, as offered for
            the front rectangle.
        :param x: the new x, in data units.
        :param y: the new y, in data units.
        :returns: a new box with the pulled x/y bounds and this box's depth.
        """
        pulled = self.to_rect().with_handle(role, x, y)
        return replace(self, x_low=pulled.x_low, x_high=pulled.x_high,
                       y_low=pulled.y_low, y_high=pulled.y_high)

    @classmethod
    def from_limits(cls, name: str, columns: Sequence[str],
                    limits: Sequence[Tuple[float, float]], *,
                    parent: Optional[str] = None) -> "BoxGate":
        """A box enclosing what is currently in view.

        How a gate is made in the volume: frame a population by spinning and
        zooming, then keep what you framed. The view is already the gesture --
        asking the user to also drag a shape on a rotated projection would be
        asking them to aim at something that is not flat.

        :param name: the new gate's name.
        :param columns: the x, y and z measurements, in that order; only the
            first three are used.
        :param limits: one ``(low, high)`` range per column, in the same order;
            only the first three are used. Fewer than three columns or ranges
            raise :class:`GateError`.
        """
        if len(columns) < 3 or len(limits) < 3:
            raise GateError(
                "a box gate needs three measurements and three ranges")
        (x0, x1), (y0, y1), (z0, z1) = limits[:3]
        return cls(name=name, parent=parent,
                   x_column=columns[0], y_column=columns[1],
                   z_column=columns[2],
                   x_low=float(x0), x_high=float(x1),
                   y_low=float(y0), y_high=float(y1),
                   z_low=float(z0), z_high=float(z1))


_GATE_CLASSES[BOX] = BoxGate


@dataclass(frozen=True)
class CylinderGate(Gate):
    """An oval drawn on one plane of the volume, extended along the third.

    The cylinder. The user draws in 2D on the plane they chose
    -- which is the only place a drag has a well-defined meaning -- and the
    shape is extended along the axis pointing out of it.

    THE PLANE IS NAMED BY ITS COLUMNS, not by a string. ``u_column`` and
    ``v_column`` are the two the oval is drawn on and ``axis_column`` is the
    normal; that says which of XY / XZ / YZ was the anchor without a second
    field that could disagree with the columns. It also reads the same from
    every camera angle, which is the principle :class:`BoxGate` states: a
    shape dragged on a rotated projection has no well-defined extent along
    the axis pointing at the viewer, so any attempt to read one off invents
    a number.

    AN UNBOUNDED AXIS IS THE DEFAULT AND THAT IS A DECISION, not an
    accident. A cylinder with no bound along its normal means exactly what
    the 2D ellipse on that plane already meant, so drawing one in 3D and
    drawing one in 2D agree; narrowing it is then an explicit act rather
    than something the user has to undo.

    :param name: unique name within a :class:`GateSet`, by which the hierarchy
        and the filter clause identify this gate; surrounding whitespace is
        stripped and an empty name raises :class:`GateError`.
    """

    u_column: str = ""
    v_column: str = ""
    axis_column: str = ""
    u_centre: float = 0.0
    v_centre: float = 0.0
    u_radius: float = 0.0
    v_radius: float = 0.0
    axis_low: Optional[float] = None
    axis_high: Optional[float] = None

    def __post_init__(self) -> None:
        """Normalise the plane columns, the axis column, the radii and the extent.

        A negative radius is taken as its absolute value, and the axis bounds are
        swapped into order.

        :raises GateError: if any column is blank, or if the plane and its axis
            do not name three different measurements.
        """
        super().__post_init__()
        for name in ("u_column", "v_column", "axis_column"):
            value = str(getattr(self, name)).strip()
            if not value:
                raise GateError(
                    f"cylinder gate {self.name!r} has no {name}; a cylinder "
                    f"is drawn on a plane and extended along the third "
                    f"measurement")
            object.__setattr__(self, name, value)
        if len({self.u_column, self.v_column, self.axis_column}) != 3:
            raise GateError(
                f"cylinder gate {self.name!r} names the same measurement "
                f"twice; the plane and its normal have to be three different "
                f"measurements")
        for name in ("u_radius", "v_radius"):
            if float(getattr(self, name)) < 0:
                object.__setattr__(self, name, abs(float(getattr(self, name))))
        low, high = _ordered(self.axis_low, self.axis_high)
        object.__setattr__(self, "axis_low", low)
        object.__setattr__(self, "axis_high", high)

    @property
    def kind(self) -> str:
        """The tag a saved cylinder gate carries.

        :returns: the shape tag.
        """
        return CYLINDER

    @property
    def columns(self) -> Tuple[str, ...]:
        """The three columns this gate reads: its two radial axes and its height axis.

        :returns: the column names, in axis order.
        """
        return (self.u_column, self.v_column, self.axis_column)

    def mask(self, frame: pd.DataFrame) -> np.ndarray:
        """Which rows fall inside the region.

        :param frame: the measurements to test.
        :returns: a boolean array, one entry per row.
        """
        what = f"gate {self.name!r}"
        u = _numeric(frame, self.u_column, what)
        v = _numeric(frame, self.v_column, what)
        axis = _numeric(frame, self.axis_column, what)
        keep = np.isfinite(u) & np.isfinite(v) & np.isfinite(axis)
        if not self.u_radius or not self.v_radius:
            return np.zeros(len(frame), dtype=bool)
        with np.errstate(invalid="ignore"):
            inside = (((u - self.u_centre) / self.u_radius) ** 2
                      + ((v - self.v_centre) / self.v_radius) ** 2) <= 1.0
        keep &= inside
        if self.axis_low is not None:
            keep &= axis >= self.axis_low
        if self.axis_high is not None:
            keep &= axis <= self.axis_high
        return keep

    def range_filters(self) -> Tuple[RangeFilter, ...]:
        """Only the normal, and only when it is bounded.

        The oval is not a conjunction of ranges -- the same reason
        :class:`PolygonGate` returns nothing -- so offering a bounding box
        for it would quietly include the corners. The axis bound IS a range
        and is exact, so it is given.
        """
        if self.axis_low is None and self.axis_high is None:
            return ()
        return (RangeFilter(column=self.axis_column, low=self.axis_low,
                            high=self.axis_high),)

    def describe(self) -> str:
        """The circular base and the height axis's bounds.

        :returns: a one-line description.
        """
        oval = (f"oval on {self.u_column}/{self.v_column} at "
                f"({self.u_centre:g}, {self.v_centre:g}) "
                f"± ({self.u_radius:g}, {self.v_radius:g})")
        if self.axis_low is None and self.axis_high is None:
            return f"{oval}, any {self.axis_column}"
        if self.axis_low is None:
            return f"{oval}, {self.axis_column} ≤ {self.axis_high:g}"
        if self.axis_high is None:
            return f"{oval}, {self.axis_column} ≥ {self.axis_low:g}"
        return (f"{oval}, {self.axis_low:g} ≤ {self.axis_column} "
                f"≤ {self.axis_high:g}")

    def to_dict(self) -> Dict[str, Any]:
        """This gate as plain data, including every coordinate
        needed to rebuild the shape.

        :returns: a JSON-safe dict.
        """
        return {"kind": CYLINDER, "name": self.name, "parent": self.parent,
                "u_column": self.u_column, "v_column": self.v_column,
                "axis_column": self.axis_column,
                "u_centre": self.u_centre, "v_centre": self.v_centre,
                "u_radius": self.u_radius, "v_radius": self.v_radius,
                "axis_low": self.axis_low, "axis_high": self.axis_high}

    def translated(self, dx: float, dy: float) -> "CylinderGate":
        """A copy moved by ``(dx, dy)``.

        :param dx: shift along the x axis.
        :param dy: shift along the y axis.
        :returns: the moved copy.
        """
        return replace(self, u_centre=self.u_centre + float(dx),
                       v_centre=self.v_centre + float(dy))

    def centre(self) -> Tuple[Optional[float], Optional[float]]:
        """The region's middle.

        :returns: ``(x, y)``.
        """
        return (self.u_centre, self.v_centre)

    def scaled(self, factor: float, *,
               about: Optional[Tuple[float, float]] = None) -> "CylinderGate":
        """A copy grown or shrunk about a point.

        :param factor: multiplier; must be positive.
        :param about: the anchor, defaulting to the gate's own centre.
        :returns: the resized copy.
        """
        _check_factor(factor)
        cu, cv = about if about is not None else self.centre()
        return replace(
            self,
            u_centre=cu + (self.u_centre - cu) * factor,
            v_centre=cv + (self.v_centre - cv) * factor,
            u_radius=self.u_radius * factor,
            v_radius=self.v_radius * factor)

    def thresholds(self) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        """The normal, ALWAYS -- even when it is currently unbounded.

        `range_filters` answers "what does this gate filter on"; an unbounded
        normal filters on nothing and is rightly absent there. This answers
        "what can the user set", and an axis they cannot see in the panel is
        an axis they cannot bound -- which is the whole of point 4.
        """
        return {self.axis_column: (self.axis_low, self.axis_high)}

    def with_threshold(self, column: str, low: Optional[float],
                    high: Optional[float]) -> "Gate":
        """Bound the NORMAL. The oval/polygon is not a range and is not one.

        This is how the user bounds the cylinder's height, which is what point 4
        of the design asks for.

        :param column: must be :attr:`axis_column`, the cylinder's normal; any
            other column raises :class:`GateError`.
        :param low: lower bound, or ``None`` to leave that side open. The two
            bounds are swapped if given in reverse.
        :param high: upper bound, or ``None`` to leave that side open.
        """
        if column != self.axis_column:
            return super().with_threshold(column, low, high)
        return _with_bounds(self, ("axis_low", "axis_high"), low, high)

    def to_ellipse(self) -> "EllipseGate":
        """The cylinder seen down its own axis: the oval that was drawn.

        The same service :meth:`BoxGate.to_rect` provides -- the 2D editor's
        handles, drag and outline all work on this unchanged, and the extent
        along the normal that a 2D view cannot express is left alone rather
        than silently reset.
        """
        return EllipseGate(name=self.name, parent=self.parent,
                           x_column=self.u_column, y_column=self.v_column,
                           x_centre=self.u_centre, y_centre=self.v_centre,
                           x_radius=self.u_radius, y_radius=self.v_radius)

    @classmethod
    def from_ellipse(cls, ellipse: "EllipseGate", axis_column: str, *,
                     axis_low: Optional[float] = None,
                     axis_high: Optional[float] = None) -> "CylinderGate":
        """Extrude a drawn oval along ``axis_column``.

        This is what "translated to 3 dims when the gate is generated"
        means: the drawing stays 2D and reuses the existing geometry, and
        the third dimension is added at the end.

        :param ellipse: the drawn oval; its name, parent, columns, centre and
            radii become the cylinder's cross-section.
        :param axis_column: the measurement the oval is extended along.
        """
        return cls(name=ellipse.name, parent=ellipse.parent,
                   u_column=ellipse.x_column, v_column=ellipse.y_column,
                   axis_column=axis_column,
                   u_centre=ellipse.x_centre, v_centre=ellipse.y_centre,
                   u_radius=ellipse.x_radius, v_radius=ellipse.y_radius,
                   axis_low=axis_low, axis_high=axis_high)


@dataclass(frozen=True)
class PrismGate(Gate):
    """A polygon drawn on one plane of the volume, extended along the third.

    The prism, and the sibling of :class:`CylinderGate` in
    every respect -- the plane is named by its columns, the normal is
    unbounded by default so it agrees with the 2D polygon, and the drawing
    stays 2D.

    :param name: unique name within a :class:`GateSet`, by which the hierarchy
        and the filter clause identify this gate; surrounding whitespace is
        stripped and an empty name raises :class:`GateError`.
    """

    u_column: str = ""
    v_column: str = ""
    axis_column: str = ""
    vertices: Tuple[Tuple[float, float], ...] = ()
    axis_low: Optional[float] = None
    axis_high: Optional[float] = None

    def __post_init__(self) -> None:
        """Normalise the plane columns, the axis column, the footprint and extent.

        :raises GateError: if any column is blank, if the plane and its axis do
            not name three different measurements, or if the footprint has fewer
            than three vertices.
        """
        super().__post_init__()
        for name in ("u_column", "v_column", "axis_column"):
            value = str(getattr(self, name)).strip()
            if not value:
                raise GateError(
                    f"prism gate {self.name!r} has no {name}; a prism is "
                    f"drawn on a plane and extended along the third "
                    f"measurement")
            object.__setattr__(self, name, value)
        if len({self.u_column, self.v_column, self.axis_column}) != 3:
            raise GateError(
                f"prism gate {self.name!r} names the same measurement twice; "
                f"the plane and its normal have to be three different "
                f"measurements")
        vertices = tuple((float(a), float(b)) for a, b in self.vertices)
        if len(vertices) < 3:
            raise GateError(
                f"prism gate {self.name!r} has {len(vertices)} vertices; a "
                f"polygon needs at least three")
        object.__setattr__(self, "vertices", vertices)
        low, high = _ordered(self.axis_low, self.axis_high)
        object.__setattr__(self, "axis_low", low)
        object.__setattr__(self, "axis_high", high)

    @property
    def kind(self) -> str:
        """The tag a saved prism gate carries.

        :returns: the shape tag.
        """
        return PRISM

    @property
    def columns(self) -> Tuple[str, ...]:
        """The three columns this gate reads: its base axes and its height axis.

        :returns: the column names, in axis order.
        """
        return (self.u_column, self.v_column, self.axis_column)

    def mask(self, frame: pd.DataFrame) -> np.ndarray:
        """Which rows fall inside the region.

        :param frame: the measurements to test.
        :returns: a boolean array, one entry per row.
        """
        what = f"gate {self.name!r}"
        u = _numeric(frame, self.u_column, what)
        v = _numeric(frame, self.v_column, what)
        axis = _numeric(frame, self.axis_column, what)
        keep = points_in_polygon(u, v, self.vertices)
        keep &= np.isfinite(axis)
        if self.axis_low is not None:
            keep &= axis >= self.axis_low
        if self.axis_high is not None:
            keep &= axis <= self.axis_high
        return keep

    def range_filters(self) -> Tuple[RangeFilter, ...]:
        """The normal only -- see :meth:`CylinderGate.range_filters`."""
        if self.axis_low is None and self.axis_high is None:
            return ()
        return (RangeFilter(column=self.axis_column, low=self.axis_low,
                            high=self.axis_high),)

    def describe(self) -> str:
        """The base outline and the height axis's bounds.

        :returns: a one-line description.
        """
        shape = (f"{len(self.vertices)}-sided polygon on "
                 f"{self.u_column}/{self.v_column}")
        if self.axis_low is None and self.axis_high is None:
            return f"{shape}, any {self.axis_column}"
        if self.axis_low is None:
            return f"{shape}, {self.axis_column} ≤ {self.axis_high:g}"
        if self.axis_high is None:
            return f"{shape}, {self.axis_column} ≥ {self.axis_low:g}"
        return (f"{shape}, {self.axis_low:g} ≤ {self.axis_column} "
                f"≤ {self.axis_high:g}")

    def to_dict(self) -> Dict[str, Any]:
        """This gate as plain data, including every coordinate
        needed to rebuild the shape.

        :returns: a JSON-safe dict.
        """
        return {"kind": PRISM, "name": self.name, "parent": self.parent,
                "u_column": self.u_column, "v_column": self.v_column,
                "axis_column": self.axis_column,
                "vertices": [list(v) for v in self.vertices],
                "axis_low": self.axis_low, "axis_high": self.axis_high}

    def translated(self, dx: float, dy: float) -> "PrismGate":
        """A copy moved by ``(dx, dy)``.

        :param dx: shift along the x axis.
        :param dy: shift along the y axis.
        :returns: the moved copy.
        """
        return replace(self, vertices=tuple(
            (u + float(dx), v + float(dy)) for u, v in self.vertices))

    def centre(self) -> Tuple[Optional[float], Optional[float]]:
        """The region's middle.

        :returns: ``(x, y)``.
        """
        array = np.asarray(self.vertices, dtype=float)
        return (float(array[:, 0].mean()), float(array[:, 1].mean()))

    def scaled(self, factor: float, *,
               about: Optional[Tuple[float, float]] = None) -> "PrismGate":
        """A copy grown or shrunk about a point.

        :param factor: multiplier; must be positive.
        :param about: the anchor, defaulting to the gate's own centre.
        :returns: the resized copy.
        """
        _check_factor(factor)
        cu, cv = about if about is not None else self.centre()
        return replace(self, vertices=tuple(
            (cu + (u - cu) * factor, cv + (v - cv) * factor)
            for u, v in self.vertices))

    def thresholds(self) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        """The normal, always -- see :meth:`CylinderGate.bounds`."""
        return {self.axis_column: (self.axis_low, self.axis_high)}

    def with_threshold(self, column: str, low: Optional[float],
                    high: Optional[float]) -> "Gate":
        """Bound the NORMAL. The oval/polygon is not a range and is not one.

        This is how the user bounds the prism's height, which is what point 4
        of the design asks for.

        :param column: must be :attr:`axis_column`, the prism's normal; any
            other column raises :class:`GateError`.
        :param low: lower bound, or ``None`` to leave that side open. The two
            bounds are swapped if given in reverse.
        :param high: upper bound, or ``None`` to leave that side open.
        """
        if column != self.axis_column:
            return super().with_threshold(column, low, high)
        return _with_bounds(self, ("axis_low", "axis_high"), low, high)

    def to_polygon(self) -> "PolygonGate":
        """The prism seen down its own axis -- see
        :meth:`CylinderGate.to_ellipse`."""
        return PolygonGate(name=self.name, parent=self.parent,
                           x_column=self.u_column, y_column=self.v_column,
                           vertices=self.vertices)

    @classmethod
    def from_polygon(cls, polygon: "PolygonGate", axis_column: str, *,
                     axis_low: Optional[float] = None,
                     axis_high: Optional[float] = None) -> "PrismGate":
        """Extrude a drawn polygon along ``axis_column``.

        :param polygon: the drawn polygon; its name, parent, columns and
            vertices become the prism's cross-section.
        :param axis_column: the measurement the polygon is extended along.
        """
        return cls(name=polygon.name, parent=polygon.parent,
                   u_column=polygon.x_column, v_column=polygon.y_column,
                   axis_column=axis_column, vertices=polygon.vertices,
                   axis_low=axis_low, axis_high=axis_high)


_GATE_CLASSES[CYLINDER] = CylinderGate
_GATE_CLASSES[PRISM] = PrismGate


@dataclass(frozen=True)
class ViewGate(Gate):
    """A shape drawn on the 3D view, extended through it along the line of sight.

    The projected lasso. The user turns the volume to whatever angle
    separates a population, then draws around it on the screen; the gate is
    every object whose PROJECTION on that view falls inside the outline --
    the outline swept straight back through the volume, whatever the angle.
    Unlike :class:`PrismGate` nothing about it is tied to one of the three
    axis planes.

    THE VIEW IS PART OF THE GATE. An outline on the screen means nothing
    without the camera it was drawn through, so the gate carries the camera
    as ``projection``: a 4 x 4 matrix taking a measurement ``(x, y, z, 1)``
    to homogeneous view coordinates ``(sx, sy, depth, sw)``, scaled so that
    ``sw`` is positive in front of the camera. The outline lives in
    ``(sx / sw, sy / sw)``. Rows one, two and four are the whole of what
    :meth:`mask` needs, so re-applying a saved gate needs no plotting library
    and gives the same answer on any machine; the depth row only lets the
    outline be drawn back into the volume from another angle.

    ``view`` and ``limits`` record the camera angles ``(elev, azim, roll)``
    and the axis limits the outline was drawn at, so the view can be
    described and shown again. They are not read by :meth:`mask`.

    :param name: the gate's unique name within its saved gate set.
    """

    x_column: str = ""
    y_column: str = ""
    z_column: str = ""
    projection: Tuple[Tuple[float, float, float, float], ...] = ()
    vertices: Tuple[Tuple[float, float], ...] = ()
    view: Tuple[float, ...] = ()
    limits: Tuple[Tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        """Normalise the columns, the camera and the outline.

        :raises GateError: blank or repeated columns, a projection that is not
            four finite rows of four, or an outline of fewer than three
            vertices.
        """
        super().__post_init__()
        for name in ("x_column", "y_column", "z_column"):
            value = str(getattr(self, name)).strip()
            if not value:
                raise GateError(
                    f"view gate {self.name!r} has no {name}; a view gate "
                    f"reads three measurements")
            object.__setattr__(self, name, value)
        if len({self.x_column, self.y_column, self.z_column}) != 3:
            raise GateError(
                f"view gate {self.name!r} names the same measurement twice")
        try:
            matrix = np.asarray(self.projection, dtype=float)
        except (TypeError, ValueError):
            matrix = np.zeros((0,))
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise GateError(
                f"view gate {self.name!r} needs its camera as four rows of "
                f"four numbers; without it the outline has no meaning")
        object.__setattr__(self, "projection",
                           tuple(tuple(float(v) for v in row)
                                 for row in matrix))
        vertices = tuple((float(a), float(b)) for a, b in self.vertices)
        if len(vertices) < 3:
            raise GateError(
                f"view gate {self.name!r} has {len(vertices)} vertices; an "
                f"outline needs at least three")
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "view",
                           tuple(float(v) for v in (self.view or ())))
        object.__setattr__(self, "limits", tuple(
            (float(lo), float(hi)) for lo, hi in (self.limits or ())))

    @property
    def kind(self) -> str:
        """The tag a saved view gate carries.

        :returns: the shape tag.
        """
        return VIEW_LASSO

    @property
    def columns(self) -> Tuple[str, ...]:
        """The three measurements the gate reads.

        :returns: ``(x, y, z)``.
        """
        return (self.x_column, self.y_column, self.z_column)

    def project(self, x, y, z) -> Tuple[np.ndarray, np.ndarray]:
        """Where measurements land on the view the gate was drawn on.

        :param x: each object's measurement along the first data axis.
        :param y: each object's measurement along the second data axis.
        :param z: each object's measurement along the third data axis.
        :returns: ``(sx, sy)``; NaN wherever a measurement is missing or the
            point is at or behind the camera.
        """
        matrix = np.asarray(self.projection, dtype=float)
        points = np.column_stack([np.asarray(x, float), np.asarray(y, float),
                                  np.asarray(z, float),
                                  np.ones(len(np.asarray(x)))])
        view = points @ matrix.T
        with np.errstate(divide="ignore", invalid="ignore"):
            sx = view[:, 0] / view[:, 3]
            sy = view[:, 1] / view[:, 3]
        behind = ~(view[:, 3] > 0)
        sx[behind] = np.nan
        sy[behind] = np.nan
        return sx, sy

    def mask(self, frame: pd.DataFrame) -> np.ndarray:
        """Which rows project inside the outline.

        :param frame: the measurements to test.
        :returns: a boolean array, one entry per row.
        """
        what = f"gate {self.name!r}"
        x = _numeric(frame, self.x_column, what)
        y = _numeric(frame, self.y_column, what)
        z = _numeric(frame, self.z_column, what)
        sx, sy = self.project(x, y, z)
        return points_in_polygon(sx, sy, self.vertices)

    def describe(self) -> str:
        """The outline, its three measurements and the angle it was drawn at.

        :returns: a one-line description.
        """
        text = (f"{len(self.vertices)}-point outline through the view of "
                f"{self.x_column}/{self.y_column}/{self.z_column}")
        if len(self.view) >= 2:
            text += (f" (elevation {self.view[0]:.0f}°, azimuth "
                     f"{self.view[1]:.0f}°)")
        return text

    def to_dict(self) -> Dict[str, Any]:
        """This gate as plain data, camera included.

        :returns: a JSON-safe dict.
        """
        return {"kind": VIEW_LASSO, "name": self.name, "parent": self.parent,
                "x_column": self.x_column, "y_column": self.y_column,
                "z_column": self.z_column,
                "projection": [list(row) for row in self.projection],
                "vertices": [list(v) for v in self.vertices],
                "view": list(self.view),
                "limits": [list(pair) for pair in self.limits]}

    def translated(self, dx: float, dy: float) -> "ViewGate":
        """A copy with the outline moved on its own view.

        :param dx: shift along the view's horizontal, in view coordinates.
        :param dy: shift along its vertical.
        :returns: the moved copy.
        """
        return replace(self, vertices=tuple(
            (a + float(dx), b + float(dy)) for a, b in self.vertices))

    def centre(self) -> Tuple[Optional[float], Optional[float]]:
        """The outline's middle, in view coordinates.

        :returns: ``(sx, sy)``.
        """
        array = np.asarray(self.vertices, dtype=float)
        return (float(array[:, 0].mean()), float(array[:, 1].mean()))

    def scaled(self, factor: float, *,
               about: Optional[Tuple[float, float]] = None) -> "ViewGate":
        """A copy with the outline grown or shrunk on its own view.

        :param factor: multiplier; must be positive.
        :param about: the anchor, defaulting to the outline's centre.
        :returns: the resized copy.
        """
        _check_factor(factor)
        cx, cy = about if about is not None else self.centre()
        return replace(self, vertices=tuple(
            (cx + (a - cx) * factor, cy + (b - cy) * factor)
            for a, b in self.vertices))


_GATE_CLASSES[VIEW_LASSO] = ViewGate

#: An axis-aligned ellipsoid in three measurements.
_ELLIPSOID = "ellipsoid"


@dataclass(frozen=True)
class _EllipsoidGate(Gate):
    """An axis-aligned ellipsoid in three measurements.

    The rounded sibling of :class:`BoxGate`: a centre and a radius on each of
    the three columns, read the same from every camera angle. A row is inside
    when its scaled distance from the centre is at most one.

    :param name: unique name within a :class:`GateSet`.
    """

    x_column: str = ""
    y_column: str = ""
    z_column: str = ""
    x_centre: float = 0.0
    y_centre: float = 0.0
    z_centre: float = 0.0
    x_radius: float = 0.0
    y_radius: float = 0.0
    z_radius: float = 0.0

    def __post_init__(self) -> None:
        """Normalise the three columns and take each radius as its size.

        :raises GateError: if a column is blank or two columns repeat.
        """
        super().__post_init__()
        for name in ("x_column", "y_column", "z_column"):
            value = str(getattr(self, name)).strip()
            if not value:
                raise GateError(
                    f"ellipsoid gate {self.name!r} has no {name}; an "
                    f"ellipsoid is drawn on three measurements")
            object.__setattr__(self, name, value)
        if len({self.x_column, self.y_column, self.z_column}) != 3:
            raise GateError(
                f"ellipsoid gate {self.name!r} names the same measurement "
                f"twice")
        for name in ("x_radius", "y_radius", "z_radius"):
            object.__setattr__(self, name, abs(float(getattr(self, name))))

    @property
    def kind(self) -> str:
        """The tag a saved ellipsoid gate carries."""
        return _ELLIPSOID

    @property
    def columns(self) -> Tuple[str, ...]:
        """The three columns this gate reads, in axis order."""
        return (self.x_column, self.y_column, self.z_column)

    def mask(self, frame: pd.DataFrame) -> np.ndarray:
        """Which rows fall inside the ellipsoid.

        :param frame: the measurements to test.
        :returns: a boolean array, one entry per row.
        """
        what = f"gate {self.name!r}"
        radii = (self.x_radius, self.y_radius, self.z_radius)
        if not all(radii):
            return np.zeros(len(frame), dtype=bool)
        total = np.zeros(len(frame), dtype=float)
        keep = np.ones(len(frame), dtype=bool)
        for column, centre, radius in zip(
                self.columns, (self.x_centre, self.y_centre, self.z_centre),
                radii):
            values = _numeric(frame, column, what)
            keep &= np.isfinite(values)
            with np.errstate(invalid="ignore"):
                total = total + ((values - centre) / radius) ** 2
        with np.errstate(invalid="ignore"):
            return keep & (total <= 1.0)

    def describe(self) -> str:
        """The centre and radii as one line.

        :returns: a one-line description.
        """
        return (f"ellipsoid on {self.x_column}/{self.y_column}/"
                f"{self.z_column} at ({self.x_centre:g}, {self.y_centre:g}, "
                f"{self.z_centre:g}) ± ({self.x_radius:g}, "
                f"{self.y_radius:g}, {self.z_radius:g})")

    def to_dict(self) -> Dict[str, Any]:
        """This gate as plain data.

        :returns: a JSON-safe dict.
        """
        return {"kind": _ELLIPSOID, "name": self.name, "parent": self.parent,
                "x_column": self.x_column, "y_column": self.y_column,
                "z_column": self.z_column,
                "x_centre": self.x_centre, "y_centre": self.y_centre,
                "z_centre": self.z_centre,
                "x_radius": self.x_radius, "y_radius": self.y_radius,
                "z_radius": self.z_radius}

    def translated(self, dx: float, dy: float) -> "_EllipsoidGate":
        """A copy moved by ``(dx, dy)`` on x and y.

        :param dx: shift along the x column.
        :param dy: shift along the y column.
        :returns: the moved copy.
        """
        return replace(self, x_centre=self.x_centre + float(dx),
                       y_centre=self.y_centre + float(dy))

    def centre(self) -> Tuple[Optional[float], Optional[float]]:
        """The middle on x and y.

        :returns: ``(x, y)``.
        """
        return (self.x_centre, self.y_centre)

    def scaled(self, factor: float, *,
               about: Optional[Tuple[float, float]] = None
               ) -> "_EllipsoidGate":
        """A copy grown or shrunk about its centre on all three axes.

        :param factor: multiplier; must be positive.
        :param about: the x/y anchor, defaulting to the centre.
        :returns: the resized copy.
        """
        _check_factor(factor)
        cx, cy = about if about is not None else self.centre()
        return replace(
            self,
            x_centre=cx + (self.x_centre - cx) * factor,
            y_centre=cy + (self.y_centre - cy) * factor,
            x_radius=self.x_radius * factor, y_radius=self.y_radius * factor,
            z_radius=self.z_radius * factor)


_GATE_CLASSES[_ELLIPSOID] = _EllipsoidGate

def _validate_edited_polygon(vertices) -> None:
    """Refuse nonfinite, collapsed or crossing outlines before an anchor commit."""
    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise GateError(tr("An edited outline needs at least three finite points."))
    spans = np.ptp(points, axis=0)
    if np.any(spans <= 0) or len(np.unique(points, axis=0)) != len(points):
        raise GateError(tr("An edited outline must have distinct points and nonzero area."))
    points = (points - points.min(axis=0)) / spans
    def cross(u, v):
        """The normalized signed planar area of two edge vectors."""
        return float(u[0] * v[1] - u[1] * v[0])
    area = sum(cross(points[i], points[(i + 1) % len(points)]) for i in range(len(points)))
    if abs(area) <= 1e-12:
        raise GateError(tr("An edited outline must have nonzero area."))
    for i in range(len(points)):
        a, b = points[i], points[(i + 1) % len(points)]
        for j in range(i + 1, len(points)):
            if j == i + 1 or (i == 0 and j == len(points) - 1):
                continue
            c, d = points[j], points[(j + 1) % len(points)]
            if np.any(np.maximum(a, b) < np.minimum(c, d) - 1e-10) or np.any(np.maximum(c, d) < np.minimum(a, b) - 1e-10):
                continue
            first = [cross(b - a, p - a) for p in (c, d)]
            second = [cross(d - c, p - c) for p in (a, b)]
            if min(first) <= 1e-10 and max(first) >= -1e-10 and min(second) <= 1e-10 and max(second) >= -1e-10:
                raise GateError(tr("Edited outline edges must not cross or overlap."))


def _triangulate_volume_cap(footprint):
    """Triangulate a simple counterclockwise polygon without filling its concavities."""
    points = np.asarray(footprint, dtype=float)
    spans = np.ptp(points, axis=0)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all() or np.any(spans <= 0):
        raise GateError(tr("The volume footprint must have finite nonzero extent on both axes."))
    points = (points - points.min(axis=0)) / spans
    pending = list(range(len(points)))
    triangles = []
    def turn(a, b, c):
        """The oriented planar area of one candidate triangle."""
        u, v = points[b] - points[a], points[c] - points[a]
        return float(u[0] * v[1] - u[1] * v[0])
    while len(pending) > 3:
        for position, b in enumerate(pending):
            a, c = pending[position - 1], pending[(position + 1) % len(pending)]
            if turn(a, b, c) <= 1e-12:
                continue
            others = [i for i in pending if i not in (a, b, c)]
            if any(turn(a, b, i) >= -1e-12 and turn(b, c, i) >= -1e-12 and turn(c, a, i) >= -1e-12 for i in others):
                continue
            triangles.append((a, b, c))
            pending.pop(position)
            break
        else:
            raise GateError(tr("The volume footprint must be a simple nondegenerate polygon."))
    triangles.append(tuple(pending))
    return triangles


def _mesh_shared_vertex(point, vertex, tolerance):
    """Preserve the original norm near tolerance; shortcut only zero/far deltas."""
    delta = point - vertex
    if len(delta) not in (2, 3):
        return np.linalg.norm(delta) <= tolerance
    a, b = float(delta[0]), float(delta[1])
    c = float(delta[2]) if len(delta) == 3 else 0.
    if a == b == c == 0:
        return True
    margin = 100 * tolerance
    if abs(a) > margin or abs(b) > margin or abs(c) > margin:
        return False
    return np.linalg.norm(delta) <= tolerance


def _mesh_triangle_contact(first, second, common, _basis=None) -> bool:
    """Reject triangle contact beyond vertices or edges shared by topology."""
    tolerance = 1e-10
    if _basis is None:
        n1 = np.cross(first[1] - first[0], first[2] - first[0])
        n2 = np.cross(second[1] - second[0], second[2] - second[0])
    else:
        n1, n2 = _basis[0][0], _basis[1][0]
    coplanar = np.max(np.abs((second - first[0]) @ n1)) <= tolerance * (np.linalg.norm(n1) if _basis is None else _basis[0][1])
    if coplanar:
        axis = int(np.argmax(np.abs(n1)))
        a, b = np.delete(first, axis, axis=1), np.delete(second, axis, axis=1)
        def cross(u, v):
            """The signed area of two planar vectors."""
            return float(u[0] * v[1] - u[1] * v[0])
        common_flat = np.delete(np.asarray(common).reshape(-1, 3), axis, axis=1)
        for left, right in ((a, b), (b, a)):
            for point in left:
                if any(_mesh_shared_vertex(point, vertex, tolerance) for vertex in common_flat):
                    continue
                signs = [cross(right[(i + 1) % 3] - right[i], point - right[i]) for i in range(3)]
                if min(signs) >= -tolerance or max(signs) <= tolerance:
                    return True
        for i in range(3):
            for j in range(3):
                p, r = a[i], a[(i + 1) % 3] - a[i]
                q, s = b[j], b[(j + 1) % 3] - b[j]
                denominator = cross(r, s)
                if abs(denominator) > tolerance:
                    t, u = cross(q - p, s) / denominator, cross(q - p, r) / denominator
                    if tolerance < t < 1 - tolerance and tolerance < u < 1 - tolerance:
                        return True
        return False
    for index, (triangle, other, normal) in enumerate(((first, second, n2), (second, first, n1))):
        if _basis is None:
            normal_norm = np.linalg.norm(normal)
            u, v = other[1] - other[0], other[2] - other[0]
            uu, uv, vv = float(u @ u), float(u @ v), float(v @ v)
            determinant = float(normal @ normal)
        else:
            _, normal_norm, u, v, uu, uv, vv, determinant = _basis[1 - index]
        for i in range(3):
            start, end = triangle[i], triangle[(i + 1) % 3]
            edge = end - start
            denominator = float(edge @ normal)
            if abs(denominator) <= tolerance * normal_norm:
                continue
            t = float((other[0] - start) @ normal) / denominator
            if t < -tolerance or t > 1 + tolerance:
                continue
            point = start + t * edge
            if any(_mesh_shared_vertex(point, vertex, tolerance) for vertex in common):
                continue
            w = point - other[0]
            wu, wv = float(w @ u), float(w @ v)
            s, r = (vv * wu - uv * wv) / determinant, (uu * wv - uv * wu) / determinant
            if s >= -tolerance and r >= -tolerance and s + r <= 1 + tolerance:
                return True
    return False


def _validate_volume_mesh(vertices, faces) -> None:
    """Require a finite connected closed orientable boundary without crossings."""
    from ...cancellation import current_token

    token = current_token()
    if token is not None:
        token.checkpoint()
    if len(vertices) < 4 or len(vertices) > 8192 or len(faces) > 16384:
        raise GateError(tr("An editable volume needs 4 to 8192 vertices and at most 16384 triangles."))
    if not np.isfinite(vertices).all() or len(np.unique(vertices, axis=0)) != len(vertices):
        raise GateError(tr("Volume vertices must be finite and distinct."))
    span = np.ptp(vertices, axis=0)
    if np.any(span <= 0):
        raise GateError(tr("A volume must have nonzero extent on all three axes."))
    points = (vertices - vertices.min(axis=0)) / span
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.min() < 0 or faces.max() >= len(points):
        raise GateError(tr("Every volume triangle must name three existing vertices."))
    triangles = points[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    if np.any(np.linalg.norm(normals, axis=1) <= 1e-12):
        raise GateError(tr("Volume triangles must not collapse."))
    edges = {}
    for index, face in enumerate(faces):
        if token is not None:
            token.checkpoint()
        for a, b in zip(face, np.roll(face, -1)):
            edges.setdefault(tuple(sorted((int(a), int(b)))), []).append((index, int(a), int(b)))
    if any(len(items) != 2 or items[0][1:] != items[1][1:][::-1] for items in edges.values()):
        raise GateError(tr("Volume surfaces must form one closed consistently oriented mesh."))
    neighbours = {i: set() for i in range(len(faces))}
    for items in edges.values():
        a, b = items[0][0], items[1][0]
        neighbours[a].add(b)
        neighbours[b].add(a)
    visited, pending = set(), [0]
    while pending:
        index = pending.pop()
        if index not in visited:
            visited.add(index)
            pending.extend(neighbours[index] - visited)
    if len(visited) != len(faces) or len(set(faces.ravel())) != len(points):
        raise GateError(tr("Volume surfaces must be connected and use every vertex."))
    volume = np.einsum('ij,ij->i', triangles[:, 0], normals).sum() / 6
    if abs(float(volume)) <= 1e-12:
        raise GateError(tr("The volume must enclose a nonzero region."))
    bases = []
    for index, triangle in enumerate(triangles):
        if token is not None:
            token.checkpoint()
        u, v = triangle[1] - triangle[0], triangle[2] - triangle[0]
        normal = normals[index]
        bases.append((normal, np.linalg.norm(normal), u, v,
                      float(u @ u), float(u @ v), float(v @ v), float(normal @ normal)))
    face_sets = [set(face) for face in faces]
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    for i, triangle in enumerate(triangles):
        if token is not None:
            token.checkpoint()
        candidates = np.flatnonzero((high[i, 0] >= low[i + 1:, 0] - 1e-10) & (high[i + 1:, 0] >= low[i, 0] - 1e-10)) + i + 1
        candidates = candidates[np.all(high[i] >= low[candidates] - 1e-10, axis=1) & np.all(high[candidates] >= low[i] - 1e-10, axis=1)]
        for j in candidates:
            if token is not None:
                token.checkpoint()
            shared = face_sets[i] & face_sets[j]
            if len(shared) == 3 or _mesh_triangle_contact(triangle, triangles[j], points[list(shared)], _basis=(bases[i], bases[j])):
                raise GateError(tr("Volume surfaces must not intersect or overlap."))


def _triangle_basis(triangle, normal):
    """The per-triangle terms :func:`_mesh_triangle_contact` reuses."""
    u, v = triangle[1] - triangle[0], triangle[2] - triangle[0]
    return (normal, np.linalg.norm(normal), u, v,
            float(u @ u), float(u @ v), float(v @ v), float(normal @ normal))


def _validate_moved_triangles(vertices, faces, moved) -> None:
    """Check the triangles an edit moved, the way :func:`_validate_volume_mesh` checks them all.

    Moving vertices or inserting an anchor keeps the boundary closed,
    connected and consistently oriented, so only what a move can break is
    checked here: finite distinct vertices, nonzero extent and enclosed
    volume, and no moved triangle collapsing, crossing or overlapping any
    other triangle. The work grows with the moved part of the boundary, not
    with the whole of it, which is what lets a drag be checked on every move;
    the edit that is kept is still validated whole.

    :param vertices: ``(N, 3)`` edited vertices.
    :param faces: ``(M, 3)`` triangles indexing them.
    :param moved: indices of the triangles that have a moved vertex.
    :raises GateError: with the same reasons as :func:`_validate_volume_mesh`.
    """
    if not np.isfinite(vertices).all() or len(np.unique(vertices, axis=0)) != len(vertices):
        raise GateError(tr("Volume vertices must be finite and distinct."))
    span = np.ptp(vertices, axis=0)
    if np.any(span <= 0):
        raise GateError(tr("A volume must have nonzero extent on all three axes."))
    points = (vertices - vertices.min(axis=0)) / span
    triangles = points[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    moved = np.asarray(moved, dtype=int)
    if np.any(np.linalg.norm(normals[moved], axis=1) <= 1e-12):
        raise GateError(tr("Volume triangles must not collapse."))
    if abs(float(np.einsum('ij,ij->i', triangles[:, 0], normals).sum() / 6)) <= 1e-12:
        raise GateError(tr("The volume must enclose a nonzero region."))
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    bases = {}
    checked = set()
    for i in moved.tolist():
        candidates = np.flatnonzero(np.all(high[i] >= low - 1e-10, axis=1) & np.all(high >= low[i] - 1e-10, axis=1))
        for j in candidates.tolist():
            pair = (min(i, j), max(i, j))
            if i == j or pair in checked:
                continue
            checked.add(pair)
            first, second = pair
            for index in pair:
                if index not in bases:
                    bases[index] = _triangle_basis(triangles[index], normals[index])
            shared = set(faces[first].tolist()) & set(faces[second].tolist())
            if len(shared) == 3 or _mesh_triangle_contact(triangles[first], triangles[second], points[sorted(shared)], _basis=(bases[first], bases[second])):
                raise GateError(tr("Volume surfaces must not intersect or overlap."))


@dataclass(frozen=True)
class VolumeAnchor:
    """A boundary point and its stable barycentric editing role.

    :param point: coordinates in the gate's three-column order.
    :param role: canonical vertex/edge/triangle weights consumed by edits.
    """

    point: Tuple[float, float, float]
    role: str


@dataclass(frozen=True)
class EditableVolumeGate(Gate):
    """A closed editable piecewise-linear volume used by both drawing and gating.

    :param name: unique gate name used by the gating hierarchy.
    :param parent: optional parent gate restricting this volume's membership.
    :param x_column: measurement along the first data axis.
    :param y_column: measurement along the second data axis.
    :param z_column: measurement along the third data axis.
    :param vertices: finite distinct three-dimensional boundary coordinates.
    :param faces: consistently oriented triangles indexing shared vertices.
    :param surface_groups: selectable surface identifier for each triangle;
        triangles in one group move together. Empty assigns one group per triangle.
    """

    x_column: str = ""
    y_column: str = ""
    z_column: str = ""
    vertices: Tuple[Tuple[float, float, float], ...] = ()
    faces: Tuple[Tuple[int, int, int], ...] = ()
    surface_groups: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Freeze and validate every coordinate, boundary connection and surface."""
        super().__post_init__()
        columns = tuple(str(getattr(self, name)).strip() for name in ('x_column', 'y_column', 'z_column'))
        if not all(columns) or len(set(columns)) != 3:
            raise GateError(tr("An editable volume requires three distinct measurement columns."))
        for name, value in zip(('x_column', 'y_column', 'z_column'), columns):
            object.__setattr__(self, name, value)
        try:
            vertices = np.asarray(self.vertices, dtype=float)
            raw_faces = np.asarray(self.faces)
            faces = np.asarray(self.faces, dtype=int)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.array_equal(raw_faces, faces):
                raise ValueError
            _validate_volume_mesh(vertices, faces)
            groups = tuple(self.surface_groups) or tuple(range(len(faces)))
            if len(groups) != len(faces) or any(not isinstance(g, (int, np.integer)) or g < 0 for g in groups):
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            if isinstance(exc, GateError):
                raise
            raise GateError(tr("Volume coordinates, triangles and surface groups are invalid.")) from exc
        object.__setattr__(self, 'vertices', tuple(tuple(float(v) for v in row) for row in vertices))
        object.__setattr__(self, 'faces', tuple(tuple(int(v) for v in row) for row in faces))
        object.__setattr__(self, 'surface_groups', tuple(int(g) for g in groups))

    @property
    def kind(self) -> str:
        """The persisted editable-volume tag."""
        return 'editable_volume'

    @property
    def columns(self) -> Tuple[str, str, str]:
        """The measurement columns matching every vertex coordinate."""
        return self.x_column, self.y_column, self.z_column

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the exact mesh, grouped surfaces and gate hierarchy."""
        return {'kind': self.kind, 'name': self.name, 'parent': self.parent,
                'x_column': self.x_column, 'y_column': self.y_column, 'z_column': self.z_column,
                'vertices': self.vertices, 'faces': self.faces, 'surface_groups': self.surface_groups}

    def describe(self) -> str:
        """Describe the measurements and the actual editable boundary size."""
        return tr("{x} × {y} × {z}: {count} volume anchors", x=self.x_column, y=self.y_column, z=self.z_column, count=len(self.vertices))

    def centre(self) -> Tuple[float, float]:
        """Return the first two components of the vertex centroid for flat tools."""
        centre = np.mean(self.vertices, axis=0)
        return float(centre[0]), float(centre[1])

    def translated(self, dx: float, dy: float) -> 'EditableVolumeGate':
        """Move the first two axes while preserving depth and all shared vertices.

        :param dx: first-axis displacement in measurement units.
        :param dy: second-axis displacement in measurement units.
        """
        return self.moved_vertices(range(len(self.vertices)), (dx, dy, 0.0))

    def scaled(self, factor: float, *, about=None) -> 'EditableVolumeGate':
        """Scale all three dimensions about the centroid or a supplied flat anchor.

        :param factor: positive finite scale factor.
        :param about: optional first/second-axis centre; depth uses its centroid.
        """
        factor = float(factor)
        if not np.isfinite(factor) or factor <= 0:
            raise GateError(tr("A volume scale must be positive and finite."))
        points = np.asarray(self.vertices)
        centre = points.mean(axis=0)
        if about is not None:
            centre[:2] = about
        return replace(self, vertices=tuple(map(tuple, centre + (points - centre) * factor)))

    def moved_vertices(self, indices, delta) -> 'EditableVolumeGate':
        """Displace each selected shared vertex once and validate the new boundary.

        :param indices: vertex indices; repeated indices are deduplicated.
        :param delta: displacement along each of the three data axes.
        :raises GateError: on invalid indices, nonfinite motion or invalid geometry.
        """
        return replace(self, vertices=tuple(map(tuple, self._moved_points(indices, delta))))

    def _moved_points(self, indices, delta) -> np.ndarray:
        """The vertices with the selected ones displaced, checked but not validated as a mesh.

        :param indices: vertex indices; repeated indices are deduplicated.
        :param delta: displacement along each of the three data axes.
        :returns: an ``(N, 3)`` array of the moved vertices.
        :raises GateError: on invalid indices or nonfinite motion.
        """
        raw_indices = np.asarray(sorted(set(indices)))
        try:
            selected = raw_indices.astype(int)
        except (ValueError, TypeError, OverflowError) as exc:
            raise GateError(tr("Volume vertex indices must be integers.")) from exc
        if not np.array_equal(raw_indices, selected):
            raise GateError(tr("Volume vertex indices must be integers."))
        movement = np.asarray(delta, dtype=float)
        if movement.shape != (3,) or not np.isfinite(movement).all() or np.any(selected < 0) or np.any(selected >= len(self.vertices)):
            raise GateError(tr("Volume motion needs existing vertices and a finite three-axis displacement."))
        points = np.asarray(self.vertices).copy()
        points[selected] += movement
        return points

    def _surface_vertices(self, groups) -> set:
        """Every vertex of the selected surfaces.

        :param groups: existing surface identifiers; repetitions have no effect.
        :raises GateError: when a surface does not exist.
        """
        selected = set(groups)
        if not selected <= set(self.surface_groups):
            raise GateError(tr("A selected volume surface does not exist."))
        return {i for face, group in zip(self.faces, self.surface_groups) if group in selected for i in face}

    def moved_surfaces(self, groups, delta) -> 'EditableVolumeGate':
        """Move selected surfaces and their shared anchors once, maintaining connectivity.

        :param groups: existing surface identifiers; repetitions have no effect.
        :param delta: displacement in the three measurement dimensions.
        """
        return self.moved_vertices(self._surface_vertices(groups), delta)

    def _preview_problem(self, vertices, faces) -> Optional[str]:
        """Why a previewed edit of this boundary would be refused, or None.

        Only the triangles with a moved or inserted vertex are checked, see
        :func:`_validate_moved_triangles`; the edit that is kept is validated
        whole when it is made.

        :param vertices: the previewed vertices, this boundary's first.
        :param faces: the previewed triangles.
        :returns: the reason, or None when the moved part is sound.
        """
        vertices = np.asarray(vertices, dtype=float)
        faces = np.asarray(faces, dtype=int)
        original = np.asarray(self.vertices, dtype=float)
        moved = np.ones(len(vertices), dtype=bool)
        moved[:len(original)] = np.any(vertices[:len(original)] != original, axis=1)
        try:
            _validate_moved_triangles(vertices, faces, np.flatnonzero(moved[faces].any(axis=1)))
        except GateError as exc:
            return str(exc)
        return None

    def _preview_surfaces(self, groups, delta) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The boundary :meth:`moved_surfaces` would make, without validating it.

        For drawing a drag while it is in progress only: the boundary may
        cross itself, and only :meth:`moved_surfaces` decides whether the
        edit is kept.

        :param groups: existing surface identifiers; repetitions have no effect.
        :param delta: displacement in the three measurement dimensions.
        :returns: ``(vertices, faces, surface_groups)`` arrays.
        """
        points = self._moved_points(self._surface_vertices(groups), delta)
        return points, np.asarray(self.faces, dtype=int), np.asarray(self.surface_groups, dtype=int)

    @classmethod
    def from_gate(cls, gate: Gate, limits=None, *, segments: int = 32,
                  depth_steps: int = 4) -> 'EditableVolumeGate':
        """Make a shared boundary for a box, cylinder, prism, ellipsoid or view gate.

        Curved surfaces become an explicitly piecewise-linear boundary when
        edited; the original analytic gate remains unchanged until commit.

        :param gate: the existing three-dimensional gate and its hierarchy.
        :param limits: finite axis bounds used only for an unbounded original
            side or a view gate's finite depth, in ``gate.columns`` order.
            Omitting required bounds is refused. A view gate is bounded at the
            nearest and farthest projected depths of these limits when edited.
        :param segments: circumference samples for curved shapes, 8 to 128.
        :param depth_steps: evenly spaced axial intervals, 1 to 16.
        :returns: the closed volume with shared selectable surfaces.
        """
        if isinstance(gate, cls):
            return gate
        segments, depth_steps = int(segments), int(depth_steps)
        if not 8 <= segments <= 128 or not 1 <= depth_steps <= 16:
            raise GateError(tr("Volume sampling needs 8 to 128 circumference samples and 1 to 16 depth intervals."))
        columns = gate.columns
        if len(columns) != 3:
            raise GateError(tr("Only a three-dimensional gate can become an editable volume."))
        bounds = tuple(limits) if limits is not None else ()
        def bound(value, axis, side):
            """Resolve one explicit bound without inventing an unseen extent."""
            if value is not None:
                return float(value)
            if len(bounds) != 3:
                raise GateError(tr("An unbounded gate needs explicit finite view limits before editing its volume."))
            return float(bounds[axis][side])
        vertices, faces, groups = [], [], []
        if isinstance(gate, BoxGate):
            pairs = [(bound(getattr(gate, f'{prefix}_low'), axis, 0), bound(getattr(gate, f'{prefix}_high'), axis, 1)) for axis, prefix in enumerate(('x', 'y', 'z'))]
            vertices = [(x, y, z) for z in pairs[2] for y in pairs[1] for x in pairs[0]]
            quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
            for group, (a, b, c, d) in enumerate(quads):
                faces.extend([(a, b, c), (a, c, d)])
                groups.extend([group, group])
        elif isinstance(gate, (CylinderGate, PrismGate)):
            if isinstance(gate, CylinderGate):
                theta = np.linspace(0, 2 * np.pi, segments, endpoint=False)
                footprint = [(gate.u_centre + gate.u_radius * float(np.cos(t)), gate.v_centre + gate.v_radius * float(np.sin(t))) for t in theta]
            else:
                footprint = list(gate.vertices)
            planar = np.asarray(footprint, dtype=float)
            spans = np.ptp(planar, axis=0)
            if np.any(spans <= 0) or not np.isfinite(planar).all():
                raise GateError(tr("The volume footprint must have finite nonzero extent on both axes."))
            planar = (planar - planar.min(axis=0)) / spans
            area = sum(planar[i][0] * planar[(i + 1) % len(footprint)][1] - planar[(i + 1) % len(footprint)][0] * planar[i][1] for i in range(len(footprint)))
            if area < 0:
                footprint.reverse()
            cap = _triangulate_volume_cap(footprint)
            count = len(footprint)
            heights = np.linspace(bound(gate.axis_low, 2, 0), bound(gate.axis_high, 2, 1), depth_steps + 1)
            vertices = [(u, v, float(z)) for z in heights for u, v in footprint]
            for layer in range(depth_steps):
                for i in range(count):
                    a, b = layer * count + i, layer * count + (i + 1) % count
                    faces.extend([(a, b, b + count), (a, b + count, a + count)])
                    groups.extend([layer * count + i] * 2)
            for triangle in cap:
                faces.append(tuple(reversed(triangle)))
                groups.append(depth_steps * count)
                faces.append(tuple(i + depth_steps * count for i in triangle))
                groups.append(depth_steps * count + 1)
        elif isinstance(gate, _EllipsoidGate):
            centre = np.asarray([gate.x_centre, gate.y_centre, gate.z_centre])
            radii = np.asarray([gate.x_radius, gate.y_radius, gate.z_radius])
            vertices = [tuple(centre + radii * (0, 0, -1))]
            for z in np.linspace(-1, 1, depth_steps + 3)[1:-1]:
                radial = np.sqrt(1 - z * z)
                for angle in np.linspace(0, 2 * np.pi, segments, endpoint=False):
                    vertices.append(tuple(centre + radii * (radial * np.cos(angle), radial * np.sin(angle), z)))
            top = len(vertices)
            vertices.append(tuple(centre + radii * (0, 0, 1)))
            rings = depth_steps + 1
            for i in range(segments):
                j = (i + 1) % segments
                faces.extend([(0, 1 + j, 1 + i), (top, 1 + (rings - 1) * segments + i, 1 + (rings - 1) * segments + j)])
                groups.extend([0, 1])
            for layer in range(rings - 1):
                for i in range(segments):
                    a, b = 1 + layer * segments + i, 1 + layer * segments + (i + 1) % segments
                    faces.extend([(a, b, b + segments), (a, b + segments, a + segments)])
                    groups.extend([2 + layer * segments + i] * 2)
        elif isinstance(gate, ViewGate):
            if len(bounds) != 3 or np.asarray(bounds).shape != (3, 2) or not np.isfinite(bounds).all() or any(hi <= lo for lo, hi in bounds):
                raise GateError(tr("A view-drawn volume needs finite increasing view limits before editing."))
            matrix = np.asarray(gate.projection, dtype=float)
            corners = np.asarray([(x, y, z, 1.) for x in bounds[0] for y in bounds[1] for z in bounds[2]])
            projected = corners @ matrix.T
            if np.any(projected[:, 3] <= 0):
                raise GateError(tr("The editable view volume must remain in front of its camera."))
            depths = projected[:, 2] / projected[:, 3]
            if not np.isfinite(depths).all() or np.ptp(depths) <= 0:
                raise GateError(tr("The view camera has no finite editable depth."))
            footprint = list(gate.vertices)
            _validate_edited_polygon(footprint)
            planar = np.asarray(footprint)
            if sum(planar[i, 0] * planar[(i + 1) % len(planar), 1] - planar[(i + 1) % len(planar), 0] * planar[i, 1] for i in range(len(planar))) < 0:
                footprint.reverse()
            cap = _triangulate_volume_cap(footprint)
            rings = []
            for depth in (float(depths.min()), float(depths.max())):
                ring = []
                for x, y in footprint:
                    system = np.vstack((matrix[0] - x * matrix[3], matrix[1] - y * matrix[3], matrix[2] - depth * matrix[3]))
                    try:
                        point = np.linalg.solve(system[:, :3], -system[:, 3])
                    except np.linalg.LinAlgError as exc:
                        raise GateError(tr("The view camera cannot resolve an editable volume boundary.")) from exc
                    if not np.isfinite(point).all() or matrix[3] @ np.append(point, 1.) <= 0:
                        raise GateError(tr("The editable view boundary must stay finite and in front of its camera."))
                    ring.append(point)
                rings.append(np.asarray(ring))
            count = len(footprint)
            vertices = [tuple(point) for fraction in np.linspace(0, 1, depth_steps + 1) for point in rings[0] + fraction * (rings[1] - rings[0])]
            for layer in range(depth_steps):
                for i in range(count):
                    a, b = layer * count + i, layer * count + (i + 1) % count
                    faces.extend([(a, b, b + count), (a, b + count, a + count)])
                    groups.extend([layer * count + i] * 2)
            for triangle in cap:
                faces.extend([tuple(reversed(triangle)), tuple(i + depth_steps * count for i in triangle)])
                groups.extend([depth_steps * count, depth_steps * count + 1])
        else:
            raise GateError(tr("This gate has no supported finite editable volume boundary."))
        return cls(name=gate.name, parent=gate.parent, x_column=columns[0],
                   y_column=columns[1], z_column=columns[2], vertices=tuple(vertices),
                   faces=tuple(faces), surface_groups=tuple(groups))

    def anchors(self, density: int = 2) -> Tuple[VolumeAnchor, ...]:
        """Sample every surface and edge with uniformly spaced barycentric anchors.

        Density changes only visible editing handles, never scientific geometry.
        Shared edges and vertices expose one canonical handle.

        :param density: subdivisions per triangle edge, 1 to 8.
        :returns: unique anchors in deterministic surface order.
        """
        density = int(density)
        if not 1 <= density <= 8:
            raise GateError(tr("Anchor density must be between 1 and 8."))
        points = np.asarray(self.vertices)
        anchors = {}
        for face in self.faces:
            for a in range(density + 1):
                for b in range(density + 1 - a):
                    weights = sorted((int(index), weight) for index, weight in zip(face, (a, b, density - a - b)) if weight)
                    divisor = int(np.gcd.reduce([weight for _, weight in weights]))
                    weights = [(index, weight // divisor) for index, weight in weights]
                    role = 'anchor:' + ','.join(f'{index}:{weight}' for index, weight in weights)
                    if role not in anchors:
                        point = sum(points[index] * weight for index, weight in weights) / sum(weight for _, weight in weights)
                        anchors[role] = VolumeAnchor(tuple(float(v) for v in point), role)
        return tuple(anchors.values())

    def with_anchor(self, role: str, point) -> 'EditableVolumeGate':
        """Move an existing vertex or insert and move an edge/surface anchor.

        Inserting an edge anchor splits every incident triangle together, so no
        crack appears between surfaces. Repeated editing never changes columns.

        :param role: canonical role returned by :meth:`anchors`.
        :param point: target coordinate in the three measurement dimensions.
        :raises GateError: invalid roles, nonfinite targets or invalid deformations.
        """
        indices, delta, inserted = self._anchor_edit(role, point)
        if inserted is None:
            return self.moved_vertices(indices, delta)
        vertices, faces, groups = inserted
        return replace(self, vertices=tuple(vertices), faces=tuple(faces), surface_groups=tuple(groups))

    def _preview_anchor(self, role: str, point) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The boundary :meth:`with_anchor` would make, without validating it.

        For drawing a drag while it is in progress only: the boundary may
        cross itself, and only :meth:`with_anchor` decides whether the edit
        is kept.

        :param role: canonical role returned by :meth:`anchors`.
        :param point: target coordinate in the three measurement dimensions.
        :returns: ``(vertices, faces, surface_groups)`` arrays.
        :raises GateError: invalid roles or nonfinite targets.
        """
        indices, delta, inserted = self._anchor_edit(role, point)
        if inserted is None:
            return (self._moved_points(indices, delta), np.asarray(self.faces, dtype=int),
                    np.asarray(self.surface_groups, dtype=int))
        vertices, faces, groups = inserted
        return np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int), np.asarray(groups, dtype=int)

    def _anchor_edit(self, role: str, point):
        """Check an anchor edit and work out what it changes.

        :param role: canonical role returned by :meth:`anchors`.
        :param point: target coordinate in the three measurement dimensions.
        :returns: ``(indices, delta, None)`` when the anchor is a vertex, or
            ``(None, None, (vertices, faces, groups))`` when it is inserted.
        :raises GateError: invalid roles or nonfinite targets.
        """
        try:
            if not role.startswith('anchor:'):
                raise ValueError
            weights = [tuple(map(int, item.split(':'))) for item in role[7:].split(',')]
            indices = {index for index, weight in weights}
            if len(indices) != len(weights) or not 1 <= len(weights) <= 3 or any(index < 0 or index >= len(self.vertices) or weight <= 0 for index, weight in weights):
                raise ValueError
            if not any(indices <= set(face) for face in self.faces):
                raise ValueError
        except (ValueError, TypeError) as exc:
            raise GateError(tr("The selected volume anchor does not exist.")) from exc
        target = np.asarray(point, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise GateError(tr("A volume anchor needs three finite coordinates."))
        if len(weights) == 1:
            old = self.vertices[weights[0][0]]
            return indices, target - old, None
        vertices = list(self.vertices) + [tuple(target)]
        new_index = len(self.vertices)
        faces, groups = [], []
        for face, group in zip(self.faces, self.surface_groups):
            if not indices <= set(face):
                faces.append(face)
                groups.append(group)
                continue
            if len(weights) == 3:
                additions = [(face[i], face[(i + 1) % 3], new_index) for i in range(3)]
            else:
                position = next(i for i in range(3) if {face[i], face[(i + 1) % 3]} == indices)
                a, b, c = (face[(position + i) % 3] for i in range(3))
                additions = [(a, new_index, c), (new_index, b, c)]
            faces.extend(additions)
            groups.extend([group] * len(additions))
        return None, None, (vertices, faces, groups)

    def mask(self, frame: pd.DataFrame) -> np.ndarray:
        """Test measured points against this same closed mesh using signed solid angles.

        Boundary points are included. Nonfinite measurements are excluded. Work
        is bounded to 4096 points per triangle without allocating a voxel volume.

        :param frame: measurements containing all three gate columns.
        :returns: one boolean per row in the original order.
        """
        points = np.column_stack([_numeric(frame, column, f"gate {self.name!r}") for column in self.columns])
        vertices = np.asarray(self.vertices)
        origin, scale = vertices.min(axis=0), np.ptp(vertices, axis=0)
        vertices = (vertices - origin) / scale
        points = (points - origin) / scale
        result = np.zeros(len(points), dtype=bool)
        eligible = np.flatnonzero(np.isfinite(points).all(axis=1) & np.all(points >= -1e-10, axis=1) & np.all(points <= 1 + 1e-10, axis=1))
        for start in range(0, len(eligible), 4096):
            indices = eligible[start:start + 4096]
            tested = points[indices]
            angles = np.zeros(len(indices))
            boundary = np.zeros(len(indices), dtype=bool)
            for face in self.faces:
                triangle = vertices[list(face)]
                a, b, c = (triangle[i] - tested for i in range(3))
                lengths = [np.linalg.norm(value, axis=1) for value in (a, b, c)]
                determinant = np.einsum('ij,ij->i', a, np.cross(b, c))
                denominator = lengths[0] * lengths[1] * lengths[2]
                denominator += np.einsum('ij,ij->i', a, b) * lengths[2]
                denominator += np.einsum('ij,ij->i', b, c) * lengths[0]
                denominator += np.einsum('ij,ij->i', c, a) * lengths[1]
                angles += 2 * np.arctan2(determinant, denominator)
                u, v = triangle[1] - triangle[0], triangle[2] - triangle[0]
                normal = np.cross(u, v)
                projected = tested - triangle[0]
                uu, uv, vv = float(u @ u), float(u @ v), float(v @ v)
                wu, wv = projected @ u, projected @ v
                divisor = float(normal @ normal)
                s, t = (vv * wu - uv * wv) / divisor, (uu * wv - uv * wu) / divisor
                boundary |= (np.abs(projected @ normal) <= 1e-10 * np.linalg.norm(normal)) & (s >= -1e-10) & (t >= -1e-10) & (s + t <= 1 + 1e-10)
            result[indices] = boundary | (np.abs(angles) > 2 * np.pi)
        return result



_GATE_CLASSES['editable_volume'] = EditableVolumeGate


@dataclass(frozen=True)
class CompositeGate(Gate):
    """Other gates, combined. The point 5.

        "if the user draws another gate on the same 3d graph they should be
         able to set the new gate as being its own gate, subtracting or
         add[ing] from/to the other gates in view"

    WHY THIS IS THE FEATURE AND NOT A CONVENIENCE. "The bright, small, round
    ones" is three measurements at once, and answering it today means gating
    twice and intersecting the results by hand -- an intersection that exists
    only in whatever the user did next. A gate that IS "this cylinder minus
    that box" is a statement someone else can re-run.

    OPERANDS ARE NAMES, NOT COPIES, and that is the whole design decision.
    Holding copies would make ``mask`` self-contained, which is tidier -- and
    would mean that adjusting one of the gates being combined left the
    composite showing the old shape, silently, for as long as nobody looked.
    One source of truth costs a resolver; two sources cost a wrong answer.

    So :meth:`mask` cannot work alone and says so rather than guessing.
    :meth:`GateSet.mask` passes the set in.

    NOT THE SAME THING AS ``parent``. A parent is SEQUENTIAL gating -- draw
    inside what you already kept -- which is always an intersection and
    always a tree. This is set algebra between siblings, which is neither.
    Both exist because both are asked for.

    :param name: unique name within a :class:`GateSet`, by which the hierarchy
        and the filter clause identify this gate; surrounding whitespace is
        stripped and an empty name raises :class:`GateError`.
    """

    operation: str = "union"
    operands: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Normalise the operation and operand names.

        :raises GateError: if the operation is not one of :data:`COMPOSITE_OPS`,
            if fewer than two operands survive stripping, if the gate lists
            itself, or if an operand is repeated -- a gate unioned with itself is
            itself and subtracted from itself is empty, so neither is likely to
            be what was meant.
        """
        super().__post_init__()
        operation = str(self.operation).strip().lower()
        if operation not in COMPOSITE_OPS:
            raise GateError(
                f"composite gate {self.name!r} has operation "
                f"{self.operation!r}; it must be one of "
                f"{', '.join(COMPOSITE_OPS)}")
        object.__setattr__(self, "operation", operation)
        operands = tuple(str(o).strip() for o in self.operands if str(o).strip())
        if len(operands) < 2:
            raise GateError(
                f"composite gate {self.name!r} combines {len(operands)} "
                f"gate(s); combining needs at least two")
        if self.name in operands:
            raise GateError(
                f"composite gate {self.name!r} combines itself")
        if len(set(operands)) != len(operands):
            raise GateError(
                f"composite gate {self.name!r} names the same gate twice; "
                f"a gate unioned with itself is itself, and subtracted from "
                f"itself is empty -- neither is likely to be meant")
        object.__setattr__(self, "operands", operands)

    @property
    def kind(self) -> str:
        """The tag a saved composite carries.

        :returns: the shape tag.
        """
        return COMPOSITE

    @property
    def columns(self) -> Tuple[str, ...]:
        """Empty: the columns are its operands', and only the set knows them.

        A composite that guessed would be guessing about gates it cannot
        see. :meth:`GateSet.columns_for` answers this properly.
        """
        return ()

    def mask(self, frame: pd.DataFrame) -> np.ndarray:
        """Always refuses: a composite names other gates and cannot stand alone.

        IT SAYS WHO TO ASK. Evaluating this needs the gates it combines, and
        only the set holding them can look them up -- so the refusal names
        the operands and points at the set rather than returning an empty
        mask that would read as "nothing matched".

        :param frame: unused; present to satisfy the gate contract.
        :returns: never; always raises.
        """
        raise GateError(
            f"composite gate {self.name!r} combines "
            f"{', '.join(self.operands)} and cannot be evaluated on its own; "
            f"ask the gate set for it")

    def mask_with(self, frame: pd.DataFrame,
                  lookup: Mapping[str, "Gate"]) -> np.ndarray:
        """Evaluate against a name -> gate mapping.

        :param frame: the measurements to test; one entry per row is returned.
        :param lookup: operand name mapped to either a gate, masked on
            ``frame``, or an already computed boolean array. Every operand must
            be present.
        :raises GateError: naming any operand the mapping does not hold. A
            composite whose operand was deleted must not quietly become the
            union of what is left.
        """
        missing = [o for o in self.operands if o not in lookup]
        if missing:
            raise GateError(
                f"composite gate {self.name!r} names "
                f"{', '.join(missing)}, which no longer exist")
        masks = [np.asarray(lookup[o], dtype=bool) if isinstance(
                     lookup[o], np.ndarray) else lookup[o].mask(frame)
                 for o in self.operands]
        if self.operation == "union":
            out = masks[0].copy()
            for extra in masks[1:]:
                out |= extra
            return out
        if self.operation == "intersect":
            out = masks[0].copy()
            for extra in masks[1:]:
                out &= extra
            return out
        out = masks[0].copy()
        for extra in masks[1:]:
            out &= ~extra
        return out

    def describe(self) -> str:
        """The operands joined by the operation, in words.

        :returns: a one-line description.
        """
        joiner = {"union": " or ", "intersect": " and ",
                  "subtract": " minus "}[self.operation]
        return joiner.join(self.operands)

    def to_dict(self) -> Dict[str, Any]:
        """This composite as plain data: the operation and the names it joins.

        :returns: a JSON-safe dict.
        """
        return {"kind": COMPOSITE, "name": self.name, "parent": self.parent,
                "operation": self.operation, "operands": list(self.operands)}

    def translated(self, dx: float, dy: float) -> "CompositeGate":
        """Unchanged: moving a composite would have to move its operands,
        and those are other gates with their own users.

        :param dx: horizontal shift; ignored.
        :param dy: vertical shift; ignored.
        """
        return self

    def scaled(self, factor: float, *,
               about: Optional[Tuple[float, float]] = None) -> "CompositeGate":
        """Itself, unchanged: a composite has no geometry of its own.

        The factor is still validated, so a caller that passes a nonsense
        multiplier is told here rather than at the next shape that has one.

        :param factor: multiplier; must be positive.
        :param about: unused; present to satisfy the gate contract.
        :returns: this gate.
        """
        _check_factor(factor)
        return self

    def centre(self) -> Tuple[Optional[float], Optional[float]]:
        """``(None, None)``: there is no geometry to have a middle.

        :returns: a pair of Nones.
        """
        return (None, None)


_GATE_CLASSES[COMPOSITE] = CompositeGate


class WandError(GateError):
    """A wand click that cannot become a gate, with the reason."""


def wand_select(frame: pd.DataFrame, x_column: str, y_column: str,
                x: float, y: float, *, tolerance: float = 0.05,
                max_radius: float = 0.35, scale: bool = True) -> np.ndarray:
    """Grow a selection outward from a clicked point.

    The watershed gesture: click inside a population and the gate finds its
    edge. Starting from the object nearest the click, the selection repeatedly
    takes every unselected object within ``tolerance`` of something already
    selected, and stops when nothing new is close enough. Two limits keep it
    from swallowing the plot:

    ``tolerance``
        how far apart two objects can be and still count as neighbours. This
        is what makes it a WATERSHED rather than a circle -- the selection
        flows along a dense ridge and stops at a gap, so an elongated or
        bent population comes out whole and the sparse space around it does
        not.
    ``max_radius``
        how far from the CLICK the selection may reach at all. Without it a
        single chain of objects bridging two populations merges them, which
        on a real scatter happens more often than not.

    Both are in SCALED units by default -- each axis mapped onto 0..1 across
    the data -- so one pair of defaults works on measurements whose ranges
    differ by orders of magnitude, and so "distance" means the same in x as
    in y. Without that, a tolerance is a distance in whichever measurement
    has the larger numbers and the other axis is effectively ignored.

    :param frame: the measurement table.
    :param x_column: column supplying the horizontal measurement; non-numeric
        entries are excluded from the candidate objects.
    :param y_column: column supplying the vertical measurement, paired row by
        row with ``x_column``.
    :param x: the clicked x, in DATA units.
    :param y: the clicked y, in data units.
    :returns: a boolean mask over ``frame``.
    :raises WandError: a column that is missing, or a click with no finite
        object anywhere near it.
    """
    what = "wand"
    xs = np.asarray(_numeric(frame, x_column, what), dtype=float)
    ys = np.asarray(_numeric(frame, y_column, what), dtype=float)
    finite = np.isfinite(xs) & np.isfinite(ys)
    if not finite.any():
        raise WandError(
            f"no object has both {x_column} and {y_column}, so there is "
            f"nothing to grow a gate from")

    if float(tolerance) <= 0:
        raise WandError("the neighbour tolerance must be greater than zero")
    if float(max_radius) <= 0:
        raise WandError("the maximum distance from the click must be "
                        "greater than zero")

    px, py = float(x), float(y)
    if scale:
        sx, sy = _unit_scale(xs[finite]), _unit_scale(ys[finite])
        ux, uy = sx(xs), sy(ys)
        upx, upy = float(sx(np.array([px]))[0]), float(sy(np.array([py]))[0])
    else:
        ux, uy, upx, upy = xs, ys, px, py

    index = np.flatnonzero(finite)
    points = np.column_stack([ux[index], uy[index]])
    from_click = np.hypot(points[:, 0] - upx, points[:, 1] - upy)

    reachable = from_click <= float(max_radius)
    if not reachable.any():
        raise WandError(
            "no object is within the maximum distance of that click; click "
            "closer to a population, or raise the maximum distance")

    seed = int(np.argmin(from_click))

    candidates = np.flatnonzero(reachable)
    local = points[candidates]
    seed_local = int(np.flatnonzero(candidates == seed)[0])

    selected = np.zeros(len(local), dtype=bool)
    selected[seed_local] = True
    frontier = [seed_local]
    tol = float(tolerance)
    while frontier:
        current = local[frontier]
        frontier = []
        remaining = np.flatnonzero(~selected)
        if remaining.size == 0:
            break
        gaps = np.hypot(
            local[remaining][:, None, 0] - current[None, :, 0],
            local[remaining][:, None, 1] - current[None, :, 1])
        grown = remaining[np.any(gaps <= tol, axis=1)]
        if grown.size:
            selected[grown] = True
            frontier = list(grown)

    mask = np.zeros(len(frame), dtype=bool)
    mask[index[candidates[selected]]] = True
    return mask


def _unit_scale(values: np.ndarray):
    """A function mapping ``values`` onto 0..1, and anything else with them.

    A degenerate axis -- every object at the same value -- maps to zero
    rather than dividing by nothing, so a wand click on a constant
    measurement selects by the other axis instead of raising.
    """
    low = float(np.min(values))
    high = float(np.max(values))
    span = high - low
    if not np.isfinite(span) or span <= 0:
        return lambda v: np.zeros_like(np.asarray(v, dtype=float))
    return lambda v: (np.asarray(v, dtype=float) - low) / span


def wand_gate(frame: pd.DataFrame, x_column: str, y_column: str,
              x: float, y: float, *, name: str = "(unnamed)",
              tolerance: float = 0.05, max_radius: float = 0.35,
              scale: bool = True,
              parent: Optional[str] = None) -> "PolygonGate":
    """Grow a selection from a click and fit a polygon around it.

    A POLYGON, not the selection itself, because a gate has to be a shape:
    re-applied to another table it must select that table's objects, and a
    list of row numbers cannot. Fitting the hull is what turns "these
    objects" into "this region", which is the difference between a lasso and
    a gate.

    :returns: the fitted gate, unnamed unless ``name`` is given.
    :raises WandError: too few objects to make a polygon out of.
    """
    mask = wand_select(frame, x_column, y_column, x, y,
                       tolerance=tolerance, max_radius=max_radius, scale=scale)
    chosen = frame.loc[mask, [x_column, y_column]].to_numpy(dtype=float)
    if len(chosen) < 3:
        raise WandError(
            f"only {len(chosen)} object(s) grew from that click, and a "
            f"polygon needs three; raise the neighbour tolerance")
    hull = _convex_hull(chosen)
    if len(hull) < 3:
        raise WandError(
            "the objects that grew from that click are in a straight line, "
            "which has no area to gate")
    return PolygonGate(name=name, parent=parent,
                       x_column=x_column, y_column=y_column,
                       vertices=tuple((float(a), float(b)) for a, b in hull))


def _cluster_matrix(frame: pd.DataFrame, x_column: str, y_column: str, *,
                    eps: float, min_samples: int, scale: bool):
    """Validate the request and return ``(raw, work)`` for DBSCAN.

    Shared by :func:`cluster_gates` and :func:`cluster_walk_candidates` so a
    Walk searches the SAME preparation the run it is tuning will use. Scaling
    is the reason this matters: ``eps`` means a different distance either
    side of that transform, so a search that scaled differently from the
    final run would recommend a number that then behaved unlike the preview.

    ``raw`` is in the measurements' own units, for hulls that must be drawn
    on the real axes; ``work`` is what DBSCAN sees.

    :raises ClusterError: a missing column, one column twice, a parameter out
        of range, too few usable rows, or a measurement that never varies.
    """
    for column in (x_column, y_column):
        if column not in frame.columns:
            raise ClusterError(f"{column!r} is not a column of this table")
    if x_column == y_column:
        raise ClusterError("clustering needs two different measurements")
    if eps <= 0:
        raise ClusterError(f"eps must be positive, got {eps!r}")
    if int(min_samples) < 2:
        raise ClusterError(
            f"min_samples must be at least 2, got {min_samples!r}")

    data = frame[[x_column, y_column]].apply(pd.to_numeric, errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    if len(data) < int(min_samples):
        raise ClusterError(
            f"only {len(data)} rows have both {x_column!r} and {y_column!r}; "
            f"fewer than min_samples={min_samples}")

    raw = data.to_numpy(dtype=float)
    spread = raw.std(axis=0)
    flat = [column for column, sd in zip((x_column, y_column), spread)
            if sd == 0]
    if flat:
        raise ClusterError(
            f"{flat[0]!r} is the same value for every object here, so there "
            f"is nothing to cluster along it. Pick a measurement that varies.")
    work = (raw - raw.mean(axis=0)) / spread if scale else raw
    return raw, work


@dataclass(frozen=True)
class ClusterCandidate:
    """One point in a clustering Walk: what this ``eps`` actually produced.

    Kept as data rather than rendered straight into a table so the search is
    testable without a GUI, and so the caller decides what "best" means --
    which it must, because the scores disagree on purpose. Silhouette is
    blind to how much was discarded, so a run that labels 90% of the plate
    as noise and tightly clusters the rest scores high although it has
    discarded most of the data.
    """

    #: The neighbourhood radius tried, in the units DBSCAN saw.
    eps: float
    #: Clusters found, excluding the noise label.
    clusters: int
    #: Share of usable rows DBSCAN labelled noise, 0.0 to 1.0.
    noise_fraction: float
    #: Mean silhouette over the clustered points, or None when fewer than two
    #: clusters were found and the score is undefined.
    silhouette: Optional[float]


def cluster_walk_candidates(frame: pd.DataFrame, x_column: str,
                            y_column: str, *, eps: float = 0.5,
                            min_samples: int = 10, scale: bool = True,
                            steps: int = 12, span: float = 3.0,
                            method: str = "dbscan"
                            ) -> List[ClusterCandidate]:
    """Try a range of ``eps`` around the chosen one and score each result.

    This is what "Walk" means elsewhere in spaCR -- try the space and show
    the candidates -- applied to the one parameter that decides how many
    populations DBSCAN finds. ``min_samples`` is deliberately held fixed:
    sweeping both turns one readable list into a grid, and eps is the
    parameter users actually get wrong.

    The sweep is GEOMETRIC, from ``eps / span`` to ``eps * span``, because
    eps is a distance and its useful range spans orders of magnitude -- an
    arithmetic sweep from 0.1 to 3.0 spends most of its steps in a region
    where every one gives the same single blob.

    :param frame: the measurement table to cluster; rows lacking either
        requested numeric measurement are omitted before fitting.
    :param x_column: the first measurement column. It must differ from
        ``y_column`` and vary among the usable rows.
    :param y_column: the second, independently varying measurement column.
    :param eps: the centre of the sweep, normally the user's current value.
    :param steps: how many radii to try, at least 2.
    :param span: multiplicative half-width, so 3.0 tries a ninefold range.
    :returns: one :class:`ClusterCandidate` per radius, ordered by ``eps``
        ascending. Radii that produce no cluster are INCLUDED, with
        ``clusters=0``, because "nothing below here works" is the most
        useful part of the answer.
    :raises ClusterError: anything :func:`_cluster_matrix` refuses, plus a
        ``steps`` or ``span`` that cannot describe a sweep.
    """
    try:
        from sklearn.metrics import silhouette_score
    except Exception as exc:
        raise ClusterError(f"clustering needs scikit-learn ({exc})") from exc

    if int(steps) < 2:
        raise ClusterError(f"a walk needs at least 2 steps, got {steps!r}")
    if span <= 1.0:
        raise ClusterError(
            f"span must be greater than 1 to describe a range, got {span!r}")

    raw, work = _cluster_matrix(frame, x_column, y_column,
                                eps=eps, min_samples=min_samples, scale=scale)

    lo, hi = float(eps) / float(span), float(eps) * float(span)
    steps = int(steps)
    radii = [lo * (hi / lo) ** (i / (steps - 1)) for i in range(steps)]

    candidates: List[ClusterCandidate] = []
    for radius in radii:
        labels = _fit_labels(work, method=method, eps=radius,
                             min_samples=min_samples)
        found = [lab for lab in np.unique(labels) if lab != -1]
        noise = float((labels == -1).sum()) / float(len(labels))
        score = None
        if len(found) >= 2:
            keep = labels != -1
            try:
                score = float(silhouette_score(work[keep], labels[keep]))
            except Exception:
                score = None
        candidates.append(ClusterCandidate(
            eps=float(radius), clusters=len(found),
            noise_fraction=noise, silhouette=score))
    return candidates


def best_cluster_candidate(candidates: Sequence[ClusterCandidate], *,
                           max_noise: float = 0.5
                           ) -> Optional[ClusterCandidate]:
    """Pick the candidate to recommend, or None when none is defensible.

    Candidates must contain at least two clusters and discard no more than
    ``max_noise`` of the objects. Among those candidates, the highest
    silhouette wins. The noise ceiling prevents a small set of tight points
    from scoring well while most observations are labelled as debris.

    Ties break toward the LARGER radius, which merges rather than splits --
    the conservative direction when two settings score alike.
    """
    usable = [c for c in candidates
              if c.silhouette is not None and c.clusters >= 2
              and c.noise_fraction <= max_noise]
    if not usable:
        return None
    return max(usable, key=lambda c: (c.silhouette, c.eps))


#: Clustering algorithms this build actually runs. Defined HERE, beside
#: `_fit_labels` which implements them, so the picker cannot offer a method
#: the code does not have -- which is exactly what went wrong: Gate Settings
#: listed "kmeans" and `cluster_gates` called DBSCAN regardless, so choosing
#: k-means returned DBSCAN's answer under another name.
CLUSTER_METHODS: Tuple[str, ...] = ("dbscan", "hdbscan")


#: Core points whose neighbourhoods are joined in one step of
#: :func:`_dbscan_labels`; it bounds each NumPy call, so a worker running a
#: Walk gives the interpreter lock back to the GUI thread between steps.
_DBSCAN_STEP_POINTS = 128


def _dbscan_labels(work, *, eps: float, min_samples: int):
    """The labels ``DBSCAN(eps, min_samples).fit_predict(work)`` returns.

    scikit-learn grows its clusters in ``dbscan_inner``, one compiled loop
    that keeps the interpreter lock for as long as it runs: 0.34-0.57 s for
    a 10,000-point Walk step under load, which held the Gate Editor's GUI
    thread while the Walk ran on a worker. The neighbourhoods are the same
    query DBSCAN makes; the clusters are grown here in bounded NumPy steps.

    The labels are identical: clusters are numbered in the order of their
    first core point, and a border point within reach of two clusters joins
    the one numbered first, as in ``dbscan_inner``.

    :param work: the points, one row each.
    :param eps: the neighbourhood radius.
    :param min_samples: neighbours, the point itself included, that make a
        point a core point.
    :returns: one label per row, ``-1`` for noise.
    """
    from sklearn.neighbors import NearestNeighbors

    neighbourhoods = NearestNeighbors(radius=float(eps)).fit(
        work).radius_neighbors(work, return_distance=False)
    sizes = np.fromiter((len(found) for found in neighbourhoods),
                        dtype=np.intp, count=len(neighbourhoods))
    core = sizes >= int(min_samples)
    labels = np.full(len(neighbourhoods), -1, dtype=np.intp)
    label = 0
    for seed in np.flatnonzero(core):
        if labels[seed] != -1:
            continue
        labels[seed] = label
        frontier = [int(seed)]
        while frontier:
            grown = []
            for start in range(0, len(frontier), _DBSCAN_STEP_POINTS):
                reached = np.concatenate([
                    neighbourhoods[point] for point in
                    frontier[start:start + _DBSCAN_STEP_POINTS]])
                fresh = np.unique(reached[labels[reached] == -1])
                labels[fresh] = label
                grown.extend(fresh[core[fresh]].tolist())
            frontier = grown
        label += 1
    return labels


def _fit_labels(work, *, method: str, eps: float, min_samples: int):
    """Cluster ``work`` with the named algorithm and return labels.

    Both supported methods are DENSITY-BASED and label sparse points ``-1``,
    which is what lets the rest of the clustering path treat them alike: the
    noise fraction means the same thing, the hulls are built the same way,
    and a Walk can score either.

    :param method: ``"dbscan"`` or ``"hdbscan"``.
    :raises ClusterError: on an unknown method, naming what is available.
    """
    name = str(method or "dbscan").strip().lower()
    if name == "dbscan":
        return _dbscan_labels(work, eps=float(eps),
                              min_samples=int(min_samples))
    if name == "hdbscan":
        try:
            from sklearn.cluster import HDBSCAN
        except ImportError as exc:
            raise ClusterError(
                "HDBSCAN needs scikit-learn 1.3 or newer; choose DBSCAN or "
                f"upgrade scikit-learn ({exc})") from exc
        return HDBSCAN(min_cluster_size=max(2, int(min_samples)), copy=False,
                       cluster_selection_epsilon=float(eps)).fit_predict(work)
    raise ClusterError(
        f"unknown clustering method {method!r}; this build has "
        f"{', '.join(CLUSTER_METHODS)}")


def cluster_gates(frame: pd.DataFrame, x_column: str, y_column: str, *,
                  eps: float = 0.5, min_samples: int = 10,
                  scale: bool = True, max_clusters: int = 20,
                  name_prefix: str = "cluster", method: str = "dbscan",
                  parent: Optional[str] = None) -> List["PolygonGate"]:
    """Find dense populations and return one gate per cluster.

    :param frame: the measurement table.
    :param x_column: the scatter's x measurement.
    :param y_column: the scatter's y measurement.
    :param eps: DBSCAN neighbourhood radius. In SCALED units when
        ``scale`` is true, which is what makes one default work across
        measurements whose ranges differ by orders of magnitude.
    :param min_samples: points needed to seed a cluster.
    :param scale: standardise both axes before clustering. On by default
        because ``cell_area`` runs to thousands and ``eccentricity`` to one,
        and unscaled DBSCAN on that pair clusters on area alone.
    :param max_clusters: refuse beyond this many. Two hundred gates is not a
        result, it is a wrongly-tuned eps, and drawing them all makes the
        editor unusable while the user works out why.
    :param name_prefix: gate names are ``<prefix> 1``, ``<prefix> 2``, ...
    :param method: ``"dbscan"`` or ``"hdbscan"``. Gate Settings offered this
        choice while this function always ran DBSCAN, so picking another
        algorithm silently returned DBSCAN's answer.
    :param parent: parent gate name, so clusters can be found inside a gate.
    :returns: one :class:`PolygonGate` per cluster, largest first. Empty when
        only noise is found.
    :raises ClusterError: a missing column, no usable rows, bad parameters,
        an unknown method, or more clusters than ``max_clusters``.
    """
    raw, work = _cluster_matrix(frame, x_column, y_column,
                                eps=eps, min_samples=min_samples, scale=scale)

    labels = _fit_labels(work, method=method, eps=eps,
                         min_samples=min_samples)
    found = [lab for lab in np.unique(labels) if lab != -1]
    if not found:
        return []
    if len(found) > int(max_clusters):
        raise ClusterError(
            f"{method} found {len(found)} clusters, more than max_clusters="
            f"{max_clusters}. Raise eps to merge them, or raise "
            f"max_clusters if this is really what you meant.")

    found.sort(key=lambda lab: int((labels == lab).sum()), reverse=True)

    gates: List[PolygonGate] = []
    for index, label in enumerate(found, start=1):
        hull = _convex_hull(raw[labels == label])
        if len(hull) < 3:
            continue
        gates.append(PolygonGate(
            name=f"{name_prefix} {index}",
            parent=parent,
            x_column=x_column,
            y_column=y_column,
            vertices=tuple((float(px), float(py)) for px, py in hull),
        ))
    return gates


def gate_from_dict(payload: Mapping[str, Any]) -> Gate:
    """Rebuild one gate from :meth:`Gate.to_dict`.

    :param payload: mapping as written by :meth:`Gate.to_dict`; its ``kind``
        selects the gate class and every other key must be a field of that
        class.
    :raises GateError: on an unknown or missing ``kind``, naming what was
        found — a gate file written by a newer build must fail with a sentence
        rather than a ``KeyError``.
    """
    data = dict(payload)
    kind = str(data.pop("kind", "")).strip()
    if kind not in _GATE_CLASSES:
        raise GateError(
            f"unknown gate kind {kind!r}; this build reads "
            f"{', '.join(GATE_KINDS)}")
    cls = _GATE_CLASSES[kind]
    if kind == POLYGON and "vertices" in data:
        data["vertices"] = tuple(tuple(v) for v in data["vertices"])
    if kind == PRISM and "vertices" in data:
        data["vertices"] = tuple(tuple(v) for v in data["vertices"])
    if kind == VIEW_LASSO:
        for key in ("projection", "vertices", "limits"):
            if key in data:
                data[key] = tuple(tuple(v) for v in data[key] or ())
        if "view" in data:
            data["view"] = tuple(data["view"] or ())
    if kind == COMPOSITE and "operands" in data:
        data["operands"] = tuple(data["operands"])
    fields = {f for f in cls.__dataclass_fields__}
    unknown = set(data) - fields
    if unknown:
        raise GateError(
            f"{kind} gate {data.get('name')!r} carries "
            f"{', '.join(sorted(unknown))}, which this build cannot "
            f"read; it was probably written by a newer spaCR")
    return cls(**data)



@dataclass(frozen=True)
class GateClause:
    """A whole gate chain as one :class:`~spacr.selection.DataFilter` clause.

    Duck-typed onto ``DataFilter`` exactly as
    :class:`~spacr.selection.RangeFilter` is — ``column``, ``mask``,
    ``describe`` — so no view has to learn what a gate is.

    One clause for the whole chain rather than one per gate: two gates on the
    same column (``area ≥ 100`` and its child ``area ≤ 500``) would otherwise
    replace each other under ``DataFilter.add``'s replace-by-column rule and
    silently widen the population.

    :param gates: the chain from the outermost gate down to the one whose
        population is selected; at least one gate is required.
    """

    gates: Tuple[Gate, ...]

    def __post_init__(self) -> None:
        """Freeze the gate names into a tuple.

        :raises GateError: if the clause names no gates.
        """
        if not self.gates:
            raise GateError("a gate clause needs at least one gate")
        object.__setattr__(self, "gates", tuple(self.gates))

    @property
    def column(self) -> str:
        """``"gate:<leaf name>"`` — the key ``DataFilter.add`` replaces on.

        Not a real column, and deliberately not one: a re-drawn gate of the
        same name replaces its older self, and two different gates never
        collide.
        """
        return f"gate:{self.gates[-1].name}"

    @property
    def name(self) -> str:
        """The chain's name, which is the name of its LAST gate.

        A chain is identified by where it ends, because that is the
        population it selects; the gates above it are how you got there.

        :returns: the deepest gate's name.
        """
        return self.gates[-1].name

    def mask(self, frame: pd.DataFrame) -> np.ndarray:
        """Rows that survive EVERY gate in the chain.

        :param frame: the measurements to test.
        :returns: a boolean array, one entry per row.
        """
        keep = np.ones(len(frame), dtype=bool)
        for gate in self.gates:
            keep &= gate.mask(frame)
        return keep

    def describe(self) -> str:
        """The chain from outermost to innermost, with the final gate spelled out.

        :returns: a one-line description.
        """
        chain = " ⊂ ".join(g.name for g in reversed(self.gates))
        return f"gate {chain} ({self.gates[-1].describe()})"



@dataclass(frozen=True)
class GateStats:
    """One row of the gating hierarchy: how many survived, and out of what.

    :param name: the gate's name.
    :param depth: how deeply the gate is nested; a root gate is 0.
    :param n_total: number of rows in the whole table.
    :param n_parent: the population this gate was drawn *inside*. For a root
        gate, the whole table.
    :param n_in: number of rows inside the gate and every gate above it.
    :param of_parent: the fraction of that population, in ``[0, 1]``.
    :param of_total: the fraction of the whole table. Both are reported
        because 90% of a parent that is 2% of the table is 1.8% of the objects.
    """

    name: str
    depth: int
    n_total: int
    n_parent: int
    n_in: int

    @property
    def of_parent(self) -> float:
        """This gate's survivors as a fraction of the population it was drawn in.

        NaN rather than zero for an empty parent: no cells entered, so the
        fraction is undefined rather than nothing having survived.

        :returns: the fraction, or NaN.
        """
        return (self.n_in / self.n_parent) if self.n_parent else float("nan")

    @property
    def of_total(self) -> float:
        """This gate's survivors as a fraction of the whole table.

        NaN rather than zero for an empty table, for the same reason.

        :returns: the fraction, or NaN.
        """
        return (self.n_in / self.n_total) if self.n_total else float("nan")

    def describe(self) -> str:
        """One indented row of the hierarchy: the count and both fractions.

        :returns: a one-line description, indented to its depth.
        """
        indent = "    " * self.depth
        parent = ("—" if not self.n_parent
                  else f"{100.0 * self.of_parent:.1f}% of parent")
        total = ("" if not self.n_total
                 else f", {100.0 * self.of_total:.1f}% of all")
        return f"{indent}{self.name}: {self.n_in:,} ({parent}{total})"


@dataclass
class GateSet:
    """An ordered, named collection of gates, with parents.

    Mutable — it is a thing the user edits — but every gate in it is frozen and
    it round-trips through :meth:`to_json`. Order is definition order, which is
    also a valid topological order because a parent has to exist before a child
    can name it.
    """

    gates: List[Gate] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Re-add every incoming gate through :meth:`add`.

        A set built from a list -- or read back from a file -- gets the same
        parent and cycle checks as one built by clicking, rather than trusting
        that whatever produced the list already validated it.
        """
        incoming = list(self.gates)
        self.gates = []
        for gate in incoming:
            self.add(gate)

    def add(self, gate: Gate) -> "GateSet":
        """Add ``gate``, replacing any gate of the same name.

        Replacing rather than appending is what makes re-drawing a gate an
        edit: the children keep pointing at the name, so adjusting a threshold
        moves everything below it rather than orphaning it.

        :param gate: the gate to add; its parent, if any, must already be in
            the set.
        :raises GateError: if the parent does not exist, or if the gate would
            close a cycle.
        """
        if gate.parent and gate.parent not in self.names:
            raise GateError(
                f"gate {gate.name!r} is drawn inside {gate.parent!r}, which "
                f"does not exist. The gates are: "
                f"{', '.join(self.names) or '(none)'}")
        before = list(self.gates)
        self.gates = [g for g in self.gates if g.name != gate.name] + [gate]
        try:
            self.path(gate.name)
        except GateError:
            self.gates = before
            raise
        return self

    def remove(self, name: str, *, cascade: bool = True) -> "GateSet":
        """Drop ``name``.

        :param name: exact gate name to remove. An unknown name leaves the set
            unchanged.
        :param cascade: also drop everything gated inside it. On by default:
            a child whose parent is gone is a gate on a population that no
            longer exists, and silently re-rooting it would change what it
            means without saying so.
        """
        name = str(name)
        if name not in self.names:
            return self
        doomed = {name}
        if cascade:
            changed = True
            while changed:
                changed = False
                for gate in self.gates:
                    if gate.parent in doomed and gate.name not in doomed:
                        doomed.add(gate.name)
                        changed = True
        else:
            for gate in self.gates:
                if gate.parent == name:
                    raise GateError(
                        f"gate {name!r} has {gate.name!r} inside it. Remove "
                        f"that first, or remove with cascade")
        self.gates = [g for g in self.gates if g.name not in doomed]
        return self

    def clear(self) -> "GateSet":
        """Drop every gate. Returns self, so it chains.

        :returns: this set, now empty.
        """
        self.gates = []
        return self

    def get(self, name: str) -> Gate:
        """The gate called ``name``.

        The refusal LISTS the names that do exist, because the mistake this
        catches is a typo or a rename, and both are answered by seeing the
        real list rather than being told the one you asked for is absent.

        :param name: the gate's name.
        :returns: the gate.
        :raises GateError: when no gate has that name.
        """
        for gate in self.gates:
            if gate.name == str(name):
                return gate
        raise GateError(
            f"there is no gate called {name!r}; the gates are "
            f"{', '.join(self.names) or '(none)'}")

    @property
    def names(self) -> Tuple[str, ...]:
        """Every gate's name, in insertion order.

        :returns: the names.
        """
        return tuple(g.name for g in self.gates)

    @property
    def is_empty(self) -> bool:
        """Whether this set holds no gates at all.

        :returns: True when empty.
        """
        return not self.gates

    def __len__(self) -> int:
        """Return the number of gates in the set."""
        return len(self.gates)

    def __contains__(self, name: object) -> bool:
        """Report whether a gate of this name is in the set.

        :param name: gate name; coerced with :func:`str`, so a ``Gate`` does not
            match -- membership is by name, as everywhere else in the set.
        :returns: ``True`` if the name is present.
        """
        return str(name) in self.names

    def children(self, name: Optional[str]) -> Tuple[Gate, ...]:
        """The gates drawn directly inside ``name`` (``None`` for the roots).

        :param name: the parent gate's name, or ``None`` (or an empty name) for
            the root gates.
        """
        return tuple(g for g in self.gates
                     if g.parent == (str(name) if name else None))

    def path(self, name: str) -> Tuple[Gate, ...]:
        """The chain from the outermost gate down to ``name``, inclusive.

        :param name: the name of the innermost gate of the chain.
        :raises GateError: on a cycle, naming the gates in it — a hierarchy
            that loops would otherwise hang whatever walked it.
        """
        gate = self.get(name)
        chain: List[Gate] = [gate]
        seen = {gate.name}
        while chain[0].parent:
            parent = chain[0].parent
            if parent in seen:
                raise GateError(
                    f"the gates {', '.join(sorted(seen))} are drawn inside "
                    f"each other in a loop; a gate hierarchy is a tree")
            seen.add(parent)
            chain.insert(0, self.get(parent))
        return tuple(chain)

    def depth(self, name: str) -> int:
        """How deeply ``name`` is nested; a root gate is 0.

        :param name: the gate's name.
        :returns: the number of enclosing gates.
        """
        return len(self.path(name)) - 1

    def order(self) -> Tuple[Gate, ...]:
        """Every gate, parents before children, siblings in definition order.

        The order the hierarchy is drawn and the percentages are read in.
        """
        out: List[Gate] = []

        def walk(parent: Optional[str]) -> None:
            """Append this gate and everything under it, depth first."""
            for gate in self.children(parent):
                out.append(gate)
                walk(gate.name)

        walk(None)
        return tuple(out)

    def mask(self, frame: pd.DataFrame, name: str) -> np.ndarray:
        """The rows of ``frame`` inside ``name`` **and every gate above it**.

        :param frame: the measurements to test; it must carry every column the
            chain reads.
        :param name: the gate whose chain is applied.
        :raises GateError: naming the missing column if ``frame`` does not
            carry what the chain needs — a gate re-applied to a table without
            the measurement is a mistake worth an exception, not a silently
            empty population.
        """
        return self._mask_chain(frame, name, ())

    def _mask_chain(self, frame: pd.DataFrame, name: str,
                    seen: Tuple[str, ...]) -> np.ndarray:
        """:meth:`mask`, carrying the composites already being evaluated."""
        keep = np.ones(len(frame), dtype=bool)
        for gate in self.path(name):
            keep &= self._mask_of(frame, gate, seen)
        return keep

    def _mask_of(self, frame: pd.DataFrame, gate: Gate,
                 seen: Tuple[str, ...]) -> np.ndarray:
        """One gate's own mask, resolving a composite's operands.

        :param seen: the composites already being evaluated, so a cycle is a
            sentence naming the loop rather than a RecursionError.
        """
        if not isinstance(gate, CompositeGate):
            return gate.mask(frame)
        if gate.name in seen:
            raise GateError(
                "composite gates form a loop: "
                + " -> ".join(seen + (gate.name,)))
        lookup = {}
        for operand in gate.operands:
            if operand not in self:
                raise GateError(
                    f"composite gate {gate.name!r} names {operand!r}, which "
                    f"no longer exists")
            lookup[operand] = self._mask_chain(
                frame, operand, seen + (gate.name,))
        return gate.mask_with(frame, lookup)

    def population(self, frame: pd.DataFrame, name: str) -> pd.DataFrame:
        """``frame`` narrowed to the gate and its ancestors.

        :param frame: the measurements to narrow.
        :param name: the gate whose chain selects the rows.
        """
        return frame.loc[self.mask(frame, name)]

    def clause_for(self, name: str) -> GateClause:
        """The whole chain as one filter clause.

        :param name: the gate whose chain, from :meth:`path`, becomes the
            clause.
        """
        return GateClause(self.path(name))

    def filter_for(self, name: str,
                   base: Optional[DataFilter] = None) -> DataFilter:
        """A :class:`~spacr.selection.DataFilter` carrying this gate.

        :param name: gate whose complete ancestor chain becomes the added
            filter clause.
        :param base: an existing filter to add the clause to. The gate is added
            rather than replacing what is there, so a gate and the Local Data
            Filter's own clauses compose — which is what "the gate becomes a
            filter every linked view honours" has to mean in a screen that also
            has a filter panel.
        """
        data_filter = base if base is not None else DataFilter()
        return data_filter.add(self.clause_for(name))

    def stats(self, frame: pd.DataFrame) -> Tuple[GateStats, ...]:
        """Count and percentages for every gate, parents first.

        :param frame: the measurements every gate is counted on.
        """
        total = int(len(frame))
        counts: Dict[str, int] = {}
        out: List[GateStats] = []
        for gate in self.order():
            n_in = int(self.mask(frame, gate.name).sum())
            counts[gate.name] = n_in
            n_parent = counts.get(gate.parent, total) if gate.parent else total
            out.append(GateStats(name=gate.name, depth=self.depth(gate.name),
                                 n_total=total, n_parent=n_parent, n_in=n_in))
        return tuple(out)

    def report(self, frame: pd.DataFrame) -> str:
        """The hierarchy as text, one gate per line, indented by depth.

        :param frame: the measurements every gate is counted on; its row count
            heads the report.
        """
        rows = self.stats(frame)
        if not rows:
            return "no gates"
        head = f"{len(frame):,} objects"
        return "\n".join([head] + [row.describe() for row in rows])

    def to_dict(self) -> Dict[str, Any]:
        """The whole set as plain data.

        :returns: a JSON-safe dict holding every gate.
        """
        return {"gates": [g.to_dict() for g in self.gates]}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GateSet":
        """Rebuild a set from plain data.

        :param payload: what :meth:`to_dict` produced.
        :returns: the rebuilt set.
        """
        rows = dict(payload).get("gates") or []
        return cls([gate_from_dict(row) for row in rows])

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        """The set as JSON text, with keys sorted so the file is diffable.

        SORTED, deliberately: a gate file that reordered itself between saves
        would show as changed in version control every time it was written.

        :param indent: passed to :func:`json.dumps`; None for the compact form.
        :returns: the JSON text.
        """
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "GateSet":
        """Rebuild a set from JSON text.

        A parse failure is reported as "this is not a gate file" rather than
        as a column and line number, because the usual cause is dropping the
        wrong file rather than a corrupted one.

        :param text: the JSON text.
        :returns: the rebuilt set.
        :raises GateError: when the text is not JSON.
        """
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise GateError(f"this is not a gate file: {exc}") from None
        return cls.from_dict(payload)

    def save(self, path: str) -> str:
        """Write the gates to ``path`` as JSON. Returns the path.

        :param path: destination file, overwritten with the UTF-8 JSON of
            :meth:`to_json`.
        """
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.to_json())
        return path

    @classmethod
    def load(cls, path: str) -> "GateSet":
        """Read a gate file written by :meth:`save`.

        :param path: a UTF-8 JSON gate file.
        """
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_json(handle.read())

    def describe(self) -> str:
        """Every gate in hierarchy order, each with its own description.

        :returns: a one-line description of the whole set.
        """
        if not self.gates:
            return "no gates"
        return " · ".join(f"{g.name}: {g.describe()}" for g in self.order())
