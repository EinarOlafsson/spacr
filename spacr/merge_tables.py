"""Merge object tables, aggregating each measurement by what it measures.

A cell with four pathogens in it has four rows in ``pathogen`` and one in
``cell``. Putting a pathogen measurement on the same axis as a cell
measurement means rolling those four up into one number -- and which number
depends entirely on what is being measured:

    area, perimeter, integrated intensity, counts   -> SUM
    minimum intensity                               -> MIN of the four
    maximum intensity                               -> MAX of the four
    mean, median                                    -> the object mean/median
    shape descriptors, positions                    -> mean
    text                                            -> the first

``spacr.io._read_and_join_tables`` already does this join, and aggregates
every numeric column with ``mean``. That silently answers a different question
per column: four pathogens' total area becomes an average area, a count
becomes an average count, and a minimum becomes a mean of minima, which is not
a minimum of anything. The join is otherwise sound -- it is where the parent
link, the timelapse key and the cardinality checks live -- so this module
changes what the aggregation is, not how the tables find each other.

**Naming.** A merged column carries its table: ``area`` from ``nucleus``
becomes ``nucleus_area``. Prefix rather than suffix so every column of one
object sorts together in the axis picker, which is how anyone looks for them.

**The primary object.** Everything is rolled up onto one table -- the cell by
default. That choice decides what a row means, so it is a setting rather than
an assumption: rolling cells onto pathogens is a legitimate thing to want and
gives a different table.
"""
from __future__ import annotations

import contextlib
import logging
import re
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .errors import ConfigurationError

from .object_roles import (
    ORGANELLE_ROLES,
    _has_anchor,
    _mixed_run_tables,
    _table_role,
    anchor_column,
    is_one_row_per_cell,
)

LOG = logging.getLogger("spacr.merge_tables")

#: How a child's rows combine into one number for the parent.
SUM, MIN, MAX, MEAN, MEDIAN, FIRST = "sum", "min", "max", "mean", "median", "first"

#: The aggregations offered, for a settings dropdown.
AGGREGATIONS: Tuple[str, ...] = (SUM, MIN, MAX, MEAN, MEDIAN, FIRST)

#: Additional explicit methods offered by the typed custom merge editor.
EXPLICIT_AGGREGATIONS: Tuple[str, ...] = AGGREGATIONS + ("last", "count", "nunique", "any", "all",
                                                         "circmean_axial")

#: Column-name patterns -> aggregation, FIRST MATCH WINS, so the order is the
#: rule. Anything unmatched falls to :data:`DEFAULT_AGGREGATION`.
#:
#: Read this as a statement about measurements, not about strings: each entry
#: is here because combining that quantity any other way answers a different
#: question. `min_intensity` is the clearest -- a mean of four minima is not
#: the minimum of anything.
AGGREGATION_RULES: Tuple[Tuple[str, str], ...] = (
    (r"(^|_)(object_label|label|id|cell_id|nucleus_id|pathogen_id|"
     r"organelle_id|cytoplasm_id|parent_id|prcfo|prcf|prc)(_|$)", FIRST),
    (r"(^|_)(count|n_objects|number)(_|$)", SUM),
    (r"(^|_)min(imum)?(_|$)", MIN),
    (r"(^|_)max(imum)?(_|$)", MAX),
    (r"(^|_)median(_|$)", MEDIAN),
    (r"(^|_)(mean|average|avg)(_|$)", MEAN),
    (r"(^|_)(area|volume|convex_area|filled_area)(_|$)", SUM),
    (r"(^|_)(perimeter|length|width|height|diameter|"
     r"equivalent_diameter|major_axis_length|minor_axis_length)(_|$)", MEAN),
    (r"(^|_)(integrated|total|sum|integral)(_|$)", SUM),
    (r"(^|_)(std|stdev|var|variance|mad|iqr|percentile|quantile|"
     r"skew|kurtosis|entropy)(_|$)", MEAN),
    (r"(^|_)(eccentricity|solidity|extent|circularity|roundness|"
     r"aspect_ratio|orientation|zernike|moment|hu)(_|$)", MEAN),
    (r"(^|_)(centroid|center|centre|coord|bbox|position|_x|_y)(_|$)", MEAN),
)

#: The child -> parent rules as they stood before item 937, kept verbatim so
#: ``aggregation_defaults='legacy'`` reproduces every older merge exactly.
AGGREGATION_RULES_V1: Tuple[Tuple[str, str], ...] = AGGREGATION_RULES

#: What an unrecognised numeric measurement gets. MEAN rather than SUM: a
#: measurement nobody thought about is more often an intensity or a ratio than
#: an extent, and a wrong mean is a smaller error than a wrong total.
DEFAULT_AGGREGATION = MEAN

#: An axis direction averaged on the circle of doubled angles (item 937).
CIRCMEAN_AXIAL = "circmean_axial"

#: How ``aggregation_defaults`` reads: the rules before item 937, or one
#: explicit rule per measurement family.
AGGREGATION_DEFAULTS: Tuple[str, ...] = ("legacy", "per_feature")

#: The child -> parent rules under ``aggregation_defaults='per_feature'``
#: (item 937): five corrections and the named profiling families, then
#: :data:`AGGREGATION_RULES_V1`. A named family keeps the method it already
#: got (the mean), so only the corrections change a value: provenance stamps
#: are taken once, an orientation is averaged as an axis, ``area_bbox`` takes
#: the largest box (a union's box is not the sum of boxes), fractions and
#: flags are averaged rather than summed, and ``n_<object>`` counts add up.
PER_FEATURE_AGGREGATION_RULES: Tuple[Tuple[str, str], ...] = (
    (r"(^|_)(n_z|measurement_ndim|feature_definitions|voxel_size_[a-z0-9_]+)$",
     FIRST),
    (r"(^|_)orientation$", CIRCMEAN_AXIAL),
    (r"(^|_)area_bbox$", MAX),
    (r"(^|_)(fraction|frac_at_d_\d+|frac_high\d+|frac_low\d+|"
     r"percent_touching)(_|$)", MEAN),
    (r"(^|_)is_[a-z0-9_]+$|^(mitotic|touches_field_edge|owned|enclosed|"
     r"infected|monolayer_ok)$|(^|_)weighted_hu_degenerate$", MEAN),
    (r"^n_[a-z]+$", SUM),
    (r"(^|_)(neighbors_within_\d+|touching_neighbors)$", MEAN),
    (r"(^|_)(haralick|pftas|lbp|gabor|granularity|homogeneity|blur|"
     r"radial_cv|mass_displacement|weighted_hu|form_factor|compactness|"
     r"cv_intensity|gini_intensity|mode_intensity|pearson_correlation|"
     r"correlation|spearman|icq|nmi|k1|k2|rwc1|rwc2|costes_m1|costes_m2|"
     r"manders_m1|manders_m2|manders_overlap_coefficient|"
     r"lstsq_slope_ij|lstsq_slope_ji|raw_overlap|otsu_m1|otsu_m2|"
     r"puncta_overlap_ij|puncta_overlap_ji|foci_contrast|"
     r"nearest_neighbor_distance|"
     r"second_neighbor_distance|distance_to_[a-z_]+)(_|$)", MEAN),
) + AGGREGATION_RULES_V1

#: Non-numeric columns take the first value: text does not add up.
TEXT_AGGREGATION = FIRST

#: What to do with objects that have no children.
NA_POLICIES: Tuple[str, ...] = ("keep", "zero", "drop")

#: Identity columns a merge joins on, and the child's link to its parent.
IDENTITY = ("plateID", "rowID", "columnID", "fieldID")

#: The ``_<object id>.png`` a crop's ``file_name`` in ``png_list`` adds to
#: the image name the object tables carry.
CROP_SUFFIX = r"_\d+\.(png|tif|tiff|jpg|jpeg)$"
PARENT_LINK = "cell_id"
PNG_TABLE = "png_list"
OBJECT_COLUMN = "object_label"

#: The tables that can be merged, and the default primary.
OBJECT_TABLES: Tuple[str, ...] = (
    "cell", "nucleus", "pathogen", "cytoplasm", *ORGANELLE_ROLES,
)
DEFAULT_PRIMARY = "cell"


class MergeError(ConfigurationError, ValueError):
    """Raised when tables cannot be merged; the message gives the reason."""


_duplicate_merge_enabled = ContextVar('spacr_duplicate_merge_enabled', default=False)
_merge_source_frames = ContextVar('spacr_merge_source_frames', default=None)


class _DuplicateObservations(MergeError):
    """Validation refusal carrying duplicate counts, local advice and anonymous key facts."""
    def __init__(self, frames, keys):
        """Record duplicate counts, local advice and anonymous key diagnostics.

        :param frames: source DataFrames indexed by table name.
        :param keys: observation-key columns for each affected table.
        """
        self.counts = {table: int(frame.loc[frame[columns].notna().all(axis=1)]
                                 .duplicated(columns, keep=False).sum())
                       for table, columns in keys.items() for frame in (frames[table],)}
        self.message = '; '.join(_duplicate_observation_message(frames[table], columns, table)
                                 for table, columns in keys.items())
        super().__init__(self.message)
        self._spacr_merge_structure = [_merge_key_structure(frames[table], columns, table, "duplicate_keys")
                                       for table, columns in keys.items()]


@dataclass(frozen=True)
class MergePolicy:
    """How a merge is performed. Every field is a user-facing setting.

    :param primary: the object everything is rolled up onto. Decides what a
        row of the merged table means.
    :param na: what happens to a primary object with no children --
        ``keep`` leaves NaN, ``zero`` fills with 0, ``drop`` removes the row.
        Not interchangeable: a cell with no pathogens genuinely has a pathogen
        count of zero, and genuinely has no pathogen mean intensity at all.
    :param overrides: column -> aggregation; an override takes precedence
        over the rules, for columns where the rule-based choice is wrong.
    :param consolidate_on_cell: whether many-per-cell child tables restrict
        output to cells that contributed a child.
    :param keep_uninfected: preserve cells without pathogens or organelles as
        the uninfected control population even while consolidating.
    :param defaults: the roll-up rules, ``'legacy'`` or ``'per_feature'``
        (:func:`aggregation_for`).
    """

    primary: str = DEFAULT_PRIMARY
    na: str = "keep"
    overrides: Mapping[str, str] = None
    consolidate_on_cell: bool = True
    keep_uninfected: bool = True
    defaults: str = "legacy"

    def __post_init__(self) -> None:
        """Validate the NA policy and retain a private copy of overrides."""
        if self.na not in NA_POLICIES:
            raise MergeError(
                f"na={self.na!r} is not one of {list(NA_POLICIES)}")
        _rollup_rules(self.defaults)
        object.__setattr__(self, "overrides", dict(self.overrides or {}))

    def how_for(self, table: str) -> str:
        """Whether ``table`` keeps cells it contributed no rows for.

        :param table: child object table whose join mode is requested.

        A cell has exactly one cytoplasm and may have multiple nuclei,
        pathogens, or organelles. The
        many-per-cell tables are rolled up to one row per cell first (see
        :func:`roll_up`), and ``consolidate_on_cell`` decides what happens to
        a cell the roll-up found nothing for:

            consolidate_on_cell=True   the analysis is about cells that have
                                       the child, so the join is inner
            consolidate_on_cell=False  keep the cell and leave the child's
                                       columns NA

        Pathogen and organelle tables follow ``keep_uninfected`` so the
        default retains uninfected control cells. Set it to ``False`` to
        restrict the merged table to infected cells.

        A one-row-per-cell table keeps whatever :data:`object_roles.JOIN_HOW`
        declares, because there is no consolidation to decide about.
        """
        from .object_roles import join_how

        name = str(table).strip().lower()
        if not self.consolidate_on_cell and not is_one_row_per_cell(name):
            return "left"
        return join_how(name, keep_uninfected=self.keep_uninfected)


def aggregation_for(column: str, *, numeric: bool = True,
                    overrides: Optional[Mapping[str, str]] = None,
                    level: str = "parent", defaults: str = "legacy") -> str:
    """How ``column`` combines when several children roll up into one parent.

    :param column: measurement column name matched against the ordered
        :data:`AGGREGATION_RULES`.
    :param numeric: text columns take the first value whatever their name.
    :param overrides: explicit choices, which always win.
    :param level: ``'parent'`` for the child -> parent roll-up, or
        ``'summary'`` for the cell -> well, guide or gene summary, whose
        rules are :data:`SUMMARY_AGGREGATION_RULES` (see
        :func:`summary_aggregation_plan`).
    :param defaults: the roll-up rules, ``'legacy'`` (:data:`AGGREGATION_RULES`)
        or ``'per_feature'`` (:data:`PER_FEATURE_AGGREGATION_RULES`).
    :returns: one of :data:`EXPLICIT_AGGREGATIONS`, or at the summary level
        one of :data:`SUMMARY_METHODS`.
    :raises MergeError: for an unknown method, level or defaults.
    """
    if str(level) == "summary":
        return _summary_rule(column, numeric=numeric, overrides=overrides)[0]
    if str(level) != "parent":
        raise MergeError(f"level={level!r} is not 'parent' or 'summary'")
    if overrides and column in overrides:
        chosen = str(overrides[column])
        if chosen not in EXPLICIT_AGGREGATIONS:
            raise MergeError(
                f"{chosen!r} is not an aggregation; choose from "
                f"{list(EXPLICIT_AGGREGATIONS)}")
        return chosen
    if not numeric:
        return TEXT_AGGREGATION
    name = str(column).lower()
    for pattern, how in _rollup_rules(defaults):
        if re.search(pattern, name):
            return how
    return DEFAULT_AGGREGATION


def _rollup_rules(defaults: str) -> Tuple[Tuple[str, str], ...]:
    """The child -> parent rule table that ``defaults`` names."""
    if defaults == "legacy":
        return AGGREGATION_RULES
    if defaults == "per_feature":
        return PER_FEATURE_AGGREGATION_RULES
    raise MergeError(f"aggregation_defaults={defaults!r} is not one of "
                     f"{list(AGGREGATION_DEFAULTS)}")


def aggregation_plan(frame: pd.DataFrame, *,
                     overrides: Optional[Mapping[str, str]] = None,
                     skip: Sequence[str] = (),
                     defaults: str = "legacy") -> Dict[str, str]:
    """The aggregation chosen for every column -- what the user gets shown.

    :param frame: child-object table whose columns will be rolled up.
    :param overrides: explicit column -> method choices, which always win.
    :param skip: columns left out of the plan, such as the group keys.
    :param defaults: ``'legacy'`` or ``'per_feature'``, as in
        :func:`aggregation_for`.
    :returns: column -> method, in the frame's column order.

    Returned rather than applied silently so the settings panel can display
    it and the user can override any of it.
    """
    plan: Dict[str, str] = {}
    for column in frame.columns:
        if column in skip:
            continue
        numeric = pd.api.types.is_numeric_dtype(frame[column])
        plan[column] = aggregation_for(column, numeric=numeric,
                                       overrides=overrides, defaults=defaults)
    return plan


def _grouped_axial_mean(grouped, columns: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Axial circular mean and resultant length of ``columns`` per group.

    :param grouped: a ``DataFrameGroupBy`` over the rows.
    :param columns: the angle columns, in radians.
    :returns: ``(angles, coherence)``, both indexed by group.
    """
    frame = grouped.obj[list(columns)].astype(float)
    keys = grouped.keys if isinstance(grouped.keys, list) else [grouped.keys]
    by = [grouped.obj[key] for key in keys]
    sin = np.sin(2.0 * frame).groupby(by, dropna=False, sort=grouped.sort,
                                       observed=True).mean()
    cos = np.cos(2.0 * frame).groupby(by, dropna=False, sort=grouped.sort,
                                       observed=True).mean()
    return 0.5 * np.arctan2(sin, cos), np.hypot(sin, cos)


def _apply_rollup_plan(grouped, plan: Mapping[str, str]) -> pd.DataFrame:
    """Aggregate one grouped child table by a roll-up plan.

    Sums keep NaN for a group with no value, ``any``/``all`` stay boolean
    with NaN for an empty group, and ``circmean_axial`` takes the axial
    circular mean (:func:`circmean_axial`).
    """
    axial = [column for column, how in plan.items() if how == CIRCMEAN_AXIAL]
    out = grouped.agg({column: (MEAN if how == CIRCMEAN_AXIAL else how)
                       for column, how in plan.items()})
    summed = [column for column, how in plan.items() if how == SUM]
    if summed:
        out[summed] = grouped[summed].sum(min_count=1)
    for column, how in plan.items():
        if how in ("any", "all"):
            out[column] = out[column].astype("boolean").mask(grouped[column].count().eq(0))
    if axial:
        angles, _coherence = _grouped_axial_mean(grouped, axial)
        out[axial] = angles.reindex(out.index)
    return out


def circmean_axial(values) -> Tuple[float, float]:
    """The mean direction of axes, and how strongly they share one.

    :param values: angles in radians of undirected axes, such as
        ``orientation`` from :func:`skimage.measure.regionprops` (in
        ``[-pi/2, pi/2]``); NaN values are left out.
    :returns: ``(angle, coherence)``: ``angle`` = ``atan2(mean sin 2t,
        mean cos 2t) / 2`` in ``(-pi/2, pi/2]``, and ``coherence``, the
        length of the mean resultant of ``2t``: 1 when every axis points
        the same way, near 0 for axes in every direction. Both are NaN
        without a value.

    An axis at +89 degrees and one at -89 degrees are 2 degrees apart, but
    their arithmetic mean is 0 degrees, perpendicular to both. Doubling the
    angle makes an axis a point on the circle (period pi), where the mean of
    the unit vectors is the mean direction (Mardia and Jupp 2000, section
    2.4).
    """
    angles = np.asarray(values, dtype=float).ravel()
    angles = angles[np.isfinite(angles)]
    if not angles.size:
        return float("nan"), float("nan")
    sin, cos = float(np.sin(2.0 * angles).mean()), float(np.cos(2.0 * angles).mean())
    return 0.5 * float(np.arctan2(sin, cos)), float(np.hypot(sin, cos))


#: The methods of the cell -> well, guide or gene summary (item 937).
#: ``drop`` leaves the column out; ``constant`` keeps the group's one value
#: and stops when a group has two; ``fraction`` is the mean of a flag,
#: written as ``<column>_fraction``; ``mean_sum`` is the per-cell mean plus
#: the total as ``<column>_sum``; ``circmean_axial`` is
#: :func:`circmean_axial` plus ``<column>_coherence``; ``fisher_z_mean``
#: averages correlations as ``tanh(mean(atanh(r)))`` with ``r`` clipped to
#: +-0.999; ``trimmed_mean`` drops 10 % of each tail.
SUMMARY_METHODS: Tuple[str, ...] = (
    "median", "mean", "trimmed_mean", "fisher_z_mean", "fraction",
    "mean_sum", "sum", "min", "max", "circmean_axial", "constant", "first",
    "drop",
)

#: Cell -> well, guide or gene defaults, ``(pattern, method, reason)``,
#: FIRST MATCH WINS on the lower-cased column name (item 937). A numeric
#: column no rule names takes the median and is listed as ``unruled`` in
#: :func:`summary_aggregation_plan`.
SUMMARY_AGGREGATION_RULES: Tuple[Tuple[str, str, str], ...] = (
    (r"(^|_)(measurement_units|measurement_ndim|feature_definitions|"
     r"foci_parameters|n_z|"
     r"voxel_size_[a-z0-9_]+|"
     r"measurement_spacing_[xyz])$", "constant",
     "A provenance stamp, not a measurement: it is kept once, and a group "
     "that mixes two values mixes units, so the summary stops."),
    (r"^(plate|plateid|plate_name|well|wellid|row|rowid|row_name|column|"
     r"columnid|column_name|field|fieldid|field_name|site|tile|timeid|"
     r"time_id|guide|sgrna|gene|gene_symbol_0|barcode|file_name|path_name|"
     r"png_path)$|(^|_)(object_label|label|labels|id|ids|object_id|prcfo|"
     r"prcf|prc)$", "drop",
     "An identifier has no average; the group keys name the row."),
    (r"^(distance|refined)$", "drop",
     "Bookkeeping of the phenotype-to-sequencing link, not a phenotype."),
    (r"(^|_)area_bbox$", "median",
     "A per-cell size; the median resists debris and clumps."),
    (r"(^|_)(centroid|bbox|coords?)(_|-|$)|(^|_)c[xy]$|"
     r"(^|_)distance_to_field_edge$", "drop",
     "Where a cell sits in its field is an acquisition artefact, not a "
     "phenotype."),
    (r"(^|_)orientation$", "circmean_axial",
     "An axis angle wraps at +-pi/2: +89 and -89 degrees are 2 degrees apart "
     "but average to 0. The axial circular mean does not, and the coherence "
     "says whether the cells share a direction at all."),
    (r"(^|_)is_[a-z0-9_]+$|(^|_)(mitotic|mitotic_noflat|touches_field_edge|"
     r"owned|enclosed|infected|monolayer_ok|weighted_hu_degenerate)$", "fraction",
     "A yes/no flag: its mean is the share of cells with it, where a median "
     "gives only 0 or 1."),
    (r"(^|_)(neighbors_within_\d+|neighbours_within_\d+|touching_neighbors|"
     r"touching_neighbours)$", "mean",
     "Each neighbour pair is counted from both sides, so a total counts it "
     "twice; the per-cell mean is the local density."),
    (r"^n_[a-z_]+$|(^|_)(count|[a-z]+_count|n_objects|"
     r"skeleton_branch_points|filament_branch_points)$", "mean_sum",
     "A count per cell: the per-cell mean compares wells with different "
     "numbers of cells, and <column>_sum keeps the total."),
    (r"(^|_)(fraction|frac_at_d_\d+|mean_frac_\d+|frac_high\d+|frac_low\d+|"
     r"percent_touching|eccentricity|solidity|extent|form_factor|"
     r"manders_m[12]|otsu_m[12]|raw_overlap|costes_m[12]|rwc[12]|m[12]_correlation(_\d+)?|"
     r"manders_overlap_coefficient|overlap_coefficient|puncta_overlap_ij|"
     r"puncta_overlap_ji)(_|$)", "mean",
     "A share bounded by 0 and 1: the mean is the expected share per cell "
     "and has no heavy tail, where the median of many zeros hides a shift."),
    (r"(^|_)filament_(length|density)$", "mean",
     "0 in every cell without a filament: the mean shows a change in few "
     "cells, where the median of many zeros hides it."),
    (r"(^|_)(haralick|pftas|lbp|gabor|granularity|homogeneity|blur)(_|$)",
     "median",
     "A per-cell texture statistic; the median, as Brieflow and "
     "CellProfiler profiles use, resists outlier cells."),
    (r"(^|_)(pearson_correlation|pearson|spearman|icq|nmi|k[12]|lstsq_slope_(ij|ji))$|"
     r"(^|_)correlation_[a-z0-9_]+$", "median",
     "A correlation coefficient: the median needs no Fisher transform, "
     "which breaks at r = +-1 in small objects; fisher_z_mean is an "
     "override."),
    (r"(^|_)(mean|median|min|max|integrated|mode)_intensity$|"
     r"(^|_)(percentile_\d+|(mean|max|min|integrated)_edge|mean_radius|"
     r"median_radius|mass_displacement|inside_outside_ratio|foci_contrast)$|"
     r"(^|_)(outside|inside|periphery)_[a-z0-9_]+$", "median",
     "An intensity or its location: per-cell intensities are skewed by "
     "bright debris and mitotic cells, so the median, the image-profiling "
     "standard, is robust."),
    (r"(^|_)(std|range|iqr|mad|cv|gini|skew|kurtosis|entropy)_intensity$|"
     r"(^|_)(std_edge|radial_cv_\d+)$", "median",
     "The spread of one cell's pixels: a per-cell statistic to summarise, "
     "robustly, not to pool."),
    (r"(^|_)(area|area_filled|area_convex|convex_area|filled_area|"
     r"perimeter|perimeter_crofton|major_axis_length|minor_axis_length|"
     r"axis_major_length|axis_minor_length|equivalent_diameter(_area)?|"
     r"feret_diameter_max|max_radius|radius_px|euler_number|compactness|"
     r"skeleton_length|hu_\d+|weighted_hu_\d+|zernike_\d+)$|"
     r"(^|_)volume(_|$)", "median",
     "A per-cell size or shape, skewed by clumps and debris; the median is "
     "robust. Compactness is not bounded above, so it is here and not with "
     "the shares."),
    (r"(^|_)(nearest_neighbor_distance|second_neighbor_distance|"
     r"distance_to_[a-z_]+|centre_to_[a-z_]+|center_to_[a-z_]+|"
     r"relative_radial_position)$", "median",
     "A distance, skewed by sparse regions; the median is robust."),
    (r"^emb_", "median",
     "An embedding dimension, reduced as embedding_aggregate's well_median."),
)

#: What a numeric column no summary rule names gets.
SUMMARY_DEFAULT = "median"

_SUMMARY_UNRULED = ("A column no rule names takes the robust median; it is "
                    "listed so a new feature without a rule is seen.")


def _summary_rule(column: str, *, numeric: bool = True,
                  overrides: Optional[Mapping[str, str]] = None) -> Tuple[str, str, str]:
    """``(method, rule, reason)`` for one column at the summary level."""
    name = str(column).lower()
    overrides = dict(overrides or {})
    matched = ([column] if column in overrides
               else [key for key in overrides if re.search(str(key), name)][:1])
    for key in matched:
        chosen = str(overrides[key])
        if chosen not in SUMMARY_METHODS:
            raise MergeError(f"{chosen!r} is not a summary aggregation; "
                             f"choose from {list(SUMMARY_METHODS)}")
        return chosen, f"override:{key}", "Chosen in aggregation_overrides."
    for pattern, method, reason in SUMMARY_AGGREGATION_RULES:
        if re.search(pattern, name):
            if not numeric and method != "constant":
                break
            return method, pattern, reason
    if not numeric:
        return "drop", "text", "Text has no average; it is left out."
    return SUMMARY_DEFAULT, "unruled", _SUMMARY_UNRULED


def summary_aggregation_plan(frame: pd.DataFrame, *,
                             overrides: Optional[Mapping[str, str]] = None,
                             skip: Sequence[str] = ()) -> pd.DataFrame:
    """The method every column gets when cells are summarised per group.

    :param frame: the per-cell table (or only its columns and dtypes).
    :param overrides: column name or regular expression -> one of
        :data:`SUMMARY_METHODS`; wins over :data:`SUMMARY_AGGREGATION_RULES`.
    :param skip: columns left out, such as the group keys.
    :returns: one row per column: ``column``, ``method``, ``rule`` (the
        matching pattern, ``override:<key>``, ``text`` or ``unruled``),
        ``reason`` and ``family`` (from
        :func:`spacr.feature_dict.parse_column`).
    :raises MergeError: for an override that is not a summary method.
    """
    from .feature_dict import parse_column

    rows = []
    for column in frame.columns:
        if column in skip:
            continue
        numeric = (pd.api.types.is_numeric_dtype(frame[column])
                   or pd.api.types.is_bool_dtype(frame[column]))
        method, rule, reason = _summary_rule(column, numeric=numeric,
                                             overrides=overrides)
        try:
            family = parse_column(str(column)).family
        except Exception:
            family = "unknown"
        rows.append({"column": column, "method": method, "rule": rule,
                     "reason": reason, "family": family})
    return pd.DataFrame(rows, columns=["column", "method", "rule", "reason",
                                       "family"])


def _fisher_z(values: pd.DataFrame) -> pd.DataFrame:
    """Fisher's z of correlations, clipped to +-0.999 first."""
    return np.arctanh(values.astype(float).clip(-0.999, 0.999))


def _summarise_block(method: str, values: pd.DataFrame, by) -> pd.DataFrame:
    """One summary method over ``values`` grouped by the ``by`` series.

    :param method: a numeric method of :data:`SUMMARY_METHODS`.
    :param values: the columns that take it, as floats.
    :param by: the group series, aligned with ``values``.
    :returns: one row per group, one column per input column.
    """
    if method == "fisher_z_mean":
        return np.tanh(_fisher_z(values).groupby(by, sort=True, observed=True,
                                                 dropna=False).mean())
    group = values.groupby(by, sort=True, observed=True, dropna=False)
    if method == "median":
        return group.median()
    if method in ("mean", "fraction", "mean_sum"):
        return group.mean()
    if method == "sum":
        return group.sum(min_count=1)
    if method == "min":
        return group.min()
    if method == "max":
        return group.max()
    if method == "trimmed_mean":
        return group.agg(_trimmed_mean_10)
    raise MergeError(f"{method!r} is not a numeric summary method")


def _trimmed_mean_10(series: pd.Series) -> float:
    """The mean after 10 % of each tail is dropped; NaN without a value."""
    from scipy.stats import trim_mean

    values = series.dropna()
    return float(trim_mean(values, 0.1)) if len(values) else float("nan")


def aggregate_by_feature(frame: pd.DataFrame, by, *,
                         columns: Optional[Sequence[str]] = None,
                         overrides: Optional[Mapping[str, str]] = None,
                         count_sum: bool = True, drop_positions: bool = True,
                         n_column: str = "n_cells") -> pd.DataFrame:
    """One row per group, each column summarised by its own default.

    :param frame: one row per cell.
    :param by: the group column or columns, such as ``['plate', 'well']``.
    :param columns: the columns to summarise; all but ``by`` when None.
    :param overrides: as :func:`summary_aggregation_plan`.
    :param count_sum: write ``<column>_sum`` beside a count's per-cell mean.
    :param drop_positions: leave positions out; False takes their median.
    :param n_column: the name of the cells-per-group column.
    :returns: the group keys, ``n_column`` and the summaries, in the
        frame's column order; a flag ``x`` becomes ``x_fraction``, an
        orientation gains ``<column>_coherence`` and a count
        ``<column>_sum``. ``attrs['aggregation_plan']`` holds the plan's
        rows (:func:`summary_aggregation_plan`) as a list of dicts.
    :raises MergeError: when a provenance stamp differs within a group, or
        the rows were measured with different feature definitions.
    """
    keys = [by] if isinstance(by, str) else list(by)
    _refuse_mixed_definitions({"the table": frame})
    chosen = [c for c in (frame.columns if columns is None else columns)
              if c not in keys and c in frame.columns]
    plan = summary_aggregation_plan(frame[chosen], overrides=overrides)
    if not drop_positions:
        moved = plan["rule"].str.contains("centroid", regex=False) & plan["method"].eq("drop")
        plan.loc[moved, "method"] = "median"
    grouped = frame.groupby(keys, sort=True, observed=True, dropna=False)
    size = grouped.size()
    methods = dict(zip(plan["column"], plan["method"]))
    numeric = frame[[c for c, m in methods.items() if m not in ("drop", "constant", "first")]]
    numeric = numeric.astype({c: float for c in numeric.columns
                              if pd.api.types.is_bool_dtype(numeric[c])})
    by_values = [frame[key] for key in keys]
    group = numeric.groupby(by_values, sort=True, observed=True, dropna=False)
    results: Dict[str, pd.Series] = {}
    for method in ("median", "mean", "fraction", "mean_sum", "sum", "min",
                   "max", "fisher_z_mean", "trimmed_mean"):
        names = [c for c, m in methods.items() if m == method]
        if names:
            results.update(_summarise_block(method, numeric[names], by_values).items())
    axial = [c for c, m in methods.items() if m == "circmean_axial"]
    coherence = {}
    if axial:
        sin = np.sin(2.0 * numeric[axial]).groupby(by_values, sort=True, observed=True,
                                                   dropna=False).mean()
        cos = np.cos(2.0 * numeric[axial]).groupby(by_values, sort=True, observed=True,
                                                   dropna=False).mean()
        results.update((0.5 * np.arctan2(sin, cos)).items())
        coherence = dict(np.hypot(sin, cos).items())
    totals = {}
    if count_sum:
        counted = [c for c, m in methods.items() if m == "mean_sum"]
        if counted:
            totals = dict(group[counted].sum(min_count=1).items())
    for column, method in methods.items():
        if method not in ("constant", "first"):
            continue
        values = frame.groupby(keys, sort=True, observed=True, dropna=False)[column]
        if method == "constant" and (values.nunique(dropna=True) > 1).any():
            raise MergeError(f"{column} differs within a group, so one summary "
                             f"row would mix two values (such as two units); "
                             f"summarise the groups apart")
        results[column] = values.first()
    out: Dict[str, pd.Series] = {n_column: size}
    for column, method in methods.items():
        if method == "drop" or column not in results:
            continue
        name = f"{column}_fraction" if method == "fraction" else column
        out[name] = results[column]
        if column in coherence:
            out[f"{column}_coherence"] = coherence[column]
        if column in totals:
            out[f"{column}_sum"] = totals[column]
    table = pd.concat(out, axis=1) if out else pd.DataFrame(index=size.index)
    table.index = size.index
    table = table.reset_index()
    table.attrs["aggregation_plan"] = plan.to_dict("records")
    return table


def table_names(db_path: str) -> Tuple[str, ...]:
    """Every table in the database, excluding SQLite's own internals.

    :param db_path: path to the measurement database.
    :returns: the table names, sorted.
    """
    from . import store

    with store.open(store.locate(db_path), verify="none") as opened:
        return tuple(opened.tables())


def mergeable_tables(db_path: str) -> Tuple[str, ...]:
    """The object tables in this database, in preference order.

    :param db_path: path to the SQLite database to inspect.
    """
    present = set(table_names(db_path))
    return tuple([t for t in OBJECT_TABLES if t in present]
                 + ([PNG_TABLE] if PNG_TABLE in present else []))


def _read(db_path: str, table: str) -> pd.DataFrame:
    """Read every row and column from one quoted database table.

    Column names are kept as stored, because merge definitions name the
    columns the database schema reports.
    """
    cached = _merge_source_frames.get()
    if cached is not None and cached[0] == str(Path(db_path).resolve()) and table in cached[1]:
        return cached[1][table].copy()
    from .tabular import read_database

    return read_database(db_path, [table], canonicalise=False, report=None,
                         migrate=False, read_only=True,
                         chunksize=2**31 - 1)[0]


def _keys_in(frame: pd.DataFrame, *, include_file_name: bool = False) -> List[str]:
    """Return canonical identity columns present, in identity order."""
    return [c for c in (*IDENTITY, "timeID", "time_id", "file_name")
            if c in frame.columns and (include_file_name or c != "file_name")]


def _merge_key_structure(frame, keys, table, reason):
    """Describe key cardinality using canonical names and anonymous counts."""
    canonical = (*IDENTITY, "timeID", "time_id", "file_name", OBJECT_COLUMN)
    complete = bool(keys) and len(set(keys)) == len(keys) and set(keys).issubset(frame)
    return {
        "reason": reason,
        "table": _table_role(table) if _has_anchor(table) else "custom",
        "present": [key for key in canonical if key in frame],
        "selected": [key for key in canonical if key in keys],
        "custom_key_count": sum(key not in canonical for key in keys),
        "missing_canonical": [key for key in canonical if key in keys and key not in frame],
        "missing_custom_count": sum(key not in canonical and key not in frame for key in keys),
        "rows": len(frame),
        "unique_keys": len(frame[keys].drop_duplicates()) if complete else None,
        "duplicate_rows": int(frame.duplicated(keys, keep=False).sum()) if complete else None,
        "null_rows": int(frame[keys].isna().any(axis=1).sum()) if complete else None,
    }


def _duplicate_observation_error(frame, keys, table):
    """Keep local identity advice separate from anonymous cardinality facts."""
    error = MergeError(_duplicate_observation_message(frame, keys, table))
    error._spacr_merge_structure = _merge_key_structure(frame, keys, table, "duplicate_keys")
    return error


def _duplicate_observation_message(frame, keys, table):
    """Describe repeated keys and existing identity columns that distinguish rows.

    :param frame: source observations, read without changing their values.
    :param keys: the currently selected observation-key columns.
    :param table: table name used in the local validation message.
    :returns: key advice, including whether complete identities still repeat.
    """
    repeated = frame.loc[frame.duplicated(keys, keep=False)]
    prefix = f"{table}: {len(repeated)} rows have duplicate observation keys {list(keys)}. "
    candidates = [column for column in (*_keys_in(frame, include_file_name=True), OBJECT_COLUMN)
                  if column in frame and column not in keys]
    selected = []
    groups = len(repeated[list(keys)].drop_duplicates())
    for column in candidates:
        count = len(repeated[[*keys, *selected, column]].drop_duplicates())
        if count > groups:
            selected.append(column)
            groups = count
    if selected:
        remaining = int(frame.duplicated([*keys, *selected], keep=False).sum())
        advice = f"Add these existing identity columns to the chosen keys: {', '.join(selected)}. "
        if not remaining:
            return prefix + advice + "They distinguish the observations; the source rows were not changed."
        return (prefix + advice + f"Even with those columns, {remaining} rows repeat complete "
                "observation identities. Inspect the repeated records and measurement-run history; "
                "they cannot be separated by these keys. The source rows were not changed.")
    if OBJECT_COLUMN in frame and (set(IDENTITY).issubset(frame) or 'file_name' in frame):
        return (prefix + "These rows already repeat the full available image/object identity. "
                "Inspect the repeated records and measurement-run history; adding identity "
                "columns cannot separate them. The source rows were not changed.")
    return (prefix + "Choose explicit keys that distinguish these observations in Customize merging, "
            "or inspect the repeated source records. No source rows were changed.")


def _full_observation_keys(frame, table):
    """Find available image/object identity columns or a PNG path identity.

    :param frame: source observations whose available columns are inspected.
    :param table: source table name, used to recognize the PNG table.
    :returns: available identity columns, or an empty list without a supported identity.
    """
    if OBJECT_COLUMN in frame and (set(IDENTITY).issubset(frame) or 'file_name' in frame):
        return _keys_in(frame, include_file_name=True) + [OBJECT_COLUMN]
    if table == PNG_TABLE and 'png_path' in frame:
        return _keys_in(frame, include_file_name=True) + ['png_path']
    return []


def _collapse_duplicate_observations(frame, keys, table, overrides):
    """Aggregate complete duplicate identities while retaining other source rows.

    :param frame: source observations to consolidate without modifying the input.
    :param keys: columns defining each complete observation identity.
    :param table: source table name for aggregation overrides and local errors.
    :param overrides: aggregation methods keyed by column or table.column.
    :returns: consolidated rows sorted by their original index, with the original columns.
    :raises MergeError: if an identifier override is not first or last, or
        duplicate identities disagree about an identifier or parent link.
    """
    complete = frame[keys].notna().all(axis=1)
    repeated = complete & frame.duplicated(keys, keep=False)
    duplicates = frame.loc[repeated]
    grouped = duplicates.groupby(keys, sort=False, dropna=False)
    methods = {}
    for column in frame:
        if column in keys:
            continue
        chosen = overrides.get(table + '.' + column, overrides.get(column))
        identifier = bool(re.search(r'(^|_)(ids?|labels?|prc|prcf|prcfo)$|ID$', str(column)))
        if identifier:
            if chosen is not None and chosen not in ('first', 'last'):
                raise MergeError(f'{table}.{column}: duplicate merging must preserve identifiers; '
                                 'choose first or last, never an arithmetic aggregation.')
            if (grouped[column].nunique(dropna=False) > 1).any():
                raise MergeError(f'{table}.{column}: duplicate identities disagree about an identifier '
                                 'or parent link; correct that relationship before merging.')
            methods[column] = 'first'
        else:
            methods[column] = aggregation_for(column,
                numeric=pd.api.types.is_numeric_dtype(frame[column]),
                overrides={column: chosen} if chosen is not None else None)
    if methods:
        collapsed = _apply_rollup_plan(grouped, methods).reset_index()
    else:
        collapsed = duplicates[keys].drop_duplicates().copy()
    collapsed.index = pd.Index([duplicates.index[indices[0]] for indices in grouped.indices.values()])
    combined = pd.concat([frame.loc[~repeated], collapsed]) if (~repeated).any() else collapsed
    return combined.sort_index(kind='stable')[frame.columns].reset_index(drop=True)


@contextlib.contextmanager
def _merge_duplicate_sources(db_path, tables, overrides=None, standard=False, observation_keys=None):
    """Yield validated source frames, consolidating duplicates only after opt-in.

    Reuse an enclosing source-frame context for the same database and tables.
    Newly read frames remain local; the source database is not changed.

    :param db_path: source database whose tables are read.
    :param tables: names of the required source tables.
    :param overrides: optional column or table.column aggregation methods.
    :param standard: require the base image keys in applicable child tables.
    :param observation_keys: optional selected observation keys per table.
    :yields: table-name to source-frame mapping for the active merge context.
    :raises MergeError: if identity keys or relationships are invalid, or
        repeated complete identities require duplicate-merging opt-in.
    """
    path = str(Path(db_path).resolve())
    cached = _merge_source_frames.get()
    if cached is not None and cached[0] == path and set(tables).issubset(cached[1]):
        yield cached[1]
        return
    frames = {table: _read(db_path, table) for table in dict.fromkeys(tables)}
    for table, chosen in (observation_keys or {}).items():
        frame = frames[table]
        actual = _full_observation_keys(frame, table)
        combined = list(dict.fromkeys([*chosen, *actual]))
        if (actual and frame.duplicated(chosen).any()
                and len(frame[combined].drop_duplicates()) > len(frame[chosen].drop_duplicates())):
            raise _duplicate_observation_error(frame, chosen, table)
    if standard:
        base = next(iter(frames))
        image_keys = _keys_in(frames[base], include_file_name=True)
        for table, frame in frames.items():
            anchor = anchor_column(table) if _has_anchor(table) else PARENT_LINK
            if table == base or (anchor not in frame and table != PNG_TABLE):
                continue
            missing = set(image_keys) - set(frame)
            if missing:
                raise MergeError(f"{table}: missing keys {', '.join(sorted(missing))}. "
                                 'Use Customize merging to map the actual columns.')
    repeated = {}
    for table, frame in frames.items():
        keys = _full_observation_keys(frame, table)
        if keys and frame.loc[frame[keys].notna().all(axis=1)].duplicated(keys).any():
            repeated[table] = keys
    if repeated and not _duplicate_merge_enabled.get():
        raise _DuplicateObservations(frames, repeated)
    for table, keys in repeated.items():
        frames[table] = _collapse_duplicate_observations(frames[table], keys, table, overrides or {})
    token = _merge_source_frames.set((path, frames))
    try:
        yield frames
    finally:
        _merge_source_frames.reset(token)


def object_keys(values: pd.Series) -> pd.Series:
    """Object identifiers as integers, whatever spelling they arrived in.

    :param values: object-label series to coerce to nullable integers.

    The object key is an integer in every object table and text in
    ``png_list`` -- ``'o5'`` -- so merging the two raised

        you are trying to merge on int64 and object columns for key
        object_label

    which names the dtypes and not the tables, and stopped the whole merge.
    The ``'o5'`` form is translated by the existing parser, which handles
    ``'omulti'``, ``'onone'``, ``'error'`` and NULL;
    plain numeric text is converted directly. Anything left becomes NA, so
    those rows do not match rather than causing the merge to fail.
    """
    if pd.api.types.is_numeric_dtype(values):
        return pd.to_numeric(values, errors="coerce").astype("Int64")
    text = values.astype("string")
    if text.str.match(r"^[a-zA-Z]", na=False).any():
        from .utils import object_label_from_png_id
        return pd.Series(object_label_from_png_id(values),
                         index=values.index).astype("Int64")
    return pd.to_numeric(text, errors="coerce").astype("Int64")


def _align_keys(left: pd.DataFrame, right: pd.DataFrame,
                keys: Sequence[str]) -> None:
    """Make both sides of a merge agree on the TYPE of every key.

    In place, on copies the caller owns. Identity columns are compared as
    text because a plate called ``1`` is read as an integer from one table and
    a string from another depending on what else is in the column -- the same
    class of failure as the object key, and just as fatal to a merge.
    """
    for key in keys:
        if key not in left.columns or key not in right.columns:
            continue
        if key == OBJECT_COLUMN:
            left[key] = object_keys(left[key])
            right[key] = object_keys(right[key])
        elif not (pd.api.types.is_numeric_dtype(left[key])
                  and pd.api.types.is_numeric_dtype(right[key])):
            left[key] = left[key].astype("string")
            right[key] = right[key].astype("string")


def aggregation_overrides(policy: MergePolicy, table: str) -> Dict[str, str]:
    """Resolve global rules and table-qualified per-column overrides.

    :param policy: Shared merge policy.
    :param table: Source table whose aggregation rules are requested.
    :returns: Unqualified column-to-method mapping for this table.
    """
    overrides = {c: value for c, value in policy.overrides.items() if "." not in c}
    overrides.update({c[len(table) + 1:]: value for c, value in policy.overrides.items()
                      if c.startswith(table + ".")})
    return overrides


def roll_up(child: pd.DataFrame, keys: Sequence[str], *,
            name: str, policy: MergePolicy) -> pd.DataFrame:
    """Aggregate ``child`` onto its parent, one rule per column.

    :param child: child-object rows to group and aggregate.
    :param keys: the parent's identity in the child -- the identity columns
        plus the parent link.
    :param name: the child table's name, used to prefix its columns.
    :param policy: merge policy supplying per-column aggregation overrides.
    :returns: one row per parent, columns prefixed with ``name``.
    :raises MergeError: the child has none of the keys.

    An unmeasured group is missing, never a measured zero. Regression and both
    interactive merge consumers use this same rule.
    """
    missing = [k for k in keys if k not in child.columns]
    if missing:
        raise MergeError(
            f"{name} has no {', '.join(missing)}, so its rows cannot be "
            f"matched to a parent; re-run Measure with the parent mask set")

    overrides = aggregation_overrides(policy, name)
    plan = aggregation_plan(child, overrides=overrides, skip=keys,
                            defaults=policy.defaults)
    grouped = child.groupby(list(keys), dropna=False)

    out = _apply_rollup_plan(grouped, plan)
    count_column = "count"
    while count_column in out or f"{name}_{count_column}" in out:
        count_column = "source_" + count_column
    measured_column = "measured"
    while measured_column in out or f"{name}_{measured_column}" in out:
        measured_column = "source_" + measured_column
    out[count_column] = grouped.size()

    measured_columns = [c for c in plan
                        if plan[c] != FIRST and c in child.columns]
    if measured_columns:
        non_null = grouped[measured_columns].count()
        out[measured_column] = non_null.min(axis=1)
        short = {c: int((non_null[c] < out[count_column]).sum())
                 for c in measured_columns
                 if (non_null[c] < out[count_column]).any()}
        if short:
            worst = sorted(short.items(), key=lambda kv: -kv[1])[:5]
            LOG.info(
                "%s roll-up: %d column(s) had missing values that pandas "
                "skips silently; worst affected %s. `%s` carries "
                "the smallest contributing count per parent, and is less "
                "than `%s` wherever this happened.",
                name, len(short),
                ", ".join(f"{c} ({n} parents)" for c, n in worst),
                f"{name}_{measured_column}", f"{name}_{count_column}")
    else:
        out[measured_column] = out[count_column]

    out = out.reset_index()

    renamed = {c: f"{name}_{c}" for c in out.columns
               if c not in keys and not str(c).startswith(f"{name}_")}
    return out.rename(columns=renamed)


#: What happens when the same column arrives from two tables carrying
#: DIFFERENT values for the same object. ``warn`` prints and keeps the
#: left-hand one; ``raise`` stops the analysis.
CONFLICT_POLICIES: Tuple[str, ...] = ("warn", "raise")


#: Columns that name WHICH object a row is, rather than measuring it. Both
#: tables read them off the same image, so they must match -- and when they
#: do not, the two tables are describing different objects under one
#: identity. Everything else is a measurement: cell ``area`` and cytoplasm
#: ``area`` are SUPPOSED to differ, and reporting that as a conflict would
#: bury the real ones.
MUST_AGREE: Tuple[str, ...] = IDENTITY + (
    "prc", "prcf", "prcfo", "cell_id", "timeID", "time_id",
    "plate_name", "row_name", "column_name", "field_name",
)


#: Columns that must agree only between tables sharing one LABEL SPACE.
#:
#: `object_label` was in MUST_AGREE and should not have been. A cell's
#: object_label is its label in the CELL mask and a pathogen's is its label
#: in the PATHOGEN mask -- two separate labellings of two separate objects,
#: with no reason on earth to coincide. Joining cell to pathogen therefore
#: warned about nearly every row of every healthy screen:
#:
#:     'object_label': 60095 of 60816 objects disagree between cell and
#:     pathogen (e.g. prcfo 0, 1, 2, 3, 4)
#:
#: which says "a defect in the data no analysis should quietly average
#: over" about data that is exactly right. A warning that fires on the
#: normal case teaches its reader to ignore it, and the real conflicts it
#: was built for go with it.
#:
#: Cytoplasm is the exception and the reason the column is not simply
#: dropped from the check: it is the cell minus its nucleus, carries the
#: CELL's label, and a disagreement there is a genuine mismatch.
SAME_LABEL_SPACE: Dict[str, Tuple[str, ...]] = {
    "object_label": ("cell", "cytoplasm"),
}


def _shares_a_label_space(column: str, left_name: str, right_name: str) -> bool:
    """Whether ``column`` has to agree between these two tables in particular.

    :data:`MUST_AGREE` is a flat list and cannot express "these two columns
    are the same fact only when the tables are related". `object_label` is
    that case -- see :data:`SAME_LABEL_SPACE`.

    :returns: True when both table names are in the column's label space.
    """
    space = SAME_LABEL_SPACE.get(str(column))
    if not space:
        return False
    return all(any(name in str(side) for name in space)
               for side in (left_name, right_name))


class ColumnConflict(MergeError):
    """One column, two tables, two different values for the same object."""


def _columns_agree(left: pd.Series, right: pd.Series) -> pd.Series:
    """Row-wise equality where a missing value cannot disagree with anything.

    ``NaN != NaN`` is right for arithmetic and wrong here: a column absent
    from both tables for a given object is not a disagreement about it.

    EITHER side missing, not only both. An UNINFECTED CELL is a cell kept on
    purpose -- ``keep_uninfected=True`` -- that has no pathogen row, so every
    column from the pathogen table is absent for it. Comparing a present
    plateID against that absence counted as a conflict, and plate1 reported

        'plateID': 172 of 553 objects disagree between cell and pathogen

    where 172 is exactly the number of cells with no pathogen in them. The
    data is right, the cells were kept deliberately, and the identity columns
    were being compared against nothing at all.
    """
    both_missing = left.isna() | right.isna()
    if (pd.api.types.is_numeric_dtype(left)
            and pd.api.types.is_numeric_dtype(right)):
        same = pd.Series(
            np.isclose(pd.to_numeric(left, errors="coerce"),
                       pd.to_numeric(right, errors="coerce"),
                       rtol=1e-9, atol=1e-12, equal_nan=True),
            index=left.index)
    else:
        same = left.astype(object).eq(right.astype(object))
    return same | both_missing


def reconcile_duplicates(frame: pd.DataFrame, suffix: str, *,
                         key: str = "prcfo",
                         left_name: str = "the primary table",
                         right_name: str = "the joined table",
                         on_conflict: str = "warn") -> pd.DataFrame:
    """Collapse ``col``/``col+suffix`` pairs that agree; report those that do not.

    Joining two measurement tables gives every shared column twice --
    ``plateID`` and ``plateID_cytoplasm`` hold the same plate written by two
    stages of the same run. Carrying both doubles the width of the frame and
    invites a downstream reader to pick the wrong one.

    The pair is therefore compared, object by object, rather than assumed: identical
    columns collapse to one, and a column that disagrees means the two tables
    describe different objects under the same identity, which is a defect in
    the data no analysis should quietly average over.

    :param frame: the merged frame, modified only by dropping columns.
    :param suffix: what the merge appended to the right-hand duplicates.
    :param key: the identity the comparison is reported against.
    :param on_conflict: ``warn`` keeps the left-hand column and prints;
        ``raise`` stops with :class:`ColumnConflict`.
    :returns: the frame with agreeing duplicates dropped.
    :raises ColumnConflict: a pair disagrees and ``on_conflict='raise'``.
    """
    if on_conflict not in CONFLICT_POLICIES:
        raise MergeError(
            f"on_conflict={on_conflict!r} is not one of "
            f"{list(CONFLICT_POLICIES)}")
    if not suffix:
        return frame

    drop, conflicts = [], []
    for right_col in [c for c in frame.columns if str(c).endswith(suffix)]:
        left_col = str(right_col)[: -len(suffix)]
        if left_col not in frame.columns:
            continue
        agree = _columns_agree(frame[left_col], frame[right_col])
        if bool(agree.all()):
            drop.append(right_col)
            continue
        if left_col not in MUST_AGREE and not _shares_a_label_space(
                left_col, left_name, right_name):
            continue
        disagreeing = frame.index[~agree]
        where = (frame.loc[disagreeing, key].astype(str).tolist()[:5]
                 if key in frame.columns else
                 [str(i) for i in disagreeing[:5]])
        conflicts.append(
            f"{left_col!r}: {int((~agree).sum())} of {len(agree)} objects "
            f"disagree between {left_name} and {right_name}"
            + (f" (e.g. {key} " + ", ".join(where) + ")" if where else ""))

    if conflicts:
        detail = ("the same column arrived from two tables with different "
                  "values for the same object:\n  "
                  + "\n  ".join(conflicts))
        if on_conflict == "raise":
            raise ColumnConflict(detail)
        LOG.warning(detail)
        print(f"WARNING: {detail}")

    return frame.drop(columns=drop) if drop else frame



def _refuse_mixed_definitions(frames: Mapping[str, pd.DataFrame]) -> None:
    """Refuse measured rows that were computed with different feature definitions.

    A table can carry the stamp of several object types
    (``cell_feature_definitions``, ``nucleus_feature_definitions``); every
    column that ends in ``feature_definitions`` is read.

    :param frames: the tables to be put together, by name.
    :raises MergeError: naming the tables, their definitions and the columns
        that hold different quantities under one name.
    """
    from .measurement_schema import (FEATURE_DEFINITIONS_COLUMN,
                                     FOCI_PARAMETERS_COLUMN,
                                     MixedFeatureDefinitionsError,
                                     _feature_definitions_held,
                                     _require_one_feature_definition,
                                     _require_one_foci_setting)

    held: Dict[str, set] = {}
    columns: List[str] = []
    for name, frame in frames.items():
        stamps = [c for c in frame.columns
                  if str(c).endswith(FEATURE_DEFINITIONS_COLUMN)]
        if not len(frame):
            continue
        columns += [str(c) for c in frame.columns]
        if not stamps:
            held[name] = _feature_definitions_held([None])
        for stamp in stamps:
            held[f"{name}.{stamp}"] = _feature_definitions_held(
                frame[stamp].drop_duplicates().tolist())
    try:
        _require_one_feature_definition(held, columns)
        _require_one_foci_setting({
            f"{name}.{column}": frame[column].drop_duplicates()
            for name, frame in frames.items() for column in frame.columns
            if str(column).endswith(FOCI_PARAMETERS_COLUMN)})
    except MixedFeatureDefinitionsError as error:
        raise MergeError(str(error)) from error


def _refuse_mixed_runs(tables: Sequence[str]) -> None:
    """Refuse a merge whose object tables come from different Measure runs.

    ``cell_1`` and ``pathogen_1`` were measured together and share object
    labels; ``cell`` and ``pathogen_1`` were not, and joining them would match
    objects by a coincidence of numbering.

    :param tables: the table names chosen for one merge.
    :raises MergeError: naming the tables of each run.
    """
    runs = _mixed_run_tables(tables)
    if runs:
        groups = "; ".join(
            f"{'current run' if run == 0 else f'run _{run}'}: {', '.join(names)}"
            for run, names in sorted(runs.items()))
        raise MergeError(
            "These tables come from different Measure runs and their objects "
            f"do not match ({groups}). Choose tables that end in the same "
            "suffix, for example cell_1, cytoplasm_1 and pathogen_1.")


def merge_tables(db_path: str, tables: Sequence[str], *,
                 policy: Optional[MergePolicy] = None) -> pd.DataFrame:
    """Merge the chosen object tables into one table, one row per primary object.

    This is what makes "a cell measurement on one axis, nuclear on another and
    pathogen on a third" possible: each table's columns arrive prefixed with
    the object they measure, so they can be told apart and picked separately.

    :param db_path: path to the SQLite measurements database.
    :param tables: which object tables to include. The primary must be one of
        them, and is added if it is not.
    :param policy: how to aggregate and what to do with childless parents.
    :returns: one row per primary object.
    :raises MergeError: the primary table is not in the database, or a child
        cannot be linked to it.
    """
    policy = policy or MergePolicy()
    available = set(table_names(db_path))
    if policy.primary not in available:
        raise MergeError(
            f"the database has no {policy.primary!r} table to merge onto; it "
            f"has {', '.join(sorted(available & set(OBJECT_TABLES))) or 'none'}")

    wanted = [t for t in dict.fromkeys([policy.primary, *tables])
              if t in available]
    _refuse_mixed_runs(wanted)
    if PNG_TABLE in tables and PNG_TABLE not in wanted and PNG_TABLE in available:
        wanted.append(PNG_TABLE)
    cached = _merge_source_frames.get()
    if cached is None or cached[0] != str(Path(db_path).resolve()) or not set(wanted).issubset(cached[1]):
        with _merge_duplicate_sources(db_path, wanted, policy.overrides, standard=True):
            return merge_tables(db_path, tables, policy=policy)
    _refuse_mixed_definitions({
        table: _merge_source_frames.get()[1][table] for table in wanted
        if table in OBJECT_TABLES})

    base = _read(db_path, policy.primary)
    keys = _keys_in(base, include_file_name=True)
    if OBJECT_COLUMN not in base.columns:
        raise MergeError(
            f"{policy.primary} has no {OBJECT_COLUMN}, so nothing can be "
            f"merged onto it")
    if base.duplicated(keys + [OBJECT_COLUMN]).any():
        raise _duplicate_observation_error(base, keys + [OBJECT_COLUMN], policy.primary)

    merged = base.rename(
        columns={c: f"{policy.primary}_{c}" for c in base.columns
                 if c not in keys + [OBJECT_COLUMN]})

    for table in wanted:
        if table == policy.primary:
            continue
        child = _read(db_path, table)
        if table == PNG_TABLE:
            merged = _merge_crops(merged, child, keys)
            continue
        anchor = anchor_column(table) if _has_anchor(table) else PARENT_LINK
        if anchor not in child.columns:
            LOG.info("%s carries no %s, so it cannot be joined onto %s; "
                     "leaving it out", table, anchor, policy.primary)
            continue

        if is_one_row_per_cell(table):
            skip = set(_keys_in(child, include_file_name="file_name" in keys)) | {anchor, "prcf", "prcfo"}
            rolled = child.rename(
                columns={c: (c if c.startswith(f"{table}_") else f"{table}_{c}")
                         for c in child.columns if c not in skip})
        else:
            child_keys = _keys_in(child, include_file_name="file_name" in keys) + [anchor]
            rolled = roll_up(child, child_keys, name=table, policy=policy)
            rolled = rolled.rename(columns={anchor: OBJECT_COLUMN})
        on = [c for c in keys + [OBJECT_COLUMN] if c in rolled.columns]
        if OBJECT_COLUMN not in on:
            LOG.info("%s cannot be joined to %s on an object key", table,
                     policy.primary)
            continue
        _align_keys(merged, rolled, on)
        how = policy.how_for(table)
        before = len(merged)
        merged = merged.merge(rolled, on=on, how=how, validate="many_to_one")
        if how == "inner" and len(merged) < before:
            LOG.info(
                "%s joined %s: %d of %d %s objects had no %s row and were "
                "removed (consolidate_on_cell=%s, keep_uninfected=%s)",
                how, table, before - len(merged), before, policy.primary,
                table, policy.consolidate_on_cell, policy.keep_uninfected)

    return _apply_na_policy(merged, policy)


def _merge_crops(merged: pd.DataFrame, png: pd.DataFrame,
                 keys: Sequence[str]) -> pd.DataFrame:
    """Attach crop paths and per-crop annotations from ``png_list``.

    Not aggregated: a crop is not a measurement, and png_list is one row per
    crop rather than per object. Its object id may be under any of the
    crop-mode columns, so the first one present is used -- a database measured
    in more than one crop mode has several, and the others belong to different
    objects entirely.

    The crop's ``file_name`` is the crop's own name
    (``Projection_H20_1_1_17.png``), not the image name the object tables
    carry (``Projection_H20_1_1``), so matching on it matched nothing. The
    image is identified by plate, row, column and field instead; only when
    those are missing is ``file_name`` used, with the crop suffix removed.

    Besides the path, every column an annotator or the Annotate screen wrote
    (``annotate``, ``annotate_verdict``, ``condition`` ...) is carried as
    ``png_list_<column>``. Crop metadata and per-class model probabilities
    (:func:`_png_annotation_columns`) are not. An object cropped more than
    once keeps the crop somebody labelled.
    """
    from .utils import PNG_OBJECT_ID_COLUMNS

    id_column = next((c for c in PNG_OBJECT_ID_COLUMNS.values()
                      if c in png.columns), None)
    if id_column is None:
        LOG.info("%s carries no object id column; no crop paths merged",
                 PNG_TABLE)
        return merged

    path_column = next((c for c in ("png_path", "path", "file_path")
                        if c in png.columns), None)
    image_known = all(c in png.columns and c in merged.columns for c in IDENTITY)
    keys = [c for c in keys if not (image_known and c == "file_name")]
    side = png[[c for c in keys if c in png.columns]].copy()
    if "file_name" in side.columns:
        side["file_name"] = side["file_name"].astype("string").str.replace(
            CROP_SUFFIX, "", regex=True, case=False)
    side[OBJECT_COLUMN] = object_keys(png[id_column])
    if path_column:
        side[f"{PNG_TABLE}_path"] = png[path_column]
    for column in _png_annotation_columns(png.columns, exclude={path_column}):
        side[f"{PNG_TABLE}_{column}"] = png[column]
    side = side.dropna(subset=[OBJECT_COLUMN])

    on = [c for c in list(keys) + [OBJECT_COLUMN] if c in side.columns]
    carried = [c for c in side.columns if c not in on]
    if carried:
        labelled = side[carried].notna().sum(axis=1)
        side = side.loc[labelled.sort_values(ascending=False, kind="stable").index]
    side = side.drop_duplicates(subset=on).sort_index()
    _align_keys(merged, side, on)
    return merged.merge(side, on=on, how="left")


def _png_annotation_columns(columns: Sequence[str],
                            exclude: Sequence[Optional[str]] = ()) -> List[str]:
    """``png_list`` columns that describe the crop's object, not the crop.

    :param columns: every column of ``png_list``.
    :param exclude: further columns already carried another way.
    :returns: annotation, verdict and condition columns in table order --
        everything except crop metadata (paths, image and object ids) and
        per-class model probabilities, which are a classifier's working
        numbers rather than a label.
    """
    from .active_learning import ROUND_PRED_PREFIX
    from .agreement import _METADATA_COLUMNS, _MODEL_COLUMN_PREFIXES
    from .utils import PNG_OBJECT_ID_COLUMNS

    skip = set(_METADATA_COLUMNS) | set(PNG_OBJECT_ID_COLUMNS.values()) | {
        "png_path", "path", "file_path", "prcf", OBJECT_COLUMN} | {
        c for c in exclude if c}
    prefixes = (ROUND_PRED_PREFIX, *_MODEL_COLUMN_PREFIXES)
    return [c for c in columns
            if c not in skip and not str(c).startswith(prefixes)]


def _apply_na_policy(frame: pd.DataFrame, policy: MergePolicy) -> pd.DataFrame:
    """What happens to a primary object with no children.

    ``zero`` fills only the COUNTS by default reasoning: a cell with no
    pathogens has a pathogen count of zero, but it does not have a pathogen
    mean intensity of zero -- it has none, and zero would be a measurement
    that was never made. Callers who want the blunter behaviour choose it
    explicitly.
    """
    counts = [c for c in frame.columns if c.endswith("_count")]
    if policy.na == "keep":
        for column in counts:
            frame[column] = frame[column].fillna(0)
        return frame
    if policy.na == "zero":
        return frame.fillna({c: 0 for c in frame.columns
                             if pd.api.types.is_numeric_dtype(frame[c])})
    if policy.na == "drop":
        if not counts:
            return frame.reset_index(drop=True)
        return frame.dropna(subset=counts, how="any").reset_index(drop=True)
    return frame



#: Reductions offered in xD mode.
REDUCTIONS: Tuple[str, ...] = ("pca", "umap", "tsne")


class ReductionError(ValueError):
    """Raised when a reduction cannot be computed; the message gives the reason."""


def reduce_dimensions(frame: pd.DataFrame, columns: Sequence[str], *,
                      method: str = "pca", components: int = 2,
                      scale: bool = True, min_coverage: float = 0.5,
                      seed: int = 0, n_neighbors: int = 15,
                      min_dist: float = 0.1,
                      perplexity: float = 30.0) -> pd.DataFrame:
    """Reduce many measurements to a few, for gating in xD.

    Gating in more dimensions than can be drawn means drawing something else:
    a projection. The components come back as ordinary columns (``PC1``,
    ``PC2``, ...), so every existing gate tool works on them unchanged -- a
    gate on PC1 vs PC2 is the same kind of object as a gate on area vs
    intensity, and saves, re-applies and exports identically.

    :param frame: object-by-measurement table to project. The returned frame is
        reindexed to this table's complete index.
    :param columns: the measurements to reduce. At least two.
    :param method: ``pca`` always available; umap and t-SNE if installed.
    :param scale: standardise first. Without it a measurement whose numbers
        are larger dominates every component regardless of what it means.
    :param min_coverage: a column with fewer than this fraction of real values
        is left out. What remains is median-filled rather than row-dropped,
        because dropping every row with a missing value can leave no rows on
        a real table.
    :param n_neighbors: UMAP only. How much of the data each point is placed
        against: small values keep local structure and fragment the map,
        large ones preserve the global shape and merge populations. Ignored
        by PCA and t-SNE, which have no such parameter -- hence the greying
        in the xD tab rather than a control that silently does nothing.
    :param min_dist: UMAP only. How tightly points may pack. Ignored elsewhere.
    :param perplexity: t-SNE only, and clamped to ``(n - 1) / 3``: sklearn
        raises outright when it exceeds the sample size, which would turn a
        legitimate setting into a failed projection on a small selection.
    :returns: a frame of components, indexed like ``frame``.
    :raises ReductionError: too few columns, too few rows, nothing numeric, or
        a method whose package is not installed.
    """
    if method not in REDUCTIONS:
        raise ReductionError(
            f"{method!r} is not one of {list(REDUCTIONS)}")
    chosen = [c for c in columns if c in frame.columns]
    if len(chosen) < 2:
        raise ReductionError(
            "reducing needs at least two measurements; pick more columns")

    data = frame[chosen].apply(pd.to_numeric, errors="coerce")

    coverage = data.notna().mean()
    keep = [c for c in chosen if coverage.get(c, 0.0) >= min_coverage]
    dropped = [c for c in chosen if c not in keep]
    if dropped:
        LOG.info("%d column(s) are under %.0f%% complete and were left out of "
                 "the projection: %s", len(dropped), min_coverage * 100,
                 ", ".join(dropped[:6]) + ("…" if len(dropped) > 6 else ""))
    if len(keep) < 2:
        raise ReductionError(
            f"only {len(keep)} of {len(chosen)} measurement(s) are at least "
            f"{min_coverage:.0%} complete, and a projection needs two; lower "
            f"the coverage requirement or pick fuller columns")

    data = data[keep]
    usable = data.fillna(data.median(numeric_only=True))
    usable = usable.dropna(axis=1, how="any")
    if usable.shape[1] < 2:
        raise ReductionError(
            "no two measurements have enough values in common to project")
    usable = usable.loc[data.notna().any(axis=1)]
    if len(usable) < 3:
        raise ReductionError(
            f"only {len(usable)} object(s) have any of these measurements; "
            f"there is nothing to project")
    chosen = list(usable.columns)

    components = max(2, min(int(components), len(chosen), len(usable)))
    values = usable.to_numpy(dtype=float)
    if scale:
        centre = values.mean(axis=0)
        spread = values.std(axis=0)
        spread[spread == 0] = 1.0
        values = (values - centre) / spread

    if method == "pca":
        from sklearn.decomposition import PCA
        model = PCA(n_components=components, random_state=seed)
        reduced = model.fit_transform(values)
        names = [f"PC{i + 1}" for i in range(reduced.shape[1])]
        out = pd.DataFrame(reduced, index=usable.index, columns=names)
        out.attrs["explained_variance"] = list(
            getattr(model, "explained_variance_ratio_", []))
    elif method == "umap":
        try:
            from .utils import umap
            _ = umap.UMAP
        except Exception as exc:
            raise ReductionError(
                "UMAP is not installed in this environment; PCA is always "
                "available") from exc
        reduced = umap.UMAP(n_components=components,
                            n_neighbors=max(2, min(int(n_neighbors),
                                                   len(values) - 1)),
                            min_dist=float(min_dist),
                            random_state=seed).fit_transform(values)
        out = pd.DataFrame(reduced, index=usable.index,
                           columns=[f"UMAP{i + 1}" for i in range(components)])
    else:
        from sklearn.manifold import TSNE
        bounded = max(5.0, min(float(perplexity), (len(values) - 1) / 3.0))
        reduced = TSNE(n_components=min(components, 3), perplexity=bounded,
                       random_state=seed).fit_transform(values)
        out = pd.DataFrame(reduced, index=usable.index,
                           columns=[f"tSNE{i + 1}"
                                    for i in range(reduced.shape[1])])

    return out.reindex(frame.index)



def group_variance_share(frame: pd.DataFrame,
                         groups: Dict[str, Sequence[str]], *,
                         scale: bool = True,
                         min_coverage: float = 0.5) -> pd.DataFrame:
    """Calculate each column group's share of variance in the input matrix.

    The matrix is prepared with the same missing-value and scaling procedure
    used by :func:`reduce_dimensions`. The result therefore characterizes the
    inputs supplied to PCA, UMAP, t-SNE, and other reducers without requiring
    method-specific loadings.

    :param frame: Measurement frame containing the candidate feature columns.
    :param groups: ``{group_name: columns}``. A column named by two groups is
        counted in both; shares may therefore sum to more than one, and this
        condition is recorded in ``result.attrs['overlapping']``.
    :param scale: Whether to standardize features before calculating variance,
        matching the corresponding reducer option.
    :param min_coverage: Minimum non-missing fraction required for a feature to
        enter the prepared matrix.
    :returns: DataFrame indexed by group with ``share`` and ``columns`` fields,
        sorted by decreasing share.
    """
    prepared, used = _prepared_matrix(frame, [c for cols in groups.values()
                                              for c in cols],
                                      scale=scale, min_coverage=min_coverage)
    if prepared.empty:
        return pd.DataFrame(columns=["share", "columns"])
    variance = prepared.var(axis=0)
    rows = {}
    for name, columns in groups.items():
        present = [c for c in columns if c in used]
        rows[name] = (float(variance[present].sum()) if present else 0.0,
                      len(present))
    total = sum(value for value, _count in rows.values())
    out = pd.DataFrame(
        [{"group": name, "share": (value / total if total else 0.0),
          "columns": count}
         for name, (value, count) in rows.items()]).set_index("group")
    out.attrs["overlapping"] = bool(
        sum(len([c for c in cols if c in used]) for cols in groups.values())
        > len(used))
    return out.sort_values("share", ascending=False)


def missingness_leak(components: pd.DataFrame, frame: pd.DataFrame,
                     columns: Sequence[str], *,
                     min_objects: int = 30) -> pd.DataFrame:
    """Test whether missing values determine where objects land in a projection.

    For each column, the objects that HAVE a value and the objects that do
    not are compared by the distance between their centroids in the
    projection, expressed in map radii so it is comparable across runs and
    across methods.

    A gap near 1 means the projection has separated the two groups about as
    far as the map is wide -- on the fact of measurement, not on a
    measurement. In spaCR that is usually infected against uninfected, a
    split that could be mistaken for a biological result.

    :param components: the reducer's output, indexed like ``frame``.
    :param frame: original measurement table used to determine which component
        rows had or lacked each input measurement.
    :param columns: the columns that went into the projection.
    :param min_objects: skip a column unless both sides have at least this
        many objects. A gap computed from four objects is noise, and
        reporting it would bury the real ones.
    :returns: one row per checked column, worst ``severity`` first. Empty --
        with its columns -- when nothing was checkable, so a caller can sort
        it without a KeyError.

    Two artefacts are checked. Which one appears depends on how the gap was
    filled:

    ``centroid_gap``
        the missing objects sit elsewhere. Near 1 means the projection
        has moved them about as far as the map is wide.
    ``dispersion_ratio``
        the missing objects collapse. ``reduce_dimensions`` fills with the
        column median, so every uninfected cell gets the same value on every
        pathogen column and they land on one point. Near 0 means they have
        no spread of their own.

    Measured on a synthetic infected/uninfected table with twelve pathogen
    columns, the median fill produced a centroid gap of 0.06 -- almost
    nothing -- and a dispersion ratio of 0.11. The centroid statistic alone
    would not have detected it, because a median fill puts the missing objects in
    the middle of the present ones rather than away from them. Both are
    reported, and ``severity`` is whichever is worse.
    """
    empty = pd.DataFrame(columns=["column", "missing_fraction", "centroid_gap",
                                  "dispersion_ratio", "severity"])
    axes = components.select_dtypes("number").dropna()
    if axes.empty or axes.shape[1] < 2:
        return empty
    coords = axes.to_numpy(dtype=float)
    radius = float(np.sqrt((((coords - coords.mean(axis=0)) ** 2).sum(axis=1)).mean()))
    if not radius:
        return empty

    rows = []
    for column in columns:
        if column not in frame.columns:
            continue
        missing = frame.loc[axes.index, column].isna().to_numpy()
        if missing.sum() < min_objects or (~missing).sum() < min_objects:
            continue
        gap = float(np.linalg.norm(
            coords[missing].mean(axis=0) - coords[~missing].mean(axis=0)))
        absent, present = _spread(coords[missing]), _spread(coords[~missing])
        ratio = absent / present if present else 1.0
        rows.append({"column": column,
                     "missing_fraction": float(missing.mean()),
                     "centroid_gap": gap / radius,
                     "dispersion_ratio": ratio,
                     "severity": max(gap / radius, 1.0 - min(ratio, 1.0))})
    if not rows:
        return empty
    return pd.DataFrame(rows).sort_values("severity", ascending=False)


def _spread(points) -> float:
    """Root-mean-square distance of ``points`` from their own centroid."""
    if len(points) == 0:
        return 0.0
    return float(np.sqrt((((points - points.mean(axis=0)) ** 2)
                          .sum(axis=1)).mean()))


def _prepared_matrix(frame: pd.DataFrame, columns: Sequence[str], *,
                     scale: bool, min_coverage: float):
    """The matrix :func:`reduce_dimensions` would build, and its columns.

    Kept in step with the reducer on purpose: a diagnostic computed on a
    differently-prepared matrix describes a projection nobody ran.
    """
    chosen = list(dict.fromkeys(c for c in columns if c in frame.columns))
    if len(chosen) < 2:
        return pd.DataFrame(), []
    data = frame[chosen].apply(pd.to_numeric, errors="coerce")
    coverage = data.notna().mean()
    keep = [c for c in chosen if coverage.get(c, 0.0) >= min_coverage]
    if len(keep) < 2:
        return pd.DataFrame(), []
    data = data[keep]
    usable = data.fillna(data.median(numeric_only=True)).dropna(axis=1, how="any")
    usable = usable.loc[data.notna().any(axis=1)]
    if usable.shape[1] < 2 or len(usable) < 3:
        return pd.DataFrame(), []
    if scale:
        centre = usable.mean(axis=0)
        spread = usable.std(axis=0).replace(0.0, 1.0)
        usable = (usable - centre) / spread
    return usable, list(usable.columns)
