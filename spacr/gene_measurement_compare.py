"""Compare measurements across annotated gene groups and remaining cells.

Comparisons can use cells, wells, or plates as observations. Statistical test
selection is delegated to :mod:`spacr.sp_stats`, and each result records its
normality, equal-variance, and sample-size evidence. Cell-level tests treat
individual cells as observations and do not account for cells that share a
well; use the well level when wells are the experimental units.
"""
from dataclasses import dataclass, field
from .project_layout import reports_dir as _layout_reports_dir
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .figures.style import figure_style, theme_target
from .multiple_testing import adjust_p_values
from .object_roles import ORGANELLE_ROLES
from .style_base import SHARED_CHOICES, FigureStyle
from .batch_correction import MAD_SCALE_ROUNDED, _center, _scale

#: Explanations for the controls in the measurement-comparison panel.
#: Entries are keyed by control field rather than by the displayed heading.
HEADING_HELP: dict = {
    "measurement": (
        "Select the measurement to plot. Choices are offered from columns "
        "available in the attached tables. An optional arithmetic operator can combine it "
        "with a second measurement; the resulting expression is recorded in "
        "the plot, legend, and saved settings."),
    "level": (
        "Define what one datapoint represents. 'cell' retains individual "
        "objects; 'well' averages measurements within each well; 'plate' "
        "averages within each plate. Screens are usually randomised at the "
        "well level, so using cells as independent observations can produce "
        "pseudoreplication."),
    "plot": (
        "Choose how the same values are displayed: box, violin, bar, jitter, "
        "or jitter over a box. This setting changes nothing about the values "
        "or statistical test; it changes only their visualization."),
    "show": (
        "Restrict the drawing to one class without changing the statistical "
        "comparison. Reported statistics continue to describe the whole "
        "comparison rather than only the visible class."),
    "compare": (
        "Select the reference population: none, other objects in the same "
        "well, control wells, or other wells on the plate. The selected "
        "contrast determines the comparison and its p-value."),
}

LEVELS: Tuple[Tuple[str, str], ...] = (
    ("cell", "one row per cell — the most rows and the fewest independent "
             "units, so a p-value here is about cells and not about wells"),
    ("well", "one row per well — the unit the screen randomises, and the "
             "honest default for a well-level design"),
    ("plate", "one row per plate — very few rows, and the only level that "
              "removes plate as a confounder entirely"),
)

#: Supported plot types and their user-facing descriptions.
PLOTS: Tuple[Tuple[str, str], ...] = (
    ("jitter_box", "jitter over box — every point, and the summary behind it"),
    ("box", "box"),
    ("jitter", "jitter — every point"),
    ("violin", "violin — the shape of the distribution"),
    ("bar", "bar — mean and error, and the least informative of the five"),
)

#: Label assigned to observations that do not belong to a named gene group.
REST = "the rest"

#: Comparison-group definitions and the confounding each one removes.
#:
#: ``within_well`` controls both plate and well effects because the two groups
#: share acquisition and treatment conditions. ``against_controls`` compares
#: annotated cells with named control wells but does not remove plate effects.
#: ``against_other_wells`` is the broadest comparison and remains exposed to
#: well and plate effects.
#:
#: The empty value preserves the default comparison against every unannotated
#: cell in the loaded data.
CONTRASTS: Tuple[Tuple[str, str, str], ...] = (
    ("", "everything else",
     "the annotated cells against every other cell loaded, wherever it is. "
     "Removes nothing, and mixes wells, controls and plates into one "
     "comparison group."),
    ("within_well", "within the well",
     "the annotated cells against the rest of the SAME well. Removes plate "
     "and well batch entirely: both sides were seeded, treated, stained and "
     "imaged together."),
    ("against_controls", "against the controls",
     "the annotated cells against the cells in the CONTROL wells. Removes "
     "nothing by itself -- it asks whether the gene moves the measurement "
     "away from where an untargeted well sits. The controls have to be "
     "named."),
    ("against_other_wells", "against every other well",
     "the annotated cells against every cell in every OTHER well. The widest "
     "comparison and the most exposed to well batch, because the two sides "
     "share no well."),
)

#: Column names that identify one well, in preference order. ``prc`` is the
#: joined plate/row/column key `process_reads` writes; the three columns are
#: what an object table straight out of a database carries.
WELL_KEY_COLUMNS: Tuple[str, ...] = ("plateID", "rowID", "columnID")


def contrast_note(contrast: str) -> str:
    """Describe the comparison group and confounding for a contrast.

    Parameters
    ----------
    contrast : str
        Contrast value from :data:`CONTRASTS`.

    Returns
    -------
    str
        User-facing explanation of the selected contrast. Unknown values
        return an empty string so older saved runs remain readable.
    """
    for value, _label, why in CONTRASTS:
        if value == str(contrast or ""):
            return why
    return ""


def well_labels(objects: "pd.DataFrame") -> Optional["pd.Series"]:
    """Resolve one well label for each object row.

    Parameters
    ----------
    objects : pandas.DataFrame
        Object table containing ``montage_well``, ``prc``, or the plate, row,
        and column identifiers in :data:`WELL_KEY_COLUMNS`.

    Returns
    -------
    pandas.Series or None
        Well labels aligned to ``objects``. ``montage_well`` is preferred so
        labels match montage captions, followed by ``prc`` and the composite
        plate/row/column key. ``None`` indicates that well identity cannot be
        recovered from the table.
    """
    columns = getattr(objects, "columns", ())
    for single in ("montage_well", "prc"):
        if single in columns:
            return objects[single].astype(str)
    if all(c in columns for c in WELL_KEY_COLUMNS):
        parts = [objects[c].astype(str) for c in WELL_KEY_COLUMNS]
        joined = parts[0]
        for part in parts[1:]:
            joined = joined + "_" + part
        return joined
    return None


def wells_of(objects: "pd.DataFrame",
             groups: Dict[str, Sequence[Any]]) -> Dict[str, Tuple[str, ...]]:
    """List the observed wells represented by each annotated group.

    Parameters
    ----------
    objects : pandas.DataFrame
        Object rows indexed by the values stored in ``groups``.
    groups : dict of str to sequence
        Group names mapped to object-index values.

    Returns
    -------
    dict of str to tuple of str
        Observed well labels in first-occurrence order. Groups with no matching
        rows and wells absent from the object table are omitted.

    Notes
    -----
    Wells are derived from the annotated object rows rather than count data,
    so the result contains only wells represented in the montage.
    """
    wells = well_labels(objects)
    if wells is None:
        return {}
    out: Dict[str, Tuple[str, ...]] = {}
    for name, members in (groups or {}).items():
        picked = objects.index.isin(list(members))
        if not picked.any():
            continue
        seen = wells[picked].astype(str)
        out[str(name)] = tuple(dict.fromkeys(seen.tolist()))
    return out


def control_wells(counts: "pd.DataFrame", typed, *,
                  guide_column: str = "grna",
                  gene_column: str = "gene") -> Tuple[str, ...]:
    """Resolve the wells occupied by named controls in count data.

    Parameters
    ----------
    counts : pandas.DataFrame
        Per-well count table with guide identifiers and recoverable well
        labels.
    typed : str or sequence of str
        Control gene or guide names. Names are resolved through
        :mod:`spacr.control_names`, including supported prefixes.
    guide_column : str, default 'grna'
        Column containing guide identifiers.
    gene_column : str, default 'gene'
        Column containing gene identifiers, when available.

    Returns
    -------
    tuple of str
        Matching well labels in first-occurrence order. An empty tuple is
        returned when the table lacks required columns or no control matches.
    """
    from .control_names import resolve_controls, rows_for

    wells = well_labels(counts)
    if wells is None or guide_column not in getattr(counts, "columns", ()):
        return ()
    guides = counts[guide_column]
    genes = counts[gene_column] if gene_column in counts.columns else None
    names = [str(g) for g in pd.Series(guides).astype(str).unique()]
    wanted = [typed] if isinstance(typed, str) else list(typed or ())
    found: List[str] = []
    for spec in resolve_controls(wanted, names=names) or ():
        mask, _said = rows_for(spec.typed, guides, genes, names=names)
        picked = np.asarray(mask, dtype=bool)
        if picked.any():
            found.extend(wells[picked].astype(str).tolist())
    return tuple(dict.fromkeys(found))

#: Arithmetic operators for combining two measurements. The expression, such
#: as ``pathogen_area / cell_area``, becomes the result's display name.
OPERATORS: Tuple[Tuple[str, str], ...] = (
    ("", "on its own"),
    ("+", "plus"),
    ("-", "minus"),
    ("*", "multiplied by"),
    ("/", "divided by"),
)


def combine(objects: "pd.DataFrame", first: str, operator: str,
            second: str) -> Tuple["pd.Series", str, int]:
    """Combine one or two measurement columns.

    :param objects: table containing the measurement columns.
    :param first: name of the first measurement column.
    :param operator: one of ``''``, ``'+'``, ``'-'``, ``'*'``, or ``'/'``.
        An empty string returns ``first`` after numeric conversion,
        with unparseable values made missing.
    :param second: name of the second measurement column. Required when
        ``operator`` is not empty.
    :returns: ``(values, name, dropped)``. ``name`` is the displayed
        expression and ``dropped`` counts zero or non-finite denominators.
    :raises KeyError: if a requested measurement column is absent.
    :raises ValueError: if ``operator`` is unsupported.

    Division by zero or a non-finite denominator produces a missing value;
    it is never converted to zero or infinity.
    """
    left = pd.to_numeric(objects[first], errors="coerce")
    if not operator:
        return left, str(first), 0
    right = pd.to_numeric(objects[second], errors="coerce")
    name = f"{first} {operator} {second}"
    if operator == "+":
        return left + right, name, 0
    if operator == "-":
        return left - right, name, 0
    if operator == "*":
        return left * right, name, 0
    if operator == "/":
        zero = (right == 0) | ~np.isfinite(right)
        values = left.divide(right.where(~zero))
        return values, name, int(zero.sum())
    raise ValueError(
        f"{operator!r} is not one of "
        f"{', '.join(repr(o) for o, _l in OPERATORS if o)}")


@dataclass
class Comparison:
    """Store one grouped measurement comparison.

    :param measurement: label for the measured value or arithmetic expression.
    :param level: observation level used to build ``frame``.
    :param frame: long-form table containing ``group``, ``value``, and the
        observation identifier when available.
    :param statistics: statistical-test records added by
        :func:`with_statistics`.
    :param note: warning or interpretation text that accompanies the result.
    """

    measurement: str
    level: str
    frame: pd.DataFrame
    statistics: List[Dict[str, Any]] = field(default_factory=list)
    note: str = ""

    @property
    def groups(self) -> Tuple[str, ...]:
        """Return group names in their first-occurrence order."""
        if not len(self.frame):
            return ()
        return tuple(self.frame["group"].astype(str).unique())

    def counts(self) -> Dict[str, int]:
        """Return the number of observations in each group."""
        if not len(self.frame):
            return {}
        return {str(k): int(v) for k, v in
                self.frame.groupby("group")["value"].size().items()}


def _unit_columns(level: str) -> Tuple[str, ...]:
    """Which columns identify one observation at ``level``."""
    if level == "plate":
        return ("plateID",)
    if level == "well":
        return ("plateID", "rowID", "columnID")
    return ()


def build(objects: pd.DataFrame, measurement: str, *,
          groups: Dict[str, Sequence[Any]],
          level: str = "well",
          value_column: Optional[str] = None,
          operator: str = "",
          second: str = "",
          contrast: str = "",
          wells: Optional[Sequence[str]] = None,
          controls: Optional[Sequence[str]] = None) -> Comparison:
    """Build the long-form table used for plotting and statistical testing.

    :param objects: per-object rows containing the requested measurements.
        Well-level comparisons also require ``plateID``, ``rowID``, and
        ``columnID``; plate-level comparisons require ``plateID``.
    :param measurement: measurement column and default display label.
    :param groups: mapping of group names to object-index values. Objects not
        listed in any group are assigned to :data:`REST`. If an object occurs
        in more than one group, the last matching mapping entry wins.
    :param level: ``'cell'``, ``'well'``, or ``'plate'``. The default is
        ``'well'``.
    :param value_column: source column to read instead of ``measurement``.
    :param operator: optional arithmetic operator from :data:`OPERATORS`.
    :param second: second measurement column used with ``operator``.
    :param contrast: which comparison group to build, from :data:`CONTRASTS`.
        The default ``''`` keeps every unannotated row, wherever it came
        from. The other three restrict it to the same well, to the control
        wells, or to every other well; each is recorded in
        :attr:`Comparison.note` together with what it removes.
    :param wells: the wells of the annotation to include. ``None`` includes
        all of them. A well left out is dropped from both sides -- it is not
        promoted into the comparison group, because a well excluded for
        being bad is no more usable as a comparison than as an annotation.
    :param controls: the wells the controls occupy, for the
        ``'against_controls'`` contrast. :func:`control_wells` resolves them
        from the count data.
    :returns: comparison data and any explanation of rows that could not be
        used. Missing measurement or identity columns produce an empty
        comparison with the reason in :attr:`Comparison.note`.

    Well- and plate-level values are means within each observation and group.
    A well containing both a named and an unassigned cell therefore contributes
    one row to each group.
    """
    column = str(value_column or measurement)
    wanted = [column] + ([str(second)] if operator and second else [])
    missing = [c for c in wanted if c not in getattr(objects, "columns", ())]
    if missing:
        return Comparison(
            measurement=measurement, level=level,
            frame=pd.DataFrame(columns=["group", "value"]),
            note=f"{', '.join(repr(c) for c in missing)} is not a column "
                 f"on these objects")

    dropped = 0
    if operator and second:
        values, measurement, dropped = combine(objects, column,
                                               str(operator), str(second))
    else:
        values = pd.to_numeric(objects[column], errors="coerce")
    labels = pd.Series(REST, index=objects.index, dtype=object)
    for name, members in (groups or {}).items():
        picked = objects.index.isin(list(members))
        labels[picked] = str(name)

    contrast = str(contrast or "")
    chosen_note = ""
    keep = pd.Series(True, index=objects.index)
    if contrast or wells is not None:
        where = well_labels(objects)
        if where is None:
            return Comparison(
                measurement=measurement, level=level,
                frame=pd.DataFrame(columns=["group", "value"]),
                note=("these object rows do not say which well they came "
                      "from: none of 'montage_well', 'prc' or "
                      f"{list(WELL_KEY_COLUMNS)} is on them, so a well-based "
                      "contrast cannot be built"))
        annotated = labels.astype(str) != REST
        theirs = set(where[annotated].astype(str))

        if wells is not None:
            wanted = {str(w) for w in wells}
            left_out = theirs - wanted
            keep &= ~where.astype(str).isin(left_out)
            annotated = annotated & where.astype(str).isin(wanted)
            if left_out:
                chosen_note = (
                    f"{len(left_out)} annotated well(s) left out: "
                    f"{', '.join(sorted(left_out))}")

        rest = ~annotated
        if contrast == "within_well":
            mine = set(where[annotated].astype(str))
            keep &= annotated | (rest & where.astype(str).isin(mine))
        elif contrast == "against_other_wells":
            keep &= annotated | (rest & ~where.astype(str).isin(theirs))
        elif contrast == "against_controls":
            named = {str(w) for w in (controls or ())}
            if not named:
                return Comparison(
                    measurement=measurement, level=level,
                    frame=pd.DataFrame(columns=["group", "value"]),
                    note=("a comparison against the controls needs the "
                          "controls named: no control well was resolved, so "
                          "there is nothing on the other side"))
            keep &= annotated | (rest & where.astype(str).isin(named))
        elif contrast:
            raise ValueError(
                f"{contrast!r} is not one of "
                f"{', '.join(repr(c) for c, _l, _w in CONTRASTS)}")

    if not bool(keep.all()):
        labels = labels[keep]
        values = values[keep]

    work = pd.DataFrame({"group": labels, "value": values})
    keys = [c for c in _unit_columns(level) if c in objects.columns]
    if level != "cell" and not keys:
        return Comparison(
            measurement=measurement, level=level,
            frame=pd.DataFrame(columns=["group", "value"]),
            note=(f"a {level}-level comparison needs "
                  f"{', '.join(_unit_columns(level))} on the object rows, "
                  f"and they are not there"))
    for key in keys:
        work[key] = objects[key].astype(str).loc[work.index]
    work = work.dropna(subset=["value"])

    if not len(work):
        return Comparison(
            measurement=measurement, level=level,
            frame=pd.DataFrame(columns=["group", "value"]),
            note=(f"no object carries a numeric {measurement!r}: every value "
                  f"is missing or could not be read as a number"))

    if level == "cell":
        work["unit"] = work.index.astype(str)
    else:
        work["unit"] = work[keys].agg("_".join, axis=1)
        work = (work.groupby(["unit", "group"], as_index=False)["value"]
                .mean())

    note = ""
    said = contrast_note(contrast) if contrast else ""
    if said:
        label = next((l for c, l, _w in CONTRASTS if c == contrast), contrast)
        note = f"{label}: {said}"
    if chosen_note:
        note = ((note + " · ") if note else "") + chosen_note
    if dropped:
        note = ((note + " · ") if note else "") + (
            f"{dropped:,} row(s) left out: the denominator was zero or "
            f"missing, which has no value rather than an extreme one")
    if level == "cell":
        units = int(work["unit"].nunique())
        note = ((note + " · ") if note else "") + (
            f"one row per CELL: {units:,} rows, and every cell from one "
            f"well shares that well's treatment — so these rows are not "
            f"independent and the p-value is about cells, not wells")
    return Comparison(measurement=measurement, level=level, frame=work,
                      note=note)


def with_statistics(comparison: Comparison) -> Comparison:
    """Run the applicable statistical test and attach its evidence.

    :param comparison: grouped observations produced by :func:`build`.
    :returns: the same comparison object with ``statistics`` replaced.

    :func:`spacr.sp_stats.perform_statistical_tests` selects among Student's
    t-test, Welch's t-test, Mann-Whitney U, one-way ANOVA, Welch's ANOVA, and
    Kruskal-Wallis from the group count and assumption checks. Each result is
    supplemented with the observation level, measurement, normality result,
    equal-variance result, and sample size per group. Comparisons with fewer
    than two groups receive no statistical records.
    """
    if len(comparison.frame) < 2 or len(comparison.groups) < 2:
        comparison.statistics = []
        return comparison
    try:
        from .sp_stats import (perform_levene_test, perform_normality_tests,
                               perform_statistical_tests)

        rows = perform_statistical_tests(comparison.frame, "group", ["value"])
        normal = perform_normality_tests(comparison.frame, "group", ["value"])
        levene = perform_levene_test(comparison.frame, "group", "value")
    except Exception as exc:                                 # noqa: BLE001
        comparison.statistics = [{
            "Test Name": "not testable",
            "Why This Test": f"the statistics engine refused: {exc}"}]
        return comparison

    for row in rows or []:
        row.setdefault("Level", comparison.level)
        row["Measurement"] = comparison.measurement
        row["Normality"] = _summarise(normal)
        row["Equal variance"] = _summarise(levene)
        row["n per group"] = "; ".join(
            f"{k}={v}" for k, v in comparison.counts().items())
    comparison.statistics = list(rows or [])
    return comparison


#: What an assumption check is worth saying, in the order a reader wants it.
#: THE VERDICT FIRST: `sp_stats` already writes a sentence ("departs from
#: normal ... p = 0.00326 < 0.05, Bonferroni"), and repeating the statistic,
#: the column name and the row count beside it buries the one part that
#: decided the test.
_CHECK_KEYS = ("Verdict", "Test Name", "p-value")


def _summarise(result) -> str:
    """One readable line from whatever shape an assumption check came back as.

    The engine returns a list of per-group dicts with a dozen fields each,
    and dumping them makes a line no one reads -- measured at 400 characters
    for a two-group normality check. This keeps the verdict and the number
    behind it.
    """
    if result is None:
        return "not computed"
    if isinstance(result, pd.DataFrame):
        result = result.to_dict("records")
    if isinstance(result, dict):
        parts = [f"{result[k]}" for k in _CHECK_KEYS if result.get(k) not in
                 (None, "")]
        return " · ".join(parts) if parts else "; ".join(
            f"{k}={v}" for k, v in result.items())
    if isinstance(result, (list, tuple)):
        lines = [_summarise(one) for one in result]
        return " | ".join(x for x in lines if x) or "not computed"
    return str(result)




def plot(comparison: Comparison, path: Optional[str] = None, *,
         kind: str = "jitter_box", title: str = ""):
    """Draw a grouped measurement comparison.

    :param comparison: grouped observations, optionally with statistics.
    :param path: output path for an additional saved copy, or ``None`` to keep
        the figure in memory only.
    :param kind: one of ``'jitter_box'``, ``'box'``, ``'jitter'``,
        ``'violin'``, or ``'bar'``.
    :param title: custom title. By default the title reports the observation
        level, selected test, and P value when available.
    :returns: a Matplotlib figure, or ``None`` when no finite values can be
        drawn.

    Named groups use the spaCR highlight palette and :data:`REST` is grey. A
    bar plot warns on the figure when its smallest group has eight or fewer
    observations, because individual points show those data more clearly.
    """
    import matplotlib.pyplot as plt

    from .gene_measurement_sweep import HOUSE, _readable

    if not len(comparison.frame) or not comparison.groups:
        return None
    order = [g for g in comparison.groups if g != REST] + (
        [REST] if REST in comparison.groups else [])
    series = [comparison.frame.loc[comparison.frame["group"] == g, "value"]
              .to_numpy(dtype=float) for g in order]
    series = [s[np.isfinite(s)] for s in series]
    if not any(len(s) for s in series):
        return None

    highlight = [HOUSE.BLUE, HOUSE.RUST, HOUSE.GREEN, HOUSE.PURPLE,
                 HOUSE.OCHRE, HOUSE.NAVY]
    colours = [HOUSE.GREY if g == REST else highlight[i % len(highlight)]
               for i, g in enumerate(order)]

    with figure_style(theme_target()):
        figure, axes = plt.subplots(figsize=(1.5 + 1.15 * len(order), 3.6))
        from .figures.bundle import _register_figure_data
        _register_figure_data(figure, comparison.frame, x="group", y="value", kind=str(kind), order=[str(g) for g in order])
        positions = np.arange(len(order))
        rng = np.random.default_rng(0)

        if kind in ("box", "jitter_box"):
            drawn = axes.boxplot(series, positions=positions, widths=0.55,
                                 patch_artist=True, showfliers=False,
                                 medianprops={"color": HOUSE.GREY_DARK,
                                              "linewidth": HOUSE.DATA})
            for patch, colour in zip(drawn["boxes"], colours):
                patch.set_facecolor(colour)
                patch.set_alpha(0.25 if kind == "jitter_box" else 0.8)
                patch.set_edgecolor(colour)
                patch.set_linewidth(HOUSE.SPINE)
            for part in ("whiskers", "caps"):
                for line in drawn[part]:
                    line.set_color(HOUSE.GREY_DARK)
                    line.set_linewidth(HOUSE.SPINE)
        if kind == "violin":
            alive = [(i, s) for i, s in enumerate(series) if len(s) > 1]
            if alive:
                drawn = axes.violinplot([s for _i, s in alive],
                                        positions=[i for i, _s in alive],
                                        widths=0.7, showextrema=False)
                for body, (i, _s) in zip(drawn["bodies"], alive):
                    body.set_facecolor(colours[i])
                    body.set_alpha(0.55)
                    body.set_edgecolor("none")
        if kind == "bar":
            means = [float(np.mean(s)) if len(s) else np.nan for s in series]
            errors = [float(np.std(s, ddof=1)) if len(s) > 1 else 0.0
                      for s in series]
            axes.bar(positions, means, yerr=errors, width=0.6, color=colours,
                     linewidth=0, error_kw={"ecolor": HOUSE.GREY_DARK,
                                            "elinewidth": HOUSE.SPINE,
                                            "capsize": 2.5})
        if kind in ("jitter", "jitter_box"):
            for i, (values, colour) in enumerate(zip(series, colours)):
                if not len(values):
                    continue
                spread = rng.uniform(-0.14, 0.14, len(values))
                axes.scatter(np.full(len(values), i) + spread, values, s=9,
                             color=colour, edgecolor="none", zorder=3,
                             rasterized=len(values) > 2000)

        axes.set_xticks(positions)
        axes.set_xticklabels(
            [f"{g}\n(n={len(s)})" for g, s in zip(order, series)],
            fontsize=HOUSE.TICK)
        axes.set_ylabel(str(comparison.measurement))
        axes.set_xlabel("")

        smallest = min((len(s) for s in series if len(s)), default=0)
        if kind == "bar" and 0 < smallest <= 8:
            axes.text(0.02, 0.98,
                      f"n = {smallest} in the smallest group: individual points "
                      f"say more than a bar here",
                      transform=axes.transAxes, fontsize=HOUSE.NOTE,
                      color=HOUSE.RUST, va="top")

        stat = (comparison.statistics or [{}])[0]
        name = str(stat.get("Test Name", "") or "")
        p_value = stat.get("p-value")
        caption = f"{comparison.level} level"
        if name:
            caption += f" · {name}"
        if isinstance(p_value, float) and np.isfinite(p_value):
            caption += f" · p = {p_value:.3g}"
        axes.set_title(title or caption, fontsize=HOUSE.LABEL)

        _readable(figure, axes)
        figure.tight_layout()
        if path:
            from .plot import save_figure

            save_figure(figure, path, bbox_inches="tight")
        return figure




def save(comparison: Comparison, folder: str, *, kind: str = "jitter_box",
         settings: Optional[Dict[str, Any]] = None,
         images: Optional[Dict[str, Sequence[Any]]] = None,
         title: str = "") -> Dict[str, str]:
    """Save a comparison and its supporting data in one folder.

    :param comparison: grouped observations, optionally with statistics.
    :param folder: destination directory, created when necessary.
    :param kind: plot type accepted by :func:`plot`.
    :param settings: regression settings to include in ``settings.json``.
    :param images: mapping from well identifiers to image arrays. Images are
        written under ``cells/<well>/``; missing images are allowed.
    :param title: optional title passed to :func:`plot`.
    :returns: mapping from artifact type to each successfully written path.

    The folder always receives ``settings.json``. When available, it also
    receives PDF and PNG figures, ``data.csv``, ``statistics.csv``, and the
    supplied cell images. The returned mapping lists only artifacts that were
    written successfully.
    """
    import json
    import os

    os.makedirs(folder, exist_ok=True)
    written: Dict[str, str] = {}

    figure = plot(comparison, kind=kind, title=title)
    if figure is not None:
        import matplotlib.pyplot as plt

        try:
            from .plot import save_figure

            for suffix in ("pdf", "png"):
                path = os.path.join(folder, f"comparison.{suffix}")
                try:
                    written[suffix] = save_figure(
                        figure, path, fmt=suffix, bbox_inches="tight")
                except Exception:                            # noqa: BLE001
                    continue
        finally:
            plt.close(figure)

    if len(comparison.frame):
        path = os.path.join(folder, "data.csv")
        comparison.frame.to_csv(path, index=False)
        written["data"] = path

    if comparison.statistics:
        path = os.path.join(folder, "statistics.csv")
        pd.DataFrame(comparison.statistics).to_csv(path, index=False)
        written["statistics"] = path

    record = {
        "measurement": comparison.measurement,
        "level": comparison.level,
        "level_means": dict(LEVELS).get(comparison.level, ""),
        "plot": kind,
        "groups": list(comparison.groups),
        "n_per_group": comparison.counts(),
        "note": comparison.note,
    }
    if settings:
        record["regression_settings"] = {
            str(k): _plain(v) for k, v in dict(settings).items()}
    path = os.path.join(folder, "settings.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True, default=str)
    written["settings"] = path

    for well, crops in (images or {}).items():
        if crops is None or not len(crops):
            continue
        here = os.path.join(folder, "cells", str(well))
        os.makedirs(here, exist_ok=True)
        for index, crop in enumerate(crops):
            try:
                from PIL import Image

                data = np.asarray(crop)
                if data.ndim == 2:
                    data = np.repeat(data[:, :, None], 3, axis=2)
                Image.fromarray(data.astype("uint8")[:, :, :3]).save(
                    os.path.join(here, f"{index:04d}.png"))
            except Exception:                                # noqa: BLE001
                continue
        written.setdefault("cells", os.path.join(folder, "cells"))

    return written


def _plain(value):
    """A settings value JSON can hold, without losing what it was."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    return str(value)



#: Columns an object's integer label can arrive under, in the order
#: :func:`object_identity` reads them. The same order
#: :data:`spacr.cell_montage._LABEL_COLUMNS` uses, because a row that the
#: crop source identified one way and this module identified another way is
#: two objects as far as the join is concerned.
LABEL_COLUMNS: Tuple[str, ...] = (
    "object_label", "label", "cell_id", "nucleus_id", "pathogen_id",
    "cytoplasm_id")


def object_identity(frame: "pd.DataFrame") -> Optional["pd.Series"]:
    """Resolve a stable plate/field/object identity for each row.

    Parameters
    ----------
    frame : pandas.DataFrame
        Object table containing ``prcfo`` or enough component columns to build
        it from a field key and an object label.

    Returns
    -------
    pandas.Series or None
        String identities aligned to ``frame``. ``None`` indicates that no
        supported object label or field key is available.

    Notes
    -----
    The ``prcfo`` key combines plate, row, column, field, and object label and
    matches the identity written by :func:`spacr.io._read_and_join_tables`.
    """
    columns = getattr(frame, "columns", ())
    if "prcfo" in columns:
        return frame["prcfo"].astype(str)
    label = next((c for c in LABEL_COLUMNS if c in columns), "")
    if not label:
        return None
    if "prcf" in columns:
        head = frame["prcf"].astype(str)
    elif "prc" in columns and "fieldID" in columns:
        head = frame["prc"].astype(str) + "_" + frame["fieldID"].astype(str)
    elif all(c in columns for c in FIELD_KEY):
        head = frame[FIELD_KEY[0]].astype(str)
        for column in FIELD_KEY[1:]:
            head = head + "_" + frame[column].astype(str)
    else:
        return None
    return head + "_" + _label_text(frame[label])


#: The columns `prcf` is built from, in the order it pastes them.
FIELD_KEY: Tuple[str, ...] = ("plateID", "rowID", "columnID", "fieldID")


def _label_text(values: "pd.Series") -> "pd.Series":
    """Object labels as the text `prcfo` uses, whichever spelling arrived.

    The object tables store the label as an integer; `png_list` stores the
    SAME object as `cell_id` in the prcfo spelling -- `o2`, not `2`. Pasting
    those two into an identity gives `..._f17_o2` on one side and `..._f17_2`
    on the other, so every row would match nothing and the join would come
    back empty while reporting no trouble at all.
    """
    import pandas as pd

    text = values.astype(str).str.strip()
    leading_letter = text.str.match(r"^[A-Za-z]")
    if not bool(leading_letter.any()):
        return text
    from .utils import object_label_from_png_id

    return pd.Series(object_label_from_png_id(values),
                     index=values.index).astype("Int64").astype(str)


def measurements_are_joined(objects: "pd.DataFrame") -> bool:
    """Return whether object rows contain joined morphology measurements.

    Parameters
    ----------
    objects : pandas.DataFrame
        Object table to inspect.

    Returns
    -------
    bool
        ``True`` when a non-identifier column uses a cell, nucleus, pathogen,
        or cytoplasm measurement prefix.
    """
    columns = {str(c) for c in getattr(objects, "columns", ())}
    return any(c.startswith(("cell_", "nucleus_", "pathogen_", "cytoplasm_"))
               and c not in ("cell_id", "nucleus_id", "pathogen_id",
                             "cytoplasm_id")
               for c in columns)


#: Columns that come across a merge even though they are not numeric.
#:
#: THE gRNA ANNOTATION IS THE GROUPING THE WHOLE SCREEN EXISTS TO SERVE, and
#: it is a string -- so the numeric filter that keeps a merge from dragging
#: every path and label across was also dropping the one column the compare
#: panel needs to offer a group at all. Named rather than "every object
#: column", because a merge that brought paths and filenames over would put
#: hundreds of useless entries in the measurement chooser.
ANNOTATION_COLUMNS: frozenset = frozenset({
    "grna", "grna_name", "gene", "gene_name", "condition", "prediction",
    "predicted_class", "annotation", "class",
    "pred", "score", "test", "cv_predicted_class",
})


#: The object tables, without the crop table. `_read_and_join_tables`
#: defaults to these PLUS `png_list`, so leaving it out has to be said
#: explicitly. The organelle slots are named for the same reason they are
#: named in :data:`spacr.run_compare.OBJECT_TABLES`: a comparison that cannot
#: see an organelle table cannot report that one run measured organelles and
#: another did not.
OBJECT_TABLES: Tuple[str, ...] = (
    "cell", "cytoplasm", "nucleus", "pathogen", *ORGANELLE_ROLES,
)


def join_measurements(objects: "pd.DataFrame",
                      databases: Sequence[str],
                      *, keep_uninfected: bool = True,
                      png_list: bool = True
                      ) -> Tuple["pd.DataFrame", str]:
    """Join morphology measurements onto montage object rows.

    Parameters
    ----------
    objects : pandas.DataFrame
        Montage object table. Its index is preserved because group membership
        is expressed with these index values.
    databases : sequence of path-like
        ``measurements.db`` files containing object measurement tables.
    keep_uninfected : bool, default True
        Preserve cells without a pathogen row when reading joined tables.
    png_list : bool, default True
        Join the crop table as well as the object tables. It carries the
        classification score and the crop path, neither of which is in any
        object table, so it is joined by default. The corresponding panel
        checkbox sets this argument.

    Returns
    -------
    frame : pandas.DataFrame
        Original rows widened with new numeric measurement columns. Existing
        columns are never replaced.
    note : str
        Empty after a clean join; otherwise a user-facing explanation of files
        or rows that could not be read or matched.

    Notes
    -----
    Object identities are matched with :func:`object_identity`. Recoverable
    read and matching failures are reported in ``note`` so callers can still
    use measurements already present on ``objects``.
    """
    from .io import _read_and_join_tables

    mine = object_identity(objects)
    if mine is None:
        return objects, ("these object rows carry no object identity "
                         "(prcfo, or prcf and an object label), so the "
                         "measurement tables cannot be joined onto them")

    frames, troubles = [], []
    for path in databases or ():
        try:
            wide = _read_and_join_tables(
                str(path), keep_uninfected=keep_uninfected,
                require_crops=False,
                table_names=None if png_list else list(OBJECT_TABLES))
        except Exception as exc:                             # noqa: BLE001
            troubles.append(f"{path}: {exc}")
            continue
        if wide is None or not len(wide):
            continue
        theirs = object_identity(wide)
        if theirs is None:
            troubles.append(f"{path}: the joined tables name no object")
            continue
        frames.append(wide.assign(_prcfo=theirs.values))
    if not frames:
        said = "no measurement table could be read"
        return objects, f"{said}: {'; '.join(troubles)}" if troubles else said

    wide = pd.concat(frames, ignore_index=True) if len(frames) > 1 \
        else frames[0]
    wide = wide.drop_duplicates(subset=["_prcfo"], keep="first")
    have = set(map(str, objects.columns))
    fresh = [c for c in wide.columns
             if str(c) not in have and str(c) != "_prcfo"
             and (pd.api.types.is_numeric_dtype(wide[c])
                  or str(c) in ANNOTATION_COLUMNS)]
    if not fresh:
        return objects, ("the measurement tables add no column these rows "
                         "do not already have")

    lookup = wide.set_index("_prcfo")[fresh]
    lookup = lookup[~lookup.index.duplicated(keep="first")]
    added = lookup.reindex(mine.values)

    out = pd.concat(
        [objects.reset_index(drop=True),
         added[fresh].reset_index(drop=True)], axis=1)
    out.index = objects.index

    matched = int(added[fresh[0]].notna().sum())
    note = ""
    if not matched and len(objects):
        return objects, (
            f"THE MERGE MATCHED NOTHING: none of {len(objects):,} object "
            f"row(s) were found in the measurement tables, so no measurement "
            f"was joined. This is a join-key problem rather than an empty "
            f"screen — the object identities on the two sides do not line "
            f"up. Nothing was changed."
            + (" · " + "; ".join(troubles) if troubles else ""))
    if matched < len(objects):
        note = (f"{len(objects) - matched:,} of {len(objects):,} object "
                f"row(s) found no match in the measurement tables and carry "
                f"no joined measurement")
    if troubles:
        note = ((note + " · ") if note else "") + "; ".join(troubles)
    return out, note



@dataclass
class ComparisonStyle(FigureStyle):
    """Appearance settings for grouped measurement comparisons.

    Shared axes, typography, grid, legend, page, and background settings are
    inherited from :class:`spacr.style_base.FigureStyle`. This class adds only
    comparison-specific choices such as plot kind, group filtering, jitter,
    and count labels.

    Parameters
    ----------
    x_label : str
        Horizontal-axis label; empty leaves the renderer's category labels.
    y_label : str
        Vertical-axis label; empty preserves the measurement name.
    title : str
        Optional title drawn above the comparison.
    x_scale : str
        Matplotlib horizontal scale inherited for house-style portability.
    y_scale : str
        Matplotlib vertical scale applied after the values are drawn.
    x_lim : tuple of float, optional
        Explicit horizontal limits, or ``None`` for data-derived limits.
    y_lim : tuple of float, optional
        Explicit vertical limits, or ``None`` for data-derived limits.
    invert_x : bool
        Reverse the horizontal axis after applying limits.
    invert_y : bool
        Reverse the vertical axis after applying limits.
    font_family : str
        Font-family value retained when styles move between figure types; the
        current comparison renderer does not apply a family override.
    font_size : float
        General text size retained for style portability; comparison text uses
        the specific title, label, and tick sizes below.
    title_font_size : float
        Title size in points.
    label_font_size : float
        Axis-label size in points.
    tick_font_size : float
        Group and value tick-label size in points.
    font_weight : str
        Weight applied to the optional title.
    figure_width : float
        Live and saved figure width in inches.
    figure_height : float
        Live and saved figure height in inches.
    dpi : int
        Resolution in dots per inch for raster exports.
    grid : bool
        Whether to show the selected grid lines.
    grid_axis : str
        Grid direction: ``"x"``, ``"y"``, ``"both"``, or ``"none"``.
    grid_color : str
        Matplotlib-compatible grid-line color.
    grid_width : float
        Grid-line width in points.
    hide_top_right_spines : bool
        Remove the top and right frame lines when true.
    legend : bool
        Retained for cross-style compatibility; comparison plots currently
        create no legend, so this value has no visual effect here.
    legend_location : str
        Retained legend position; unused while comparisons have no legend.
    background_color : str
        Matplotlib-compatible page and axes background, or ``"none"``.
    transparent : bool
        Export raster/vector backgrounds transparently when supported.
    kind : str
        Plot geometry from :data:`PLOTS`: box, jitter, violin, bar, or the
        default jitter-over-box combination.
    only : str
        Draw only one named group; stored statistics continue to describe the
        complete comparison.
    rest_color : str
        Color of the :data:`REST` group; empty uses the house grey.
    marker_size : float
        Scatter-marker area in squared typographic points.
    jitter_width : float
        Maximum random horizontal displacement on either side of a category.
    show_counts : bool
        Append each group's observation count to its tick label.
    """

    #: Which of :data:`PLOTS` to draw.
    kind: str = "jitter_box"
    #: Draw only this group, or ``''`` for all of them. A filter on the
    #: DRAW: the statistics still describe the whole comparison, because a
    #: test computed on one of two groups is not a comparison at all.
    only: str = ""
    #: The colour of the unannotated side. Grey, because grey is the default
    #: ink for data and colour is an argument -- the one rule the house style
    #: keeps above all others.
    rest_color: str = ""
    #: Point size for the jitter, and the half-width it is spread over.
    marker_size: float = 9.0
    jitter_width: float = 0.14
    #: Draw the n under each group's tick label.
    show_counts: bool = True

    CHOICES = dict(SHARED_CHOICES, kind=tuple(k for k, _label in PLOTS))


def render_comparison(comparison: Comparison, style: "ComparisonStyle" = None,
                      *, figure=None, save_path=None):
    """Render a grouped measurement comparison.

    Parameters
    ----------
    comparison : Comparison
        Grouped observations returned by :func:`build`.
    style : ComparisonStyle, optional
        Plot appearance. The default style is used when omitted.
    figure : matplotlib.figure.Figure, optional
        Existing figure to clear and redraw. Reusing a figure preserves the
        live-canvas object while restyling.
    save_path : path-like, optional
        Also write the completed figure through spaCR's export pipeline.

    Returns
    -------
    figure, axes
        Rendered Matplotlib objects, or ``(None, None)`` when no finite
        observations can be drawn.
    """
    import matplotlib.pyplot as plt

    from .figures.style import figure_style, theme_target
    from .gene_measurement_sweep import HOUSE
    from .style_base import apply_page, write

    style = style or ComparisonStyle()
    if comparison is None or not len(comparison.frame) or not comparison.groups:
        return None, None

    showing = comparison
    if style.only:
        from dataclasses import replace as _replace

        frame = showing.frame
        showing = _replace(
            showing, frame=frame[frame["group"].astype(str) == style.only])

    order = [g for g in showing.groups if g != REST] + (
        [REST] if REST in showing.groups else [])
    series = [showing.frame.loc[showing.frame["group"] == g, "value"]
              .to_numpy(dtype=float) for g in order]
    series = [s[np.isfinite(s)] for s in series]
    if not any(len(s) for s in series):
        return None, None

    highlight = [HOUSE.BLUE, HOUSE.RUST, HOUSE.GREEN, HOUSE.PURPLE,
                 HOUSE.OCHRE, HOUSE.NAVY]
    rest = style.rest_color or HOUSE.GREY
    colours = [rest if g == REST else highlight[i % len(highlight)]
               for i, g in enumerate(order)]

    with figure_style(theme_target()):
        if figure is None:
            figure, axes = plt.subplots(
                figsize=(style.figure_width, style.figure_height))
        else:
            figure.clear()
            axes = figure.add_subplot(111)
        from .figures.bundle import _register_figure_data
        _register_figure_data(figure, showing.frame, x="group", y="value", kind=str(style.kind or "jitter_box"), order=[str(g) for g in order])
        positions = np.arange(len(order))
        rng = np.random.default_rng(0)
        kind = str(style.kind or "jitter_box")

        if kind in ("box", "jitter_box"):
            drawn = axes.boxplot(series, positions=positions, widths=0.55,
                                 patch_artist=True, showfliers=False)
            for patch, colour in zip(drawn["boxes"], colours):
                patch.set_facecolor(colour)
                patch.set_alpha(0.30 if kind == "jitter_box" else 0.85)
                patch.set_edgecolor(HOUSE.GREY_DARK)
        if kind == "violin":
            alive = [(i, s) for i, s in enumerate(series) if len(s)]
            drawn = axes.violinplot([s for _i, s in alive],
                                    positions=[i for i, _s in alive],
                                    widths=0.7, showextrema=False)
            for body, (i, _s) in zip(drawn["bodies"], alive):
                body.set_facecolor(colours[i])
                body.set_alpha(0.55)
                body.set_edgecolor("none")
        if kind == "bar":
            means = [float(np.mean(s)) if len(s) else np.nan for s in series]
            errors = [float(np.std(s, ddof=1)) if len(s) > 1 else 0.0
                      for s in series]
            axes.bar(positions, means, yerr=errors, width=0.6, color=colours,
                     linewidth=0)
        if kind in ("jitter", "jitter_box"):
            for i, (values, colour) in enumerate(zip(series, colours)):
                if not len(values):
                    continue
                spread = rng.uniform(-style.jitter_width, style.jitter_width,
                                     len(values))
                axes.scatter(np.full(len(values), i) + spread, values,
                             s=style.marker_size, color=colour,
                             edgecolor="none", zorder=3,
                             rasterized=len(values) > 2000)

        axes.set_xticks(positions)
        axes.set_xticklabels(
            [f"{g}\n(n={len(s)})" if style.show_counts else str(g)
             for g, s in zip(order, series)])
        axes.set_ylabel(str(comparison.measurement))
        apply_page(figure, axes, style)

    if save_path:
        write(figure, save_path, style)
    return figure, axes


#: The constant that makes a median absolute deviation estimate a normal
#: standard deviation, so a robust z of 1 means what a z of 1 means.
MAD_TO_SD: float = MAD_SCALE_ROUNDED


#: The columns of a robust scale (:func:`robust_z_to_controls`, item 1207): one row
#: per group and feature, the centre and spread every row of the group is
#: scored against and how many reference cells set them.
ROBUST_SCALE_COLUMNS: Tuple[str, ...] = ("group", "feature", "centre",
                                         "spread", "reference_cells")


def _plain_numbers(values: pd.DataFrame) -> pd.DataFrame:
    """``values`` with every nullable column as float64, its empty values NaN; other columns keep their type."""
    nullable = [i for i, kind in enumerate(values.dtypes) if pd.api.types.is_extension_array_dtype(kind)]
    if not nullable:
        return values
    columns = [values.iloc[:, i] for i in range(values.shape[1])]
    for i in nullable:
        columns[i] = pd.Series(columns[i].to_numpy(np.float64, na_value=np.nan), index=values.index,
                               name=values.columns[i])
    return pd.concat(columns, axis=1)


def robust_z_to_controls(cells: pd.DataFrame, features: Sequence[str], *,
                         control: Optional[pd.Series] = None,
                         group: str = "well",
                         scale: Optional[pd.DataFrame] = None,
                         return_scale: bool = False):
    """Each feature as a robust z against the control cells of its own group.

    :param cells: one row per cell.
    :param features: the numeric columns to normalise.
    :param control: a boolean Series over ``cells``; True marks a control
        (non-targeting) cell. Needed unless ``scale`` is given.
    :param group: the column whose groups are normalised separately, the
        well in an optical pooled screen.
    :param scale: a given scale (:data:`ROBUST_SCALE_COLUMNS`, item 1207: a
        frozen per-well scale) to score against instead of one made from
        ``control`` (:func:`_apply_robust_scale`). A group it has no rows
        for is NaN.
    :param return_scale: also return the scale used.
    :returns: a frame of the same index and ``features`` columns:
        ``(x - median_control) / (1.4826 * MAD_control)`` within the group;
        with ``return_scale``, ``(frame, scale)``.
    :raises ValueError: when neither ``control`` nor ``scale`` is given.

    THE CONTROLS SET THE SCALE, as in Funk et al. 2022: each well's
    non-targeting cells are that well's reference, so a well-to-well shift
    in staining moves the reference with it rather than reading as a
    phenotype. A group whose controls have zero spread, or no controls at
    all, is NaN rather than infinite.

    WITHOUT A GIVEN SCALE THE ARITHMETIC IS UNCHANGED (item 1207): the
    centre and spread are made and applied in the cells' own float type,
    as before, so every caller's z is byte-identical to earlier runs;
    ``return_scale`` only records them, as float64, in
    :data:`ROBUST_SCALE_COLUMNS`. A given scale is applied in float64; it
    agrees with the fresh z to float precision, and a writeback scores
    every row against the same stored scale.
    """
    if scale is not None:
        return _apply_robust_scale(cells, features, scale, group, return_scale)
    if control is None:
        raise ValueError("robust_z_to_controls needs control or scale")
    control = pd.Series(control, index=cells.index).fillna(False).astype(bool)
    values = _plain_numbers(cells.loc[:, list(features)].apply(pd.to_numeric, errors="coerce"))
    out = pd.DataFrame(np.nan, index=cells.index, columns=list(features))
    made: List[Dict[str, Any]] = []
    for key, rows in cells.groupby(group, sort=False).groups.items():
        rows = pd.Index(rows)
        reference = values.loc[rows[control.loc[rows].to_numpy()]]
        if reference.empty:
            continue
        centre = _center(reference, True)
        spread = _scale(reference, True, centre=centre, constant=MAD_TO_SD,
                        zero_scale="nan")
        out.loc[rows] = ((values.loc[rows] - centre) / spread).to_numpy()
        if return_scale:
            made += [{"group": str(key), "feature": name,
                      "centre": float(centre[name]),
                      "spread": float(spread[name]),
                      "reference_cells": int(len(reference))}
                     for name in dict.fromkeys(features)]
    if not return_scale:
        return out
    return out, pd.DataFrame(made, columns=list(ROBUST_SCALE_COLUMNS)).astype(
        {"group": object, "feature": object, "centre": np.float64,
         "spread": np.float64, "reference_cells": np.int64})


def _apply_robust_scale(cells: pd.DataFrame, features: Sequence[str],
                        scale: pd.DataFrame, group: str, return_scale: bool):
    """Score every row against a given per-group scale, in float64 (item 1207).

    :param cells: one row per cell.
    :param features: the numeric columns.
    :param scale: :data:`ROBUST_SCALE_COLUMNS` rows.
    :param group: the grouping column.
    :param return_scale: return ``(frame, scale)``.
    :returns: the robust z frame, NaN for a group the scale lacks.
    """
    names = list(features)
    values = cells.loc[:, names].apply(pd.to_numeric, errors="coerce"
                                       ).astype(np.float64)
    values = _plain_numbers(values)
    out = pd.DataFrame(np.nan, index=cells.index, columns=names)
    table = scale.set_index(["group", "feature"])[["centre", "spread"]]
    held = set(table.index.get_level_values(0))
    for key, members in cells.groupby(group, sort=False).groups.items():
        if str(key) not in held:
            continue
        here = table.loc[str(key)].reindex(names)
        centre = here["centre"].to_numpy(np.float64)
        spread = here["spread"].to_numpy(np.float64)
        members = pd.Index(members)
        out.loc[members] = (values.loc[members].to_numpy(np.float64)
                            - centre) / spread
    return (out, scale) if return_scale else out


#: The condensation terms a mitotic rule may add to the DNA and area rule
#: (item 1146b): ``name -> (sign, what it reads)``. A term keeps a cell when
#: ``sign * z > sign * threshold``: +1 needs the robust z above the
#: threshold, -1 below it.
MITOTIC_TERMS: Dict[str, Tuple[int, str]] = {
    "texture": (1, "nuclear DNA GLCM homogeneity at the smallest measured "
                   "distance: condensed chromosomes are evenly filled"),
    "cv": (-1, "nuclear DNA coefficient of variation: condensed chromatin "
               "is uniformly bright, interphase chromatin is mottled"),
    "solidity": (-1, "nucleus solidity: chromosome arms and rosettes are "
                     "less convex than an interphase nucleus"),
    "halo": (1, "cytoplasm DNA mean: a rounded mitotic cell's chromatin "
                "glows past the nucleus mask"),
}

#: The default robust-z threshold of each term (item 1146b; starting points
#: from 200 eye-labelled CP186A cells, to be chosen on plate A).
MITOTIC_TERM_Z: Dict[str, float] = {"texture": 2.0, "cv": -1.0,
                                    "solidity": -0.5, "halo": 2.0}


def mitotic_rule_terms(method: str) -> Tuple[str, ...]:
    """The condensation terms of a mitotic rule name.

    :param method: ``'dna_area'`` (no term) or term names of
        :data:`MITOTIC_TERMS` joined by ``'+'``, such as ``'texture+cv'``.
    :returns: the terms, in the order given.
    :raises ValueError: for an unknown name.
    """
    text = str(method or "dna_area").strip().lower()
    if text == "dna_area":
        return ()
    terms = tuple(t.strip() for t in text.split("+") if t.strip())
    unknown = [t for t in terms if t not in MITOTIC_TERMS]
    if unknown or not terms:
        raise ValueError(f"mitotic rule {method!r}: use 'dna_area' or terms of "
                         f"{tuple(MITOTIC_TERMS)} joined by '+'")
    return terms


def mitotic_term_columns(dna: str, columns: Sequence[str],
                         terms: Sequence[str]) -> Dict[str, str]:
    """The measured column each condensation term reads, named from the DNA column.

    :param dna: the nuclear mean DNA column: ``nucleus_<channel>_mean_intensity``
        (OPS, e.g. ``nucleus_dapi_mean_intensity``) or
        ``nucleus_channel_<i>_mean_intensity`` (Measure).
    :param columns: the columns the cell table has.
    :param terms: the terms wanted.
    :returns: ``term -> column``: ``texture`` the DNA channel's
        ``homogeneity_distance_<d>`` with the smallest ``d`` present (OPS
        writes 2, 4, 8; Measure 8, 16, 32 by default), ``cv`` its
        ``cv_intensity``, ``solidity`` the nucleus ``solidity`` and ``halo``
        the same channel's ``cytoplasm_..._mean_intensity``.
    :raises ValueError: when a term's column is absent.
    """
    if not terms:
        return {}
    have = set(columns)
    if not dna.endswith("_mean_intensity"):
        raise ValueError(f"{dna!r} is not a mean-intensity column")
    stem = dna[:-len("_mean_intensity")]
    compartment = stem.split("_", 1)[0]
    out: Dict[str, str] = {}
    for term in terms:
        if term == "texture":
            found = sorted((int(c.rsplit("_", 1)[1]), c) for c in have
                           if c.startswith(f"{stem}_homogeneity_distance_")
                           and c.rsplit("_", 1)[1].isdigit())
            column = found[0][1] if found else f"{stem}_homogeneity_distance_<d>"
        elif term == "cv":
            column = f"{stem}_cv_intensity"
        elif term == "solidity":
            column = f"{compartment}_solidity"
        else:
            column = "cytoplasm" + stem[len(compartment):] + "_mean_intensity"
        if column not in have:
            raise ValueError(f"mitotic term {term!r} needs column {column!r}, "
                             "which the cell table does not have")
        out[term] = column
    return out


def mitotic_calls(cells: pd.DataFrame, *, dna: str, area: str,
                  group: str = "well", dna_z: float = 3.0,
                  area_z: float = 0.0,
                  reference: Optional[pd.Series] = None,
                  method: str = "dna_area",
                  term_z: Optional[Mapping[str, float]] = None,
                  term_columns: Optional[Mapping[str, str]] = None,
                  scale: Optional[pd.DataFrame] = None,
                  return_scale: bool = False):
    """Mitotic cells, called from nuclear DNA intensity and nuclear area.

    :param cells: one row per cell.
    :param dna: the nuclear mean DNA (DAPI) intensity column.
    :param area: the nuclear area column.
    :param group: normalise within this column's groups.
    :param dna_z: the robust z above which the DNA mean must sit.
    :param area_z: the robust z the nuclear area must not exceed.
    :param reference: an optional boolean mask over ``cells``: the cells
        whose median and spread set each group's scale. None is every cell.
        A cell outside the reference is still called, against the
        reference's scale; the reference cells get the calls they would get
        were they the only cells (item 1136: the store's tables call every
        owned cell against the aggregate's genotyped population).
    :param method: ``'dna_area'`` (the default, the item 1136 rule) or
        condensation terms of :data:`MITOTIC_TERMS` joined by ``'+'``
        (:func:`mitotic_rule_terms`), each added to the DNA and area rule.
    :param term_z: per term, its robust-z threshold; a term not given takes
        :data:`MITOTIC_TERM_Z`.
    :param term_columns: per term, the column it reads; a term not given
        takes :func:`mitotic_term_columns` of ``dna``.
    :param scale: a frozen scale (:data:`MITOTIC_SCALE_COLUMNS`, item 1207)
        to call every row against instead of one made from ``reference``;
        its rule, terms, columns and thresholds must be this call's.
    :param return_scale: also return the scale used.
    :returns: a boolean Series over ``cells``; with ``return_scale``,
        ``(calls, scale)``, the scale in :data:`MITOTIC_SCALE_COLUMNS`.
    :raises ValueError: for an unknown method or an absent term column, or
        a ``scale`` made with another rule, column or threshold.

    A mitotic nucleus is condensed chromatin: its DNA is packed into a
    smaller area, so its MEAN DNA intensity is far above an interphase
    nucleus's while its area is at or below the median. Both are robust z
    scores against every cell of the group, so the rule needs no absolute
    intensity and travels between plates. It is a deliberately simple rule:
    Funk et al. 2022 trained a classifier on DNA and tubulin features, which
    this does not reproduce, and a cell in early prophase is missed.

    WHY THE TERMS (item 1146b). On Funk plate A the DNA and area rule is
    sensitive but not specific: bright interphase nuclei (G2, or a well
    stained small nucleus) pass it, so ribosome knockouts, which pile up
    such nuclei, score as high as mitotic-arrest knockouts. Each term asks
    one more thing of condensed chromatin, again as a robust z against the
    group's reference cells, so it too needs no absolute value.
    """
    terms = mitotic_rule_terms(method)
    every = (pd.Series(True, index=cells.index) if reference is None else
             pd.Series(np.asarray(reference, dtype=bool), index=cells.index))
    columns = dict(mitotic_term_columns(dna, list(cells.columns), [
        t for t in terms if t not in (term_columns or {})]))
    columns.update({t: c for t, c in (term_columns or {}).items() if t in terms})
    thresholds = {**MITOTIC_TERM_Z, **dict(term_z or {})}
    features = list(dict.fromkeys([dna, area, *columns.values()]))
    roles = pd.DataFrame(
        [("dna", dna, float(dna_z)), ("area", area, float(area_z))]
        + [(t, columns[t], float(thresholds[t])) for t in terms],
        columns=["term", "feature", "threshold"])
    rule = "+".join(terms) or "dna_area"
    given = None
    if scale is not None:
        _check_mitotic_scale(scale, roles, rule)
        given = scale[list(ROBUST_SCALE_COLUMNS)].drop_duplicates(
            ["group", "feature"])
    z, used = robust_z_to_controls(cells, features, control=every,
                                   group=group, scale=given,
                                   return_scale=True)
    called = (z[dna] > float(dna_z)) & (z[area] <= float(area_z))
    for term in terms:
        sign = MITOTIC_TERMS[term][0]
        called &= sign * z[columns[term]] > sign * float(thresholds[term])
    if not return_scale:
        return called
    if scale is None:
        scale = roles.merge(used, on="feature", how="inner").assign(rule=rule)
        scale = scale.sort_values(["group", "term"], kind="stable")[
            list(MITOTIC_SCALE_COLUMNS)].reset_index(drop=True)
    return called, scale


#: The columns of a mitotic scale (item 1207): :data:`ROBUST_SCALE_COLUMNS`
#: per group and term (``dna``, ``area`` or a condensation term), with the
#: robust-z threshold the term is held to and the rule name.
MITOTIC_SCALE_COLUMNS: Tuple[str, ...] = (
    "group", "term", "feature", "centre", "spread", "reference_cells",
    "threshold", "rule")


def _check_mitotic_scale(scale: pd.DataFrame, roles: pd.DataFrame,
                         rule: str) -> None:
    """Refuse a frozen mitotic scale made with another rule, column or threshold (item 1207).

    :param scale: the given scale (:data:`MITOTIC_SCALE_COLUMNS`).
    :param roles: ``term, feature, threshold`` of this call.
    :param rule: this call's rule name.
    :raises ValueError: when the scale's rule or its ``(term, feature,
        threshold)`` set differs from this call's.
    """
    absent = [c for c in MITOTIC_SCALE_COLUMNS if c not in scale]
    if absent:
        raise ValueError(f"the mitotic scale lacks columns {absent}")
    rules = sorted(set(scale["rule"].astype(str)))
    wanted = {(str(t), str(f), float(v)) for t, f, v in roles.itertuples(
        index=False)}
    held = {(str(t), str(f), float(v)) for t, f, v in zip(
        scale["term"], scale["feature"], scale["threshold"])}
    if rules != [rule] or held != wanted:
        raise ValueError(
            f"the frozen mitotic scale was made with rule {rules} and terms "
            f"{sorted(held)}; this call is rule {rule!r} with terms "
            f"{sorted(wanted)}; rebuild the scale on purpose to change them")


def aggregate_guides(cells: pd.DataFrame, features: Sequence[str], *,
                     guide: str = "guide", gene: str = "gene",
                     mitotic: Optional[str] = None,
                     method: str = "median") -> pd.DataFrame:
    """One row per guide: its gene, cell count and per-feature medians.

    :param cells: one row per cell, already normalised if wanted.
    :param features: the columns to summarise.
    :param guide: the guide column.
    :param gene: the gene column.
    :param mitotic: an optional boolean column; its mean becomes
        ``mitotic_fraction`` and its sum ``mitotic_cells``.
    :param method: ``'median'`` (every feature; the OPS profiles, as
        Brieflow) or ``'per_feature'``, each feature by its own default
        (:func:`spacr.merge_tables.aggregate_by_feature`; flags become
        ``<feature>_fraction``, counts gain ``<feature>_sum`` and
        orientations ``<feature>_coherence``).
    :returns: ``guide, gene, n_cells, [mitotic_cells, mitotic_fraction,]
        <features>``.
    :raises ValueError: for an unknown ``method``.
    """
    _check_profile_method(method)
    grouped = cells.groupby([guide, gene], sort=True, observed=True)
    if method == "per_feature":
        from .merge_tables import aggregate_by_feature

        out = aggregate_by_feature(cells, [guide, gene], columns=list(features)
                                   ).set_index([guide, gene]).drop(columns="n_cells")
        out.attrs.pop("aggregation_plan", None)
    else:
        out = grouped[list(features)].median()
    out.insert(0, "n_cells", grouped.size())
    if mitotic is not None:
        flags = cells[mitotic].astype(bool)
        out.insert(1, "mitotic_cells",
                   flags.groupby([cells[guide], cells[gene]]).sum())
        out.insert(2, "mitotic_fraction",
                   out["mitotic_cells"] / out["n_cells"])
    return out.reset_index().rename(columns={guide: "guide", gene: "gene"})


#: How a gene profile is reduced from its cells (``ops_aggregate_level``).
AGGREGATE_LEVELS: Tuple[str, ...] = ("guides", "cells")

#: How non-targeting guides become profile rows (``ops_nt_rows``).
NT_ROW_MODES: Tuple[str, ...] = ("pseudo", "barcode")


#: How guide and gene profiles reduce their features (item 937).
PROFILE_METHODS: Tuple[str, ...] = ("median", "per_feature")


def _check_profile_method(method: str) -> None:
    """Refuse a profile reduction other than :data:`PROFILE_METHODS`."""
    if method not in PROFILE_METHODS:
        raise ValueError(f"method must be one of {list(PROFILE_METHODS)}; "
                         f"got {method!r}")


def _guide_summary_overrides(features: Sequence[str]) -> Dict[str, str]:
    """How a gene reduces its guides' per-feature summaries.

    A guide median is reduced by the median, as before; a mean, share or
    per-cell count by the mean (each guide one vote); a count total by the
    sum; an orientation by the axial circular mean and its coherence by the
    mean.

    :param features: the cell-level feature names.
    :returns: guide-table column -> summary method, keyed by exact name.
    """
    from .merge_tables import aggregation_for

    out: Dict[str, str] = {}
    for feature in features:
        method = aggregation_for(feature, level="summary")
        if method == "drop":
            continue
        if method == "fraction":
            out[f"{feature}_fraction"] = "mean"
        elif method == "mean_sum":
            out[feature] = "mean"
            out[f"{feature}_sum"] = "sum"
        elif method == "circmean_axial":
            out[feature] = "circmean_axial"
            out[f"{feature}_coherence"] = "mean"
        elif method in ("constant", "first", "median", "min", "max", "sum"):
            out[feature] = method
        else:
            out[feature] = "mean"
    return out


def aggregate_genes(guides: pd.DataFrame, features: Sequence[str], *,
                    level: str = "guides",
                    cells: Optional[pd.DataFrame] = None,
                    gene: str = "gene",
                    min_cells: Optional[int] = None,
                    method: str = "median") -> pd.DataFrame:
    """One row per gene: the median of its guides' medians, or of its cells.

    :param guides: the table :func:`aggregate_guides` returns.
    :param features: the feature columns to reduce.
    :param level: ``'guides'`` (the median of the gene's guide medians) or
        ``'cells'`` (the median over every cell of the gene).
    :param cells: the cell table the guides were reduced from; ``level=
        'cells'`` needs it.
    :param gene: the gene column of ``cells``.
    :param min_cells: when set, genes with this many cells or fewer are
        left out.
    :param method: ``'median'`` or ``'per_feature'``, as in
        :func:`aggregate_guides`. With ``'per_feature'`` and ``level=
        'guides'`` a gene reduces its guides' summaries by the matching
        method: medians by the median, means and shares by the mean, totals
        by the sum.
    :returns: ``gene, n_guides, n_cells, [mitotic_cells, mitotic_index,]
        <features>``. The mitotic index pools the gene's cells -- mitotic
        cells over all cells -- which is how the published per-gene
        ``mitotic_index`` is defined.
    :raises ValueError: for an unknown ``level``, or ``level='cells'``
        without ``cells``.

    THE CELL LEVEL FOLLOWS BRIEFLOW. Brieflow (Di Bernardo et al., Nat
    Commun 2026, doi:10.1038/s41467-026-73643-7; cheeseman-lab/brieflow,
    MIT licence) reduces a gene as the median of all of its cells
    (``lib.aggregate.aggregate`` by ``gene_symbol_0``). A guide with many
    cells then weighs more than one with few, where the guide level gives
    every guide one vote. On plate A of Funk et al. 2022 the cell level
    raised mean retrieval mAP from 0.0602 to 0.0639 in TVN space.
    """
    level = str(level or "guides").strip().lower()
    if level not in AGGREGATE_LEVELS:
        raise ValueError(f"level must be one of {list(AGGREGATE_LEVELS)}; "
                         f"got {level!r}")
    _check_profile_method(method)
    grouped = guides.groupby("gene", sort=True)
    if level == "cells":
        if cells is None:
            raise ValueError("level='cells' needs the cell table")
        by_cell = cells.groupby(gene, sort=True)
        if method == "per_feature":
            from .merge_tables import aggregate_by_feature

            out = aggregate_by_feature(cells, gene, columns=list(features)
                                       ).set_index(gene).drop(columns="n_cells")
            out.attrs.pop("aggregation_plan", None)
        else:
            out = by_cell[list(features)].median()
        out.index.name = "gene"
        out.insert(0, "n_guides", grouped.size().reindex(out.index)
                   .fillna(0).astype(int))
        out.insert(1, "n_cells", by_cell.size())
    elif method == "per_feature":
        from .merge_tables import aggregate_by_feature

        overrides = _guide_summary_overrides(features)
        columns = [name for name in overrides if name in guides.columns]
        out = aggregate_by_feature(guides, "gene", columns=columns,
                                   overrides=overrides, count_sum=False
                                   ).set_index("gene").drop(columns="n_cells")
        out.attrs.pop("aggregation_plan", None)
        out.insert(0, "n_guides", grouped.size())
        out.insert(1, "n_cells", grouped["n_cells"].sum())
    else:
        out = grouped[list(features)].median()
        out.insert(0, "n_guides", grouped.size())
        out.insert(1, "n_cells", grouped["n_cells"].sum())
    if "mitotic_cells" in guides:
        mitotic = grouped["mitotic_cells"].sum().reindex(out.index).fillna(0)
        out.insert(2, "mitotic_cells", mitotic.astype(int))
        out.insert(3, "mitotic_index", out["mitotic_cells"] / out["n_cells"])
    if min_cells is not None:
        out = out[out["n_cells"] > int(min_cells)]
    return out.reset_index()


def nt_row_names(guides: Sequence, genes: Sequence, *, rows: str = "pseudo",
                 control_prefix: str = "nontargeting",
                 nt_guides: Optional[Sequence] = None, group_size: int = 4,
                 seed: int = 0, drop_incomplete: bool = True,
                 pseudo_prefix: str = "NTpseudo_") -> np.ndarray:
    """The gene name each cell (or guide) gets when controls become rows.

    :param guides: the guide of every row.
    :param genes: the gene of every row; a name starting with
        ``control_prefix`` (any case) marks a non-targeting guide.
    :param rows: ``'pseudo'`` groups the non-targeting guides at random into
        pseudo-genes of ``group_size``, named ``NTpseudo_00``,
        ``NTpseudo_01``, ...; ``'barcode'`` makes every non-targeting guide
        its own row, named ``<control_prefix>_<guide>``.
    :param control_prefix: the control gene prefix.
    :param nt_guides: the non-targeting guides the pseudo-genes are drawn
        from; by default those among ``guides``. Pass the full set when only
        part of the cells is named, so every part gets the same groups.
    :param group_size: guides per pseudo-gene.
    :param seed: the permutation seed.
    :param drop_incomplete: name the guides of a last, smaller pseudo-gene
        ``nontargeting_drop`` so they can be left out.
    :param pseudo_prefix: the pseudo-gene name before its two-digit number.
    :returns: the gene names; targeting rows keep their gene.
    :raises ValueError: for an unknown ``rows``.

    The pseudo-genes are drawn as in the improved Funk plate A analysis:
    the sorted unique non-targeting guides are permuted with
    ``numpy.random.default_rng(seed)`` and guide ``i`` goes to pseudo-gene
    ``rank_i // group_size``, where ``rank_i`` is its position in the
    permutation. A pseudo-gene is processed exactly as a gene, so it is the
    null a gene's statistic is compared against. One row per barcode is
    Brieflow's layout (Di Bernardo et al., Nat Commun 2026).
    """
    rows = str(rows or "pseudo").strip().lower()
    if rows not in NT_ROW_MODES:
        raise ValueError(f"rows must be one of {list(NT_ROW_MODES)}; got {rows!r}")
    guides = np.asarray(guides).astype(str)
    names = np.asarray(genes).astype(str).astype(object)
    control = pd.Series(names).str.lower().str.startswith(
        control_prefix.lower()).to_numpy()
    if rows == "barcode":
        names[control] = [f"{control_prefix}_{g}" for g in guides[control]]
        return names
    pool = guides[control] if nt_guides is None else np.asarray(nt_guides).astype(str)
    universe = np.array(sorted(set(pool)))
    rank = np.argsort(np.random.default_rng(int(seed)).permutation(len(universe)))
    mapping = {g: f"{pseudo_prefix}{k // int(group_size):02d}"
               for g, k in zip(universe, rank)}
    if drop_incomplete:
        sizes = pd.Series(mapping).value_counts()
        mapping = {g: p for g, p in mapping.items()
                   if sizes[p] == int(group_size)}
    names[control] = [mapping.get(g, "nontargeting_drop") for g in guides[control]]
    return names


_GENE_PVALUE_NULLS: Tuple[str, ...] = ("calibrated", "cell_bootstrap")


def _calibrated_null(control_values: pd.Series, control_guides: pd.DataFrame,
                     feature: str) -> Optional[Dict[str, float]]:
    """The normal null of one feature from non-targeting cells and guides.

    :param control_values: the feature over the non-targeting cells.
    :param control_guides: one row per non-targeting guide, with
        ``n_cells`` and the feature's guide median.
    :param feature: the feature column of ``control_guides``.
    :returns: ``centre``, ``cell_variance`` and ``between_variance``, or
        None when the null cannot be estimated.

    The cell variance is the squared robust standard deviation of the
    control cells (1.4826 times their MAD). A median of ``n`` cells then
    varies by ``pi / 2 * cell_variance / n``. The between-guide variance is
    what the non-targeting guide medians vary by beyond that, floored at
    zero.
    """
    cells = pd.to_numeric(control_values, errors="coerce").to_numpy(float)
    cells = cells[np.isfinite(cells)]
    medians = pd.to_numeric(control_guides[feature],
                            errors="coerce").to_numpy(float)
    sizes = control_guides["n_cells"].to_numpy(float)
    finite = np.isfinite(medians) & (sizes > 0)
    medians, sizes = medians[finite], sizes[finite]
    if cells.size == 0 or medians.size < 2:
        return None
    cell_variance = float(
        (MAD_TO_SD * np.median(np.abs(cells - np.median(cells)))) ** 2)
    sampling = np.pi / 2 * cell_variance / sizes
    between = max(0.0, float(np.var(medians, ddof=1) - sampling.mean()))
    if cell_variance + between <= 0:
        return None
    return {"centre": float(np.median(medians)),
            "cell_variance": cell_variance,
            "between_variance": between}


def bootstrap_gene_pvalues(control_values: pd.DataFrame,
                           guides: pd.DataFrame, features: Sequence[str], *,
                           n_boot: int = 1000, seed: int = 0,
                           max_cells: int = 2000,
                           null: str = "calibrated",
                           control_guides: Optional[pd.DataFrame] = None
                           ) -> pd.DataFrame:
    """Two-sided P values per gene against non-targeting controls.

    :param control_values: one row per non-targeting cell, ``features``
        columns, on the same scale as the guide medians.
    :param guides: :func:`aggregate_guides` output for the genes to test.
    :param features: the features to test.
    :param n_boot: simulated or bootstrap replicates; P values resolve to
        ``1 / (n_boot + 1)``.
    :param seed: the random seed, so a rerun gives the same table.
    :param max_cells: the cell bootstrap caps a guide's draw at this many
        cells. The median of a larger draw barely moves, and the cost is
        linear in it. The calibrated null does not use it.
    :param null: ``'calibrated'`` or ``'cell_bootstrap'``.
    :param control_guides: :func:`aggregate_guides` output for the
        non-targeting guides. The calibrated null needs it.
    :returns: ``gene`` plus ``<feature>_pvalue`` and ``<feature>_fdr``
        (Benjamini-Hochberg across genes) per feature. With the calibrated
        null, ``attrs["null"]`` holds each feature's centre, cell variance
        and between-guide variance.
    :raises ValueError: for an unknown ``null``, or for the calibrated null
        without ``control_guides``.

    BOTH NULLS REPEAT THE GENE'S OWN SAMPLING. The gene statistic is the
    median of its guide medians. Each null draws one value per guide of the
    gene, sized like that guide, and takes their median.

    THE CALIBRATED NULL IS THE DEFAULT. Each simulated guide median is drawn
    from a normal distribution centred on the median of the non-targeting
    guides. Its variance is ``between + pi / 2 * cell / n``. Here ``n`` is
    the guide's cell count and ``cell`` is the squared robust standard
    deviation of the control cells. The ``between`` term is the variance
    the non-targeting guide medians show beyond cell sampling. Cells of one
    guide share wells, fields and clonal patches, so in an optical pooled
    screen that term is large.

    THE CELL BOOTSTRAP IGNORES THE BETWEEN-GUIDE VARIANCE. It draws as many
    non-targeting cells as each guide has and takes their median, which is
    the construction of Funk et al. 2022. Its null therefore holds only
    cell-sampling noise, and its P values are too small. On one plate of the
    Funk et al. 2022 screen it called 4,053 of 5,049 genes and a third of
    the non-targeting guides hits. It is kept only to rerun analyses made
    before spaCR 1.5.1.8.
    """
    null = str(null or "calibrated").strip().lower()
    if null not in _GENE_PVALUE_NULLS:
        raise ValueError(f"null must be one of {list(_GENE_PVALUE_NULLS)}; "
                         f"got {null!r}")
    if null == "calibrated" and control_guides is None:
        raise ValueError(
            "the calibrated null needs control_guides, the guide medians of "
            "the non-targeting guides; pass null='cell_bootstrap' for the "
            "earlier test")
    rng = np.random.default_rng(int(seed))
    replicates = int(n_boot)
    params: Dict[str, Optional[Dict[str, float]]] = {}
    pool: Dict[str, np.ndarray] = {}
    if null == "calibrated":
        params = {feature: _calibrated_null(control_values[feature],
                                            control_guides, feature)
                  for feature in features}
    else:
        pool = {feature: pd.to_numeric(control_values[feature],
                                       errors="coerce").dropna().to_numpy()
                for feature in features}
    rows = []
    for gene, members in guides.groupby("gene", sort=True):
        row: Dict[str, Any] = {"gene": gene}
        if null == "calibrated":
            for feature in features:
                column = members[feature]
                values = (column.to_numpy()
                          if pd.api.types.is_float_dtype(column)
                          else pd.to_numeric(column, errors="coerce")
                          .to_numpy(float))
                sizes = members["n_cells"].to_numpy(float)
                keep = np.isfinite(values)
                fit = params[feature]
                if fit is None or not keep.any():
                    row[f"{feature}_pvalue"] = np.nan
                    continue
                centre = fit["centre"]
                observed = float(np.median(values[keep]))
                spread = np.sqrt(fit["between_variance"] + np.pi / 2
                                 * fit["cell_variance"] / sizes[keep])
                simulated = np.median(
                    centre + rng.standard_normal((replicates, spread.size))
                    * spread, axis=1)
                extreme = np.abs(simulated - centre) >= abs(observed - centre)
                row[f"{feature}_pvalue"] = float(
                    (extreme.sum() + 1) / (replicates + 1))
            rows.append(row)
            continue
        sizes = np.minimum(members["n_cells"].to_numpy(int), int(max_cells))
        for feature in features:
            values = pool[feature]
            observed = float(np.nanmedian(members[feature]))
            if values.size == 0 or not np.isfinite(observed):
                row[f"{feature}_pvalue"] = np.nan
                continue
            centre = float(np.median(values))
            null_medians = np.empty(replicates)
            per_guide = np.empty((replicates, sizes.size))
            for index, size in enumerate(sizes):
                draws = rng.choice(values, size=(replicates, max(1, size)))
                per_guide[:, index] = np.median(draws, axis=1)
            null_medians[:] = np.median(per_guide, axis=1)
            extreme = np.abs(null_medians - centre) >= abs(observed - centre)
            row[f"{feature}_pvalue"] = float(
                (extreme.sum() + 1) / (replicates + 1))
        rows.append(row)
    out = pd.DataFrame(rows)
    for feature in features:
        column = f"{feature}_pvalue"
        if column not in out:
            continue
        fdr = pd.Series(np.nan, index=out.index)
        finite = out[column].notna()
        if finite.any():
            fdr[finite] = adjust_p_values(out.loc[finite, column].to_numpy(),
                                          "fdr_bh")[0]
        out[f"{feature}_fdr"] = fdr
    if null == "calibrated":
        out.attrs["null"] = params
    return out


#: Name prefixes that mark a non-targeting profile row, besides the control
#: prefix itself: the pseudo-genes of :func:`nt_row_names`.
_PSEUDO_PREFIXES: Tuple[str, ...] = ("ntpseudo",)


def _integrated_cdf_difference(guide_values: np.ndarray,
                               control_values: np.ndarray) -> float:
    """The signed area between the control and guide empirical CDFs.

    The integral of ``F_control(x) - F_guide(x)`` over the score range,
    evaluated exactly on the step functions. It equals
    ``mean(guide) - mean(control)``, so it is negative when the guide shifts
    the score down.

    :param guide_values: the score of every cell of the guide.
    :param control_values: the score of every non-targeting cell.
    :returns: the signed area.
    """
    grid = np.union1d(guide_values, control_values)
    if grid.size < 2:
        return 0.0
    left = grid[:-1]
    guide_cdf = np.searchsorted(np.sort(guide_values), left, side="right"
                                ) / guide_values.size
    control_cdf = np.searchsorted(np.sort(control_values), left, side="right"
                                  ) / control_values.size
    return float(np.sum((control_cdf - guide_cdf) * np.diff(grid)))


def _permuted_mean_shifts(guide_values: Sequence[np.ndarray],
                          control_values: np.ndarray, permutations: int,
                          rng: np.random.Generator, *,
                          chunk: int = 256) -> np.ndarray:
    """A gene statistic under random relabelling of its cells and the controls.

    Each permutation pools the cells of every guide of the gene with the
    non-targeting cells, draws as many cells as each guide has, without
    replacement, as that guide, and keeps the rest as the control. The gene
    statistic is the mean over guides of the guide mean minus the control
    mean, which is what the integrated CDF difference equals. Relabelling the
    guides jointly keeps the shared control in every guide, so the null has
    the same spread as the observed statistic.

    :param guide_values: the scores of the cells of each guide.
    :param control_values: the score of every non-targeting cell.
    :param permutations: how many relabellings.
    :param rng: the random generator.
    :param chunk: relabellings drawn at once, bounding memory to
        ``chunk`` times the pooled cell count.
    :returns: one null gene statistic per permutation.
    """
    sizes = [values.size for values in guide_values]
    pooled = np.concatenate([*guide_values, control_values])
    total, drawn = pooled.sum(), int(sum(sizes))
    rest = pooled.size - drawn
    edges = np.cumsum([0, *sizes])
    out = np.empty(permutations, dtype=float)
    for start in range(0, permutations, chunk):
        count = min(chunk, permutations - start)
        keys = rng.random((count, pooled.size))
        picked = np.argpartition(keys, drawn - 1, axis=1)[:, :drawn]
        order = np.argsort(np.take_along_axis(keys, picked, axis=1), axis=1)
        values = pooled[np.take_along_axis(picked, order, axis=1)]
        control_mean = (total - values.sum(axis=1)) / rest
        guide_means = np.stack(
            [values[:, edges[i]:edges[i + 1]].mean(axis=1)
             for i in range(len(sizes))], axis=1)
        out[start:start + count] = guide_means.mean(axis=1) - control_mean
    return out


def translocation_gene_scores(cells: pd.DataFrame, score: str, *,
                              guide: str = "guide", gene: str = "gene",
                              group: Optional[str] = None,
                              control_prefix: str = "nontargeting",
                              min_cells: int = 20,
                              permutations: int = 10000, seed: int = 0,
                              fdr_method: str = "fdr_bh"
                              ) -> Dict[str, pd.DataFrame]:
    """Per-gene translocation scores against non-targeting cells, with FDR.

    The gene score of Feldman et al. (2019) for a per-cell translocation
    readout such as the nuclear DNA-marker correlation. For each guide with
    at least ``min_cells`` cells, the score is the integrated difference
    between the cumulative distribution of the non-targeting cells and that
    of the guide cells, negative when the guide lowers the readout (a
    translocation defect). The sign is fixed: a NEGATIVE score always means a
    translocation defect and a positive one a gain, whatever way the
    integral is written elsewhere. A gene scores the mean of its guides. Its P value
    comes from relabelling the cells of all its guides jointly with the
    non-targeting cells, and is two-sided with resolution
    ``1 / (permutations + 1)``. Mann-Whitney P values of all
    the cells of the gene against the non-targeting cells are reported
    beside it.
    Both P values are corrected across the genes of each group.

    :param cells: one row per cell with a confident guide call.
    :param score: the per-cell readout column.
    :param guide: the guide column.
    :param gene: the gene column.
    :param group: an optional column (for example the stimulus) scored
        separately; ``None`` scores all cells together.
    :param control_prefix: genes starting with this, in any case, are the
        non-targeting controls.
    :param min_cells: guides with fewer scored cells are left out.
    :param permutations: relabellings per gene.
    :param seed: the random seed, so a rerun gives the same tables.
    :param fdr_method: the correction, any name accepted by
        :func:`spacr.multiple_testing.adjust_p_values`.
    :returns: ``{"guides": ..., "genes": ...}``. Guides: ``group, gene,
        guide, n_cells, score``. Genes: ``group, gene, score, n_guides,
        n_cells, p, q, mannwhitney_p, mannwhitney_q``, sorted by group and
        score.
    :raises KeyError: when a named column is missing.
    :raises ValueError: when a group has no non-targeting cells with a
        finite score, or ``permutations`` or ``min_cells`` is below 1.
    """
    from scipy.stats import mannwhitneyu

    from .multiple_testing import adjust_p_values

    if int(permutations) < 1 or int(min_cells) < 1:
        raise ValueError("permutations and min_cells must both be at least 1")
    columns = [score, guide, gene] + ([group] if group is not None else [])
    missing = [name for name in columns if name not in cells.columns]
    if missing:
        raise KeyError(f"cells lack the columns {missing}")
    table = cells[columns].copy()
    table[score] = pd.to_numeric(table[score], errors="coerce")
    table = table[np.isfinite(table[score].to_numpy(dtype=float))]
    groups = ([(None, table)] if group is None
              else list(table.groupby(group, sort=True, observed=True)))
    rng = np.random.default_rng(int(seed))
    guide_rows, gene_rows = [], []
    for label, part in groups:
        control = _control_rows(part[gene].to_numpy(), control_prefix)
        control_values = part.loc[control, score].to_numpy(dtype=float)
        if control_values.size == 0:
            raise ValueError(
                f"no non-targeting cells (gene starting {control_prefix!r}) "
                f"with a finite {score!r} in group {label!r}")
        targeted = part[~control]
        per_gene: Dict[Any, List[Tuple[float, np.ndarray]]] = {}
        for (gene_name, guide_name), cells_of in targeted.groupby(
                [gene, guide], sort=True, observed=True):
            values = cells_of[score].to_numpy(dtype=float)
            if values.size < int(min_cells):
                continue
            observed = _integrated_cdf_difference(values, control_values)
            per_gene.setdefault(gene_name, []).append((observed, values))
            guide_rows.append({"group": label, "gene": gene_name,
                               "guide": guide_name, "n_cells": values.size,
                               "score": observed})
        for gene_name, entries in per_gene.items():
            observed = float(np.mean([entry[0] for entry in entries]))
            null = _permuted_mean_shifts([entry[1] for entry in entries],
                                         control_values, int(permutations), rng)
            exceed = int(np.sum(np.abs(null) >= abs(observed) - 1e-12))
            gene_cells = targeted.loc[targeted[gene] == gene_name, score
                                      ].to_numpy(dtype=float)
            gene_rows.append({
                "group": label, "gene": gene_name, "score": observed,
                "n_guides": len(entries),
                "n_cells": int(sum(entry[1].size for entry in entries)),
                "p": (exceed + 1) / (int(permutations) + 1),
                "mannwhitney_p": float(mannwhitneyu(
                    gene_cells, control_values, alternative="two-sided").pvalue),
            })
    guides = pd.DataFrame(guide_rows, columns=["group", "gene", "guide",
                                               "n_cells", "score"])
    genes = pd.DataFrame(gene_rows, columns=["group", "gene", "score",
                                             "n_guides", "n_cells", "p",
                                             "mannwhitney_p"])
    genes["q"] = np.nan
    genes["mannwhitney_q"] = np.nan
    families = pd.Series([repr(value) for value in genes["group"]],
                         index=genes.index, dtype=object)
    for family in pd.unique(families):
        index = families.index[families == family]
        for p_column, q_column in (("p", "q"),
                                   ("mannwhitney_p", "mannwhitney_q")):
            genes.loc[index, q_column] = adjust_p_values(
                genes.loc[index, p_column].to_numpy(dtype=float),
                method=fdr_method)[0]
    genes = genes[["group", "gene", "score", "n_guides", "n_cells", "p", "q",
                   "mannwhitney_p", "mannwhitney_q"]]
    return {"guides": guides.reset_index(drop=True),
            "genes": genes.sort_values(["group", "score"], na_position="first",
                                       kind="mergesort").reset_index(drop=True)}


def _control_rows(names: Sequence, control_prefix: str = "nontargeting"
                  ) -> np.ndarray:
    """True for every name that marks a non-targeting row (any case).

    :param names: gene names.
    :param control_prefix: the control gene prefix.
    :returns: a boolean array.
    """
    prefixes = (control_prefix.lower(), *_PSEUDO_PREFIXES)
    return pd.Series(np.asarray(names, dtype=object)).astype(str).str.lower(
    ).str.startswith(prefixes).to_numpy()


class _RowEmbedder:
    """Standardise the gene rows and keep the PCs holding ``variance``.

    :class:`spacr.ops_reference._GeneEmbedding` under the name this module
    calls: the transform is fitted on the gene rows and kept, and calling
    the object embeds guide rows of the same feature space with it.
    """

    def __init__(self, values, variance: float = 0.99, seed: int = 0):
        """Fit the embedding.

        :param values: the gene rows, one row per gene.
        :param variance: the share of variance the PCA keeps.
        :param seed: the PCA seed.
        """
        from .ops_reference import _GeneEmbedding

        self._fitted = _GeneEmbedding(values, variance, seed)
        self.rows = self._fitted.rows

    def __call__(self, values) -> np.ndarray:
        """Embed other rows with the fitted transform.

        :param values: rows of the same feature columns.
        :returns: the embedded rows.
        """
        return self._fitted.transform(values)


def contrastive_weighting(genes: pd.DataFrame, guides: pd.DataFrame,
                          features: Sequence[str], *,
                          control_prefix: str = "nontargeting",
                          min_cells: Optional[int] = 10,
                          variance: float = 0.99, seed: int = 0
                          ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Weight gene profiles by how far each direction rises above guide noise.

    :param genes: one row per gene with ``gene``, ``n_cells`` and the
        ``features``; non-targeting rows (names starting with
        ``control_prefix`` or ``NTpseudo``) are kept as rows but not fitted.
    :param guides: one row per guide with ``guide``, ``gene``, ``n_cells``
        and the same ``features``. The non-targeting guides give the noise.
    :param features: the profile columns.
    :param control_prefix: the control gene prefix.
    :param min_cells: genes with this many cells or fewer are left out
        first; None keeps every gene.
    :param variance: the share of variance the embedding keeps.
    :param seed: the PCA seed.
    :returns: ``(gene_rows, guide_rows, info)``: ``gene, n_cells, w_0 ...``
        and ``guide, gene, n_cells, w_0 ...`` in the weighted space (only the
        directions with a weight above 0; the cosine of two rows is the same
        with the zero columns), and
        ``lambda``, ``weights``, ``directions_kept``, ``kbar`` and
        ``nt_guides``.
    :raises ValueError: when fewer than two directions have lambda above 1.

    The gene rows are embedded (standardised, PCA 99 %) and the guide rows
    put in the same space. The noise covariance is the Ledoit-Wolf
    covariance (Ledoit & Wolf 2004) of the centred non-targeting guide rows,
    divided by ``kbar``, the mean number of guides per targeting gene, since
    a gene profile pools that many guides. The generalised eigenproblem
    ``Sigma_genes v = lambda Sigma_noise v`` gives directions ordered by
    signal over noise; each is weighted by ``max((lambda - 1) / lambda,
    0)``, a Wiener weight. This is a contrastive eigenproblem in the spirit
    of contrastive PCA (Abid et al. 2018).

    IT REFUSES A DEGENERATE SPACE. On profiles already shrunk toward the
    controls (:func:`shrink_gene_profiles`) no direction rises above the
    noise, every weight is 0 and every row the zero vector; a retrieval
    score then ranks ties first and reports AP = 1. Do not stack the two.
    """
    from scipy.linalg import eigh
    from sklearn.covariance import LedoitWolf

    if min_cells is not None:
        genes = genes[genes["n_cells"] > int(min_cells)]
    genes = genes.reset_index(drop=True)
    names = genes["gene"].to_numpy()
    embed = _RowEmbedder(genes[list(features)].to_numpy(float),
                         variance=variance, seed=seed)
    targeting = ~_control_rows(names, control_prefix)
    keep = guides["gene"].isin(set(names)) | _control_rows(guides["gene"],
                                                           control_prefix)
    guides = guides[keep.to_numpy()].reset_index(drop=True)
    guide_rows = embed(guides[list(features)].to_numpy(float))
    guide_nt = _control_rows(guides["gene"], control_prefix)
    kbar = float(pd.Series(guides["gene"].to_numpy()[~guide_nt])
                 .value_counts().mean())
    noise = guide_rows[guide_nt] - guide_rows[guide_nt].mean(0)
    noise = LedoitWolf().fit(noise).covariance_ / kbar
    lam, vectors = eigh(np.cov(embed.rows[targeting], rowvar=False), noise)
    lam, vectors = lam[::-1], vectors[:, ::-1]
    weights = np.clip((lam - 1) / lam, 0, None)
    above = int((lam > 1).sum())
    if above < 2:
        raise ValueError(
            f"contrastive weighting refused: only {above} direction(s) have "
            "lambda above 1, so the weighted profiles would be degenerate; "
            "profiles shrunk toward the controls should not be weighted")
    kept = weights > 0
    basis = vectors[:, kept] * weights[kept]
    z_genes, z_guides = embed.rows @ basis, guide_rows @ basis
    columns = [f"w_{j}" for j in range(z_genes.shape[1])]
    out_genes = pd.DataFrame(z_genes, columns=columns)
    out_genes.insert(0, "gene", names)
    out_genes.insert(1, "n_cells", genes["n_cells"].to_numpy())
    out_guides = pd.DataFrame(z_guides, columns=columns)
    out_guides.insert(0, "guide", guides["guide"].to_numpy())
    out_guides.insert(1, "gene", guides["gene"].to_numpy())
    out_guides.insert(2, "n_cells", guides["n_cells"].to_numpy())
    info = {"lambda": lam, "weights": weights, "directions_kept": above,
            "kbar": kbar, "nt_guides": int(guide_nt.sum()),
            "genes": int(targeting.sum())}
    return out_genes, out_guides, info


#: Gene-profile options applied after :func:`contrastive_weighting`
#: (``ops_guide_efficacy``).
GUIDE_EFFICACY_MODES: Tuple[str, ...] = ("jacks_blend",)


def _unit_rows(values: np.ndarray) -> np.ndarray:
    """Every row scaled to length 1 (a zero row stays zero).

    :param values: a matrix.
    :returns: the scaled matrix.
    """
    return values / np.clip(np.linalg.norm(values, axis=1, keepdims=True),
                            1e-12, None)


def _rank_one_efficacy(rows: np.ndarray, weights: np.ndarray, *,
                       iters: int, emax: float
                       ) -> Tuple[np.ndarray, np.ndarray, int]:
    """Fit ``x_g = e_g m`` to one gene's guide rows.

    :param rows: the gene's guide rows.
    :param weights: each guide's weight (its cell count).
    :param iters: the most alternations run.
    :param emax: the cap on an efficacy before rescaling.
    :returns: ``(m, e, iterations)``: the profile ``sum w e x / sum w e^2``,
        the efficacies and the alternations run.
    """
    e = np.ones(len(rows))
    done = 0
    for done in range(1, int(iters) + 1):
        den = (weights * e ** 2).sum()
        if den <= 0:
            e = np.ones(len(rows))
            den = weights.sum()
        m = (weights * e) @ rows / den
        mm = m @ m
        if mm <= 0:
            break
        e_new = np.clip(rows @ m / mm, 0, emax)
        e_new = (e_new / max(e_new.max(), 1e-12) if e_new.max() > 0
                 else np.ones(len(rows)))
        if np.allclose(e_new, e, atol=1e-6):
            e = e_new
            break
        e = e_new
    m = (weights * e) @ rows / max((weights * e ** 2).sum(), 1e-12)
    return m, e, done


def efficacy_profile_rows(z: np.ndarray, groups: Sequence[Optional[np.ndarray]],
                          guide_rows: np.ndarray, guide_cells: np.ndarray, *,
                          iters: int = 20, emax: float = 1.0
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """The efficacy-weighted profile ``M`` of every gene row from its guide rows.

    :param z: the gene rows; a row without guides keeps its own values.
    :param groups: each gene row's guide indices (None or empty for none);
        a guide bootstrap passes the drawn indices.
    :param guide_rows: one row per guide, in the columns of ``z``.
    :param guide_cells: each guide's cell count.
    :param iters: the most alternations per gene.
    :param emax: the cap on an efficacy before rescaling.
    :returns: ``(m_rows, efficacy)``: ``M`` per gene row and the efficacy
        of every guide (NaN for a guide no row used).
    """
    m_rows = np.array(z, dtype=float, copy=True)
    efficacy = np.full(len(guide_rows), np.nan)
    for i, index in enumerate(groups):
        if index is None or len(index) == 0:
            continue
        m_rows[i], e, _done = _rank_one_efficacy(
            guide_rows[index], guide_cells[index], iters=iters, emax=emax)
        efficacy[index] = e
    return m_rows, efficacy


def efficacy_blend(z: np.ndarray, m_rows: np.ndarray) -> np.ndarray:
    """The ``jacks_blend`` rows ``Z/|Z| + M/|M|``.

    :param z: the all-cell gene rows.
    :param m_rows: the efficacy-weighted rows (:func:`efficacy_profile_rows`).
    :returns: the blended rows.
    """
    return _unit_rows(np.asarray(z, float)) + _unit_rows(np.asarray(m_rows, float))


def guide_efficacy_profiles(genes: pd.DataFrame, guides: pd.DataFrame, *,
                            columns: Optional[Sequence[str]] = None,
                            iters: int = 20, emax: float = 1.0
                            ) -> Tuple[pd.DataFrame, pd.Series]:
    """Gene profiles that weight each guide by how well it knocks down.

    :param genes: the gene rows :func:`contrastive_weighting` returns
        (``gene``, ``n_cells``, ``w_*``); with the cell level of
        :func:`aggregate_genes` they are the all-cell gene medians.
    :param guides: its guide rows (``guide``, ``gene``, ``n_cells``,
        ``w_*``).
    :param columns: the profile columns; by default the ``w_*`` columns.
    :param iters: the most alternations per gene (``ops_guide_efficacy_iters``).
    :param emax: the cap on an efficacy before rescaling
        (``ops_guide_efficacy_emax``).
    :returns: ``(rows, efficacy)``: one row per gene, ``gene, n_cells`` and
        the columns of ``Z/|Z| + M/|M|``, whose cosine is the similarity;
        and the efficacy of every guide, indexed by guide.
    :raises ValueError: when the weighted space has fewer than two
        directions, as :func:`contrastive_weighting` refuses.

    THE GUIDE MODEL IS JACKS' RANK-1 MODEL (Allen et al. 2019, Genome Res,
    doi:10.1101/gr.238923.118), with the profile features in the role of
    JACKS' screens: each guide row is ``x_g = e_g m + noise``, the noise
    variance proportional to ``1 / n_cells(g)``. Starting from ``e = 1``,
    ``m = sum w e x / sum w e^2`` (``w`` the cell counts) and ``e =
    clip(<x, m> / <m, m>, 0, emax)`` alternate, ``e`` rescaled so its
    maximum is 1, for at most ``iters`` rounds or until ``e`` changes by
    less than 1e-6. The efficacy-weighted profile ``M`` is then blended
    with the all-cell gene profile ``Z`` as unit vectors. A gene row
    without guide rows keeps ``Z``. The method uses no reference labels.
    """
    if columns is None:
        columns = [c for c in genes.columns if str(c).startswith("w_")]
    columns = list(columns)
    z = genes[columns].to_numpy(float)
    if (np.abs(z).sum(axis=0) > 0).sum() < 2:
        raise ValueError(
            "guide efficacy refused: the weighted profiles have fewer than "
            "two directions; run contrastive_weighting first")
    members = pd.Series(guides["gene"].to_numpy())
    members = members.groupby(members).indices
    groups = [members.get(name) for name in genes["gene"].to_numpy()]
    m_rows, values = efficacy_profile_rows(
        z, groups, guides[columns].to_numpy(float),
        guides["n_cells"].to_numpy(float), iters=iters, emax=emax)
    efficacy = pd.Series(values, index=guides["guide"].to_numpy(), dtype=float)
    rows = pd.DataFrame(efficacy_blend(z, m_rows), columns=columns)
    rows.insert(0, "gene", genes["gene"].to_numpy())
    rows.insert(1, "n_cells", genes["n_cells"].to_numpy())
    return rows, efficacy


#: The cell-cycle phases of :func:`cell_cycle_phases`, in profile order.
CELL_CYCLE_PHASES: Tuple[str, ...] = ("G1", "SG2", "M")

#: What ``ops_profile_cell_cycle`` may be besides empty.
CELL_CYCLE_PROFILES: Tuple[str, ...] = ("concat", *CELL_CYCLE_PHASES)


def g1_mode(log_dna: np.ndarray, *, bins: int = 120,
            smooth: float = 2.0) -> float:
    """The G1 peak of a log2 DNA-content distribution.

    :param log_dna: log2 integrated nuclear DNA intensity of interphase
        cells.
    :param bins: histogram bins between the 0.5th and 99.5th percentiles.
    :param smooth: the Gaussian smoothing of the histogram, in bins.
    :returns: the centre of the highest bin of the smoothed histogram.
    """
    from scipy.ndimage import gaussian_filter1d

    low, high = np.percentile(log_dna, [0.5, 99.5])
    counts, edges = np.histogram(log_dna, bins=int(bins), range=(low, high))
    smoothed = gaussian_filter1d(counts.astype(float), float(smooth))
    return float(edges[np.argmax(smoothed)] + (edges[1] - edges[0]) / 2)


def cell_cycle_phases(cells: pd.DataFrame, *, dna: str, control: pd.Series,
                      mitotic: str = "mitotic", group: str = "well",
                      split_log2: float = 0.30,
                      mode_cells: Optional[pd.Series] = None) -> pd.DataFrame:
    """Each cell's cell-cycle phase: G1, S/G2 or M.

    :param cells: one row per cell.
    :param dna: the integrated nuclear DNA (DAPI) intensity column,
        flat-field corrected.
    :param control: True for a non-targeting cell.
    :param mitotic: the boolean mitotic-call column (the DNA rule of
        :func:`mitotic_calls` or a trained classifier).
    :param group: the column whose groups (wells) find their own G1 peak.
    :param split_log2: interphase cells this far above the G1 peak, in log2
        units, are S/G2 (``ops_profile_g1_sg2_split_log2``; 0.30 is about
        1.23 times G1 DNA, the dip of the non-targeting histogram on Funk
        plate A).
    :param mode_cells: the cells the G1 peak is found on; by default the
        non-targeting interphase cells.
    :returns: ``phase`` (``'G1'``, ``'SG2'`` or ``'M'``) and
        ``dna_log2_rel`` (log2 DNA minus the group's G1 peak), on the index
        of ``cells``.

    The G1 peak is the mode of the smoothed histogram of log2 DNA content
    (:func:`g1_mode`), found per well on the non-targeting interphase cells,
    so a knockout that piles cells up in S/G2 does not move it.
    """
    control = pd.Series(control, index=cells.index).fillna(False).astype(bool)
    flags = cells[mitotic].astype(bool).to_numpy()
    if mode_cells is None:
        mode_cells = control & ~flags
    mode_cells = pd.Series(mode_cells, index=cells.index).fillna(False
                                                                 ).astype(bool)
    log_dna = np.log2(np.clip(pd.to_numeric(cells[dna], errors="coerce")
                              .to_numpy(float), 1, None))
    relative = np.full(len(cells), np.nan)
    for _key, rows in cells.groupby(group, sort=False).indices.items():
        anchor = rows[mode_cells.to_numpy()[rows]]
        if len(anchor) == 0:
            continue
        relative[rows] = log_dna[rows] - g1_mode(log_dna[anchor])
    phase = np.where(flags, "M", np.where(relative < float(split_log2),
                                          "G1", "SG2"))
    return pd.DataFrame({"phase": phase,
                         "dna_log2_rel": relative.astype(np.float32)},
                        index=cells.index)


def phase_profiles(cells: pd.DataFrame, features: Sequence[str], *,
                   control: pd.Series, phase: str = "phase",
                   group: str = "well", guide: str = "guide",
                   gene: str = "gene",
                   phases: Sequence[str] = CELL_CYCLE_PHASES,
                   drop_genes: Sequence[str] = ("nontargeting_drop",)
                   ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Guide and gene profiles resolved by cell-cycle phase.

    :param cells: one row per cell with ``phase``, ``group``, ``guide``,
        ``gene`` and the ``features`` (TVN components in the published
        analysis).
    :param features: the profile columns.
    :param control: True for a non-targeting cell.
    :param phase: the phase column (:func:`cell_cycle_phases`).
    :param group: each group (well) is centred on its own controls.
    :param guide: the guide column.
    :param gene: the gene column.
    :param phases: the phases profiled, in column order.
    :param drop_genes: gene names left out of both tables after the
        centring (the guides :func:`nt_row_names` could not group).
    :returns: ``(guides, genes)``. The guide table has ``guide, gene`` and
        per phase ``<phase>_n_cells`` and ``<phase>_<feature>``; a guide
        with no cell in a phase has NaN there. The gene table has ``gene``
        and the ``<phase>_<feature>`` columns: the median of its guides.

    Within each well and phase, every cell is first centred on the median of
    the well's non-targeting cells of the same phase. A profile then shows
    what the knockout changes within a phase, not that it moves cells
    between phases (the phase fractions say that). The concatenated profile
    ``[G1 | S/G2 | M]`` keeps the three apart. A gene's cells therefore count
    in the phase they are in.
    """
    control = pd.Series(control, index=cells.index).fillna(False
                                                           ).astype(bool).to_numpy()
    values = cells[list(features)].to_numpy()
    centred = values.copy()
    stage = cells[phase].astype(str).to_numpy()
    wells = cells[group].to_numpy()
    for well in pd.unique(wells):
        for name in phases:
            rows = (wells == well) & (stage == name)
            reference = rows & control
            if reference.any():
                centred[rows] -= np.median(values[reference], axis=0)
    parts = []
    for name in phases:
        rows = stage == name
        columns = [f"{name}_{c}" for c in features]
        frame = pd.DataFrame(centred[rows], columns=columns)
        frame["guide"] = cells[guide].to_numpy()[rows]
        frame["gene"] = cells[gene].to_numpy()[rows]
        grouped = frame.groupby(["guide", "gene"], sort=True)
        table = grouped[columns].median()
        table.insert(0, f"{name}_n_cells", grouped.size())
        parts.append(table)
    guides = pd.concat(parts, axis=1).reset_index()
    guides = guides[~guides["gene"].isin(list(drop_genes))].reset_index(drop=True)
    columns = [f"{name}_{c}" for name in phases for c in features]
    genes = guides.groupby("gene", sort=True)[columns].median().reset_index()
    return guides, genes


def phase_columns(table: pd.DataFrame, profile: str) -> List[str]:
    """The profile columns ``ops_profile_cell_cycle`` keeps.

    :param table: a :func:`phase_profiles` table.
    :param profile: ``'concat'`` for every phase, or one phase name.
    :returns: the ``<phase>_<feature>`` columns of the chosen phases.
    :raises ValueError: for an unknown profile.
    """
    profile = str(profile).strip()
    if profile not in CELL_CYCLE_PROFILES:
        raise ValueError(f"the cell-cycle profile must be one of "
                         f"{list(CELL_CYCLE_PROFILES)}; got {profile!r}")
    chosen = CELL_CYCLE_PHASES if profile == "concat" else (profile,)
    return [c for c in table.columns
            if any(str(c).startswith(f"{p}_") for p in chosen)
            and not str(c).endswith("_n_cells")]


def field_folds(wells: Sequence, sites: Sequence, folds: int = 5) -> np.ndarray:
    """The cross-fitting fold of every field, fixed by its name.

    :param wells: the well of every cell.
    :param sites: the field (site) of every cell.
    :param folds: the number of folds.
    :returns: the fold of every cell: the first eight hex digits of the md5
        of ``"<well>|<site>"`` modulo ``folds``, so a field is in the same
        fold for every gene and every run.
    """
    import hashlib

    return np.array([int(hashlib.md5(f"{w}|{s}".encode()).hexdigest()[:8], 16)
                     % int(folds) for w, s in zip(wells, sites)])


def storey_penetrance(u: np.ndarray, lam: float = 0.5) -> float:
    """The share of a gene's cells that carry its phenotype.

    :param u: each gene cell's percentile among held-out control cells
        (uniform when the gene has no effect).
    :param lam: the percentile below which only non-responders are assumed
        to fall (``ops_penetrance_lambda``).
    :returns: ``1 - F(lam) / lam``, Storey's estimator (Storey 2002) of the
        non-null share: non-responding cells look like controls, responding
        cells sit above the controls' median.
    """
    return 1.0 - np.mean(np.asarray(u) <= lam) / lam


def _field_bootstrap(u: np.ndarray, fields: np.ndarray, lam: float,
                     reps: int, seed: int) -> Tuple[float, float]:
    """A 95 % interval of the penetrance from resampling whole fields.

    :param u: the cells' control percentiles.
    :param fields: each cell's field.
    :param lam: the Storey lambda.
    :param reps: bootstrap draws.
    :param seed: the bootstrap seed, the same for every gene.
    :returns: the 2.5th and 97.5th percentiles.
    """
    codes, inverse = np.unique(fields, return_inverse=True)
    below = np.bincount(inverse, weights=(u <= lam).astype(float),
                        minlength=len(codes))
    counts = np.bincount(inverse, minlength=len(codes)).astype(float)
    rng = np.random.default_rng(int(seed))
    draws = []
    for _ in range(int(reps)):
        w = np.bincount(rng.integers(0, len(codes), len(codes)),
                        minlength=len(codes))
        draws.append(1.0 - (w @ below) / max(w @ counts, 1) / lam)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def _mixture_fit(z: np.ndarray, iters: int = 200
                 ) -> Tuple[float, float, float, float, np.ndarray]:
    """``(1 - p) N(0, 1) + p N(mu1, s1^2)`` by EM, the control part fixed.

    :param z: the cells' control z scores.
    :param iters: the most EM rounds.
    :returns: ``(log likelihood, p, mu1, s1, posterior)``, the posterior
        being each cell's probability of being a responder.
    """
    from scipy import stats

    high = z > np.quantile(z, 0.7)
    p = 0.3
    mu1 = z[high].mean() if high.any() else 1.0
    s1 = max(z[high].std() if high.sum() > 1 else 1.0, 0.3)
    for _ in range(int(iters)):
        a = (1 - p) * stats.norm.pdf(z, 0, 1)
        b = p * stats.norm.pdf(z, mu1, s1)
        r = b / np.clip(a + b, 1e-300, None)
        p_new = np.clip(r.mean(), 1e-4, 1 - 1e-4)
        mu1 = (r * z).sum() / max(r.sum(), 1e-9)
        s1 = max(np.sqrt((r * (z - mu1) ** 2).sum() / max(r.sum(), 1e-9)), 0.2)
        if abs(p_new - p) < 1e-6:
            p = p_new
            break
        p = p_new
    density = (1 - p) * stats.norm.pdf(z, 0, 1) + p * stats.norm.pdf(z, mu1, s1)
    ll = np.log(np.clip(density, 1e-300, None)).sum()
    posterior = p * stats.norm.pdf(z, mu1, s1) / np.clip(density, 1e-300, None)
    return ll, p, mu1, s1, posterior


def escaper_statistics(z: np.ndarray, *, dbic: float = 10.0,
                       min_separation: float = 2.0
                       ) -> Tuple[Dict[str, Any], np.ndarray]:
    """Does a gene's response split its cells into responders and escapers?

    :param z: the gene cells' z scores against held-out control cells.
    :param dbic: the BIC margin the mixture must win by
        (``ops_escaper_dbic``).
    :param min_separation: the responder mode's least distance from the
        controls, in control standard deviations (``ops_escaper_min_sep``).
    :returns: ``(statistics, posterior)``: ``dBIC``, ``mix_p``,
        ``mix_mu1``, ``mix_s1``, ``shift_delta``, ``shift_kappa`` and
        ``escaper_raw``, and each cell's responder probability.

    Two models are compared: a unimodal shift ``N(delta, kappa^2)`` (two
    parameters) and the controls plus a responder mode, ``(1 - p) N(0, 1) +
    p N(mu1, s1^2)`` (three). A gene is an escaper candidate when the
    mixture wins by ``dbic``, ``0.1 <= p <= 0.9`` and ``mu1`` is at least
    ``min_separation``.
    """
    from scipy import stats

    n = len(z)
    mu, sd = z.mean(), z.std()
    ll_shift = stats.norm.logpdf(z, mu, sd).sum()
    ll_mix, p, mu1, s1, posterior = _mixture_fit(z)
    delta = (-2 * ll_shift + 2 * np.log(n)) - (-2 * ll_mix + 3 * np.log(n))
    call = bool(delta > dbic and 0.1 <= p <= 0.9 and mu1 >= min_separation)
    return ({"dBIC": float(delta), "mix_p": float(p), "mix_mu1": float(mu1),
             "mix_s1": float(s1), "shift_delta": float(mu),
             "shift_kappa": float(sd), "escaper_raw": call}, posterior)


def ashman_d(mu1: Any, s1: Any) -> Any:
    """Ashman's D between the control mode N(0, 1) and N(mu1, s1^2).

    :param mu1: the responder mode's mean.
    :param s1: its standard deviation.
    :returns: ``sqrt(2) |mu1| / sqrt(1 + s1^2)`` (Ashman et al. 1994); above
        2 the two modes are clearly separated.
    """
    return np.sqrt(2) * np.abs(mu1) / np.sqrt(1 + np.asarray(s1) ** 2)


def _name_seed(name: str) -> int:
    """A seed fixed by a gene's name.

    :param name: the gene name.
    :returns: the first eight hex digits of its md5 as an integer.
    """
    import hashlib

    return int(hashlib.md5(str(name).encode()).hexdigest()[:8], 16)


class _Penetrance:
    """The cross-fitted penetrance test of one screen's cells."""

    def __init__(self, x: np.ndarray, guide_of: np.ndarray, fold: np.ndarray,
                 field: np.ndarray, *, folds: int, lam: float, reps: int,
                 simulations: int, seed: int, dbic: float,
                 min_separation: float):
        """Hold the cells and the options.

        :param x: one row per cell, the profile columns.
        :param guide_of: each cell's guide.
        :param fold: each cell's cross-fitting fold.
        :param field: each cell's field.
        :param folds: the number of folds.
        :param lam: the Storey lambda.
        :param reps: field-bootstrap draws.
        :param simulations: unimodal simulations an escaper call must beat.
        :param seed: the screen seed.
        :param dbic: the escaper BIC margin.
        :param min_separation: the escaper mode separation.
        """
        self.x, self.guide_of, self.fold, self.field = x, guide_of, fold, field
        self.folds, self.lam, self.reps = int(folds), float(lam), int(reps)
        self.simulations, self.seed = int(simulations), int(seed)
        self.dbic, self.min_separation = float(dbic), float(min_separation)

    def crossfit(self, gene_rows: np.ndarray, reference: np.ndarray
                 ) -> Tuple[np.ndarray, np.ndarray]:
        """Each gene cell scored by a classifier that never saw its field.

        :param gene_rows: the gene's cells.
        :param reference: the control cells it is told apart from.
        :returns: ``(u, z)``: each gene cell's percentile among, and z score
            against, the held-out control cells of its fold.
        """
        from .sklearn_compat import logistic_regression

        xg, xn = self.x[gene_rows], self.x[reference]
        fg, fn = self.fold[gene_rows], self.fold[reference]
        u = np.full(len(gene_rows), np.nan)
        z = np.full(len(gene_rows), np.nan)
        for k in range(self.folds):
            train_g, train_n = fg != k, fn != k
            if (fg == k).sum() == 0 or train_g.sum() < 10:
                continue
            model = logistic_regression(C=0.1, class_weight="balanced",
                                        max_iter=300)
            model.fit(np.vstack([xg[train_g], xn[train_n]]),
                      np.r_[np.ones(train_g.sum()), np.zeros(train_n.sum())])
            held = np.sort(model.decision_function(xn[fn == k]))
            scores = model.decision_function(xg[fg == k])
            u[fg == k] = np.searchsorted(held, scores, side="right") / len(held)
            z[fg == k] = (scores - held.mean()) / held.std()
        return u, z

    def analyse(self, name: str, gene_rows: np.ndarray, reference: np.ndarray,
                kind: str) -> Tuple[Dict[str, Any], pd.DataFrame,
                                    Dict[str, np.ndarray]]:
        """The penetrance, escaper and guide statistics of one gene.

        :param name: the gene.
        :param gene_rows: its cells.
        :param reference: the control cells.
        :param kind: the row's kind, such as ``'active gene'``.
        :returns: ``(row, guides, cells)``: the gene row, its guide rows and
            the per-cell ``rows``, ``u``, ``z`` and ``p_responder``.
        """
        from scipy import stats

        u, z = self.crossfit(gene_rows, reference)
        ok = np.isfinite(u)
        gene_rows, u, z = gene_rows[ok], u[ok], z[ok]
        low, high = _field_bootstrap(u, self.field[gene_rows], self.lam,
                                     self.reps, self.seed + 1)
        own = self.guide_of[gene_rows]
        row: Dict[str, Any] = {
            "gene": name, "kind": kind, "cells": int(len(gene_rows)),
            "guides": int(len(set(own))),
            "penetrance": storey_penetrance(u, self.lam), "pen_lo": low,
            "pen_hi": high, "penetrance_l25": storey_penetrance(u, 0.25),
            "frac_above_nt95": float(np.mean(u > 0.95)),
            "median_z": float(np.median(z))}
        escaper, posterior = escaper_statistics(
            z, dbic=self.dbic, min_separation=self.min_separation)
        row.update(escaper)
        rng = np.random.default_rng(_name_seed(name))
        false_calls = np.nan
        if escaper["escaper_raw"]:
            false_calls = 0
            for _ in range(self.simulations):
                simulated, _p = escaper_statistics(
                    rng.normal(escaper["shift_delta"], escaper["shift_kappa"],
                               len(z)), dbic=self.dbic,
                    min_separation=self.min_separation)
                false_calls += simulated["escaper_raw"]
        row["sim_false_calls"] = false_calls
        row["escaper"] = bool(escaper["escaper_raw"] and false_calls == 0)
        threshold = escaper["mix_mu1"] / 2
        guide_rows = []
        for g in sorted(set(own)):
            k = own == g
            guide_rows.append({
                "gene": name, "guide": g, "cells": int(k.sum()),
                "pen_guide": storey_penetrance(u[k], self.lam)
                if k.sum() >= 10 else np.nan,
                "resp_frac": float(np.mean(z[k] > threshold)),
                "n_resp": int((z[k] > threshold).sum())})
        guides = pd.DataFrame(guide_rows)
        het = np.nan
        if len(guides) >= 2 and guides["n_resp"].sum() > 0:
            table = np.c_[guides["n_resp"], guides["cells"] - guides["n_resp"]]
            table = table[table.sum(1) > 0]
            if (table.sum(0) > 0).all() and len(table) >= 2:
                het = stats.chi2_contingency(table)[1]
        row["guide_het_p"] = float(het) if het == het else np.nan
        row["guide_resp_span"] = (float(guides["resp_frac"].max()
                                        - guides["resp_frac"].min())
                                  if len(guides) else np.nan)
        row["guide_driven"] = (bool(row["guide_het_p"] < 1e-3
                                    and row["guide_resp_span"] > 0.4)
                               if row["guide_het_p"] == row["guide_het_p"]
                               else False)
        return row, guides, {"rows": gene_rows, "u": u, "z": z,
                             "p_responder": posterior}


def penetrance_tests(cells: pd.DataFrame, features: Sequence[str],
                     genes: Sequence[str], *, control: pd.Series,
                     guide: str = "sgRNA", gene: str = "gene",
                     well: str = "well", site: str = "site",
                     folds: int = 5, control_pool: int = 20000,
                     lam: float = 0.5, reps: int = 500,
                     simulations: int = 20, min_cells: int = 50,
                     shuffled: int = 100, dbic: float = 10.0,
                     min_separation: float = 2.0, seed: int = 20261107
                     ) -> Dict[str, pd.DataFrame]:
    """Per-gene penetrance and escapers, with their controls.

    :param cells: one row per cell with ``guide``, ``gene``, ``well``,
        ``site`` and the ``features`` (TVN components).
    :param features: the profile columns.
    :param genes: the genes to test, in order (the active genes).
    :param control: True for a non-targeting cell.
    :param guide: the guide column.
    :param gene: the gene column.
    :param well: the well column.
    :param site: the field column.
    :param folds: cross-fitting folds (``ops_penetrance_folds``).
    :param control_pool: control cells drawn once, in proportion to each
        well, as every gene's reference (``ops_penetrance_nt_pool``).
    :param lam: the Storey lambda (``ops_penetrance_lambda``).
    :param reps: field-bootstrap draws for the interval.
    :param simulations: unimodal simulations an escaper call must beat.
    :param min_cells: genes with fewer cells are not tested.
    :param shuffled: genes rerun with shuffled labels, the second control.
    :param dbic: the escaper BIC margin (``ops_escaper_dbic``).
    :param min_separation: the escaper mode separation
        (``ops_escaper_min_sep``).
    :param seed: the seed of the control pool, the bootstrap and the
        shuffled-gene draw.
    :returns: ``genes``, ``controls``, ``guides`` and ``cells`` tables with
        the columns of the published analysis.

    EVERY CELL IS SCORED BY A MODEL THAT NEVER SAW ITS FIELD. Fields go to
    folds by name (:func:`field_folds`). For each fold an L2 logistic
    regression (balanced classes) is trained on the gene's and the
    controls' cells of the other folds, and the held-out gene cells are
    placed on the held-out control cells: ``u`` is their control
    percentile, uniform without an effect, and ``z`` their control z score.
    The penetrance is Storey's estimator on ``u`` (:func:`storey_penetrance`)
    with a 95 % interval from resampling whole fields; escapers are tested
    on ``z`` (:func:`escaper_statistics`), and a call stands only if none
    of ``simulations`` unimodal simulations of the fitted shift makes it.
    Guides are compared by the share of their cells above half the
    responder mode (chi-square). CONTROLS: the non-targeting pseudo-genes
    (:func:`nt_row_names`) scored against the pool without their own
    cells, which should show no penetrance; and ``shuffled`` genes whose
    gene and control labels are permuted, whose penetrance should fall to
    the real cells' share times the gene's penetrance.
    """
    x = cells[list(features)].to_numpy(np.float32)
    names = cells[gene].astype(str).to_numpy()
    guide_of = cells[guide].astype(str).to_numpy()
    wells = cells[well].to_numpy()
    fold = field_folds(wells, cells[site].to_numpy(), folds)
    field = (cells[well].astype(str) + "|" + cells[site].astype(str)).to_numpy()
    control = pd.Series(control, index=cells.index).fillna(False
                                                           ).astype(bool).to_numpy()
    pseudo = nt_row_names(guide_of, np.where(control, "nontargeting", "x"),
                          rows="pseudo")
    pseudo = np.where(control, pseudo, "")
    pseudo = np.where(pseudo == "nontargeting_drop", "", pseudo)
    rng = np.random.default_rng(int(seed))
    nt_rows = np.flatnonzero(control)
    pool = np.sort(np.concatenate([
        rng.choice(nt_rows[wells[nt_rows] == w],
                   min(int(round(control_pool * (wells[nt_rows] == w).mean())),
                       int((wells[nt_rows] == w).sum())),
                   replace=False) for w in sorted(pd.unique(wells))]))
    test = _Penetrance(x, guide_of, fold, field, folds=folds, lam=lam,
                       reps=reps, simulations=simulations, seed=seed, dbic=dbic,
                       min_separation=min_separation)
    by_gene = pd.Series(np.arange(len(names))).groupby(names).indices
    rows, guide_tables, cell_tables = [], [], []
    for name in genes:
        if name not in by_gene or len(by_gene[name]) < int(min_cells):
            continue
        row, guides, per_cell = test.analyse(name, by_gene[name], pool,
                                             "active gene")
        rows.append(row)
        guide_tables.append(guides)
        picked = per_cell["rows"]
        cell_tables.append(pd.DataFrame({
            "gene": name, "well": wells[picked],
            "site": cells[site].to_numpy()[picked],
            "guide": guide_of[picked], "u": per_cell["u"].astype(np.float32),
            "z": per_cell["z"].astype(np.float32),
            "p_responder": per_cell["p_responder"].astype(np.float32)},
            index=cells.index[picked]))
    controls = []
    for name in sorted(set(pseudo) - {""}):
        row, guides, _cells = test.analyse(
            name, np.flatnonzero(pseudo == name), pool[pseudo[pool] != name],
            "control: NT pseudo-gene")
        controls.append(row)
        guide_tables.append(guides)
    candidates = [g for g in genes if g in by_gene]
    chosen = list(np.random.default_rng(int(seed) + 2).choice(
        candidates, min(int(shuffled), len(list(genes))), replace=False)) \
        if int(shuffled) > 0 and candidates else []
    for name in chosen:
        members = by_gene[name]
        everyone = np.r_[members, pool]
        labels = np.r_[np.ones(len(members), bool), np.zeros(len(pool), bool)]
        labels = labels[np.random.default_rng(_name_seed(name)).permutation(
            len(labels))]
        row, _g, _c = test.analyse(f"{name}__shuffled", everyone[labels],
                                   everyone[~labels], "control: shuffled labels")
        row["real_gene_share"] = float(np.r_[np.ones(len(members), bool),
                                             np.zeros(len(pool), bool)][labels].mean())
        controls.append(row)
    return {"genes": pd.DataFrame(rows), "controls": pd.DataFrame(controls),
            "guides": (pd.concat(guide_tables, ignore_index=True)
                       if guide_tables else pd.DataFrame()),
            "cells": (pd.concat(cell_tables) if cell_tables else pd.DataFrame())}


#: The nulls :func:`phase_tests` can calibrate on (``ops_phase_null``).
PHASE_NULLS: Tuple[str, ...] = ("targeting", "nt")


def _phase_guide_medians(x: np.ndarray, guides: np.ndarray, wells: np.ndarray,
                         stages: np.ndarray, control: np.ndarray,
                         mask: np.ndarray, by_phase: bool,
                         columns: Sequence[str]) -> pd.DataFrame:
    """Guide medians of the masked cells, centred on the controls.

    :param x: the cells' profile columns.
    :param guides: each cell's guide.
    :param wells: each cell's well.
    :param stages: each cell's phase.
    :param control: True for a control cell.
    :param mask: the cells used.
    :param by_phase: centre within well and phase (else within well).
    :param columns: the profile column names.
    :returns: one row per guide: ``n`` and the medians.
    """
    y = x[mask].copy()
    w_, p_, c_ = wells[mask], stages[mask], control[mask]
    for w in sorted(pd.unique(wells)):
        if by_phase:
            for p in CELL_CYCLE_PHASES:
                k = (w_ == w) & (p_ == p)
                if k.any():
                    y[k] -= np.median(y[k & c_], axis=0)
        else:
            k = w_ == w
            y[k] -= np.median(y[k & c_], axis=0)
    frame = pd.DataFrame(y, columns=list(columns))
    frame["guide"] = guides[mask]
    grouped = frame.groupby("guide", sort=True)
    medians = grouped[list(columns)].median()
    medians.insert(0, "n", grouped.size())
    return medians


def _noise_fit(medians: np.ndarray, n: np.ndarray
               ) -> Tuple[np.ndarray, np.ndarray]:
    """``m_jd^2 = a_d + b_d / n_j`` fitted over control guides.

    :param medians: control guide medians.
    :param n: their cell counts.
    :returns: ``(a, b)``, floored at 1e-8.
    """
    design = np.c_[np.ones(len(n)), 1.0 / n]
    coef, *_ = np.linalg.lstsq(design, medians ** 2, rcond=None)
    return np.clip(coef[0], 1e-8, None), np.clip(coef[1], 1e-8, None)


def _omnibus(medians: np.ndarray, n: np.ndarray, a: np.ndarray,
             b: np.ndarray) -> Tuple[float, np.ndarray]:
    """``T = sum_d M_d^2 / V_d`` of one gene's guides.

    :param medians: the gene's guide medians.
    :param n: their cell counts.
    :param a: the between-guide variance per dimension.
    :param b: the cell sampling term per dimension.
    :returns: ``(T, mean)``.
    """
    k = len(n)
    mean = medians.mean(0)
    variance = (a[None, :] + b[None, :] / n[:, None]).sum(0) / k ** 2
    return float((mean ** 2 / variance).sum()), mean


def _random_targeting_set(rng: np.random.Generator,
                          groups: Sequence[Sequence[int]]) -> np.ndarray:
    """Four guides, one from each of four random targeting genes.

    :param rng: the stream.
    :param groups: the guide rows of every targeting gene.
    :returns: four guide rows.
    """
    return np.array([members[rng.integers(len(members))]
                     for members in (groups[k] for k in rng.choice(
                         len(groups), 4, replace=False))])


def _phase_profile_tests(name: str, medians: pd.DataFrame,
                         other: Optional[pd.DataFrame],
                         context: Mapping[str, Any]) -> pd.DataFrame:
    """The omnibus tests of one profile of :func:`phase_tests`.

    :param name: the profile.
    :param medians: its guide medians.
    :param other: for an interaction, the guide medians of the gene's other
        cells; else None.
    :param context: ``columns``, ``gene_of``, ``fit`` (the control guides
        the noise is fitted on), ``controls``, ``null``, ``null_sets``,
        ``fresh_sets`` and ``seed``.
    :returns: one row per gene (and fresh random set).
    """
    from scipy import stats

    columns, gene_of = context["columns"], context["gene_of"]
    medians = medians[medians.n >= 3]
    if other is not None:
        common = medians.index.intersection(other.index[other.n >= 3])
        values = (medians.loc[common, columns].to_numpy()
                  - other.loc[common, columns].to_numpy())
        n = 1.0 / (1.0 / medians.loc[common, "n"].to_numpy()
                   + 1.0 / other.loc[common, "n"].to_numpy())
        index = common
    else:
        values = medians[columns].to_numpy()
        n = medians.n.to_numpy().astype(float)
        index = medians.index
    owner = gene_of.reindex(index).to_numpy()
    fit = np.isin(index, context["fit"])
    a, b = _noise_fit(values[fit], n[fit])
    rng = np.random.default_rng(context["seed"])
    fresh: List[np.ndarray] = []
    if context["null"] == "nt":
        sets = [rng.choice(np.flatnonzero(fit), 4, replace=False)
                for _ in range(context["null_sets"])]
    else:
        targeting = ~np.isin(index, context["controls"])
        groups = pd.Series(np.flatnonzero(targeting)).groupby(
            owner[targeting]).apply(list).tolist()
        sets = [_random_targeting_set(rng, groups)
                for _ in range(context["null_sets"])]
        fresh = [_random_targeting_set(rng, groups)
                 for _ in range(context["fresh_sets"])]
    scores = np.array([_omnibus(values[s], n[s], a, b)[0] for s in sets])
    m, v = scores.mean(), scores.var()
    scale, df = v / (2 * m), 2 * m * m / v
    rows = []
    for gene_name, members in pd.Series(np.arange(len(index))).groupby(
            owner).indices.items():
        if gene_name == "nontargeting_drop" or len(members) < 2:
            continue
        t, mean = _omnibus(values[members], n[members], a, b)
        rows.append({"gene": gene_name, "profile": name,
                     "guides": len(members), "cells": float(n[members].sum()),
                     "T": t, "p": float(stats.chi2.sf(t / scale, df)),
                     "norm": float(np.linalg.norm(mean))})
    for k, s in enumerate(fresh):
        t, _mean = _omnibus(values[s], n[s], a, b)
        rows.append({"gene": f"RANDSET_{k:04d}", "profile": name, "guides": 4,
                     "cells": float(n[s].sum()), "T": t,
                     "p": float(stats.chi2.sf(t / scale, df)), "norm": np.nan})
    frame = pd.DataFrame(rows)
    tested = ~frame.gene.str.startswith(("NTpseudo", "RANDSET"))
    frame["q"] = np.nan
    frame.loc[tested, "q"] = adjust_p_values(
        frame.p[tested].to_numpy(), "fdr_bh")[0]
    frame["null_scale_c"], frame["null_df_nu"] = scale, df
    return frame


def phase_tests(cells: pd.DataFrame, features: Sequence[str], *,
                control: pd.Series, guide: str = "sgRNA",
                gene: str = "gene", well: str = "well",
                phase: str = "phase", null: str = "targeting",
                null_sets: int = 4000, fresh_sets: int = 2000,
                seed: int = 20261107) -> Dict[str, Any]:
    """Which genes change cells in one cell-cycle phase only?

    :param cells: one row per cell with ``guide``, ``gene`` (non-targeting
        cells under pseudo-gene names, :func:`nt_row_names`), ``well``,
        ``phase`` and the ``features``.
    :param features: the profile columns.
    :param control: True for a non-targeting cell.
    :param guide: the guide column.
    :param gene: the gene column.
    :param well: the well column.
    :param phase: the phase column (:func:`cell_cycle_phases`).
    :param null: ``'targeting'`` calibrates on random sets of four
        targeting guides of four genes, ``'nt'`` on random sets of four
        control guides (``ops_phase_null``).
    :param null_sets: random sets the null is fitted on.
    :param fresh_sets: with the targeting null, fresh random sets scored as
        genes, the held-out check.
    :param seed: the seed of every profile's null.
    :returns: ``tests`` (one row per gene and profile), ``calls`` (one row
        per gene, with ``specific_<phase>``, ``specific_<phase>_interaction``
        and ``composition_only``) and ``summary``.

    Profiles are ``pooled`` (every cell, centred on its well's controls) and
    each phase (that phase's cells, centred on the well's controls of the
    same phase); a guide is the median of its cells, with at least three.
    A gene's statistic is ``T = sum_d M_d^2 / V_d`` over the dimensions,
    ``M`` the mean of its guides and ``V_d = (1/K^2) sum_j (a_d + b_d /
    n_j)``, the noise fitted on the control guides of the first half of the
    pseudo-genes; the second half is held out. ``T`` is referred to a scaled
    chi-square matched to the null sets' mean and variance. The targeting
    null is the main one: every targeting guide cuts DNA, control guides do
    not, so against controls almost every gene differs pooled. The
    interaction profiles test a phase against the gene's other cells.
    A gene is phase-specific when its phase ``q < 0.1`` (Benjamini-Hochberg)
    and its pooled ``q >= 0.1``.
    """
    from scipy import stats

    null = str(null or "targeting").strip().lower()
    if null not in PHASE_NULLS:
        raise ValueError(f"null must be one of {list(PHASE_NULLS)}; got {null!r}")
    columns = list(features)
    x = cells[columns].to_numpy(np.float32)
    guides = cells[guide].astype(str).to_numpy()
    wells = cells[well].to_numpy()
    stages = cells[phase].astype(str).to_numpy()
    control = pd.Series(control, index=cells.index).fillna(False
                                                           ).astype(bool).to_numpy()
    profiles = {"pooled": _phase_guide_medians(
        x, guides, wells, stages, control, np.ones(len(x), bool), False, columns)}
    for p in CELL_CYCLE_PHASES:
        profiles[p] = _phase_guide_medians(x, guides, wells, stages, control,
                                           stages == p, True, columns)
        profiles[f"not_{p}"] = _phase_guide_medians(
            x, guides, wells, stages, control, stages != p, True, columns)
    gene_of = pd.Series(cells[gene].astype(str).to_numpy(), index=guides
                        ).groupby(level=0).first()
    control_guides = [g for g in gene_of.index
                      if gene_of[g].startswith(("NTpseudo", "nontargeting"))]
    numbers = sorted({int(gene_of[g][-2:]) for g in control_guides
                      if gene_of[g].startswith("NTpseudo")})
    half = (max(numbers) + 1) // 2 if numbers else 0
    fit_guides = [g for g in control_guides
                  if not (gene_of[g].startswith("NTpseudo")
                          and int(gene_of[g][-2:]) >= half)]
    held_out = {f"NTpseudo_{k:02d}" for k in numbers if k >= half}

    context = {"columns": columns, "gene_of": gene_of, "fit": fit_guides,
               "controls": control_guides, "null": null,
               "null_sets": int(null_sets), "fresh_sets": int(fresh_sets),
               "seed": int(seed)}
    parts = [_phase_profile_tests(name, profiles[name], None, context)
             for name in ("pooled", *CELL_CYCLE_PHASES)]
    parts += [_phase_profile_tests(f"interaction_{p}", profiles[p],
                                   profiles[f"not_{p}"], context)
              for p in CELL_CYCLE_PHASES]
    tests = pd.concat(parts, ignore_index=True)
    calls = tests.pivot_table(index="gene", columns="profile",
                              values=["p", "q", "norm", "cells", "guides"])
    calls.columns = [f"{a}_{b}" for a, b in calls.columns]
    calls = calls.reset_index()
    for p in CELL_CYCLE_PHASES:
        calls[f"specific_{p}"] = (calls[f"q_{p}"] < 0.1) & (calls["q_pooled"] >= 0.1)
        calls[f"specific_{p}_interaction"] = (calls[f"specific_{p}"]
                                              & (calls[f"q_interaction_{p}"] < 0.1))
    calls["composition_only"] = (calls.q_pooled < 0.1) & ~(
        (calls.q_G1 < 0.1) | (calls.q_SG2 < 0.1) | (calls.q_M < 0.1))
    held = tests[tests.gene.isin(held_out)]
    summary: Dict[str, Any] = {}
    if null != "nt":
        fresh_rows = tests[tests.gene.str.startswith("RANDSET")]
        summary["control_fresh_random_gene_sets_p_lt_0.05_by_profile"] = {
            k: float((v < 0.05).mean()) for k, v in fresh_rows.groupby("profile").p}
        calls = calls[~calls.gene.str.startswith("RANDSET")].reset_index(drop=True)
    for p in CELL_CYCLE_PHASES:
        summary[p] = {"specific": int(calls[f"specific_{p}"].sum()),
                      "specific_with_interaction": int(
                          calls[f"specific_{p}_interaction"].sum()),
                      "phase_sig": int((calls[f"q_{p}"] < 0.1).sum())}
    summary["pooled_sig"] = int((calls.q_pooled < 0.1).sum())
    summary["composition_only"] = int(calls.composition_only.sum())
    summary["control_NT_pseudo_p_lt_0.05_by_profile"] = {
        k: float((v < 0.05).mean()) for k, v in held.groupby("profile").p}
    summary["control_NT_pseudo_min_p_by_profile"] = {
        k: float(v.min()) for k, v in held.groupby("profile").p}
    return {"tests": tests, "calls": calls, "summary": summary}


def disk_offsets(radius: int = 50, grid: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """The pixel offsets of a disk sampled on a grid.

    :param radius: the disk radius in pixels (``ops_neighbour_radius_px``).
    :param grid: the sampling step in pixels (``ops_neighbour_grid_px``).
    :returns: ``(dy, dx)``; radius 50 on a 2-pixel grid gives 1,961 offsets.
    """
    oy, ox = np.mgrid[-radius:radius + 1:grid, -radius:radius + 1:grid]
    inside = oy ** 2 + ox ** 2 <= radius * radius
    return oy[inside].astype(np.int32), ox[inside].astype(np.int32)


def mask_neighbours(cell_mask: np.ndarray, labels: Sequence[int],
                    centroids: np.ndarray, *, radius: int = 50,
                    grid: int = 2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Every cell whose mask reaches within ``radius`` of a cell's nucleus.

    :param cell_mask: one field's cell label image (0 is background).
    :param labels: the receivers' labels in that image.
    :param centroids: their nucleus centroids, ``(row, col)`` per receiver.
    :param radius: the neighbourhood radius in pixels.
    :param grid: the disk is sampled on this grid, so a neighbour that
        touches the disk only in a sliver narrower than ``grid`` can be
        missed.
    :returns: ``(pairs, receivers)``: ``r_label, n_label, n_px`` (neighbour
        mask pixels on the sampled disk) per pair, the receiver itself left
        out; and per receiver ``label, cy, cx, edge_dist,
        disk_occupied_frac, n_nbr``. Neighbours are any segmented cell,
        genotyped or not.
    """
    oy, ox = disk_offsets(radius, grid)
    height, width = cell_mask.shape
    centroids = np.asarray(centroids, float)
    cy = np.rint(centroids[:, 0]).astype(np.int32)
    cx = np.rint(centroids[:, 1]).astype(np.int32)
    yy = cy[:, None] + oy[None]
    xx = cx[:, None] + ox[None]
    found = cell_mask[np.clip(yy, 0, height - 1), np.clip(xx, 0, width - 1)
                      ].astype(np.int64)
    inside = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
    found = np.where(inside, found, 0)
    own = np.asarray(labels).astype(np.int64)
    found = np.where(found == own[:, None], 0, found)
    occupied = (found > 0).sum(1)
    top = int(cell_mask.max()) + 1
    receiver = np.repeat(np.arange(len(own)), found.shape[1])
    key = receiver * top + found.ravel()
    key = key[found.ravel() > 0]
    unique, counts = np.unique(key, return_counts=True)
    r_index, n_label = unique // top, unique % top
    pairs = pd.DataFrame({"r_label": own[r_index].astype(np.int32),
                          "n_label": n_label.astype(np.int32),
                          "n_px": counts.astype(np.int32)})
    edge = np.minimum.reduce([centroids[:, 0], centroids[:, 1],
                              height - 1 - centroids[:, 0],
                              width - 1 - centroids[:, 1]])
    receivers = pd.DataFrame({
        "label": own.astype(np.int32), "cy": centroids[:, 0].astype(np.float32),
        "cx": centroids[:, 1].astype(np.float32),
        "edge_dist": edge.astype(np.float32),
        "disk_occupied_frac": (occupied / len(oy)).astype(np.float32),
        "n_nbr": np.bincount(r_index, minlength=len(own)).astype(np.int16)})
    return pairs, receivers


#: Which receivers :func:`neighbour_effects` uses (``ops_neighbour_receivers``).
NEIGHBOUR_RECEIVERS: Tuple[str, ...] = ("inactive", "nt")


def _within_field(values: np.ndarray, fields: np.ndarray) -> np.ndarray:
    """Each column minus its field mean (a field fixed effect).

    :param values: one row per cell.
    :param fields: each cell's field.
    :returns: the demeaned float64 matrix.
    """
    values = values.astype(np.float64, copy=True)
    return values - pd.DataFrame(values).groupby(fields).transform("mean").to_numpy()


def _residualise_receivers(receivers: pd.DataFrame, z: np.ndarray, *,
                           centre: float) -> np.ndarray:
    """Receiver features with field, density and position regressed out.

    :param receivers: ``site, n_nbr, n_geno_nbr, disk_occupied_frac, cy,
        cx`` per receiver.
    :param z: their features, own-gene mean already removed.
    :param centre: the field centre in pixels (row and column).
    :returns: the residuals (float32): within-field OLS (Frisch-Waugh-Lovell)
        on binned neighbour count, genotyped-neighbour count, occupied disk
        fraction and 200-pixel radial position.
    """
    fields = receivers["site"].to_numpy()
    count = np.clip(receivers["n_nbr"].to_numpy(), 0, 12)
    typed = np.clip(receivers["n_geno_nbr"].to_numpy(), 0, 8)
    occupied = receivers["disk_occupied_frac"].to_numpy()
    occupied = np.digitize(occupied, np.quantile(occupied, np.linspace(0.1, 0.9, 9)))
    radial = np.clip((np.hypot(receivers["cy"].to_numpy() - centre,
                               receivers["cx"].to_numpy() - centre) // 200
                      ).astype(int), 0, 9)
    design = np.column_stack([count[:, None] == np.arange(1, 13)[None],
                              typed[:, None] == np.arange(1, 9)[None],
                              occupied[:, None] == np.arange(1, 10)[None],
                              radial[:, None] == np.arange(1, 10)[None]]
                             ).astype(np.float32)
    design, z = _within_field(design, fields), _within_field(z, fields)
    beta, *_ = np.linalg.lstsq(design, z, rcond=None)
    return (z - design @ beta).astype(np.float32)


def _exposure_statistics(prepared: Sequence[Mapping[str, Any]], labels,
                         design: str, size: int, reference: int
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exposed-receiver means against the reference, with field-clustered
    variance.

    :param prepared: per well, from :func:`neighbour_effects`.
    :param labels: per well ``(gene codes, pseudo codes, guide codes)`` the
        neighbours carry (shuffled for a null).
    :param design: ``'inactive'`` or ``'nt'`` receivers.
    :param size: the number of gene codes.
    :param reference: the code of the control reference.
    :returns: ``(n_exposed, T, d, V)``.
    """
    import scipy.sparse as sp

    dims = prepared[0]["z"].shape[1]
    n = np.zeros(size)
    total = np.zeros((size, dims))
    squares = np.zeros((size, dims))
    cross = np.zeros((size, dims))
    counts = np.zeros(size)
    for well, (codes, pseudo, guide_codes) in zip(prepared, labels):
        use = well["receivers"] if design == "inactive" else well["receivers_nt"]
        ri, ni = well["ri"], well["ni"]
        ok = use[ri] & (guide_codes[ni] != well["guide_codes"][ri])
        ri, ni = ri[ok], ni[ok]
        carried = codes[ni]
        own = well["gene_codes"][ri]
        exposed = (carried != own) | (carried == reference)
        rows = np.r_[ri[exposed], ri[pseudo[ni] >= 0]]
        cols = np.r_[carried[exposed], pseudo[ni][pseudo[ni] >= 0]]
        cells = len(well["receivers"])
        matrix = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                               shape=(cells, size))
        matrix.data[:] = 1.0
        matrix.sum_duplicates()
        matrix.data[:] = 1.0
        field_codes, field_index = np.unique(well["site"], return_inverse=True)
        coo = matrix.tocoo()
        key = coo.col.astype(np.int64) * len(field_codes) + field_index[coo.row]
        unique, inverse = np.unique(key, return_inverse=True)
        membership = sp.csr_matrix((np.ones(len(inverse), np.float32),
                                    (coo.row, inverse)), shape=(cells, len(unique)))
        sums = np.asarray(membership.T @ well["z"], dtype=np.float64)
        sizes = np.asarray(membership.sum(0)).ravel()
        gene_of_key = (unique // len(field_codes)).astype(int)
        np.add.at(n, gene_of_key, sizes)
        np.add.at(total, gene_of_key, sums)
        np.add.at(squares, gene_of_key, sums ** 2)
        np.add.at(cross, gene_of_key, sizes[:, None] * sums)
        np.add.at(counts, gene_of_key, sizes ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / n[:, None]
        variance = (squares - 2 * mean * cross + mean ** 2 * counts[:, None]) / (
            n[:, None] ** 2)
        d = mean - mean[reference][None, :]
        t = (d ** 2 / (variance + variance[reference][None, :])).sum(1)
    return n, t, d, (variance + variance[reference][None, :]).astype(np.float32)


def _shuffled_labels(prepared: Sequence[Mapping[str, Any]], kind: str,
                     rep: int, wells: Sequence[str], seed: int):
    """Neighbour labels permuted within fields for one null replicate.

    :param prepared: per well, from :func:`neighbour_effects`.
    :param kind: ``'shuffle'`` permutes genotypes among the field's cells;
        ``'clone'`` keeps same-guide neighbour clusters together and permutes
        whole clusters within the field.
    :param rep: the replicate.
    :param wells: the well order the seeds follow.
    :param seed: the base seed.
    :returns: per well ``(gene codes, pseudo codes, guide codes)``.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    out = []
    for well in prepared:
        rng = np.random.default_rng(seed + 1000 * rep + list(wells).index(
            well["well"]) + (0 if kind == "shuffle" else 500))
        site = well["site"]
        index = np.arange(len(site))
        if kind == "shuffle":
            order = index.copy()
            for _s, members in pd.Series(index).groupby(site).indices.items():
                order[members] = members[rng.permutation(len(members))]
        else:
            ri, ni = well["ri"], well["ni"]
            same = well["guide_codes"][ri] == well["guide_codes"][ni]
            graph = sp.coo_matrix((np.ones(same.sum()), (ri[same], ni[same])),
                                  shape=(len(site), len(site)))
            count, component = connected_components(graph, directed=False)
            first = pd.Series(index).groupby(component).first().to_numpy()
            component_site = site[first]
            moved = first.copy()
            for _s, members in pd.Series(np.arange(count)).groupby(
                    component_site).indices.items():
                moved[members] = first[members][rng.permutation(len(members))]
            order = moved[component]
        out.append((well["gene_codes"][order], well["pseudo_codes"][order],
                    well["guide_codes"][order]))
    return out


def neighbour_effects(wells: Mapping[str, Tuple[pd.DataFrame, pd.DataFrame,
                                                pd.DataFrame]],
                      features: Sequence[str], *, active: Sequence[str],
                      receivers: str = "inactive", null_reps: int = 5,
                      edge_px: float = 50.0, field_centre: float = 1480.0,
                      seed: int = 20261107) -> Dict[str, Any]:
    """Does a knockout change its unperturbed neighbours?

    :param wells: per well ``(cells, receivers, pairs)``: the analysed cells
        (``site, label, sgRNA, gene`` and the ``features``), the receiver
        table and the neighbour pairs of :func:`mask_neighbours` (with a
        ``site`` column).
    :param features: the profile columns.
    :param active: genes with a phenotype of their own; their cells are
        never receivers.
    :param receivers: ``'inactive'`` (own gene non-targeting or inactive)
        or ``'nt'`` (own gene non-targeting only)
        (``ops_neighbour_receivers``).
    :param null_reps: replicates of each null (``ops_neighbour_null_reps``).
    :param edge_px: receivers nearer the field edge are left out.
    :param field_centre: the field centre in pixels, for radial position.
    :param seed: the base seed of the nulls.
    :returns: ``tests`` (``gene, n_exposed, T, kind, p_clone, q_clone,
        p_shuffle, q_shuffle``), ``nulls``, ``d``, ``V`` and ``names``.

    A receiver is exposed to gene X when a genotyped neighbour carries X; a
    neighbour with the receiver's own guide never counts, so clone sisters
    are not exposures, and the reference is exposure to a control
    neighbour. Receiver features are its TVN components minus its own
    gene's mean in the well, residualised within field on local density
    and radial position (Frisch-Waugh-Lovell). The statistic is ``T =
    sum_d d^2 / (v_X + v_ref)``, ``d`` the exposed-minus-reference mean and
    ``v`` its field-clustered variance. Nulls: genotypes shuffled within
    each field, and a clone-preserving shuffle that moves whole same-guide
    clusters; the control pseudo-genes are exposures too. ``p`` is
    empirical against the pooled null genes of the same exposure-count
    quintile, ``q`` Benjamini-Hochberg across genes.
    """
    receivers = str(receivers or "inactive").strip().lower()
    if receivers not in NEIGHBOUR_RECEIVERS:
        raise ValueError(f"receivers must be one of {list(NEIGHBOUR_RECEIVERS)}; "
                         f"got {receivers!r}")
    order = list(wells)
    all_genes, control_guides = set(), set()
    for name in order:
        frame = wells[name][0]
        all_genes |= set(frame["gene"].astype(str))
        nt = frame["gene"].astype(str).str.lower().str.startswith("nontargeting")
        control_guides |= set(frame.loc[nt, "sgRNA"].astype(str))
    universe = sorted(control_guides)
    pseudo_names = nt_row_names(universe, ["nontargeting"] * len(universe),
                                rows="pseudo")
    pseudo = {g: p for g, p in zip(universe, pseudo_names)
              if p != "nontargeting_drop"}
    targeting = sorted(g for g in all_genes
                       if not g.lower().startswith("nontargeting"))
    names = targeting + sorted(set(pseudo.values())) + ["NT"]
    code = {g: i for i, g in enumerate(names)}
    reference = code["NT"]
    active = set(active)
    prepared = []
    for name in order:
        cells, table, pairs = wells[name]
        cells = cells.merge(table, on=["site", "label"], how="left")
        key = pd.Series(np.arange(len(cells)),
                        index=pd.MultiIndex.from_arrays([cells.site, cells.label]))
        ni = key.reindex(pd.MultiIndex.from_arrays([pairs.site, pairs.n_label])
                         ).fillna(-1).astype(int).to_numpy()
        ri = key.reindex(pd.MultiIndex.from_arrays([pairs.site, pairs.r_label])
                         ).to_numpy().astype(int)
        cells["n_geno_nbr"] = np.bincount(ri[ni >= 0], minlength=len(cells))
        genes_here = cells["gene"].astype(str).to_numpy()
        guides_here = cells["sgRNA"].astype(str).to_numpy()
        gene_codes = np.array([code.get(g, reference)
                               if not g.lower().startswith("nontargeting")
                               else reference for g in genes_here])
        pseudo_codes = np.array([code[pseudo[s]] if s in pseudo else -1
                                 for s in guides_here])
        own_inactive = (gene_codes == reference) | ~np.isin(genes_here, list(active))
        use = (cells["edge_dist"].to_numpy() >= edge_px) & own_inactive
        z = cells[list(features)].to_numpy(np.float32)
        z = z - pd.DataFrame(z).groupby(genes_here).transform("mean").to_numpy(np.float32)
        residual = np.zeros_like(z)
        residual[use] = _residualise_receivers(cells[use], z[use],
                                               centre=field_centre)
        keep = ni >= 0
        prepared.append({"well": name, "receivers": use,
                         "receivers_nt": use & (gene_codes == reference),
                         "z": residual, "ri": ri[keep], "ni": ni[keep],
                         "gene_codes": gene_codes, "pseudo_codes": pseudo_codes,
                         "guide_codes": pd.factorize(guides_here)[0],
                         "site": cells["site"].to_numpy()})
    observed = [(w["gene_codes"], w["pseudo_codes"], w["guide_codes"])
                for w in prepared]
    n, t, d, v = _exposure_statistics(prepared, observed, receivers,
                                      len(names), reference)
    tests = pd.DataFrame({"gene": names, "n_exposed": n, "T": t})
    nulls = []
    for kind in ("shuffle", "clone"):
        for rep in range(int(null_reps)):
            labels = _shuffled_labels(prepared, kind, rep, order, int(seed))
            nn, tt, _d, _v = _exposure_statistics(prepared, labels, receivers,
                                                  len(names), reference)
            nulls.append(pd.DataFrame({"gene": names, "n_exposed": nn, "T": tt,
                                       "null": kind, "rep": rep}))
    nulls = pd.concat(nulls, ignore_index=True)
    tests["kind"] = np.where(tests.gene.str.startswith("NTpseudo"),
                             "control: NT pseudo-gene",
                             np.where(tests.gene == "NT", "reference", "gene"))
    in_targeting = nulls.gene.isin(targeting) & (nulls.n_exposed > 0) & np.isfinite(nulls["T"])
    edges = np.quantile(nulls[(nulls.null == "clone") & in_targeting].n_exposed,
                        [0.2, 0.4, 0.6, 0.8])
    observed_bin = np.digitize(tests.n_exposed, edges)
    finite = np.isfinite(tests["T"].to_numpy()) & (tests.n_exposed.to_numpy() > 0)
    for kind in ("clone", "shuffle"):
        pooled = nulls[(nulls.null == kind) & in_targeting]
        pooled_bin = np.digitize(pooled.n_exposed, edges)
        p = np.full(len(tests), np.nan)
        for b in range(5):
            ref = np.sort(pooled["T"].to_numpy()[pooled_bin == b])
            rows = (observed_bin == b) & finite
            p[rows] = (len(ref) - np.searchsorted(ref, tests["T"].to_numpy()[rows],
                                                  side="left") + 1) / (len(ref) + 1)
        tests[f"p_{kind}"] = p
        genes_rows = (tests.kind == "gene").to_numpy() & np.isfinite(p)
        q = np.full(len(tests), np.nan)
        q[genes_rows] = adjust_p_values(p[genes_rows], "fdr_bh")[0]
        tests[f"q_{kind}"] = q
    return {"tests": tests, "nulls": nulls, "d": d, "V": v,
            "names": np.array(names)}


def _escaper_class(row: Mapping[str, Any]) -> str:
    """Why an escaper gene's cells split, from its statistics.

    :param row: one row of :func:`escaper_classes`.
    :returns: the class name.
    """
    if row["set"] != "escaper":
        return "control"
    if row["guide_driven"]:
        return "guide-driven"
    if row["phase_chi_p"] < 1e-3 and abs(row["cycling_share_diff"]) > 0.2:
        return "cell-cycle-coupled"
    if (row["Pwrong_mw_p"] < 0.01
            and row["error_explainable_share"] >= 0.5 * row["nonresp_share"]):
        return "genotype-error-like"
    if row["ashman_D"] > 2:
        return "within-guide escapers (candidate)"
    return "weakly bimodal (heavy-tailed shift)"


def escaper_classes(genes: pd.DataFrame, cells: pd.DataFrame, *,
                    controls: int = 300, seed: int = 20261107
                    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Are escaper genes guide-driven, cell-cycle-coupled or genotype errors?

    :param genes: the ``genes`` table of :func:`penetrance_tests`.
    :param cells: its ``cells`` table with ``phase`` and, per cell, the
        genotype-error probability ``e``, ``n_exact``, ``runner_margin``,
        ``source`` and ``n_reads`` of the genotype confidence model.
    :param controls: non-escaper genes analysed the same way, the control.
    :param seed: the seed of the control draw.
    :returns: ``(table, summary)``: one row per escaper and control gene
        with the responder and non-responder genotype-error rates (and a
        one-sided Mann-Whitney P), phase composition (chi-square P),
        responder shares in well-supported and single-read cells, Ashman's
        D (:func:`ashman_d`) and ``escaper_class``.
    """
    from scipy import stats

    genes = genes.copy()
    cells = cells.copy()
    cells["well_supported"] = ((cells.n_exact >= 3) & (cells.runner_margin >= 0.999)
                               & (cells.source == "primary"))
    cells["single_read"] = cells.n_reads <= 1
    genes["ashman_D"] = ashman_d(genes.mix_mu1, genes.mix_s1)
    rng = np.random.default_rng(int(seed))
    escapers = set(genes.gene[genes.escaper])
    chosen = set(rng.choice(genes.gene[~genes.escaper].to_numpy(),
                            min(int(controls), int((~genes.escaper).sum())),
                            replace=False))
    rows = []
    for name, d in cells[cells.gene.isin(escapers | chosen)].groupby("gene"):
        r = d.p_responder > 0.5
        nr = ~r
        row = {"gene": name, "set": "escaper" if name in escapers
               else "control: non-escaper active gene",
               "cells": len(d), "responders": int(r.sum()),
               "Pwrong_resp": float(d.e[r].mean()),
               "Pwrong_nonresp": float(d.e[nr].mean()),
               "Pwrong_mw_p": float(stats.mannwhitneyu(
                   d.e[nr].dropna(), d.e[r].dropna(), alternative="greater").pvalue)
               if r.sum() > 5 and nr.sum() > 5 else np.nan,
               "nonresp_share": float(nr.mean()),
               "error_explainable_share": float(d.e.mean()),
               "resp_share_well_supported": float(r[d.well_supported].mean())
               if d.well_supported.sum() >= 20 else np.nan,
               "resp_share_single_read": float(r[d.single_read].mean())
               if d.single_read.sum() >= 20 else np.nan,
               "n_well_supported": int(d.well_supported.sum()),
               "n_single_read": int(d.single_read.sum())}
        for p in CELL_CYCLE_PHASES:
            row[f"{p}_resp"] = float((d.phase[r] == p).mean()) if r.any() else np.nan
            row[f"{p}_nonresp"] = float((d.phase[nr] == p).mean()) if nr.any() else np.nan
        table = pd.crosstab(r, d.phase).to_numpy()
        row["phase_chi_p"] = (float(stats.chi2_contingency(table)[1])
                              if table.shape[0] == 2 and table.shape[1] >= 2
                              else np.nan)
        row["cycling_share_diff"] = float(
            (row["SG2_resp"] + row["M_resp"]) - (row["SG2_nonresp"] + row["M_nonresp"]))
        rows.append(row)
    keep = ["gene", "penetrance", "pen_lo", "pen_hi", "mix_p", "mix_mu1", "mix_s1",
            "ashman_D", "dBIC", "guide_het_p", "guide_resp_span", "guide_driven"]
    keep += [c for c in ("in_hits2",) if c in genes]
    out = pd.DataFrame(rows).merge(genes[keep], on="gene")
    out["escaper_class"] = out.apply(_escaper_class, axis=1)
    hit, ctl = out[out.set == "escaper"], out[out.set != "escaper"]
    summary = {
        "escapers": int(len(hit)),
        "classes": {k: int(v) for k, v in hit.escaper_class.value_counts().items()},
        "escapers_nonresp_higher_Pwrong_p<0.01": int((hit.Pwrong_mw_p < 0.01).sum()),
        "control_nonresp_higher_Pwrong_p<0.01": int((ctl.Pwrong_mw_p < 0.01).sum()),
        "controls": int(len(ctl)),
        "median_nonresp_share_escapers": float(hit.nonresp_share.median()),
        "median_error_explainable_share_escapers": float(
            hit.error_explainable_share.median()),
        "median_resp_share_well_supported_minus_single_read_escapers": float(
            (hit.resp_share_well_supported - hit.resp_share_single_read).median()),
        "median_resp_share_well_supported_minus_single_read_controls": float(
            (ctl.resp_share_well_supported - ctl.resp_share_single_read).median()),
        "escapers_phase_chi_p<1e-3": int((hit.phase_chi_p < 1e-3).sum()),
        "controls_phase_chi_p<1e-3": int((ctl.phase_chi_p < 1e-3).sum()),
        "escapers_ashman_D>2": int((hit.ashman_D > 2).sum())}
    return out, summary

def shrink_gene_profiles(guides: pd.DataFrame, features: Sequence[str], *,
                         control_prefix: str = "nontargeting",
                         n_cells: Optional[Sequence[float]] = None,
                         prior_df: float = 4.0
                         ) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Gene profiles shrunk toward the controls by their guides' reliability.

    :param guides: one row per guide with ``gene``, ``n_cells`` and the
        ``features`` (TVN components, whose per-cell variance is about 1).
    :param features: the profile columns.
    :param control_prefix: genes whose name starts with it (or with
        ``NTpseudo``) are the non-targeting rows that set the noise.
    :param n_cells: each guide's cell count; by default ``n_cells``.
    :param prior_df: the degrees of freedom of the non-targeting noise
        estimate when it is pooled with a gene's own guide spread
        (``ops_profile_shrinkage_prior_df``).
    :returns: ``(genes, factor, parameters)``: one row per gene, ``gene``
        and the shrunk ``features``; each gene's mean shrink factor; and
        ``a_between``, ``tau2`` and ``prior_df``.

    Per feature ``d``, a guide's noise is the between-guide variance
    ``a_d`` of the non-targeting guides plus the sampling variance of a
    median of ``n`` cells, ``(pi / 2) v_d / n`` with ``v_d = 1``. For each
    gene that noise, averaged over its guides, is pooled with the gene's own
    between-guide variance (``K - 1`` degrees of freedom against
    ``prior_df``), so a gene whose guides disagree is shrunk more. The
    prior signal variance ``tau2_d`` comes from the moments of the
    targeting genes, and the gene's mean guide profile, centred on the
    non-targeting guides, is multiplied by ``tau2 / (tau2 + V / K)``. This
    is empirical-Bayes variance moderation (Smyth 2004) followed by a
    James-Stein-type shrinkage. Do not stack it with
    :func:`contrastive_weighting`, which then has no direction left.
    """
    values = guides[list(features)].to_numpy(float)
    names = guides["gene"].to_numpy()
    nt = _control_rows(names, control_prefix)
    counts = np.asarray(guides["n_cells"] if n_cells is None else n_cells,
                        float)
    centre = values[nt].mean(0)
    centred = values - centre
    cell_variance = np.ones(len(features))
    residual = centred[nt] ** 2 - (np.pi / 2) * cell_variance[None, :] / counts[nt, None]
    between = np.clip(residual.mean(0), 1e-6, None)
    members = pd.Series(names)
    means, pooled_variances, genes = [], [], []
    for name, index in members.groupby(members).indices.items():
        rows = centred[index]
        k = len(index)
        noise = (between[None, :] + (np.pi / 2) * cell_variance[None, :]
                 / counts[index, None]).mean(0)
        spread = rows.var(0, ddof=1) if k > 1 else np.zeros(len(features))
        pooled = (prior_df * noise + (k - 1) * spread) / (prior_df + k - 1)
        pooled_variances.append(pooled / k)
        means.append(rows.mean(0))
        genes.append(name)
    means, pooled_variances = np.array(means), np.array(pooled_variances)
    targeting = ~_control_rows(genes, control_prefix)
    tau2 = np.clip(means[targeting].var(0) - pooled_variances[targeting].mean(0),
                   1e-6, None)
    factor = tau2[None, :] / (tau2[None, :] + pooled_variances)
    out = pd.DataFrame(factor * means, columns=list(features))
    out.insert(0, "gene", genes)
    return (out, pd.Series(factor.mean(1), index=genes),
            {"a_between": between.tolist(), "tau2": tau2.tolist(),
             "prior_df": prior_df})


#: The generic axes :func:`remove_generic_axes` knows
#: (``ops_profile_generic_axes``).
GENERIC_AXES: Tuple[str, ...] = ("log_cells_per_guide", "shift_G1",
                                 "shift_SG2", "shift_M", "essential_axis")


def generic_covariates(genes: pd.DataFrame, cells: pd.DataFrame, *,
                       control: pd.Series, gene: str = "gene",
                       phase: str = "phase") -> pd.DataFrame:
    """Per-gene covariates of fitness and cell-cycle arrest.

    :param genes: one row per gene with ``gene``, ``n_guides`` and
        ``n_cells`` (:func:`aggregate_genes`).
    :param cells: one row per cell with ``gene`` and ``phase``
        (:func:`cell_cycle_phases`).
    :param control: True for a non-targeting cell.
    :param gene: the gene column of ``cells``.
    :param phase: the phase column of ``cells``.
    :returns: ``gene, n_guides, n_cells, frac_G1, frac_SG2, frac_M,
        cells_per_guide, shift_G1, shift_SG2, shift_M``: each phase's share
        of the gene's cells, and that share minus the non-targeting cells'
        share.

    Cells per guide falls when a knockout kills or slows cells, so it is a
    fitness readout of the screen itself; the phase shifts measure arrest.
    """
    stage = cells[phase].astype(str).to_numpy()
    flags = pd.DataFrame({"gene": cells[gene].to_numpy(),
                          **{p: stage == p for p in CELL_CYCLE_PHASES}})
    shares = flags.groupby("gene")[list(CELL_CYCLE_PHASES)].mean()
    shares.columns = [f"frac_{p}" for p in CELL_CYCLE_PHASES]
    out = genes[["gene", "n_guides", "n_cells"]].merge(
        shares, left_on="gene", right_index=True)
    out["cells_per_guide"] = out["n_cells"] / out["n_guides"]
    control = pd.Series(control, index=cells.index).fillna(False
                                                           ).astype(bool).to_numpy()
    reference = flags[control][list(CELL_CYCLE_PHASES)].mean()
    for p in CELL_CYCLE_PHASES:
        out[f"shift_{p}"] = out[f"frac_{p}"] - reference[p]
    return out


def fitness_bins(genes: Sequence, cells_per_guide: Sequence, *,
                 bins: int = 10, control_prefix: str = "nontargeting"
                 ) -> np.ndarray:
    """Quantile bins of log cells per guide; the lowest bin is fitness genes.

    :param genes: gene names; non-targeting rows get -1.
    :param cells_per_guide: each gene's cells per guide.
    :param bins: the number of bins.
    :param control_prefix: the control gene prefix.
    :returns: the bin of every gene, 0 the most depleted.
    """
    values = np.log(np.clip(np.asarray(cells_per_guide, float), 1, None))
    nt = _control_rows(genes, control_prefix)
    out = np.full(len(values), -1)
    edges = np.quantile(values[~nt], np.linspace(0, 1, int(bins) + 1)[1:-1])
    out[~nt] = np.searchsorted(edges, values[~nt])
    return out


def remove_generic_axes(values: np.ndarray, genes: Sequence,
                        covariates: pd.DataFrame, *,
                        axes: Sequence[str] = GENERIC_AXES,
                        min_rho: float = 0.30,
                        control_prefix: str = "nontargeting",
                        guide_values: Optional[np.ndarray] = None,
                        guide_genes: Optional[Sequence] = None
                        ) -> Tuple[np.ndarray, Dict[str, Any],
                                   Optional[np.ndarray], Optional[np.ndarray]]:
    """Regress fitness and arrest out of gene profiles.

    :param values: one row per gene, the profile columns.
    :param genes: the gene of every row.
    :param covariates: :func:`generic_covariates`, indexed by gene or with a
        ``gene`` column; every gene of ``genes`` must be in it.
    :param axes: what to remove (``ops_profile_generic_axes``):
        ``log_cells_per_guide`` and the ``shift_<phase>`` covariates are
        regressed out; ``essential_axis`` also projects out the fitness
        genes' main direction when it tracks fitness.
    :param min_rho: the essential axis is removed only when the genes'
        scores on it correlate with log cells per guide by more than this
        in absolute Spearman rho (``ops_profile_essential_axis_min_rho``).
    :param control_prefix: non-targeting rows are corrected but not fitted.
    :param guide_values: optional guide rows of the same space, corrected
        with the same fit.
    :param guide_genes: the gene of every guide row.
    :returns: ``(residuals, report, axis, guide_residuals)``. The report
        holds ``var_removed_by_covariates``, ``covariates``,
        ``essential_genes``,
        ``essential_axis_rho_with_log_cells_per_guide``,
        ``essential_axis_removed`` and, when removed,
        ``var_removed_by_essential_axis``.
    :raises ValueError: for an unknown axis.

    Each profile column is fitted across the targeting genes by ordinary
    least squares on the standardised covariates (intercept kept), and the
    covariate part is subtracted from every row, non-targeting rows
    included. The essential axis is the first right singular vector of the
    uncentred profiles of the lowest decile of cells per guide
    (:func:`fitness_bins`); it is projected out only when it tracks
    fitness, so a profile direction that merely contains many fitness genes
    stays.
    """
    unknown = [a for a in axes if a not in GENERIC_AXES]
    if unknown:
        raise ValueError(f"unknown generic axes {unknown}; choose from "
                         f"{list(GENERIC_AXES)}")
    table = covariates.set_index("gene") if "gene" in covariates else covariates
    table = table.loc[list(genes)]
    x = np.asarray(values, float)
    names = np.asarray(genes)
    targeting = ~_control_rows(names, control_prefix)
    labels = {"log_cells_per_guide": "log cells per guide",
              "shift_G1": "G1 fraction shift", "shift_SG2": "S/G2 fraction shift",
              "shift_M": "M fraction shift"}
    chosen = [a for a in axes if a != "essential_axis"]
    report: Dict[str, Any] = {}
    residuals = x
    beta = None
    design = None
    if chosen:
        design = np.column_stack([
            np.log(table["cells_per_guide"]) if a == "log_cells_per_guide"
            else table[a] for a in chosen])
        from .ops_tvn import _column_mean_sd

        centre, spread = _column_mean_sd(design, np.flatnonzero(targeting), zero_sd="keep")
        design = np.column_stack([np.ones(len(design)), (design - centre) / spread])
        beta, *_ = np.linalg.lstsq(design[targeting], x[targeting], rcond=None)
        residuals = x - design[:, 1:] @ beta[1:]
        total = ((x[targeting] - x[targeting].mean(0)) ** 2).sum()
        report["var_removed_by_covariates"] = float(
            1 - ((residuals[targeting] - residuals[targeting].mean(0)) ** 2).sum()
            / total)
        report["covariates"] = [labels[a] for a in chosen]
    axis = None
    removed = False
    if "essential_axis" in axes:
        from scipy.stats import spearmanr

        cells_per_guide = table["cells_per_guide"].to_numpy()
        essential = fitness_bins(names, cells_per_guide,
                                 control_prefix=control_prefix) == 0
        _u, _s, vt = np.linalg.svd(x[essential], full_matrices=False)
        axis = vt[0] / np.linalg.norm(vt[0])
        rho = float(spearmanr(x[targeting] @ axis,
                              np.log(cells_per_guide[targeting])).correlation)
        removed = abs(rho) > float(min_rho)
        report.update({"essential_genes": int(essential.sum()),
                       "essential_axis_rho_with_log_cells_per_guide": rho,
                       "essential_axis_removed": bool(removed)})
        if removed:
            before = ((residuals[targeting] - residuals[targeting].mean(0)) ** 2).sum()
            residuals = residuals - np.outer(residuals @ axis, axis)
            report["var_removed_by_essential_axis"] = float(
                1 - ((residuals[targeting] - residuals[targeting].mean(0)) ** 2
                     ).sum() / before)
    guide_residuals = None
    if guide_values is not None:
        guide_residuals = np.asarray(guide_values, float).copy()
        if beta is not None:
            index = pd.Index(names).get_indexer(list(guide_genes))
            found = index >= 0
            guide_residuals[found] = (guide_residuals[found]
                                      - design[index[found], 1:] @ beta[1:])
        if removed:
            guide_residuals = guide_residuals - np.outer(guide_residuals @ axis,
                                                         axis)
    return residuals, report, axis, guide_residuals


def guide_mean_vectors(guide_rows: np.ndarray, guide_genes: Sequence, *,
                       normalise: bool = True
                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each gene as the mean of its guides' unit vectors.

    :param guide_rows: one row per guide, in an embedded space.
    :param guide_genes: the gene of every guide.
    :param normalise: scale each mean to length 1, so the dot product of
        two genes is the cosine of their means.
    :returns: ``(genes, vectors, guides_per_gene)``, genes sorted.

    Without ``normalise`` the dot product of two genes is exactly the mean
    of their ``k_A x k_B`` guide-guide cosines. That rewards a single-guide
    row (length 1) over a gene whose guides disagree (length below 1), and
    on Funk plate A single-barcode control rows then filled 58 % of the top
    ten neighbours; normalising removes that.
    """
    unit = _unit_rows(np.asarray(guide_rows, float))
    members = pd.Series(np.asarray(guide_genes))
    names, vectors, sizes = [], [], []
    for name, index in members.groupby(members).indices.items():
        names.append(name)
        vectors.append(unit[index].mean(0))
        sizes.append(len(index))
    vectors = np.array(vectors)
    if normalise:
        vectors = _unit_rows(vectors)
    return np.array(names), vectors, np.array(sizes)


def _upper_tail(null: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``(1 + #null >= value) / (1 + N)`` against a sorted null.

    :param null: the sorted null values.
    :param values: the observed values.
    :returns: the P values.
    """
    return (1 + len(null) - np.searchsorted(null, values, side="left")) / (1 + len(null))


class _GuideSetNull:
    """The similarity of two random guide sets, per pair of set sizes.

    Draws follow one seeded stream in the order they are asked for, so the
    same calls give the same nulls.
    """

    def __init__(self, unit: np.ndarray, targeting: np.ndarray,
                 genes: np.ndarray, control: np.ndarray, *, size: int,
                 control_size: int, seed: int):
        """Index the guides.

        :param unit: unit guide vectors.
        :param targeting: row indices of the targeting guides.
        :param genes: the gene of each targeting guide.
        :param control: row indices of the non-targeting guides.
        :param size: draws per targeting null.
        :param control_size: draws per non-targeting null.
        :param seed: the seed of the stream.
        """
        self.unit, self.control = unit, control
        self.size, self.control_size = int(size), int(control_size)
        self.rng = np.random.default_rng(int(seed))
        frame = pd.Series(targeting).groupby(genes)
        self.by_gene = {k: np.asarray(v) for k, v in frame}
        self.names = np.array(sorted(self.by_gene))
        self.cache: Dict[Tuple[int, int, str], np.ndarray] = {}

    def draw(self, k: int, pool: str) -> np.ndarray:
        """One random guide set of ``k`` guides.

        :param k: the set size.
        :param pool: ``'targeting'`` (one guide from each of ``k`` distinct
            random genes) or ``'nt'`` (``k`` non-targeting guides).
        :returns: guide row indices.
        """
        if pool == "nt":
            return self.rng.choice(self.control, k, replace=False)
        picked = self.rng.choice(len(self.names), k, replace=False)
        return np.array([self.rng.choice(self.by_gene[self.names[x]])
                         for x in picked])

    def __call__(self, ka: int, kb: int, pool: str = "targeting") -> np.ndarray:
        """The sorted null for sets of ``ka`` and ``kb`` guides.

        :param ka: one set size.
        :param kb: the other set size.
        :param pool: ``'targeting'`` or ``'nt'``.
        :returns: the sorted null similarities (float32).
        """
        key = (min(ka, kb), max(ka, kb), pool)
        if key not in self.cache:
            values = np.empty(self.size if pool == "targeting"
                              else self.control_size, np.float32)
            for i in range(len(values)):
                a = self.draw(key[0], pool)
                b = self.draw(key[1], pool)
                values[i] = self.unit[a].mean(0) @ self.unit[b].mean(0)
            self.cache[key] = np.sort(values)
        return self.cache[key]


def _shape_pvalues(similarity: np.ndarray, ka: np.ndarray, kb: np.ndarray,
                   null: "_GuideSetNull") -> np.ndarray:
    """P values of pair similarities against the null of their set sizes.

    :param similarity: one value per pair.
    :param ka: the guides of the first gene of each pair.
    :param kb: the guides of the second gene.
    :param null: the null of random guide sets.
    :returns: the P values.
    """
    p = np.empty(len(similarity))
    low, high = np.minimum(ka, kb), np.maximum(ka, kb)
    for shape in set(zip(low, high)):
        rows = (low == shape[0]) & (high == shape[1])
        p[rows] = _upper_tail(null(*shape), similarity[rows])
    return p


def guide_level_similarity(guides: pd.DataFrame, features: Sequence[str], *,
                           genes: Optional[Sequence[str]] = None,
                           control_prefix: str = "nontargeting",
                           null_size: int = 200000,
                           control_null_size: int = 20000, seed: int = 0,
                           alpha: float = 0.05) -> Dict[str, Any]:
    """Gene-gene similarity from guides, with a P value for every pair.

    :param guides: one row per guide with ``gene`` and the ``features``;
        non-targeting guides carry pseudo-gene names (:func:`nt_row_names`).
    :param features: the profile columns.
    :param genes: the targeting genes whose pairs are tested (the active
        genes in the published analysis); by default every targeting gene.
    :param control_prefix: the control gene prefix.
    :param null_size: random guide-set pairs per pair of set sizes
        (``ops_guide_null_size``); P values resolve to ``1 / (N + 1)``.
    :param control_null_size: non-targeting guide-set pairs in the reported
        control null.
    :param seed: the seed of the one random stream.
    :param alpha: the false discovery rate of ``pairs_q05``.
    :returns: ``pairs`` (``gene_a, gene_b, s, p, q`` for every tested pair),
        ``calibration_p`` (the pseudo-gene x gene P values, the control),
        ``similarity`` and ``names`` (the gene x gene matrix, tested genes
        then pseudo-genes) and ``summary``.

    The guides are embedded as the benchmark embeds them (standardised, PCA
    99 %, fitted on the guides) and scaled to unit length; ``s(A, B)`` is
    the mean of the ``k_A x k_B`` guide-guide cosines. The null of a pair
    is ``null_size`` similarities between two random guide sets of the same
    sizes, each guide from a distinct random targeting gene, so a P value
    asks whether two genes agree more than random guides do. Benjamini-
    Hochberg gives ``q`` across all pairs. The pseudo-genes, paired with
    every tested gene, should give uniform P values; the share under 0.05 is
    the calibration control. Non-targeting guide sets give a second null,
    reported for comparison. Without reference sets this does not annotate
    pairs with CORUM or STRING; :mod:`spacr.ops_clusters` scores those.
    """
    from .multiple_testing import adjust_p_values

    unit = _unit_rows(_RowEmbedder(guides[list(features)].to_numpy(float)).rows)
    names = guides["gene"].to_numpy()
    nt = _control_rows(names, control_prefix)
    targeting = np.flatnonzero(~nt)
    null = _GuideSetNull(unit, targeting, names[targeting], np.flatnonzero(nt),
                         size=null_size, control_size=control_null_size,
                         seed=seed)
    tested = sorted(set(null.by_gene) if genes is None
                    else set(genes) & set(null.by_gene))
    pseudo = sorted(set(names[nt]))
    rows = tested + pseudo
    vectors = np.array([unit[null.by_gene[x]].mean(0) if x in null.by_gene
                        else unit[np.flatnonzero(names == x)].mean(0)
                        for x in rows])
    sizes = np.array([len(null.by_gene[x]) if x in null.by_gene
                      else int((names == x).sum()) for x in rows])
    similarity = vectors @ vectors.T
    n = len(tested)
    upper = np.triu_indices(n, 1)
    s = similarity[upper]
    p = _shape_pvalues(s, sizes[upper[0]], sizes[upper[1]], null)
    q = adjust_p_values(p, "fdr_bh", alpha=alpha)[0]
    control = similarity[n:, :n].ravel()
    calibration = _shape_pvalues(control, np.repeat(sizes[n:], n),
                                 np.tile(sizes[:n], len(pseudo)), null)
    control_null = null(4, 4, "nt")
    tested_names = np.array(tested)
    pairs = pd.DataFrame({"gene_a": tested_names[upper[0]],
                          "gene_b": tested_names[upper[1]],
                          "s": s, "p": p, "q": q})
    summary = {
        "active_genes": n, "pairs_tested": int(len(s)),
        "pairs_q05": int((q < alpha).sum()),
        "null_random_guides_4x4_p95": float(np.quantile(null(4, 4), 0.95)),
        "null_NT_guides_4x4_p95": float(np.quantile(control_null, 0.95)),
        "calibration_NT_pseudo_x_active (control)": {
            "pairs": int(len(calibration)),
            "frac_p_lt_0.05": float((calibration < 0.05).mean()),
            "frac_p_lt_0.01": float((calibration < 0.01).mean())}}
    return {"pairs": pairs, "calibration_p": calibration,
            "similarity": similarity, "names": np.array(rows),
            "summary": summary}


def _mean_distance(u: np.ndarray, v: np.ndarray) -> float:
    """The mean Euclidean distance between the rows of two matrices.

    :param u: one matrix.
    :param v: the other.
    :returns: the mean over all row pairs.
    """
    squared = (u ** 2).sum(1)[:, None] + (v ** 2).sum(1)[None] - 2 * u @ v.T
    return float(np.sqrt(np.clip(squared, 0, None)).mean())


def responder_profiles(cells: pd.DataFrame, features: Sequence[str], *,
                       control: pd.Series, guide: str = "guide",
                       gene: str = "gene", use: Optional[pd.Series] = None,
                       alpha: float = 0.05, folds: int = 5,
                       max_cells: int = 3000, control_pool: int = 20000,
                       min_cells: int = 20, energy_cells: int = 300,
                       energy_controls: int = 2000, directions: int = 64,
                       quantiles: int = 32, seed: int = 0) -> Dict[str, Any]:
    """Per gene: which of its cells respond, how they differ, and how far
    its cell distribution is from the controls'.

    :param cells: one row per cell with ``guide``, ``gene`` and the
        ``features`` (TVN components).
    :param features: the profile columns.
    :param control: True for a non-targeting cell.
    :param guide: the guide column.
    :param gene: the gene column; non-targeting cells carry pseudo-gene
        names (:func:`nt_row_names`) so they are processed as genes.
    :param use: the cells to use (interphase cells in the published
        analysis, with ``nontargeting_drop`` cells left out); all by default.
    :param alpha: the share of control cells a threshold lets through
        (``ops_profile_responder_alpha``).
    :param folds: cross-fitting folds.
    :param max_cells: a gene with more cells is subsampled to this many.
    :param control_pool: control cells drawn once as the reference.
    :param min_cells: genes with fewer cells are skipped.
    :param energy_cells: gene cells in the energy distance and the sliced
        Wasserstein embedding.
    :param energy_controls: control cells in the energy distance.
    :param directions: random projections of the sliced Wasserstein
        embedding.
    :param quantiles: quantiles per projection.
    :param seed: the seed of the one random stream.
    :returns: ``summary`` (``gene, cells_used, flagged_frac,
        responder_fraction, energy_distance_vs_NT, responders``),
        ``genes`` (``gene`` and the responder-shift profile),
        ``guides`` (``guide, gene, responders`` and its profile) and
        ``sliced_wasserstein`` (genes x ``directions * quantiles``).

    RESPONDERS ARE CALLED BY A CROSS-FITTED DISCRIMINANT. Per fold, the
    direction is the gene's mean minus the controls' mean on the other
    folds, and a cell is flagged when its projection exceeds the held-out
    controls' ``1 - alpha`` quantile. The responder fraction is ``(flagged
    - alpha) / (1 - alpha)``, floored at 0: the share of the gene's cells
    with the phenotype, its penetrance. The responder profile is the mean
    of the flagged gene cells minus the mean of the flagged control cells
    (the plain mean difference when fewer than five of either are
    flagged), so a phenotype carried by a few cells is not diluted by the
    rest. A control cell of the gene's own guides is never its reference.

    The energy distance (Szekely & Rizzo 2013) compares ``energy_cells``
    gene cells with ``energy_controls`` control cells. The sliced
    Wasserstein embedding (Bonneel et al. 2015) gives each gene the
    ``quantiles`` quantiles of its cells along ``directions`` fixed random
    directions, so the Euclidean distance between two embeddings
    approximates their sliced Wasserstein distance.
    """
    x = cells[list(features)].to_numpy(np.float32)
    names = cells[gene].astype(str).to_numpy()
    guide_of = cells[guide].astype(str).to_numpy()
    control = pd.Series(control, index=cells.index).fillna(False
                                                           ).astype(bool).to_numpy()
    use = (np.ones(len(cells), bool) if use is None
           else pd.Series(use, index=cells.index).fillna(False).astype(bool).to_numpy())
    rng = np.random.default_rng(int(seed))
    index = np.flatnonzero(use)
    by_gene = pd.Series(names[index]).groupby(names[index]).indices
    controls = index[control[index]]
    pool = rng.choice(controls, min(int(control_pool), len(controls)),
                      replace=False)
    pool_guides = guide_of[pool]
    projections = rng.standard_normal((len(features), int(directions)))
    projections /= np.linalg.norm(projections, axis=0, keepdims=True)
    levels = (np.arange(int(quantiles)) + 0.5) / int(quantiles)
    rows, gene_rows, guide_rows, embedding = [], [], [], []
    for name in sorted(by_gene):
        members = index[by_gene[name]]
        if len(members) < int(min_cells):
            continue
        if len(members) > int(max_cells):
            members = np.sort(rng.choice(members, int(max_cells), replace=False))
        reference = pool[~np.isin(pool_guides, guide_of[members])]
        if len(reference) == 0:
            continue
        xg, xn = x[members].astype(np.float64), x[reference].astype(np.float64)
        fold_g = rng.integers(0, int(folds), len(members))
        fold_n = rng.integers(0, int(folds), len(reference))
        flag_g = np.zeros(len(members), bool)
        flag_n = np.zeros(len(reference), bool)
        for f in range(int(folds)):
            w = xg[fold_g != f].mean(0) - xn[fold_n != f].mean(0)
            w /= max(np.linalg.norm(w), 1e-12)
            held = xn[fold_n == f] @ w
            threshold = np.quantile(held, 1 - alpha)
            flag_g[fold_g == f] = (xg[fold_g == f] @ w) > threshold
            flag_n[fold_n == f] = held > threshold
        share = float(flag_g.mean())
        fraction = max(0.0, (share - alpha) / (1 - alpha))
        if flag_g.sum() >= 5 and flag_n.sum() >= 5:
            profile = xg[flag_g].mean(0) - xn[flag_n].mean(0)
        else:
            profile = xg.mean(0) - xn.mean(0)
        gene_rows.append(profile)
        own = guide_of[members]
        for g in np.unique(own):
            picked = (own == g) & flag_g
            if picked.sum() >= 3 and flag_n.sum() >= 5:
                v = xg[picked].mean(0) - xn[flag_n].mean(0)
            else:
                v = xg[own == g].mean(0) - xn.mean(0)
            guide_rows.append((g, name, int(picked.sum()), *v))
        a = xg[rng.choice(len(xg), min(int(energy_cells), len(xg)), replace=False)]
        b = xn[rng.choice(len(xn), min(int(energy_controls), len(xn)), replace=False)]
        energy = (2 * _mean_distance(a, b) - _mean_distance(a, a)
                  - _mean_distance(b[:int(energy_cells)], b[:int(energy_cells)]))
        embedding.append(np.quantile(a @ projections, levels, axis=0).T.ravel())
        rows.append({"gene": name, "cells_used": len(members),
                     "flagged_frac": share, "responder_fraction": fraction,
                     "energy_distance_vs_NT": energy,
                     "responders": int(flag_g.sum())})
    summary = pd.DataFrame(rows)
    genes_out = pd.DataFrame(np.array(gene_rows, np.float32),
                             columns=list(features))
    genes_out.insert(0, "gene", summary["gene"].to_numpy() if len(summary) else [])
    guides_out = pd.DataFrame(guide_rows, columns=["guide", "gene", "responders",
                                                   *features])
    return {"summary": summary, "genes": genes_out, "guides": guides_out,
            "sliced_wasserstein": np.array(embedding, np.float32)}


def distribution_distances(cells: pd.DataFrame, features: Sequence[str], *,
                           control: pd.Series, **options: Any
                           ) -> Tuple[pd.DataFrame, np.ndarray]:
    """Each gene's energy distance to the controls and its sliced
    Wasserstein embedding.

    :param cells: as :func:`responder_profiles`.
    :param features: the profile columns.
    :param control: True for a non-targeting cell.
    :param options: passed to :func:`responder_profiles`, whose random
        stream also draws the responder folds, so the distances are the
        same as in its summary.
    :returns: ``(distances, embedding)``: ``gene`` and
        ``energy_distance_vs_NT``, and one sliced Wasserstein row per gene.
    """
    result = responder_profiles(cells, features, control=control, **options)
    return (result["summary"][["gene", "energy_distance_vs_NT"]],
            result["sliced_wasserstein"])


#: How :func:`embedding_profiles` normalises single-cell embeddings.
EMBEDDING_NORMS: Tuple[str, ...] = ("tvn", "robustz")


def _well_statistics(embedding, rows: np.ndarray, wells: np.ndarray,
                     control: np.ndarray, chunk: int,
                     method: str = "two_pass") -> Tuple[Dict[Any, np.ndarray], ...]:
    """Per-well mean, standard deviation, control median and control MAD.

    :param embedding: the embedding rows (an array or a memory map).
    :param rows: the rows used, in order.
    :param wells: the well of each used row.
    :param control: True for a control row.
    :param chunk: rows read at a time.
    :param method: ``'two_pass'`` or ``'legacy'``, as in
        :func:`spacr.ops_tvn.batch_mean_sd`.
    :returns: ``(mean, sd, median, mad)`` keyed by well; a zero SD or MAD is 1.
    """
    from .ops_tvn import _streamed_batch_statistics

    return _streamed_batch_statistics(embedding, rows, wells, control, chunk,
                                      constant=MAD_TO_SD, method=method)


def _scaled_by_well(x: np.ndarray, wells: np.ndarray, centre: Mapping,
                    scale: Mapping) -> np.ndarray:
    """Rows centred and scaled by their well's statistics.

    :param x: the rows.
    :param wells: each row's well.
    :param centre: the per-well centre.
    :param scale: the per-well scale.
    :returns: the scaled rows, in the dtype of ``x``.
    """
    out = np.empty_like(x)
    for w in np.unique(wells):
        k = wells == w
        out[k] = (x[k] - centre[w]) / scale[w]
    return out


def embedding_profiles(embedding, cells: pd.DataFrame, *,
                       control: pd.Series, rows: Optional[np.ndarray] = None,
                       guide: str = "sgRNA", gene: str = "gene",
                       well: str = "well", norm: str = "tvn",
                       sample: int = 100000, seed: int = 0,
                       chunk: int = 200000, whiten_epsilon: float = 0.0,
                       well_statistics: str = "two_pass"
                       ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Gene profiles from frozen single-cell embeddings.

    :param embedding: one row per exported cell (a NumPy array or memory
        map, any float dtype); only the rows of ``rows`` are read, a chunk
        at a time, so a large export stays on disk.
    :param cells: one row per profiled cell, in the order of ``rows``, with
        ``guide``, ``gene`` (non-targeting cells under pseudo-gene names,
        :func:`nt_row_names`; ``nontargeting_drop`` cells are left out of
        the profiles) and ``well``.
    :param control: True for a non-targeting cell.
    :param rows: the embedding row of each cell; by default ``0..n-1``.
    :param guide: the guide column.
    :param gene: the gene column.
    :param well: the well column (the batch).
    :param norm: ``'tvn'`` (per-well centre-scale, PCA 99 % fitted on a
        ``sample``-cell sample, then TVN on the control cells with CORAL by
        well, :func:`spacr.ops_tvn.tvn_on_controls`) or ``'robustz'``
        (per-well robust z against the control cells, then PCA 99 %).
    :param sample: cells the PCA is fitted on.
    :param seed: the sample and PCA seed.
    :param chunk: embedding rows read at a time.
    :param whiten_epsilon: the TVN whitening epsilon; 0 is Brieflow's TVN.
    :param well_statistics: ``'two_pass'`` (float64 two-pass per-well mean
        and SD) or ``'legacy'`` (the single-pass float32 sums of settings
        saved before schema 962).
    :returns: ``(genes, info)``: ``gene, n_guides, n_cells, emb_0 ...``
        (a guide is the median of its cells, a gene the median of its
        guides) and ``components`` and ``cells``.
    :raises ValueError: for an unknown ``norm``.

    The cells are the ones the measurements were profiled on, so the
    embedding and measurement profiles of :func:`fusion_profiles` describe
    the same cells.
    """
    from sklearn.decomposition import PCA

    norm = str(norm or "tvn").strip().lower()
    if norm not in EMBEDDING_NORMS:
        raise ValueError(f"norm must be one of {list(EMBEDDING_NORMS)}; got {norm!r}")
    rows = np.arange(len(cells)) if rows is None else np.asarray(rows)
    wells = cells[well].to_numpy()
    control = pd.Series(control, index=cells.index).fillna(False
                                                           ).astype(bool).to_numpy()
    mean, sd, median, mad = _well_statistics(embedding, rows, wells, control, chunk,
                                                  well_statistics)
    centre, scale = (mean, sd) if norm == "tvn" else (median, mad)
    rng = np.random.default_rng(int(seed))
    picked = np.sort(rng.choice(len(rows), min(int(sample), len(rows)), replace=False))
    fit = np.asarray(embedding[rows[picked]], dtype=np.float32)
    pca = PCA(n_components=0.99, random_state=int(seed)).fit(
        _scaled_by_well(fit, wells[picked], centre, scale))
    del fit
    scores = np.empty((len(rows), pca.n_components_), np.float32)
    for start in range(0, len(rows), int(chunk)):
        x = np.asarray(embedding[rows[start:start + int(chunk)]], dtype=np.float32)
        scores[start:start + len(x)] = pca.transform(_scaled_by_well(
            x, wells[start:start + int(chunk)], centre, scale)).astype(np.float32)
    if norm == "tvn":
        from .ops_tvn import tvn_on_controls

        scores, _info = tvn_on_controls(scores, control, wells,
                                        whiten_epsilon=float(whiten_epsilon))
    columns = [f"emb_{j}" for j in range(scores.shape[1])]
    keep = cells[gene].astype(str).to_numpy() != "nontargeting_drop"
    frame = pd.concat([cells.loc[keep, [guide, gene]].reset_index(drop=True),
                       pd.DataFrame(scores[keep], columns=columns)], axis=1)
    guides = aggregate_guides(frame, columns, guide=guide, gene=gene)
    return aggregate_genes(guides, columns), {"components": int(pca.n_components_),
                                              "cells": int(keep.sum())}


def fusion_profiles(blocks: Mapping[str, pd.DataFrame], *,
                    variance: float = 0.99, seed: int = 0) -> pd.DataFrame:
    """Gene profiles of several blocks joined with equal weight.

    :param blocks: name -> gene table (``gene``, ``n_cells`` and profile
        columns starting ``PC_``, ``emb_`` or ``f_``), in join order; the
        first block's cell counts are kept (``ops_fusion_blocks``).
    :param variance: the share of variance each block keeps.
    :param seed: the PCA seed.
    :returns: ``gene, n_cells, f_<block>0 ...`` for the genes every block
        has.

    Each block is standardised across genes, PCA-whitened to ``variance``
    and divided by the square root of its dimension count, so a block's
    squared norm averages one whatever its width, and a 768-dimension
    embedding cannot outvote a 100-dimension measurement profile.
    """
    from sklearn.decomposition import PCA

    from .ops_tvn import _column_mean_sd

    parts, counts = [], None
    for name, table in blocks.items():
        columns = [c for c in table.columns if str(c).startswith(("PC_", "emb_", "f_"))]
        x = table[columns].to_numpy(float)
        centre, spread = _column_mean_sd(x, zero_sd="exact")
        x = (x - centre) / spread
        p = PCA(n_components=variance, whiten=True, random_state=int(seed)).fit_transform(x)
        p /= np.sqrt(p.shape[1])
        parts.append(pd.DataFrame(p, columns=[f"f_{name}{j}" for j in range(p.shape[1])],
                                  index=table["gene"].to_numpy()))
        if counts is None:
            counts = table.set_index("gene")["n_cells"]
    fused = parts[0]
    for part in parts[1:]:
        fused = fused.join(part, how="inner")
    fused.insert(0, "n_cells", counts.reindex(fused.index).to_numpy())
    fused.index.name = "gene"
    return fused.reset_index()


#: The cells-per-gene caps of the E-test power curve (item 917); None is
#: every cell.
ETEST_POWER_CELLS: Tuple[Optional[int], ...] = (10, 25, 50, 100, 200, 500, None)

#: The two distances an E-statistic is computed with, as column suffixes.
ETEST_METRICS: Tuple[str, ...] = ("sqeuclidean", "euclidean")


def _squared_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances of every row of ``a`` to every row of ``b``."""
    left = (a * a).sum(1)[:, None]
    right = (b * b).sum(1)[None, :]
    return np.clip(left + right - 2 * a @ b.T, 0, None)


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values, clipped to [0, 1]; NaN p stay NaN."""
    return adjust_p_values(p, "fdr_bh")[0]


def _upper_p(null: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``(1 + #null >= value) / (1 + len(null))`` for every value."""
    ordered = np.sort(np.asarray(null, float))
    return (1 + len(ordered) - np.searchsorted(ordered, np.asarray(values, float), side="left")) \
        / (1 + len(ordered))


class EnergyReference:
    """A fixed set of control cells every E-statistic is measured against.

    :param reference: control cells by dimensions.

    ``energy(x)`` returns ``(E_sqeuclidean, E_euclidean)`` of the cells
    ``x``: ``2 mean d(x, y) - mean_{x != x'} d(x, x') - mean_{y != y'} d(y, y')``,
    with ``d`` the squared Euclidean distance (scPerturb's default) and the
    Euclidean distance (the energy distance of Szekely and Rizzo).
    """

    def __init__(self, reference: np.ndarray):
        """Precompute the reference's own mean distances."""
        self.reference = np.asarray(reference, np.float64)
        distances = _squared_distances(self.reference, self.reference)
        np.fill_diagonal(distances, 0.0)
        m = len(self.reference)
        self.within_sq = distances.sum() / (m * (m - 1))
        self.within_eu = np.sqrt(distances).sum() / (m * (m - 1))

    def energy(self, cells: np.ndarray) -> Tuple[float, float]:
        """The two E-statistics of ``cells`` against the reference.

        :param cells: at least two cells by dimensions.
        :returns: ``(E_sqeuclidean, E_euclidean)``.
        """
        cells = np.asarray(cells, np.float64)
        n = len(cells)
        cross = _squared_distances(cells, self.reference)
        within = _squared_distances(cells, cells)
        np.fill_diagonal(within, 0.0)
        return (2 * cross.mean() - within.sum() / (n * (n - 1)) - self.within_sq,
                2 * np.sqrt(cross).mean() - np.sqrt(within).sum() / (n * (n - 1)) - self.within_eu)


def energy_distance(x: np.ndarray, y: np.ndarray, metric: str = "euclidean") -> float:
    """The E-statistic of two cell sets.

    :param x: cells by dimensions.
    :param y: cells by dimensions.
    :param metric: ``'euclidean'`` (energy distance) or ``'sqeuclidean'``.
    :returns: ``2 mean d(x, y) - mean_{x != x'} d(x, x') - mean_{y != y'} d(y, y')``.
    :raises ValueError: for an unknown metric.
    """
    if metric not in ETEST_METRICS:
        raise ValueError(f"the E-distance metric must be one of {list(ETEST_METRICS)}; got {metric!r}")
    values = EnergyReference(y).energy(x)
    return float(values[ETEST_METRICS.index(metric)])


class EnergyTest:
    """Per-gene E-statistics and E-tests against non-targeting cells (item 917).

    :param cells: the per-cell aligned embedding, cells by dimensions.
    :param labels: each cell's gene; control cells start with ``control``.
    :param guides: each cell's guide; the control guides with at least
        ``min_guide_cells`` cells are scored as their own rows.
    :param control: the control prefix (case-sensitive).
    :param n_ref: control cells in the fixed reference, drawn with
        ``default_rng(seed)``. Guide-null mode reserves whole guide
        identities for this reference before drawing its cells.
    :param n_null: empirical-null pseudo-genes drawn outside the reference
        with ``default_rng(seed + 1 + n)``, ``n`` the null cell count.
        Guide-null scoring uses ``max(1000, n_null)`` whole-guide permutations,
        or all assignments for a smaller exact space. Its diagnostic
        :meth:`null` retains this requested number of pseudo-genes.
    :param n_holdout: held-out control pseudo-genes scored against the null.
        Empirical-null draws use ``default_rng(seed + 2 + n)``; guide-null
        scoring draws use ``default_rng(seed + 200 + subsample_seed)`` and
        match the profile frequencies of the scored genes.
    :param seed: the base seed.
    :param mode: ``'empirical_null'`` (the null above), ``'guide_null'``
        (whole-guide membership permutations between each query and matched
        NT blocks, preserving exact per-guide counts after subsampling;
        reference, NT null and held-out control guides are disjoint), or ``'permutation'`` (scPerturb's
        label permutation of the gene's cells and the reference,
        ``permutations`` times, ``default_rng(seed + 3)``).
    :param permutations: label permutations per gene in permutation mode.
    :param min_cells: genes with fewer cells after the cap are skipped.
    :param min_guide_cells: the cells a control guide needs to be a row.

    ``score(n, subsample_seed)`` caps every gene and control guide at ``n``
    cells (``default_rng(seed + 100 + subsample_seed)``, genes in sorted
    order, then the control guides); ``n`` None keeps every cell. Only
    empirical-null mode uses one median-sized null. Guide-null mode fixes
    each NT guide in one capacity-compatible count stratum independently of
    feature values; exchangeability is conditional on this allocation and
    the counts. Query guide blocks participate in their permutation null.
    Assignments use ``default_rng(seed + 300 + subsample_seed)``; Monte Carlo
    sampling includes the observed assignment and uses add-one p-values.
    Sparse guide-pair distance sums are reused across matched profiles.
    """

    def __init__(self, cells: np.ndarray, labels: Sequence, guides: Sequence, *,
                 control: str = "nontargeting", n_ref: int = 2000, n_null: int = 1000,
                 n_holdout: int = 500, seed: int = 0, mode: str = "empirical_null",
                 permutations: int = 1000, min_cells: int = 3, min_guide_cells: int = 10,
                 workers: int = 0):
        """Draw the reference and group the cells by gene and control guide."""
        if mode not in ("empirical_null", "guide_null", "permutation"):
            raise ValueError("the E-test mode must be empirical_null, guide_null or permutation; "
                             f"got {mode!r}")
        self.cells = cells
        labels = np.asarray(labels).astype(str)
        guides = np.asarray(guides)
        self._guides = guides
        nt = np.char.startswith(labels.astype("U"), control)
        nt_index = np.flatnonzero(nt)
        if len(nt_index) <= n_ref:
            raise ValueError(f"the E-test needs more than {n_ref} control cells; got {len(nt_index)}")
        self.seed, self.n_null, self.n_holdout = int(seed), int(n_null), int(n_holdout)
        self.mode, self.permutations = mode, int(permutations)
        self.min_cells = int(min_cells)
        self.workers = max(0, int(workers or 0))
        self.genes = pd.Series(np.arange(len(labels))[~nt]).groupby(labels[~nt]).apply(np.asarray)
        control_guides = pd.Series(nt_index).groupby(guides[nt_index]).apply(np.asarray)
        self.control_guides = control_guides[control_guides.map(len) >= int(min_guide_cells)]
        self._nulls: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        if mode == "guide_null":
            self._initialize_guide_null(nt_index, control_guides, n_ref)
        else:
            self._reference_indices = np.random.default_rng(self.seed).choice(nt_index, n_ref, replace=False)
            self.rest = np.setdiff1d(nt_index, self._reference_indices)
        self.reference = EnergyReference(self._rows(self._reference_indices))
        if mode == "guide_null":
            count = np.array([len(self._reference_indices)], dtype=np.int64)
            within = self._prefix_distance_sums(self._reference_indices, self._reference_indices, count, count)[0]
            self.reference.within_sq, self.reference.within_eu = within / (count[0] * (count[0] - 1))

    def _initialize_guide_null(self, nt_index, pools, n_ref):
        """Reserve a fixed whole-guide reference bank and split the remaining guides once."""
        from .qt.i18n import tr

        if (pd.isna(self._guides).any() or len(pools) < 3 or n_ref < 2
                or self.n_null < 1 or self.n_holdout < 0):
            raise ValueError(tr("guide_null needs known guide identities, at least three NT guides, "
                                "two reference cells and positive null draws; provide sufficient controls."))
        names = pools.index.to_numpy()
        order = np.random.default_rng(self.seed + 7).permutation(len(names))
        reserved = max(1, len(names) // 3)
        capacity = pools.map(len).to_numpy()[order].cumsum()
        while reserved < len(names) - 1 and capacity[reserved - 1] < n_ref:
            reserved += 1
        if reserved > len(names) - 2 or capacity[reserved - 1] < n_ref:
            raise ValueError(tr("NT guides cannot supply the reference and disjoint null/held-out banks; "
                                "provide more control guides or request fewer reference cells."))
        reference_bank = np.concatenate([pools[g] for g in names[order[:reserved]]])
        self._reference_indices = np.random.default_rng(self.seed).choice(reference_bank, n_ref, replace=False)
        remaining = names[order[reserved:]]
        self._pools = pools.loc[remaining]
        self.rest = np.sort(np.concatenate(self._pools.tolist()))
        assert not np.intersect1d(reference_bank, self.rest).size
        assert np.isin(self._reference_indices, nt_index).all()
        self._halves = (remaining[: len(remaining) // 2], remaining[len(remaining) // 2:])
        self._pool_rows = self._pools.tolist()
        self._pool_sizes = np.array([len(rows) for rows in self._pool_rows])
        positions = {name: position for position, name in enumerate(remaining)}
        self._half_positions = tuple(np.array([positions[name] for name in half]) for half in self._halves)
        self._eligibility_sets = {}
        self._control_cross = None
        self._permutation_banks = {}
        self._permutation_bank_bytes = 0

    def _rows(self, index: np.ndarray) -> np.ndarray:
        """The embedding rows of ``index``, double precision."""
        return np.asarray(self.cells[index], np.float64)

    def _profile(self, index):
        """Return the exact positive per-guide cell counts in descending order."""
        return tuple(sorted(pd.Series(self._guides[index]).value_counts().tolist(), reverse=True))

    def _guide_eligibility(self, profile, half):
        """Find exact capacity-compatible guide sets for each ordered profile position."""
        from .qt.i18n import tr

        profile = tuple(int(count) for count in profile)
        if not profile or min(profile) < 1 or sum(profile) < 2 or profile != tuple(sorted(profile, reverse=True)):
            raise ValueError(tr("A guide-null profile needs descending positive cell counts totaling at least two."))
        half_number = 0 if np.array_equal(half, self._halves[0]) else 1
        if not np.array_equal(half, self._halves[half_number]):
            raise ValueError(tr("Use the reserved null or held-out NT guide bank for matched sampling."))
        positions = self._half_positions[half_number]
        sizes = self._pool_sizes[positions]
        levels = np.unique(sizes)
        eligibility = []
        for number, count in enumerate(profile):
            key = (half_number, int(np.searchsorted(levels, count)))
            if key not in self._eligibility_sets:
                self._eligibility_sets[key] = tuple(int(i) for i in positions[sizes >= count])
            candidates = self._eligibility_sets[key]
            if len(candidates) <= number:
                raise ValueError(tr("The NT guide bank cannot match cell profile {profile} without reuse or "
                                    "truncation; provide enough distinct control guides with those cell counts.")
                                 .format(profile=profile))
            eligibility.append(candidates)
        return tuple(eligibility)

    def _sample_groups(self, draw, eligibility, counts):
        """Draw distinct eligible guides and independent cell permutations for exact prefixes."""
        chosen, groups = set(), []
        for candidates, count in zip(eligibility, counts):
            guide = int(draw.choice([value for value in candidates if value not in chosen]))
            chosen.add(guide)
            groups.append(draw.permutation(self._pool_rows[guide])[:int(count)])
        return groups

    def _cross_reference_rows(self, index):
        """Compute stable per-cell reference means with bounded direct-distance blocks."""
        from scipy.spatial.distance import cdist
        from .qt.i18n import tr

        result = np.empty((len(index), 2), dtype=np.float64)
        width = max(1, min(256, 1048576 // len(self.reference.reference)))
        for start in range(0, len(index), width):
            stop = min(start + width, len(index))
            distances = cdist(self._rows(index[start:stop]), self.reference.reference, metric="sqeuclidean")
            if not np.isfinite(distances).all():
                raise ValueError(tr("Guide-null distances must be finite; repair nonfinite or overflowing embedding values."))
            result[start:stop, 0] = distances.mean(axis=1)
            np.sqrt(distances, out=distances)
            result[start:stop, 1] = distances.mean(axis=1)
        return result

    def _reference_cross_means(self, index):
        """Compute and cache reference means only for requested control cells."""
        positions = np.searchsorted(self.rest, index)
        if np.any(positions >= len(self.rest)) or not np.array_equal(self.rest[positions], index):
            return self._cross_reference_rows(index)
        if self._control_cross is None:
            self._control_cross = np.full((len(self.rest), 2), np.nan)
        missing = np.unique(positions[np.isnan(self._control_cross[positions, 0])])
        if len(missing):
            self._control_cross[missing] = self._cross_reference_rows(self.rest[missing])
        return self._control_cross[positions]

    def _prefix_distance_sums(self, left, right, left_counts, right_counts):
        """Sum exact requested distance rectangles while bounding temporary matrix memory."""
        from scipy.spatial.distance import cdist
        from .qt.i18n import tr

        a, b = self._rows(left), self._rows(right)
        result = np.empty((len(left_counts), 2), dtype=np.float64)
        carry = np.zeros((len(b), 2), dtype=np.float64)
        width = max(1, min(256, 1048576 // len(b)))
        for start in range(0, len(a), width):
            stop = min(start + width, len(a))
            squared = cdist(a[start:stop], b, metric="sqeuclidean")
            if not np.isfinite(squared).all():
                raise ValueError(tr("Guide-null distances must be finite; repair nonfinite or overflowing embedding values."))
            selected = (left_counts > start) & (left_counts <= stop)
            for metric in range(2):
                if metric:
                    np.sqrt(squared, out=squared)
                prefix = squared.cumsum(axis=0).cumsum(axis=1)
                prefix += carry[:, metric]
                result[selected, metric] = prefix[left_counts[selected] - start - 1,
                                                  right_counts[selected] - 1]
                carry[:, metric] = prefix[-1]
        return result

    def _prefix_energies(self, groups, profiles):
        """Evaluate exact profiles and retain raw component magnitudes for roundoff bounds."""
        profiles = np.asarray(profiles, dtype=np.int64)
        cross = np.zeros((len(profiles), 2), dtype=np.float64)
        within = np.zeros_like(cross)
        for number, rows in enumerate(groups):
            counts = profiles[:, number]
            prefix = self._reference_cross_means(rows).cumsum(axis=0)
            cross += prefix[counts - 1]
            within += self._prefix_distance_sums(rows, rows, counts, counts)
            for previous in range(number):
                within += 2 * self._prefix_distance_sums(
                    groups[previous], rows, profiles[:, previous], counts)
        total = profiles.sum(axis=1)[:, None]
        fixed = np.array([self.reference.within_sq, self.reference.within_eu])
        cross = 2 * cross / total
        within = within / (total * (total - 1))
        self._last_prefix_scale = np.abs(cross) + np.abs(within) + np.abs(fixed)
        return cross - within - fixed

    def _guide_permutation_bank(self, profile):
        """Fix disjoint, capacity-compatible NT blocks independently of feature values.

        Each distinct cell count defines a stratum. Eligible NT guides are
        assigned once among compatible strata, weighted by query counts.
        Strata without NT guides keep their query blocks fixed.
        Exchangeability is conditional on these counts and this allocation;
        cells never move between guide blocks. Cached rows and pair sums
        have eight-entry and conservative 64 MiB accounting limits.
        """
        profile = tuple(int(count) for count in profile)
        if profile in self._permutation_banks:
            bank = self._permutation_banks.pop(profile)
            self._permutation_banks[profile] = bank
            return bank
        available = self._half_positions[0]
        available = available[self._pool_sizes[available] >= min(profile)]
        if not len(available):
            return {"profile": profile, "supported": False, "rows": (), "strata": (),
                    "cross": np.empty((0, 2)), "pairs": {}, "cached": False, "bytes": 0}
        counts, multiplicities = np.unique(profile, return_counts=True)
        counts, multiplicities = counts[::-1], multiplicities[::-1]
        draw = np.random.default_rng(np.random.SeedSequence([self.seed, 97, len(profile), *profile]))
        available = draw.permutation(available)
        chosen = [[] for _ in counts]
        first = np.searchsorted(-counts, -self._pool_sizes[available])
        for start in np.unique(first):
            candidates = available[first == start]
            weights = multiplicities[start:].cumsum()
            allocation = start + np.searchsorted(weights, draw.random(len(candidates)) * weights[-1])
            for slot in np.unique(allocation):
                chosen[slot].extend(candidates[allocation == slot].tolist())
        rows, strata = [], []
        for count, number, positions in zip(counts, multiplicities, chosen):
            first = len(rows)
            rows.extend(draw.permutation(self._pool_rows[position])[:count].copy() for position in positions)
            strata.append({"cells": int(count), "query_count": int(number),
                           "nt_indices": tuple(range(first, len(rows)))})
        rows = tuple(rows)
        cross = np.full((len(rows), 2), np.nan)
        size = sum(row.nbytes + 320 for row in rows) + cross.nbytes + 1024 + 1024 * len(strata)
        bank = {"profile": profile, "supported": True, "rows": rows, "strata": tuple(strata),
                "cross": cross, "pairs": {}, "cached": False, "bytes": size}
        limit = getattr(self, "_guide_profile_limit", 64 * 1024 ** 2)
        while self._permutation_banks and (len(self._permutation_banks) >= 8
                                         or self._permutation_bank_bytes + size > limit):
            removed = self._permutation_banks.pop(next(iter(self._permutation_banks)))
            self._permutation_bank_bytes -= removed["bytes"]
            removed["cached"] = False
        if size <= limit:
            self._permutation_banks[profile] = bank
            self._permutation_bank_bytes += size
            bank["cached"] = True
        return bank

    def _guide_permutation_assignments(self, strata, rng):
        """Enumerate small spaces or sample the full stratified assignment space.

        Each stratum lists query block indices first, followed by NT block
        indices, and the number to select. Monte Carlo draws are independent
        uniform subsets with replacement across draws, including the observed
        assignment. Exact enumeration omits the observed assignment so the
        add-one calculation includes it exactly once. Extremely large spaces
        are reported as power-of-two bounds instead of huge decimal strings.
        """
        from itertools import combinations, product
        from math import comb, prod

        space = prod(comb(len(pool), number) for pool, number in strata)
        budget = max(1000, self.n_null)
        observed = np.concatenate([pool[:number] for pool, number in strata])
        exact = space <= budget + 1
        if exact:
            choices = [tuple(combinations(pool, number)) for pool, number in strata]
            assignments = [np.concatenate(parts) for parts in product(*choices)]
            assignments = np.asarray([row for row in assignments if not np.array_equal(row, observed)],
                                     dtype=np.int64).reshape(space - 1, len(observed))
        else:
            assignments = np.empty((budget, len(observed)), dtype=np.int64)
            offset = 0
            for pool, number in strata:
                width = max(1, 1048576 // len(pool))
                for start in range(0, budget, width):
                    stop = min(start + width, budget)
                    keys = rng.random((stop - start, len(pool)))
                    selected = np.argpartition(keys, number - 1, axis=1)[:, :number]
                    assignments[start:stop, offset:offset + number] = pool[selected]
                offset += number
        bits = space.bit_length()
        description = str(space) if bits <= 4096 else f"[2^{bits - 1},2^{bits})"
        metadata = {"permutation_space": description, "permutation_draws": len(assignments),
                    "permutation_resolution": 1 / (space if exact else budget + 1),
                    "permutation_exact": exact, "permutation_supported": True}
        return assignments, metadata

    def _guide_cell_geometry(self):
        """Cache squared NT cell distances for batched exact rectangle lookups.

        Small rectangles retain the original einsum reduction, including
        diagonal and nonfinite values. The cell matrix and guide-pair LRU
        share a 512 MiB budget; larger banks keep the bounded pairwise path.
        """
        if hasattr(self, "_guide_cell_distances"):
            return self._guide_cell_distances
        self._guide_cell_distances = None
        self._guide_cell_bytes = 0
        positions = self._half_positions[0]
        total = int(self._pool_sizes[positions].sum())
        size = 8 * total * total + 8 * len(self._pool_rows) + 512
        limit = 512 * 1024 ** 2
        if size > limit:
            return None
        cache = getattr(self, "_guide_geometry_cache", {})
        while cache and getattr(self, "_guide_geometry_bytes", 0) + size > limit:
            removed = cache.pop(next(iter(cache)))
            self._guide_geometry_bytes -= removed.nbytes + 512
            del removed
        offsets = np.full(len(self._pool_rows), -1, dtype=np.int64)
        offsets[positions] = np.r_[0, np.cumsum(self._pool_sizes[positions])[:-1]]
        rows = np.concatenate([self._pool_rows[position] for position in positions])
        distances = np.empty((total, total), dtype=np.float64)
        dimension = max(1, self.reference.reference.shape[1])
        embedded = self._rows(rows) if total * dimension <= 1048576 else None
        width = max(1, 1048576 // dimension)
        with np.errstate(over="ignore", invalid="ignore"):
            for row in range(total):
                a = embedded[row:row + 1] if embedded is not None else self._rows(rows[row:row + 1])
                for start in range(row, total, width):
                    stop = min(start + width, total)
                    b = embedded[start:stop] if embedded is not None else self._rows(rows[start:stop])
                    differences = a[None, :, None, :] - b[None, None, :, :]
                    squared = np.einsum("bijd,bijd->bij", differences, differences)[0, 0]
                    distances[row, start:stop] = squared
                    distances[start:stop, row] = squared
        self._guide_cell_offsets = offsets
        self._guide_cell_size = total
        self._guide_cell_bytes = size
        self._guide_cell_distances = distances
        return distances

    def _guide_distance_geometry(self, left, right, prefix):
        """Cache stable NT cell distances across profiles within a 512 MiB LRU.

        The direct-subtraction and cdist kernels retain separate entries so
        sampled rectangles use their original arithmetic. Full-guide work
        is tiled, and oversized entries fall back to the sampled reducer.
        Nonfinite unused cells are checked only after sampling a rectangle.
        """
        from scipy.spatial.distance import cdist

        reverse = left > right
        left, right = min(left, right), max(left, right)
        key = (left, right, prefix)
        if not hasattr(self, "_guide_geometry_cache"):
            self._guide_geometry_cache = {}
            self._guide_geometry_bytes = 0
        cache = self._guide_geometry_cache
        if key in cache:
            distances = cache.pop(key)
            cache[key] = distances
            return distances.transpose(0, 2, 1) if reverse else distances
        left_rows, right_rows = self._pool_rows[left], self._pool_rows[right]
        size = 16 * len(left_rows) * len(right_rows) + 512
        limit = getattr(self, "_guide_geometry_limit",
                        512 * 1024 ** 2 - getattr(self, "_guide_cell_bytes", 0))
        if size > limit:
            return None
        while cache and self._guide_geometry_bytes + size > limit:
            removed = cache.pop(next(iter(cache)))
            self._guide_geometry_bytes -= removed.nbytes + 512
            del removed
        distances = np.empty((2, len(left_rows), len(right_rows)), dtype=np.float64)
        dimension = max(1, self.reference.reference.shape[1])
        right_width = max(1, min(len(right_rows), 1048576 // dimension))
        left_width = max(1, min(len(left_rows), 1048576 // (right_width * dimension)))
        with np.errstate(over="ignore", invalid="ignore"):
            for right_start in range(0, len(right_rows), right_width):
                right_stop = min(right_start + right_width, len(right_rows))
                b = self._rows(right_rows[right_start:right_stop])
                for left_start in range(0, len(left_rows), left_width):
                    left_stop = min(left_start + left_width, len(left_rows))
                    a = self._rows(left_rows[left_start:left_stop])
                    if prefix:
                        squared = cdist(a, b, metric="sqeuclidean")
                    else:
                        differences = a[None, :, None, :] - b[None, None, :, :]
                        squared = np.einsum("bijd,bijd->bij", differences, differences)[0]
                    distances[0, left_start:left_stop, right_start:right_stop] = squared
                    np.sqrt(squared, out=distances[1, left_start:left_stop, right_start:right_stop])
        cache[key] = distances
        self._guide_geometry_bytes += size
        return distances.transpose(0, 2, 1) if reverse else distances

    def _guide_cached_pair_sums(self, left, right, left_positions, right_positions, prefix):
        """Reduce sampled cached NT distances in the original cell order and precision."""
        from .qt.i18n import tr

        distances = self._guide_distance_geometry(left, right, prefix)
        if distances is None:
            return None
        if not prefix:
            selected = np.ascontiguousarray(distances[:, left_positions[:, None], right_positions[None, :]])
            if not np.isfinite(selected[0]).all():
                raise ValueError(tr("Guide-null distances must be finite; repair nonfinite or overflowing embedding values."))
            return selected.sum(axis=(1, 2))
        carry = np.zeros((len(right_positions), 2), dtype=np.float64)
        width = max(1, min(256, 1048576 // len(right_positions)))
        for start in range(0, len(left_positions), width):
            selected = np.ascontiguousarray(
                distances[:, left_positions[start:start + width, None], right_positions[None, :]])
            if not np.isfinite(selected[0]).all():
                raise ValueError(tr("Guide-null distances must be finite; repair nonfinite or overflowing embedding values."))
            for metric in range(2):
                cumulative = selected[metric].cumsum(axis=0).cumsum(axis=1)
                cumulative += carry[:, metric]
                carry[:, metric] = cumulative[-1]
        return carry[-1]

    def _guide_pair_cache(self, bank, count):
        """Reserve a compact pair table inside the existing 64 MiB profile budget."""
        if "pair_values" in bank:
            return bank["pair_values"]
        size = 16 * count * count + 512
        if (not bank["cached"] or bank["pairs"] or count * count > 100000
                or self._permutation_bank_bytes + size > getattr(self, "_guide_profile_limit", 64 * 1024 ** 2)):
            return None
        values = np.full((count, count, 2), np.nan, dtype=np.float64)
        bank["pair_values"] = values
        bank["bytes"] += size
        self._permutation_bank_bytes += size
        return values

    def _guide_pair_sums(self, groups, pairs, bank, query_count, local):
        """Compute only requested guide-pair sums using bounded direct subtraction.

        Matched NT rectangles share cell geometry and batch reductions.
        Query rectangles use direct cdist differences; large rectangles keep
        their original prefix reducer. Compact profile tables and sparse
        fallback sums share the existing 64 MiB accounting budget.
        """
        from scipy.spatial.distance import cdist
        from .qt.i18n import tr

        total = len(groups)
        result = np.empty((len(pairs), 2), dtype=np.float64)
        left_ids, right_ids = np.divmod(np.asarray(pairs, dtype=np.int64), total)
        nt_pairs = left_ids >= query_count
        pending = np.ones(len(pairs), dtype=bool)
        pair_values = self._guide_pair_cache(bank, total - query_count)
        if pair_values is not None:
            numbers = np.flatnonzero(nt_pairs)
            values = pair_values[left_ids[numbers] - query_count, right_ids[numbers] - query_count]
            ready = ~np.isnan(values[:, 0])
            result[numbers[ready]] = values[ready]
            pending[numbers[ready]] = False
            numbers = np.flatnonzero(~nt_pairs)
        else:
            numbers = np.arange(len(pairs))
        for number in numbers:
            left, right = left_ids[number], right_ids[number]
            value = (bank["pairs"].get((int(left - query_count), int(right - query_count)))
                     if left >= query_count else local.get(int(pairs[number])))
            if value is None:
                continue
            result[number] = value
            pending[number] = False
        counts = np.asarray([len(rows) for rows in groups], dtype=np.int64)
        numbers = np.flatnonzero(pending)
        shapes = np.column_stack((counts[left_ids[numbers]], counts[right_ids[numbers]]))
        distinct, inverse = np.unique(shapes, axis=0, return_inverse=True)
        missing = {}
        for slot, shape in enumerate(distinct):
            selected = numbers[inverse == slot]
            missing[tuple(shape)] = np.column_stack((selected, left_ids[selected], right_ids[selected]))
        dimension = self.reference.reference.shape[1]
        geometry = {}
        if any(left >= query_count for requests in missing.values() for _, left, _ in requests):
            pool_positions = self._pools.index.get_indexer(
                self._guides[[rows[0] for rows in groups[query_count:]]])
            for number, (rows, position) in enumerate(zip(groups[query_count:], pool_positions), query_count):
                full = self._pool_rows[position]
                indices = np.searchsorted(full, rows)
                assert position >= 0 and np.array_equal(full[indices], rows)
                geometry[number] = (int(position), indices)
        cell_distances = None
        if any(left_count * right_count * dimension <= 1048576
               and any(left >= query_count for _, left, _ in requests)
               for (left_count, right_count), requests in missing.items()):
            cell_distances = self._guide_cell_geometry()
        cell_indices = None
        if cell_distances is not None and geometry:
            longest = max(len(indices) for _, indices in geometry.values())
            if total * longest <= 1048576:
                cell_indices = np.empty((total, longest), dtype=np.int64)
                for number, (position, indices) in geometry.items():
                    cell_indices[number, :len(indices)] = indices + self._guide_cell_offsets[position]
        for (left_count, right_count), requests in missing.items():
            if cell_distances is not None and left_count * right_count * dimension <= 1048576:
                retained = requests[requests[:, 1] >= query_count]
                width = max(1, 1048576 // (left_count * right_count))
                for start in range(0, len(retained), width):
                    selected = retained[start:start + width]
                    if cell_indices is not None:
                        left_rows = cell_indices[selected[:, 1], :left_count]
                        right_rows = cell_indices[selected[:, 2], :right_count]
                    else:
                        left_rows = np.stack([geometry[left][1] + self._guide_cell_offsets[geometry[left][0]]
                                              for _, left, _ in selected])
                        right_rows = np.stack([geometry[right][1] + self._guide_cell_offsets[geometry[right][0]]
                                               for _, _, right in selected])
                    squared = cell_distances[left_rows[:, :, None], right_rows[:, None, :]]
                    if not np.isfinite(squared).all():
                        raise ValueError(tr("Guide-null distances must be finite; repair nonfinite or overflowing embedding values."))
                    values = np.empty((len(selected), 2), dtype=np.float64)
                    values[:, 0] = squared.sum(axis=(1, 2))
                    np.sqrt(squared, out=squared)
                    values[:, 1] = squared.sum(axis=(1, 2))
                    result[selected[:, 0]] = values
                    if pair_values is not None:
                        pair_values[selected[:, 1] - query_count, selected[:, 2] - query_count] = values
                    elif bank["cached"]:
                        for (_, left, right), value in zip(selected, values):
                            if (len(bank["pairs"]) < 100000
                                    and self._permutation_bank_bytes + 320 <= getattr(self, "_guide_profile_limit", 64 * 1024 ** 2)):
                                bank["pairs"][(left - query_count, right - query_count)] = (float(value[0]), float(value[1]))
                                bank["bytes"] += 320
                                self._permutation_bank_bytes += 320
                requests = requests[requests[:, 1] < query_count]
            uncached = []
            for number, left, right in requests:
                value = None
                if left >= query_count:
                    left_guide, left_positions = geometry[left]
                    right_guide, right_positions = geometry[right]
                    value = self._guide_cached_pair_sums(
                        left_guide, right_guide, left_positions, right_positions,
                        left_count * right_count * dimension > 1048576)
                if value is None:
                    uncached.append((number, left, right))
                    continue
                result[number] = value
                if pair_values is not None:
                    pair_values[left - query_count, right - query_count] = value
                elif (bank["cached"] and len(bank["pairs"]) < 100000
                        and self._permutation_bank_bytes + 320 <= getattr(self, "_guide_profile_limit", 64 * 1024 ** 2)):
                    bank["pairs"][(left - query_count, right - query_count)] = (float(value[0]), float(value[1]))
                    bank["bytes"] += 320
                    self._permutation_bank_bytes += 320
            requests = uncached
            width = max(1, 1048576 // max(1, left_count * right_count * dimension))
            for start in range(0, len(requests), width):
                selected = requests[start:start + width]
                if left_count * right_count * dimension > 1048576:
                    values = np.array([self._prefix_distance_sums(
                        groups[left], groups[right], np.array([left_count]), np.array([right_count]))[0]
                        for _, left, right in selected])
                else:
                    squared = np.empty((len(selected), left_count, right_count), dtype=np.float64)
                    for position, (_, left, right) in enumerate(selected):
                        a, b = self._rows(groups[left]), self._rows(groups[right])
                        if left < query_count:
                            squared[position] = cdist(a, b, metric="sqeuclidean")
                        else:
                            differences = a[None, :, None, :] - b[None, None, :, :]
                            squared[position] = np.einsum("bijd,bijd->bij", differences, differences)[0]
                    if not np.isfinite(squared).all():
                        raise ValueError(tr("Guide-null distances must be finite; repair nonfinite or overflowing embedding values."))
                    values = np.empty((len(selected), 2))
                    values[:, 0] = squared.sum(axis=(1, 2))
                    np.sqrt(squared, out=squared)
                    values[:, 1] = squared.sum(axis=(1, 2))
                for (number, left, right), value in zip(selected, values):
                    result[number] = value
                    retained = (float(value[0]), float(value[1]))
                    if left >= query_count:
                        if pair_values is not None:
                            pair_values[left - query_count, right - query_count] = value
                        elif (bank["cached"] and len(bank["pairs"]) < 100000
                                and self._permutation_bank_bytes + 320 <= getattr(self, "_guide_profile_limit", 64 * 1024 ** 2)):
                            bank["pairs"][(left - query_count, right - query_count)] = retained
                            bank["bytes"] += 320
                            self._permutation_bank_bytes += 320
                    elif len(local) < 100000:
                        local[left * total + right] = retained
        return result

    def _guide_assignment_energies(self, groups, assignments, bank):
        """Evaluate whole-guide selections from only the requested guide-pair sums."""
        query_count = len(groups) - len(bank["rows"])
        query_rows = np.concatenate(groups[:query_count])
        starts = np.r_[0, np.cumsum([len(row) for row in groups[:query_count]])[:-1]]
        query_cross = np.add.reduceat(self._reference_cross_means(query_rows), starts, axis=0)
        selected_nt = np.unique(assignments[assignments >= query_count] - query_count)
        missing = selected_nt[np.isnan(bank["cross"][selected_nt, 0])]
        if len(missing):
            nt_rows = [bank["rows"][number] for number in missing]
            nt_starts = np.r_[0, np.cumsum([len(row) for row in nt_rows])[:-1]]
            bank["cross"][missing] = np.add.reduceat(
                self._reference_cross_means(np.concatenate(nt_rows)), nt_starts, axis=0)
        cross = np.vstack([query_cross, bank["cross"]])
        counts = np.array([len(rows) for rows in groups], dtype=np.int64)
        selected_count = assignments.shape[1]
        left, right = np.triu_indices(selected_count)
        weights = np.where(left == right, 1, 2)
        values = np.empty((len(assignments), 2), dtype=np.float64)
        scales = np.empty_like(values)
        fixed = np.array([self.reference.within_sq, self.reference.within_eu])
        width = max(1, 1048576 // max(1, len(left)))
        local = {}
        for start in range(0, len(assignments), width):
            stop = min(start + width, len(assignments))
            selected = assignments[start:stop]
            a, b = selected[:, left], selected[:, right]
            encoded = np.minimum(a, b) * len(groups) + np.maximum(a, b)
            needed, inverse = np.unique(encoded, return_inverse=True)
            sums = self._guide_pair_sums(groups, needed, bank, query_count, local)
            within = (sums[inverse].reshape(len(selected), len(left), 2) * weights[None, :, None]).sum(axis=1)
            cells = counts[selected].sum(axis=1)[:, None]
            between = 2 * cross[selected].sum(axis=1) / cells
            within /= cells * (cells - 1)
            values[start:stop] = between - within - fixed
            scales[start:stop] = np.abs(between) + np.abs(within) + np.abs(fixed)
        return values, scales

    def _guide_permutation_plan(self, index, rng):
        """Prepare one query and consume its assignment draws on the calling thread."""
        codes, names = pd.factorize(self._guides[index], sort=True)
        query = [np.asarray(index)[codes == number] for number in range(len(names))]
        query.sort(key=len, reverse=True)
        profile = tuple(len(rows) for rows in query)
        bank = self._guide_permutation_bank(profile)
        if not bank["supported"]:
            metadata = {"permutation_space": "1", "permutation_draws": 0,
                "permutation_resolution": 1.0, "permutation_exact": True,
                "permutation_supported": False, "matched_controls": 0, "stratum_counts": ()}
            return {"index": index, "query": tuple(query), "profile": profile,
                    "assignments": None, "metadata": metadata}
        strata = tuple((np.r_[np.flatnonzero(np.asarray(profile) == item["cells"]),
                              np.asarray(item["nt_indices"], dtype=np.int64) + len(query)], item["query_count"])
                       for item in bank["strata"])
        assignments, metadata = self._guide_permutation_assignments(strata, rng)
        return {"index": index, "query": tuple(query), "profile": profile,
                "assignments": assignments, "metadata": metadata}

    def _guide_evaluate_plan(self, plan):
        """Evaluate a prepared query using private caches without consuming permutation draws."""
        from .qt.i18n import tr

        index, query = plan["index"], plan["query"]
        metadata = dict(plan["metadata"])
        if not metadata["permutation_supported"]:
            observed = self._prefix_energies([index], [[len(index)]])[0]
            return observed, np.ones(2), metadata
        bank = self._guide_permutation_bank(plan["profile"])
        assignments = plan["assignments"]
        selections = np.vstack([np.arange(len(query)), assignments])
        values, scales = self._guide_assignment_energies(tuple(query) + bank["rows"], selections, bank)
        if not np.isfinite(values).all():
            raise ValueError(tr("Guide-null statistics must be finite; repair the embedding before scoring."))
        operations = 4 * (len(self.reference.reference) + len(index) + len(query) ** 2
                          + self.reference.reference.shape[1]) + 8
        error = operations * np.finfo(np.float64).eps
        gamma = error / (1 - error)
        tolerance = gamma * (scales[1:] + scales[0])
        pvalues = (1 + (values[1:] >= values[0] - tolerance).sum(axis=0)) / (1 + len(assignments))
        metadata["matched_controls"] = len(bank["rows"])
        metadata["stratum_counts"] = tuple((item["cells"], item["query_count"], len(item["nt_indices"]))
                                            for item in bank["strata"])
        return values[0], pvalues, metadata

    def _guide_permutation_test(self, index, rng):
        """Test one exact post-cap profile by serial planning and evaluation."""
        return self._guide_evaluate_plan(self._guide_permutation_plan(index, rng))

    def _guide_worker_count(self, job_count):
        """Bound outer scoring threads by job count, CPU availability and actual BLAS limits."""
        import os

        if job_count < 32:
            return 1
        if int(getattr(self, "workers", 0) or 0) > 0:
            return int(self.workers)
        try:
            from threadpoolctl import threadpool_info
        except ImportError:
            return 1
        native = min((int(pool["num_threads"]) for pool in threadpool_info()
                      if pool.get("user_api") == "blas" and int(pool.get("num_threads") or 0) > 0), default=1)
        try:
            available = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            available = os.cpu_count() or 1
        return max(1, min(4, available, native))

    def _guide_context(self, geometry_limit, profile_limit):
        """Share read-only inputs while giving a planner or worker independent bounded caches."""
        context = object.__new__(type(self))
        context.__dict__.update(self.__dict__)
        context._permutation_banks = {}
        context._permutation_bank_bytes = 0
        context._guide_geometry_cache = {}
        context._guide_geometry_bytes = 0
        context._eligibility_sets = {}
        context._control_cross = None
        context._nulls = {}
        context.__dict__.pop("_last_prefix_scale", None)
        context._guide_geometry_limit = int(geometry_limit)
        context._guide_profile_limit = int(profile_limit)
        return context

    def _guide_run_plans(self, jobs, rng, job_count):
        """Yield ordered tagged results with main-thread planning and at most eight futures.

        Jobs yield a caller-owned tag and cell indices. Parent caches retain
        their reservations; one independent planner and the workers divide
        the remaining profile budget. Only workers reserve the remaining
        geometry budget, sharing the parent's dense NT matrix without writes.
        Shared guide-index lookup state is initialized before concurrent reads.
        """
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        import threading

        workers = self._guide_worker_count(job_count)
        if workers <= 1:
            for tag, index in jobs:
                yield tag, len(index), self._guide_permutation_test(index, rng)
            return
        self._guide_cell_geometry()
        self._pools.index.get_indexer(self._halves[0])
        remaining_geometry = max(0, getattr(self, "_guide_geometry_limit",
                                           512 * 1024 ** 2 - self._guide_cell_bytes)
                                 - getattr(self, "_guide_geometry_bytes", 0))
        remaining_profiles = max(0, getattr(self, "_guide_profile_limit", 64 * 1024 ** 2)
                                 - self._permutation_bank_bytes)
        geometry_limit = remaining_geometry // workers
        profile_limit = remaining_profiles // (workers + 1)
        planner = self._guide_context(0, profile_limit)
        local = threading.local()

        def initialize():
            """Create one cache-isolated context per executor thread."""
            local.context = self._guide_context(geometry_limit, profile_limit)

        def evaluate(plan):
            """Evaluate one already sampled plan in this thread's private context."""
            return local.context._guide_evaluate_plan(plan)

        pending = deque()
        iterator = iter(jobs)
        executor = ThreadPoolExecutor(max_workers=workers, initializer=initialize)
        try:
            exhausted = False
            while pending or not exhausted:
                while len(pending) < 8 and not exhausted:
                    try:
                        tag, index = next(iterator)
                    except StopIteration:
                        exhausted = True
                        break
                    plan = planner._guide_permutation_plan(index, rng)
                    pending.append((tag, len(index), executor.submit(evaluate, plan)))
                if pending:
                    tag, count, future = pending.popleft()
                    yield tag, count, future.result()
        finally:
            for _tag, _count, future in pending:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)

    def null(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """The null and held-out E-statistics of ``n``-cell control pseudo-genes.

        :param n: the pseudo-genes' cell count.
        :returns: ``(null, holdout)``, each ``draws x 2`` (squared Euclidean,
            Euclidean).

        In guide-null mode this diagnostic mixes the exact guide-count
        profiles obtained by capping eligible real genes to ``n`` cells.
        It uses NT-only pseudo-genes for effect-size diagnostics, with
        ``default_rng(seed + 11 + n)`` and ``default_rng(seed + 12 + n)``.
        Gene p-values instead use query-inclusive whole-guide permutations
        at their exact observed profiles and do not use these arrays.
        """
        if n not in self._nulls and self.mode == "guide_null":
            from .qt.i18n import tr

            if not isinstance(n, (int, np.integer)) or n < 2:
                raise ValueError(tr("A diagnostic guide-null draw needs an integer cell count of at least two."))
            eligible = [index for index in self.genes.values if len(index) >= n]
            if not eligible:
                raise ValueError(tr("No real gene has {cells} cells for the diagnostic null; choose a supported cell count.")
                                 .format(cells=n))
            sets = []
            for offset, half in ((11, self._halves[0]), (12, self._halves[1])):
                draw = np.random.default_rng(self.seed + offset + n)
                count = self.n_null if offset == 11 else self.n_holdout
                values = np.empty((count, 2), dtype=np.float64)
                for number in range(count):
                    gene = eligible[int(draw.integers(len(eligible)))]
                    selected = gene if len(gene) == n else draw.choice(gene, n, replace=False)
                    index = self._pseudo_gene(draw, half, self._profile(selected))
                    values[number] = self._prefix_energies([index], [[n]])[0]
                sets.append(values)
            if len(self._nulls) >= 16:
                self._nulls.pop(next(iter(self._nulls)))
            self._nulls[n] = (sets[0], sets[1])
        if n not in self._nulls:
            draw = np.random.default_rng(self.seed + 1 + n)
            null = np.array([self.reference.energy(self._rows(draw.choice(self.rest, n, replace=False)))
                             for _ in range(self.n_null)])
            draw = np.random.default_rng(self.seed + 2 + n)
            hold = np.array([self.reference.energy(self._rows(draw.choice(self.rest, n, replace=False)))
                             for _ in range(self.n_holdout)])
            self._nulls[n] = (null, hold)
        return self._nulls[n]

    def _pseudo_gene(self, draw: np.random.Generator, half: np.ndarray, profile: Tuple[int, ...]) -> np.ndarray:
        """Sample every exact profile count from a distinct eligible control guide."""
        eligibility = self._guide_eligibility(profile, half)
        return np.concatenate(self._sample_groups(draw, eligibility, profile))

    def _score_guides(self, n, subsample_seed):
        """Score whole-guide permutations and retain finite-denominator control diagnostics."""
        import warnings
        from .qt.i18n import tr

        if n is not None and (not isinstance(n, (int, np.integer)) or n < 2):
            raise ValueError(tr("Guide-null scoring needs an integer cell cap of at least two, or None for all cells."))
        draw = np.random.default_rng(self.seed + 100 + int(subsample_seed))
        heldout_names = set(self._halves[1])
        items = [(name, index, True) for name, index in self.genes.items()]
        items.extend((f"NTguide_{name}", index, False) for name, index in self.control_guides.items()
                     if name in heldout_names)
        permute = np.random.default_rng(self.seed + 300 + int(subsample_seed))
        rows, row_pvalues, metadata, gene_profiles, gene_flags = [], [], [], [], []

        def gene_jobs():
            """Apply caps and retain real-gene profiles in the original scoring order."""
            for name, index, is_gene in items:
                if n is not None and len(index) > n:
                    index = draw.choice(index, n, replace=False)
                if len(index) < 2 or is_gene and len(index) < self.min_cells:
                    continue
                if is_gene:
                    gene_profiles.append(self._profile(index))
                yield (name, is_gene), index

        for (name, is_gene), count, result in self._guide_run_plans(gene_jobs(), permute, len(items)):
            values, pvalues, details = result
            if not is_gene and not details["permutation_supported"]:
                pvalues = np.full(2, np.nan)
            rows.append((name, count, values[0], values[1]))
            row_pvalues.append(pvalues)
            metadata.append(details)
            gene_flags.append(is_gene)
        if not gene_profiles:
            raise ValueError(tr("No gene has enough cells for guide-null scoring; provide genes meeting min_cells."))
        is_gene = np.asarray(gene_flags, dtype=bool)
        supported = np.array([item["permutation_supported"] for item in metadata], dtype=bool)
        resolutions = np.array([item["permutation_resolution"] for item in metadata])
        unsupported_genes = int((is_gene & ~supported).sum())
        unscored = int((~is_gene & ~supported).sum())
        low_resolution = supported & (resolutions >= 0.05)
        if unsupported_genes:
            warnings.warn(tr(
                "P-values default to one for {count} genes whose exact guide profiles lack matched NT controls; "
                "provide more eligible control guides.").format(count=unsupported_genes),
                UserWarning, stacklevel=2)
        if low_resolution.any():
            warnings.warn(tr(
                "Whole-guide permutation resolution cannot attain p < 0.05 for {count} scored rows "
                "(minimum attainable p {minimum:.6g} to {maximum:.6g}); see permutation_resolution "
                "and provide more independent matched NT guides.")
                .format(count=int(low_resolution.sum()), minimum=float(resolutions[low_resolution].min()),
                        maximum=float(resolutions[low_resolution].max())),
                UserWarning, stacklevel=2)
        if unscored:
            warnings.warn(tr(
                "P-values are unavailable for {count} held-out NT guides with unsupported cell counts; "
                "their statistics remain visible. Provide matched control guides for those diagnostics.")
                .format(count=unscored), UserWarning, stacklevel=2)
        draw = np.random.default_rng(self.seed + 200 + int(subsample_seed))
        held_pvalues = np.full((self.n_holdout, 2), np.nan)
        held_low_resolution = 0

        def heldout_jobs():
            """Preserve profile draws, unsupported skips and held-out guide sampling order."""
            for number in range(self.n_holdout):
                profile = gene_profiles[int(draw.integers(len(gene_profiles)))]
                try:
                    self._guide_eligibility(profile, self._halves[1])
                except ValueError:
                    continue
                index = self._pseudo_gene(draw, self._halves[1], profile)
                yield number, index

        for number, _count, result in self._guide_run_plans(heldout_jobs(), permute, self.n_holdout):
            _, pvalues, details = result
            if details["permutation_supported"]:
                held_pvalues[number] = pvalues
                held_low_resolution += details["permutation_resolution"] >= 0.05
        held_supported = np.isfinite(held_pvalues[:, 0])
        held_unscored = int((~held_supported).sum())
        if held_unscored:
            warnings.warn(tr(
                "P-values are unavailable for {count} held-out pseudo-genes with unsupported guide profiles; "
                "provide matched held-out controls.").format(count=held_unscored),
                UserWarning, stacklevel=2)
        row_pvalues = np.asarray(row_pvalues)
        table = pd.DataFrame(rows, columns=["gene", "cells", "e_sqeuclidean", "e_euclidean"])
        for key in ("permutation_space", "permutation_draws", "permutation_resolution",
                    "permutation_exact", "permutation_supported"):
            table[key] = [item[key] for item in metadata]
        null_cells = int(np.median(table.loc[is_gene, "cells"]))
        summary = []
        for number, metric in enumerate(ETEST_METRICS):
            column = f"e_{metric}"
            table[f"p_{column}"] = row_pvalues[:, number]
            table.loc[is_gene, f"q_{column}"] = _bh(table.loc[is_gene, f"p_{column}"])
            q = table.loc[is_gene, f"q_{column}"]
            held = (100 * float((held_pvalues[held_supported, number] < 0.05).mean())
                    if held_supported.any() else float("nan"))
            nt_p = row_pvalues[~is_gene, number]
            nt_p = nt_p[np.isfinite(nt_p)]
            summary.append({
                "n": "all" if n is None else str(n), "seed": int(subsample_seed), "distance": metric,
                "genes": int(is_gene.sum()), "hits_q05": int((q < 0.05).sum()),
                "hit_pct": 100 * float((q < 0.05).mean()), "nt_pseudo_p05_pct": held,
                "nt_guide_p05_pct": 100 * float((nt_p < 0.05).mean()) if len(nt_p) else float("nan"),
                "nt_guides": int((~is_gene).sum()),
                "nt_guides_scored": len(nt_p), "nt_guides_unscored": unscored,
                "genes_unsupported": unsupported_genes,
                "genes_low_resolution": int((is_gene & low_resolution).sum()),
                "nt_guides_low_resolution": int((~is_gene & low_resolution).sum()),
                "nt_pseudo_scored": int(held_supported.sum()), "nt_pseudo_unscored": held_unscored,
                "nt_pseudo_low_resolution": int(held_low_resolution),
                "genes_p05_pct": 100 * float((table.loc[is_gene, f"p_{column}"] < 0.05).mean()),
                "null_cells": null_cells})
        return {"table": table, "summary": summary}

    def _permutation_p(self, x: np.ndarray, observed: Tuple[float, float],
                       rng: np.random.Generator) -> Tuple[float, float]:
        """scPerturb's E-test p of one gene by permuting the pooled labels."""
        pooled = np.vstack([x, self.reference.reference])
        squared = _squared_distances(pooled, pooled)
        np.fill_diagonal(squared, 0.0)
        roots = np.sqrt(squared)
        n, total = len(x), len(pooled)
        exceed = np.zeros(2)
        for _ in range(self.permutations):
            order = rng.permutation(total)
            a, b = order[:n], order[n:]
            values = []
            for matrix in (squared, roots):
                cross = matrix[np.ix_(a, b)].mean()
                within_a = matrix[np.ix_(a, a)].sum() / (n * (n - 1))
                within_b = matrix[np.ix_(b, b)].sum() / ((total - n) * (total - n - 1))
                values.append(2 * cross - within_a - within_b)
            exceed += np.asarray(values) >= np.asarray(observed)
        return tuple((1 + exceed) / (1 + self.permutations))

    def score(self, n: Optional[int] = None, subsample_seed: int = 0) -> Dict[str, Any]:
        """E-statistics, p and q of every gene and control guide at a cap of ``n`` cells.

        :param n: the cells-per-gene cap; None keeps every cell.
        :param subsample_seed: the subsampling seed.
        :returns: ``{"table", "summary"}``: ``table`` has ``gene``, ``cells``,
            ``e_sqeuclidean``, ``e_euclidean`` and, per metric, ``p_*`` and
            (genes only, BH over genes) ``q_*``; control guides are rows
            named ``NTguide_<guide>``. ``summary`` has one row per metric:
            genes, hits at q < 0.05, the held-out pseudo-genes' and control
            guides' shares at p < 0.05.

        Guide-null p-values permute intact query and NT guide blocks within
        exact cell-count strata; only held-out NT guides appear as diagnostic
        rows. Its held-out pseudo-genes follow the frequency of profiles
        among scored genes. The table adds ``permutation_space`` (decimal
        string, or power-of-two bounds for huge spaces), ``permutation_draws``,
        ``permutation_resolution``, ``permutation_exact`` and
        ``permutation_supported``. Exact enumeration excludes the observed
        assignment from the draw count and adds it once to the denominator.
        Unsupported genes retain p=1; unsupported optional diagnostics retain
        NaN. Summary counts identify unsupported and coarse-resolution rows,
        and false-positive diagnostic percentages use only finite p-values.
        """
        if self.mode == "guide_null":
            return self._score_guides(n, subsample_seed)
        null_cells = int(np.median(self.genes.map(len))) if n is None else int(n)
        null, hold = self.null(null_cells) if self.mode != "permutation" else (None, None)
        draw = np.random.default_rng(self.seed + 100 + int(subsample_seed))
        permute = np.random.default_rng(self.seed + 3)
        rows, pvalues = [], []
        for name, index in list(self.genes.items()) + [
                (f"NTguide_{g}", ix) for g, ix in self.control_guides.items()]:
            control_row = name.startswith("NTguide_")
            if n is not None and len(index) > n:
                index = draw.choice(index, n, replace=False)
            if not control_row and len(index) < self.min_cells:
                continue
            x = self._rows(index)
            values = self.reference.energy(x)
            rows.append((name, len(index), values[0], values[1]))
            if self.mode == "permutation":
                pvalues.append(self._permutation_p(x, values, permute))
        table = pd.DataFrame(rows, columns=["gene", "cells", "e_sqeuclidean", "e_euclidean"])
        is_gene = ~table["gene"].str.startswith("NTguide_")
        summary = []
        for j, metric in enumerate(ETEST_METRICS):
            column = f"e_{metric}"
            if self.mode != "permutation":
                table[f"p_{column}"] = _upper_p(null[:, j], table[column].to_numpy())
                held = 100 * float((_upper_p(null[:, j], hold[:, j]) < 0.05).mean())
            else:
                table[f"p_{column}"] = [p[j] for p in pvalues]
                held = float("nan")
            table.loc[is_gene, f"q_{column}"] = _bh(table.loc[is_gene, f"p_{column}"])
            q = table.loc[is_gene, f"q_{column}"]
            summary.append({
                "n": "all" if n is None else str(n), "seed": int(subsample_seed), "distance": metric,
                "genes": int(is_gene.sum()), "hits_q05": int((q < 0.05).sum()),
                "hit_pct": 100 * float((q < 0.05).mean()),
                "nt_pseudo_p05_pct": held,
                "nt_guide_p05_pct": 100 * float((table.loc[~is_gene, f"p_{column}"] < 0.05).mean()),
                "nt_guides": int((~is_gene).sum()),
                "genes_p05_pct": 100 * float((table.loc[is_gene, f"p_{column}"] < 0.05).mean()),
                "null_cells": null_cells})
        return {"table": table, "summary": summary}


def energy_distance_test(cells: np.ndarray, labels: Sequence, control: str = "nontargeting",
                         n_ref: int = 2000, n_null: int = 1000, seed: int = 0, *,
                         guides: Optional[Sequence] = None, n_cells: Optional[int] = None,
                         subsample_seed: int = 0, **options) -> Dict[str, Any]:
    """Per-gene E-distance and E-test against non-targeting cells.

    :param cells: the per-cell aligned embedding, cells by dimensions.
    :param labels: each cell's gene; control cells start with ``control``.
    :param control: the control prefix.
    :param n_ref: control cells in the fixed reference.
    :param n_null: control pseudo-genes in the null.
    :param seed: the base seed (see :class:`EnergyTest`).
    :param guides: each cell's guide, for the control-guide rows; the
        labels when None.
    :param n_cells: the cells-per-gene cap; None keeps every cell.
    :param subsample_seed: the subsampling seed.
    :param options: the other :class:`EnergyTest` options.
    :returns: :meth:`EnergyTest.score`.
    """
    test = EnergyTest(cells, labels, labels if guides is None else guides, control=control,
                      n_ref=n_ref, n_null=n_null, seed=seed, **options)
    return test.score(n_cells, subsample_seed)


def subsample_power(cells: np.ndarray, labels: Sequence, ns: Sequence[Optional[int]],
                    seeds: Sequence[int], scorer=None, **options) -> Dict[str, Any]:
    """A cells-per-gene power curve.

    :param cells: the per-cell aligned embedding.
    :param labels: each cell's gene.
    :param ns: the caps; None is every cell, scored once with the first seed.
    :param seeds: the subsampling seeds.
    :param scorer: ``scorer(n, seed)`` returning ``{"table", "summary"}``;
        an :class:`EnergyTest` built from ``cells``, ``labels`` and
        ``options`` when None.
    :param options: :class:`EnergyTest` options (``guides`` included).
    :returns: ``{"tables": {(n, seed): table}, "hits": frame}``, the hits
        table holding every summary row in loop order.
    """
    if scorer is None:
        guides = options.pop("guides", None)
        test = EnergyTest(cells, labels, labels if guides is None else guides, **options)
        scorer = test.score
    tables, hits = {}, []
    for n in ns:
        for seed in (list(seeds)[:1] if n is None else list(seeds)):
            result = scorer(n, seed)
            tables[("all" if n is None else str(n), int(seed))] = result["table"]
            hits.extend(result["summary"])
    return {"tables": tables, "hits": pd.DataFrame(hits)}


def _median_rows(embedding: np.ndarray, keys: np.ndarray) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Per-key medians of the embedding rows, keys in sorted order."""
    frame = pd.DataFrame({"key": keys})
    names, medians, counts = [], [], []
    for key, group in frame.groupby("key"):
        medians.append(np.median(embedding[group.index.to_numpy(), :], axis=0))
        names.append(key)
        counts.append(len(group))
    return names, np.vstack(medians), np.asarray(counts)


def subsample_profiles(embedding: np.ndarray, labels: Sequence, guides: Sequence, n: int, seed: int,
                       *, control: str = "nontargeting", min_cells: int = 10
                       ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Gene and guide medians from at most ``n`` cells per targeting gene.

    :param embedding: the per-cell aligned embedding.
    :param labels: each cell's gene; control cells start with ``control``
        and every control cell is kept.
    :param guides: each cell's guide.
    :param n: the cap.
    :param seed: picks with ``default_rng(1000 * n + seed)``, genes in
        sorted order.
    :param control: the control prefix.
    :param min_cells: gene rows with this many cells or fewer are dropped,
        unless ``n`` is at most ``min_cells``, when rows of at least ``n``
        cells are kept.
    :returns: ``(genes, guides)``: ``gene, n_cells, PC_*`` (control guides as
        ``<control>_<guide>`` rows, from the label) and ``guide, gene,
        n_cells, PC_*`` (control guides named by the label's suffix, gene
        ``control``), the medians in the embedding's precision.
    """
    labels = pd.Series(np.asarray(labels).astype(str))
    guides = np.asarray(guides).astype(str)
    nt = labels.str.startswith(control).to_numpy()
    targeting = pd.Series(np.flatnonzero(~nt)).groupby(labels.to_numpy()[~nt]).apply(np.asarray)
    rng = np.random.default_rng(1000 * int(n) + int(seed))
    picks = [ix if len(ix) <= n else np.sort(rng.choice(ix, n, replace=False)) for ix in targeting]
    index = np.sort(np.concatenate(picks + [np.flatnonzero(nt)]))
    rows = np.asarray(embedding[index])
    kept = labels.to_numpy()[index]
    columns = [f"PC_{j}" for j in range(rows.shape[1])]
    names, medians, counts = _median_rows(rows, kept)
    genes = pd.DataFrame(medians, columns=columns)
    genes.insert(0, "gene", names)
    genes.insert(1, "n_cells", counts)
    floor = int(n) if int(n) <= int(min_cells) else int(min_cells) + 1
    genes = genes[genes["n_cells"] >= floor].reset_index(drop=True)
    is_nt = nt[index]
    guide = np.where(is_nt, pd.Series(kept).str.split("_", n=1).str[1].to_numpy(), guides[index]).astype(str)
    gene = np.where(is_nt, control, kept)
    names, medians, counts = _median_rows(rows, guide)
    owner = pd.Series(gene).groupby(guide).first()
    guide_table = pd.DataFrame(medians, columns=columns)
    guide_table.insert(0, "guide", names)
    guide_table.insert(1, "gene", owner.reindex(names).to_numpy())
    guide_table.insert(2, "n_cells", counts)
    return genes, guide_table


def _etest_list(value: Any, default: Sequence[Any]) -> List[Any]:
    """A list setting; null entries (or 'all') mean every cell."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return list(default)
    items = value.split(",") if isinstance(value, str) else list(value)
    out = []
    for item in items:
        if item is None or str(item).strip().lower() in ("", "none", "null", "all"):
            out.append(None)
        else:
            out.append(int(item))
    return out


def _etest_figure(hits: pd.DataFrame, path: str) -> str:
    """Genes called and held-out false positives against the cells per gene.

    :param hits: the power table.
    :param path: the PNG written.
    :returns: ``path``.
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    from .figures.bundle import _register_figure_data
    from .figures.style import figure_style, resolve_label_ground
    from .plot import _checked_savefig

    order = list(dict.fromkeys(hits["n"].astype(str)))
    with figure_style("print"):
        figure = Figure(figsize=(6.4, 3.6))
        ax = figure.subplots()
        width = 0.8 / max(hits["distance"].nunique(), 1)
        colours = {"euclidean": "#1f6f8b", "sqeuclidean": "#3a7ca5"}
        rng = np.random.default_rng(0)
        for k, (metric, d) in enumerate(hits.groupby("distance", sort=False)):
            x = np.array([order.index(v) for v in d["n"].astype(str)]) + (k - 0.5) * width
            means = d.groupby("n", sort=False)["hit_pct"].mean().reindex(order)
            ax.bar(np.arange(len(order)) + (k - 0.5) * width, means.to_numpy(), width,
                   color=colours.get(metric, "#555555"), alpha=0.6, label=f"genes called, {metric}",
                   hatch="" if k == 0 else "..")
            ax.scatter(x + rng.uniform(-width / 4, width / 4, len(x)), d["hit_pct"], s=10,
                       color="#0b2545", alpha=0.6)
        control = hits.groupby("n", sort=False)["nt_pseudo_p05_pct"].mean().reindex(order)
        ax.plot(np.arange(len(order)), control.to_numpy(), color="#8d99ae", marker="s",
                label="held-out control pseudo-genes, p < 0.05")
        ax.set_xticks(np.arange(len(order)))
        ax.set_xticklabels(order)
        ax.set_xlabel("cells per gene (at most)")
        ax.set_ylabel("% of genes")
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
        _register_figure_data(figure, lambda: hits.assign(n=hits["n"].astype(str)), x="n", y="hit_pct",
                              hue="distance", kind="bar", order=order)
        figure.tight_layout()
        _checked_savefig(figure, path, dpi=150, bbox_inches="tight",
                         facecolor=resolve_label_ground("print"))
    return path


def etest_phase(settings: Mapping[str, Any], cells_folder: str, destination: str,
                report=None) -> Dict[str, Any]:
    """The ``etest`` phase of the OPS profile path (item 917).

    :param settings: read for ``ops_etest_cells`` (a folder with
        ``cells_E.npy``, the per-cell aligned embedding, and
        ``cells_meta.parquet`` with ``gene_symbol_0`` and
        ``cell_barcode_0``; ``cells_folder`` when empty),
        ``ops_etest_metric`` (``'both'``, ``'euclidean'`` or
        ``'sqeuclidean'``), ``ops_etest_reference_cells``,
        ``ops_etest_null``, ``ops_etest_holdout``, ``ops_etest_mode``,
        ``ops_etest_permutations``, ``ops_power_cells``,
        ``ops_power_seeds``, ``ops_power_retrieval``,
        ``ops_control_prefix`` and, for the retrieval curve,
        ``ops_reference_dir``, ``ops_power_gene_list``,
        ``ops_power_reference_rows`` and the profile options
        :func:`power_profile_rows` reads.
    :param cells_folder: the profile run folder, where the profile phase
        writes the embedding when ``ops_etest`` is on.
    :param destination: ``dst_root``; outputs go to its
        ``results/ops_etest``.
    :param report: called with progress lines.
    :returns: ``{"folder", "outputs"}``.
    :raises ValueError: when the embedding is missing or a setting is bad.
    """
    import os

    from .tabular import read_table, write_table

    say = report or (lambda text: None)
    source = str(settings.get("ops_etest_cells") or cells_folder)
    matrix = os.path.join(source, "cells_E.npy")
    meta_path = os.path.join(source, "cells_meta.parquet")
    if not (os.path.isfile(matrix) and os.path.isfile(meta_path)):
        raise ValueError(f"the etest phase needs cells_E.npy and cells_meta.parquet in {source}; run the "
                         "profile phase with ops_etest on, or set ops_etest_cells")
    from .ops_settings import phase_workers

    metric = str(settings.get("ops_etest_metric") or "both").strip().lower()
    if metric not in ("both",) + ETEST_METRICS:
        raise ValueError(f"ops_etest_metric must be both, euclidean or sqeuclidean; got {metric!r}")
    prefix = str(settings.get("ops_control_prefix") or "nontargeting")
    meta = read_table(meta_path, canonicalise=False, report=None,
                      columns=["gene_symbol_0", "cell_barcode_0"])
    cells = np.load(matrix, mmap_mode="r")
    labels = meta["gene_symbol_0"].astype(str).to_numpy()
    guides = meta["cell_barcode_0"].to_numpy()
    ns = _etest_list(settings.get("ops_power_cells"), ETEST_POWER_CELLS)
    seeds = [int(s) for s in (settings.get("ops_power_seeds") or [0, 1, 2])]
    say(f"etest: {len(labels)} cells, caps {ns}, seeds {seeds}")
    test = EnergyTest(np.asarray(cells, np.float64), labels, guides, control=prefix,
                      n_ref=int(settings.get("ops_etest_reference_cells") or 2000),
                      n_null=int(settings.get("ops_etest_null") or 1000),
                      n_holdout=int(settings.get("ops_etest_holdout") or 500),
                      workers=phase_workers(settings, "etest"),
                      mode=str(settings.get("ops_etest_mode") or "guide_null"),
                      permutations=int(settings.get("ops_etest_permutations") or 1000))
    folder = os.path.join(_layout_reports_dir(destination), "ops_etest")
    os.makedirs(folder, exist_ok=True)
    outputs: Dict[str, str] = {}
    dropped = [] if metric == "both" else [m for m in ETEST_METRICS if m != metric]

    def scorer(n: Optional[int], seed: int) -> Dict[str, Any]:
        """Score one cap and seed, write its table and log its hit rate."""
        result = test.score(n, seed)
        table = result["table"].drop(columns=[c for c in result["table"].columns
                                              if any(c.endswith(f"e_{m}") for m in dropped)])
        tag = "all" if n is None else str(n)
        outputs[f"edist_n{tag}_s{seed}"] = write_table(
            table, os.path.join(folder, f"edist_per_gene_n{tag}_s{seed}.csv.gz"), canonicalise=False)
        summary = [row for row in result["summary"] if row["distance"] not in dropped]
        say(f"etest n={tag} seed {seed}: " + ", ".join(
            f"{row['distance']} {row['hits_q05']} of {row['genes']} genes" for row in summary))
        return {"table": table, "summary": summary}

    power = subsample_power(cells, labels, ns, seeds, scorer)
    outputs["power_hits"] = write_table(power["hits"], os.path.join(folder, "power_hits.csv"),
                                        canonicalise=False)
    outputs["figure"] = _etest_figure(power["hits"], os.path.join(folder, "power_hits.png"))
    if bool(settings.get("ops_power_retrieval", False)):
        outputs.update(_power_retrieval(cells, labels, guides, [n for n in ns if n is not None], seeds,
                                        settings, folder, prefix, say))
    return {"folder": folder, "outputs": outputs}

#: The references the retrieval power curve scores (item 917): the REPORT
#: halves of CORUM, STRING >= 0.7 and BioGRID.
POWER_RETRIEVAL_REFERENCES: Tuple[str, ...] = ("CORUM@REPORT", "STRING>=0.7@REPORT", "BioGRID@REPORT")

#: The seed of the retrieval power curve's shuffled-label control.
POWER_RETRIEVAL_SHUFFLE_SEED = 3


def power_profile_rows(genes: pd.DataFrame, guides: pd.DataFrame, settings: Mapping[str, Any], *,
                       control: str = "nontargeting", min_cells: int = 10
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """The final gene rows of one subsampled draw, built as the profile phase builds them.

    :param genes: the gene medians of :func:`subsample_profiles`.
    :param guides: its guide medians.
    :param settings: read for ``ops_profile_gene_universe`` (a table with a
        ``gene`` column, or a JSON list: the genes kept, in that order, then
        the control rows), ``ops_profile_weighting``
        (``'contrastive_wiener'``: :func:`contrastive_weighting`),
        ``ops_guide_efficacy`` (``'jacks_blend'``:
        :func:`guide_efficacy_profiles` on the weighted rows) and their
        options.
    :param control: the control prefix.
    :param min_cells: gene rows with this many cells or fewer are left out
        of the weighting, as :func:`subsample_profiles` left them out.
    :returns: ``(names, rows)``: the row names (control guides as
        ``<control>_<guide>``) and the rows whose cosine is the similarity:
        ``Z/|Z| + M/|M|`` with the guide efficacy, otherwise the profile
        columns embedded as the evaluate phase embeds them
        (:func:`spacr.ops_reference.embed_gene_profiles`).
    :raises ValueError: for an unknown weighting or efficacy, or the
        efficacy without the weighting.
    """
    import json

    from . import ops_reference
    from .tabular import read_table

    weighting = str(settings.get("ops_profile_weighting") or "").strip().lower() or None
    efficacy = str(settings.get("ops_guide_efficacy") or "").strip().lower() or None
    if weighting not in (None, "contrastive_wiener"):
        raise ValueError(f"ops_profile_weighting must be empty or contrastive_wiener; got {weighting!r}")
    if efficacy not in (None, "jacks_blend"):
        raise ValueError(f"ops_guide_efficacy must be empty or jacks_blend; got {efficacy!r}")
    if efficacy and not weighting:
        raise ValueError("ops_guide_efficacy runs in the weighted space; set ops_profile_weighting "
                         "to contrastive_wiener")
    guides = guides.copy()
    is_nt = guides["gene"].astype(str) == control
    guides.loc[is_nt, "gene"] = control + "_" + guides.loc[is_nt, "guide"].astype(str)
    universe = settings.get("ops_profile_gene_universe")
    if universe:
        if isinstance(universe, str) and not universe.endswith(".json"):
            listed = read_table(universe, canonicalise=False, report=None)["gene"].astype(str).tolist()
        else:
            if isinstance(universe, str):
                with open(universe, encoding="utf-8") as handle:
                    universe = json.load(handle)
            listed = [str(v) for v in universe]
        have = set(genes["gene"].astype(str))
        controls = ops_reference.is_control(genes["gene"], (control, "ntpseudo"))
        order = [g for g in listed if g in have] + list(genes["gene"][controls])
        genes = genes.set_index("gene").loc[order].reset_index()
        guides = guides[guides["gene"].isin(set(order))].reset_index(drop=True)
    columns = [c for c in genes.columns if str(c).startswith("PC_")]
    if weighting:
        genes, guides, _info = contrastive_weighting(genes, guides, columns, control_prefix=control,
                                                     min_cells=int(min_cells))
        columns = [c for c in genes.columns if str(c).startswith("w_")]
    names = genes["gene"].astype(str).to_numpy()
    if efficacy:
        rows, _efficacy = guide_efficacy_profiles(
            genes, guides, columns=columns,
            iters=int(settings.get("ops_guide_efficacy_iters") or 20),
            emax=float(settings.get("ops_guide_efficacy_emax") or 1.0))
        return rows["gene"].astype(str).to_numpy(), rows[columns].to_numpy(np.float32)
    return names, ops_reference.embed_gene_profiles(genes[columns].to_numpy(float))


def power_retrieval(arms: Mapping[str, Tuple[Sequence[str], np.ndarray]], reference_dir: Any, *,
                    genes: Optional[Sequence[str]] = None,
                    references: Sequence[str] = POWER_RETRIEVAL_REFERENCES, top: int = 10,
                    shuffle_seed: int = POWER_RETRIEVAL_SHUFFLE_SEED) -> Dict[str, pd.DataFrame]:
    """Ranked retrieval of reference partners by several profile arms on one gene list.

    Every arm is scored on the same genes: the targeting rows every arm
    has (and, when given, in ``genes``), sorted. The cosine of the rows
    ranks them; the per-gene average precision is
    :func:`spacr.sp_stats.pair_map` (without p values), and the top-``top``
    partner hit is whether a reference partner is among the ``top`` most
    similar genes. The control is the same ranking with the gene labels
    permuted (``default_rng(shuffle_seed)``). Each later arm is tested
    against the first: a Wilcoxon signed-rank test of the per-gene AP and
    an exact McNemar test of the top-``top`` hits, Holm-adjusted over every
    test.

    :param arms: ``{arm: (names, rows)}``; the first is the comparator.
    :param reference_dir: the folder of the reference sets
        (:func:`spacr.ops_reference.reference_dirs`).
    :param genes: restrict the gene list to these genes.
    :param references: the references scored, with their halves.
    :param top: the neighbours the partner hit looks at.
    :param shuffle_seed: the seed of the shuffled-label control.
    :returns: ``genes`` (the gene list), ``summary`` (``arm, reference,
        queries, mAP, random_mAP, shuffled_mAP, top10_partner_pct,
        p_at_10``), ``per_gene`` (:func:`spacr.sp_stats.pair_map` columns
        with ``arm, reference, top10_hit, p_at_10``) and ``tests``.
    :raises ValueError: when no arm is given or the arms share no gene.
    """
    from scipy.stats import binomtest, wilcoxon

    from . import ops_reference, sp_stats
    from .multiple_testing import adjust_p_values

    if not arms:
        raise ValueError("power_retrieval needs at least one arm")
    common = None
    for names, _rows in arms.values():
        names = np.asarray(names).astype(str)
        kept = set(names[~ops_reference.is_control(names)])
        common = kept if common is None else common & kept
    if genes is not None:
        common &= {str(g) for g in genes}
    gene_list = np.array(sorted(common), dtype=object)
    if not len(gene_list):
        raise ValueError("the arms share no targeting gene to score")
    n = len(gene_list)
    index = {g: i for i, g in enumerate(gene_list)}
    pairs = {r: ops_reference.reference_pairs(r, reference_dir) for r in references}
    positives = {r: ops_reference.positive_matrix(gene_list, pairs[r]) for r in references}
    shuffled = gene_list[np.random.default_rng(int(shuffle_seed)).permutation(n)]
    summary, per_gene = [], []
    for arm, (names, rows) in arms.items():
        x = pd.DataFrame(np.asarray(rows), index=np.asarray(names).astype(str)).loc[gene_list]
        sims = sp_stats.profile_cosine(x.to_numpy(float)).astype(np.float64)
        np.fill_diagonal(sims, -np.inf)
        order = np.argsort(-sims, axis=1)[:, :int(top)]
        for reference in references:
            table = sp_stats.pair_map(sims, gene_list, positives[reference], pvalues=False)
            queries = np.array([index[g] for g in table["gene"]], dtype=int)
            hits = np.take_along_axis(positives[reference][queries], order[queries], 1)
            control = sp_stats.pair_map(sims, shuffled, ops_reference.positive_matrix(
                shuffled, pairs[reference]), pvalues=False)
            table = table.assign(arm=arm, reference=reference, top10_hit=hits.any(1),
                                 p_at_10=hits.mean(1))
            per_gene.append(table)
            summary.append({"arm": arm, "reference": reference, "queries": len(table),
                            "mAP": table["ap"].mean(), "random_mAP": table["expected_ap"].mean(),
                            "shuffled_mAP": control["ap"].mean(),
                            "top10_partner_pct": 100 * table["top10_hit"].mean(),
                            "p_at_10": table["p_at_10"].mean()})
    per_gene = pd.concat(per_gene, ignore_index=True)
    first = list(arms)[0]
    tests = []
    for reference in references:
        scored = per_gene[per_gene["reference"] == reference]
        ap = scored.pivot(index="gene", columns="arm", values="ap")
        hit = scored.pivot(index="gene", columns="arm", values="top10_hit")
        for arm in list(arms)[1:]:
            both = ap[[first, arm]].dropna().index
            differs = bool((ap.loc[both, arm] != ap.loc[both, first]).any())
            p_ap = float(wilcoxon(ap.loc[both, arm], ap.loc[both, first]).pvalue) if differs else 1.0
            mine = hit.loc[both, arm].astype(bool)
            theirs = hit.loc[both, first].astype(bool)
            only_arm, only_first = int((mine & ~theirs).sum()), int((~mine & theirs).sum())
            tests.append({"reference": reference, "arm": arm, "vs": first, "genes": len(both),
                          "mAP_arm": ap.loc[both, arm].mean(), "mAP_ref": ap.loc[both, first].mean(),
                          "test": "Wilcoxon AP", "p": p_ap})
            tests.append({"reference": reference, "arm": arm, "vs": first, "genes": len(both),
                          "top10_arm_only": only_arm, "top10_ref_only": only_first,
                          "test": "McNemar top-10",
                          "p": float(binomtest(only_arm, only_arm + only_first, 0.5).pvalue)
                          if only_arm + only_first else 1.0})
    tests = pd.DataFrame(tests, columns=["reference", "arm", "vs", "genes", "mAP_arm", "mAP_ref", "test",
                                         "p", "top10_arm_only", "top10_ref_only"])
    if len(tests):
        tests["p_holm"] = adjust_p_values(tests["p"].to_numpy(float), "holm")[0]
    else:
        tests["p_holm"] = pd.Series(dtype=float)
    return {"genes": pd.DataFrame({"gene": gene_list.astype(str)}), "summary": pd.DataFrame(summary),
            "per_gene": per_gene, "tests": tests}


def _power_rows_file(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Ready profile rows: an ``.npz`` with ``names`` and ``pcs``, or a table of ``gene`` plus numbers."""
    from .tabular import read_table

    if str(path).lower().endswith(".npz"):
        with np.load(path, allow_pickle=True) as stored:
            return np.asarray(stored["names"]).astype(str), np.asarray(stored["pcs"])
    table = read_table(str(path), canonicalise=False, report=None)
    columns = [c for c in table.columns if c not in ("gene", "n_cells")
               and pd.api.types.is_numeric_dtype(table[c])]
    return table["gene"].astype(str).to_numpy(), table[columns].to_numpy(float)


def _power_retrieval(cells, labels, guides, ns, seeds, settings, folder, prefix, say) -> Dict[str, str]:
    """The retrieval power curve: every draw's final rows scored on one gene list.

    :param cells: the per-cell embedding.
    :param labels: each cell's gene.
    :param guides: each cell's guide.
    :param ns: the caps.
    :param seeds: the subsampling seeds.
    :param settings: read for ``ops_reference_dir``, ``ops_profile_min_cells``,
        ``ops_power_gene_list``, ``ops_power_reference_rows`` and the
        options of :func:`power_profile_rows`.
    :param folder: the etest results folder.
    :param prefix: the control prefix.
    :param say: the progress callback.
    :returns: the paths written.

    The arms are, in order: the ready rows of ``ops_power_reference_rows``
    (``reference``) when given, every cell (``all``) and each cap and seed
    (``n<n>_s<seed>``); each later arm is tested against the first
    (:func:`power_retrieval`).
    """
    import os

    from .tabular import read_table, write_table

    reference_dir = settings.get("ops_reference_dir")
    if not reference_dir:
        raise ValueError("ops_power_retrieval needs ops_reference_dir, the folder of the reference sets")
    min_cells = int(settings.get("ops_profile_min_cells", 10))
    outputs: Dict[str, str] = {}
    arms: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    ready = settings.get("ops_power_reference_rows")
    if ready:
        arms["reference"] = _power_rows_file(str(ready))
    draws = [("all", len(labels), 0)] + [(f"n{n}_s{seed}", n, seed) for n in ns for seed in seeds]
    for arm, n, seed in draws:
        genes, guide_rows = subsample_profiles(cells, labels, guides, n, seed, control=prefix,
                                               min_cells=min_cells)
        if arm != "all":
            for name, table in (("genes", genes), ("guides", guide_rows)):
                outputs[f"power_{name}_n{n}_s{seed}"] = write_table(
                    table, os.path.join(folder, "power_profiles", f"{name}_n{n}_s{seed}.parquet"),
                    canonicalise=False)
        floor = int(n) - 1 if int(n) <= min_cells else min_cells
        arms[arm] = power_profile_rows(genes, guide_rows, settings, control=prefix, min_cells=floor)
        say(f"etest retrieval {arm}: {len(arms[arm][0])} rows")
    listed = settings.get("ops_power_gene_list")
    wanted = (read_table(str(listed), canonicalise=False, report=None)["gene"].astype(str).tolist()
              if listed else None)
    scored = power_retrieval(arms, reference_dir, genes=wanted)
    for name, file in (("genes", "power_retrieval_genes.csv"), ("summary", "power_retrieval_summary.csv"),
                       ("per_gene", "power_retrieval_pergene.csv.gz"),
                       ("tests", "power_retrieval_tests.csv")):
        outputs[f"power_retrieval_{name}"] = write_table(scored[name], os.path.join(folder, file),
                                                         canonicalise=False)
    say(f"etest retrieval: {len(scored['genes'])} genes scored in {len(arms)} arms")
    return outputs
