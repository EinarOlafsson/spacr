"""A trained mitotic-cell classifier for optical pooled screens.

:func:`spacr.gene_measurement_compare.mitotic_calls` calls a cell mitotic
with a fixed rule on nuclear DNA intensity and area. On plate A of Funk et
al. 2022 the per-gene mitotic index from that rule correlates with Funk et
al.'s at Spearman rho = 0.32 only. Funk et al. trained a classifier on DNA and
tubulin features instead; this module does the same with labelled cells.

* :func:`read_mitotic_labels` reads a labelled-cell table (optionally
  through a separate crop-to-cell mapping, so labellers stay blind to well
  and gene) and turns its stages into mitotic calls.
* :func:`mitotic_features` picks the DNA (nuclear) and tubulin (cell and
  cytoplasm) features from a cell table.
* :func:`train_mitotic_classifier` fits a gradient-boosting classifier on
  labelled cells and reports grouped cross-validation, with folds split by
  well or field so that cells of one image never sit on both sides, and a
  shuffled-label control that shows what chance scores.
* :func:`sampling_weights` re-weights a label set that over-samples some
  cells (such as the rule's mitotic calls) so that training and metrics
  describe the whole screen.
* :func:`predict_mitotic` calls new cells; :func:`save_mitotic_classifier`
  and :func:`load_mitotic_classifier` keep a trained model on disk, and the
  OPS aggregate phase uses it through ``ops_mitotic_model``.
* :func:`mitotic_index_agreement` compares per-gene mitotic indices with a
  reference, such as Funk et al.'s published table, with a shuffled control.

Everything runs on the CPU. The labels must come from the user: a set of
cells annotated mitotic or not. spaCR does not ship labels or a trained
model, and it does not make labels from the rule, because a classifier
trained on the rule's calls can only learn the rule.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

#: The metrics every fold reports.
FOLD_METRICS = ("accuracy", "balanced_accuracy", "precision", "recall", "f1",
                "roc_auc", "average_precision")

#: Label classes that count as mitotic, after :func:`_normalise_class`.
MITOTIC_CLASSES = ("prophase-prometaphase", "prophase", "prometaphase", "metaphase",
                   "anaphase-telophase", "anaphase", "telophase", "telophase-daughter",
                   "mitotic-stage-disputed", "mitotic", "mitosis")

#: Label classes that count as not mitotic.
INTERPHASE_CLASSES = ("interphase", "not mitotic", "non-mitotic", "nonmitotic")

#: Label classes left out of training: crops that show no usable cell.
EXCLUDED_CLASSES = ("artefact", "artifact", "unclear", "skip")

#: The cell key a label table is joined on.
CELL_KEY = ("plate", "well", "site", "label")

#: The format marker of a saved classifier.
MODEL_FORMAT = "spacr-ops-mitotic-classifier-1"


def _normalise_class(value: Any) -> str:
    """A label class in lower case, with ``_`` and ``/`` read as ``-``."""
    text = str(value).strip().lower().replace("_", "-").replace("/", "-")
    return " ".join(text.split())


def _read_or_copy(source: Any) -> pd.DataFrame:
    """A table from a path, read through :func:`spacr.tabular.read_table`,
    or a copy of a frame or anything :class:`pandas.DataFrame` accepts.

    :param source: a path, or tabular data.
    :returns: the table, its column names as written: the OPS cell key is
        ``plate, well, site, label``, which canonicalising would rename.
    """
    if isinstance(source, (str, bytes)) or hasattr(source, "__fspath__"):
        from .tabular import read_table
        path = source.decode() if isinstance(source, bytes) else source
        return read_table(path, canonicalise=False, report=None)
    return pd.DataFrame(source).copy()


def read_mitotic_labels(labels: Any, mapping: Any = None, *, class_column: Optional[str] = None,
                        id_column: Optional[str] = None, artefacts: str = "drop") -> pd.DataFrame:
    """Read a table of labelled cells and turn the classes into mitotic calls.

    :param labels: a CSV path or a frame with one row per labelled cell and
        a class column: ``interphase``, ``prophase-prometaphase``,
        ``metaphase``, ``anaphase-telophase``, ``telophase-daughter`` (one
        half of a telophase pair that segmentation split, counted as
        mitotic), ``mitotic-stage-disputed`` or ``artefact`` (case, ``_``
        and ``/`` do not matter).
    :param mapping: when ``labels`` names crops rather than cells, a CSV path
        or frame that maps each crop to its cell: the shared id column plus
        ``plate, well, site, label``. Keeping it separate lets the labellers
        work blind to well and gene.
    :param class_column: the class column; found among ``class_fine``,
        ``class``, ``stage``, ``phase``, ``annotation``, ``call``,
        ``label_class`` and ``class3`` when None, or ``label`` when the
        table has no cell key.
    :param id_column: the column shared by ``labels`` and ``mapping``; the
        one column both have, other than the class, when None.
    :param artefacts: ``'drop'`` leaves artefact crops out; ``'negative'``
        keeps them as not mitotic, so a classifier learns not to call them
        and its precision counts them as false calls.
    :returns: ``plate, well, site, label, stage, mitotic``: one row per
        labelled cell, ``stage`` the normalised class and ``mitotic`` True
        for every mitotic stage.
    :raises ValueError: for a class that is none of the known ones, a cell
        labelled twice with different classes, or a missing column.
    """
    table = _read_or_copy(labels)
    has_key = all(c in table for c in CELL_KEY)
    if class_column is None:
        options = ["class_fine", "class", "stage", "phase", "annotation", "call",
                   "label_class", "class3"]
        if not has_key:
            options.append("label")
        class_column = next((c for c in options if c in table), None)
        if class_column is None:
            raise ValueError(f"no class column in the label table; looked for {options}")
    table = table.rename(columns={class_column: "_class"})
    if mapping is not None:
        cells = _read_or_copy(mapping)
        missing = [c for c in CELL_KEY if c not in cells]
        if missing:
            raise ValueError(f"the mapping lacks the cell key columns {missing}")
        if id_column is None:
            shared = [c for c in table.columns if c in cells.columns and c not in CELL_KEY]
            if len(shared) != 1:
                raise ValueError(f"cannot tell the id column shared by labels and mapping; "
                                 f"candidates {shared}; pass id_column")
            id_column = shared[0]
        table = table[[id_column, "_class"]].merge(
            cells[[id_column, *CELL_KEY]], on=id_column, how="left", validate="many_to_one")
        unmapped = int(table["plate"].isna().sum())
        if unmapped:
            raise ValueError(f"{unmapped} labelled crops have no row in the mapping")
    elif not has_key:
        raise ValueError(f"the label table needs {list(CELL_KEY)} or a mapping")
    table["stage"] = table["_class"].map(_normalise_class)
    known = set(MITOTIC_CLASSES) | set(INTERPHASE_CLASSES) | set(EXCLUDED_CLASSES)
    unknown = sorted(set(table["stage"]) - known)
    if unknown:
        raise ValueError(f"unknown label classes {unknown}")
    if artefacts not in ("drop", "negative"):
        raise ValueError(f"artefacts must be 'drop' or 'negative'; got {artefacts!r}")
    if artefacts == "drop":
        table = table[~table["stage"].isin(EXCLUDED_CLASSES)]
    table["mitotic"] = table["stage"].isin(MITOTIC_CLASSES)
    keyed = table[[*CELL_KEY, "stage", "mitotic"]].drop_duplicates()
    clash = keyed.duplicated(list(CELL_KEY), keep=False)
    if clash.any():
        raise ValueError(f"{int(clash.sum())} rows label the same cell with different classes")
    return keyed.reset_index(drop=True)


def mitotic_features(columns: Sequence[str], *, dna: str = "dapi",
                     tubulin: Optional[str] = "gfp") -> List[str]:
    """The DNA and tubulin features a mitotic classifier is trained on.

    :param columns: the cell table's columns.
    :param dna: the DNA channel name in the column names.
    :param tubulin: the tubulin channel name, or None to use DNA only.
    :returns: in table order, every nuclear shape feature, every
        ``nucleus_<dna>_*`` and ``cell_<dna>_*`` feature and, with a tubulin
        channel, every ``cell_<tubulin>_*`` and ``cytoplasm_<tubulin>_*``
        feature.
    """
    import re

    dna = dna.lower()
    prefixes = [f"nucleus_{dna}_", f"cell_{dna}_"]
    if tubulin:
        prefixes += [f"cell_{tubulin.lower()}_", f"cytoplasm_{tubulin.lower()}_"]
    names = [str(c).lower() for c in columns]
    channels = {m.group(1) for m in (re.match(r"^(?:cell|nucleus|cytoplasm)_([a-z0-9]+)_"
                                              r"mean_intensity$", n) for n in names) if m}
    out = []
    for column, name in zip(columns, names):
        if name.startswith(tuple(prefixes)):
            out.append(column)
        elif name.startswith("nucleus_") and name.split("_")[1] not in channels:
            out.append(column)
    return out


def _well_robust_z(cells: pd.DataFrame, features: Sequence[str],
                   group: Optional[str]) -> np.ndarray:
    """Every feature as a robust z against all cells of its group.

    With ``group`` None the values are returned unchanged, as float32.
    Computed one column and one group at a time, so a whole plate needs only
    the float32 result in memory.
    """
    if group is None:
        return cells[list(features)].to_numpy(np.float32)
    from .batch_correction import MAD_SCALE_ROUNDED, _center, _scale

    groups = pd.factorize(cells[group])[0]
    rows_of = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    out = np.empty((len(cells), len(features)), np.float32)
    for j, feature in enumerate(features):
        column = cells[feature].to_numpy(np.float64)
        column = np.where(np.isfinite(column), column, np.nan)
        for rows in rows_of:
            block = column[rows]
            median = _center(block, True)
            mad = _scale(block, True, centre=median, constant=MAD_SCALE_ROUNDED,
                         zero_scale="keep")
            out[rows, j] = (block - median) / mad if mad > 0 else np.nan
    return out


def _normalization_groups(cells, group):
    """Return positional rows for each value of the chosen normalization column.

    :param cells: reference or query cells.
    :param group: the group column, normally the well.
    :returns: group values mapped to row indices, with None for missing keys.
    :raises ValueError: when the group column is absent.
    """
    if group not in cells:
        from .qt.i18n import tr

        raise ValueError(tr("normalise_by column {group!r} is not in the reference cell table").format(group=group))
    result = {}
    codes, values = pd.factorize(cells[group])
    for code in np.unique(codes):
        key = None if code == -1 else values[code]
        if isinstance(key, np.generic):
            key = key.item()
        result[key] = np.flatnonzero(codes == code)
    return result


def _fit_population_normalization(cells, features, group):
    """Fit per-group medians and scaled MADs on a complete reference population.

    :param cells: every cell of the reference wells, including unlabelled cells.
    :param features: ordered feature columns.
    :param group: the normalization column.
    :returns: reference statistics and their feature/group metadata.
    :raises ValueError: for an empty population or missing features.
    """
    if not len(cells):
        from .qt.i18n import tr

        raise ValueError(tr("reference_cells must contain the full reference wells"))
    missing = [name for name in features if name not in cells]
    if missing:
        from .qt.i18n import tr

        raise ValueError(tr("reference_cells lacks feature columns: {missing}").format(missing=missing))
    from .batch_correction import MAD_SCALE_ROUNDED, _center, _scale

    fitted = {}
    for key, rows in _normalization_groups(cells, group).items():
        median = np.full(len(features), np.nan)
        scale = np.full(len(features), np.nan)
        for j, feature in enumerate(features):
            values = cells[feature].iloc[rows].to_numpy(np.float64, na_value=np.nan)
            values = values[np.isfinite(values)]
            if len(values):
                median[j] = _center(values, True, skipna=False)
                scale[j] = _scale(values, True, centre=median[j], skipna=False,
                                  constant=MAD_SCALE_ROUNDED, zero_scale="nan")
        fitted[key] = {"median": median, "scale": scale, "cells": int(len(rows))}
    return {"schema": 1, "group": group, "features": list(features),
            "reference_cells": int(len(cells)), "groups": fitted}


def _apply_population_normalization(cells, reference):
    """Normalize labelled or query rows against their explicit complete reference.

    :param cells: the rows to transform, possibly a subset of the reference.
    :param reference: statistics fitted on full wells from this population.
    :returns: float32 features in the reference column order.
    :raises ValueError: when an explicit reference omits a requested group.
    """
    features = reference["features"]
    out = np.empty((len(cells), len(features)), dtype=np.float32)
    for key, rows in _normalization_groups(cells, reference["group"]).items():
        if key not in reference["groups"]:
            from .qt.i18n import tr

            raise ValueError(tr("reference_cells has no full population for group {key!r}").format(key=key))
        stats = reference["groups"][key]
        for j, feature in enumerate(features):
            values = cells[feature].iloc[rows].to_numpy(np.float64, na_value=np.nan)
            values = np.where(np.isfinite(values), values, np.nan)
            out[rows, j] = (values - stats["median"][j]) / stats["scale"][j]
    return out


def _label_enrichment(labels, reference_labels, reference_cells, weight):
    """Report enrichment only against supplied population truth or sampling weights.

    :param labels: boolean labels of the training rows.
    :param reference_labels: optional boolean truth for every reference row.
    :param reference_cells: the complete population aligned with that truth.
    :param weight: optional post-stratification weights of the labelled rows.
    :returns: label and reference fractions, with the source of the comparison.
    :raises ValueError: for incomplete or nonboolean reference truth.
    """
    import warnings

    fraction = float(np.mean(labels))
    population, evidence = None, "unknown"
    if reference_labels is not None:
        truth = pd.Series(reference_labels)
        if (len(truth) != len(reference_cells) or truth.isna().any()
                or not truth.isin([False, True]).all()):
            from .qt.i18n import tr

            raise ValueError(tr("reference_labels must contain one boolean for every reference cell"))
        population, evidence = float(truth.astype(bool).mean()), "reference_labels"
    elif weight is not None and np.isfinite(weight).all() and weight.sum() > 0:
        population, evidence = float(np.average(labels, weights=weight)), "sample_weight"
    if (population is not None and abs(fraction - population) >= 0.10
            and max(fraction, population) >= 2 * min(fraction, population)):
        from .qt.i18n import tr

        message = (tr(
            "The training label set is enriched for mitosis: {fraction:.1%} labelled "
            "versus {population:.1%} in the reference ({evidence}); use sampling_weights "
            "for population-level calibration") if fraction > population else tr(
                "The training label set is depleted for mitosis: {fraction:.1%} labelled "
                "versus {population:.1%} in the reference ({evidence}); use sampling_weights "
                "for population-level calibration"))
        warnings.warn(
            message.format(fraction=fraction, population=population, evidence=evidence),
            UserWarning, stacklevel=2)
    return {"label_mitotic_fraction": fraction, "reference_mitotic_fraction": population,
            "reference_fraction_source": evidence}


def _model(kind: str, seed: int, balanced: bool = True):
    """The classifier named ``kind``: ``'hist_gradient_boosting'``, ``'logistic'`` or
    ``'xgboost'`` (item 990; class balance comes from sample weights, not ``balanced``)."""
    weight = "balanced" if balanced else None
    if kind == "hist_gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                              class_weight=weight, random_state=seed)
    if kind == "logistic":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=2000, class_weight=weight))
    if kind == "xgboost":
        from xgboost import XGBClassifier

        from .ml import _xgboost_cpu_safe

        return XGBClassifier(**_xgboost_cpu_safe({
            "n_estimators": 300, "learning_rate": 0.1, "max_depth": 6, "random_state": seed,
            "n_jobs": 1, "tree_method": "hist"}))
    raise ValueError(f"model must be 'hist_gradient_boosting', 'logistic' or 'xgboost'; "
                     f"got {kind!r}")


def _fit(model, x, y, weight):
    """Fit ``model``, with sample weights when given."""
    if weight is None:
        return model.fit(x, y)
    if hasattr(model, "steps"):
        return model.fit(x, y, **{f"{model.steps[-1][0]}__sample_weight": weight})
    return model.fit(x, y, sample_weight=weight)


def _fold_scores(truth: np.ndarray, probability: np.ndarray, threshold: float,
                 weight: Optional[np.ndarray] = None) -> Dict[str, float]:
    """The :data:`FOLD_METRICS` of one fold, weighted when ``weight`` is given."""
    from sklearn import metrics

    called = probability >= threshold
    two = len(np.unique(truth)) == 2
    w = {"sample_weight": weight}
    return {
        "accuracy": float(metrics.accuracy_score(truth, called, **w)),
        "balanced_accuracy": float(metrics.balanced_accuracy_score(truth, called, **w)),
        "precision": float(metrics.precision_score(truth, called, zero_division=0, **w)),
        "recall": float(metrics.recall_score(truth, called, zero_division=0, **w)),
        "f1": float(metrics.f1_score(truth, called, zero_division=0, **w)),
        "roc_auc": float(metrics.roc_auc_score(truth, probability, **w)) if two else float("nan"),
        "average_precision": float(metrics.average_precision_score(truth, probability, **w))
        if two else float("nan"),
    }


def _cross_validate(x, y, groups, kind, n_splits, seed, threshold, weight=None,
                    balanced=True):
    """Grouped cross-validation: per-fold scores and out-of-fold probabilities."""
    from sklearn.model_selection import GroupKFold

    folds = GroupKFold(n_splits=n_splits)
    probability = np.full(len(y), np.nan)
    rows = []
    for k, (train, test) in enumerate(folds.split(x, y, groups)):
        if len(np.unique(y[train])) < 2:
            raise ValueError(f"fold {k} has only one class in its training cells; "
                             "label more cells or use fewer folds")
        model = _fit(_model(kind, seed, balanced), x[train], y[train],
                     None if weight is None else weight[train])
        probability[test] = model.predict_proba(x[test])[:, 1]
        rows.append({"fold": k, "test_cells": int(len(test)),
                     "test_mitotic": int(y[test].sum()),
                     "test_groups": int(len(np.unique(groups[test]))),
                     **_fold_scores(y[test], probability[test], threshold,
                                    None if weight is None else weight[test])})
    return pd.DataFrame(rows), probability


def sampling_weights(strata: Sequence[Any], population_shares: Mapping[Any, float],
                     groups: Optional[Sequence[Any]] = None) -> np.ndarray:
    """Post-stratification weights that make a stratified label set stand for the screen.

    :param strata: the sampling stratum of every labelled cell, for example
        the DNA rule's call (``True``/``False``), when the label set
        over-samples rule-mitotic cells.
    :param population_shares: each stratum's share of all cells, as
        ``{stratum: share}``, or ``{(group, stratum): share}`` with
        ``groups``.
    :param groups: an optional group (the well) per labelled cell, when the
        shares differ between groups. Every group then weighs as much as
        its labelled cells.
    :returns: one weight per labelled cell, averaging 1: a cell stands for
        ``share / labelled cells of its stratum``.
    :raises ValueError: when a stratum has no share.
    """
    strata = pd.Series(list(strata))
    keys = strata if groups is None else pd.Series(list(zip(groups, strata)))
    counts = keys.map(keys.value_counts())
    missing = sorted({str(k) for k in keys if k not in population_shares})
    if missing:
        raise ValueError(f"no population share for strata {missing}")
    w = keys.map(population_shares).to_numpy(float) / counts.to_numpy(float)
    if groups is not None:
        g = pd.Series(list(groups))
        size = g.map(g.value_counts()).to_numpy(float)
        total = pd.Series(w).groupby(g.to_numpy()).transform("sum").to_numpy()
        w = w / total * size
    return w * len(w) / w.sum()


def train_mitotic_classifier(cells: pd.DataFrame, labels: Sequence[bool],
                             features: Optional[Sequence[str]] = None, *,
                             groups: Optional[Sequence[Any]] = None,
                             normalise_by: Optional[str] = "well",
                             model: str = "hist_gradient_boosting", n_splits: int = 5,
                             seed: int = 0, threshold: float = 0.5,
                             shuffled_control: bool = True,
                             sample_weight: Optional[Sequence[float]] = None,
                             balanced: Optional[bool] = None,
                             reference_cells: Optional[pd.DataFrame] = None,
                             reference_labels: Optional[Sequence[bool]] = None) -> Dict[str, Any]:
    """Train a mitotic classifier and validate it with grouped cross-validation.

    :param cells: one row per labelled cell, with the feature columns and the
        ``normalise_by`` column.
    :param labels: True for a mitotic cell, one per row of ``cells``.
    :param features: the columns to learn from; :func:`mitotic_features`
        of the table's columns when None.
    :param groups: the cross-validation groups, one per cell: the well, or
        the field (well and site). Cells of one group are always in the same
        fold. Required: a random split puts neighbours from the same image
        on both sides and overstates the accuracy.
    :param normalise_by: make each feature a robust z against the full
        reference population of this column (normally the well). None
        uses raw values. Use distinct group identifiers when combining
        wells from several plates in one table.
    :param model: ``'hist_gradient_boosting'`` (the default) or
        ``'logistic'``, a simpler baseline.
    :param n_splits: the number of folds; at most the number of groups.
    :param seed: the model seed and the label-shuffle seed.
    :param threshold: the probability above which a cell is called mitotic.
    :param shuffled_control: also cross-validate on labels shuffled within
        each group, which keeps every group's mitotic share. Its scores are
        what a model that learnt nothing achieves.
    :param sample_weight: one weight per cell, used in training and in
        every metric. Pass :func:`sampling_weights` when the labelled cells
        were not drawn at random (for example half of them from the rule's
        mitotic calls); the metrics then describe the whole screen and the
        model learns the screen's mitotic share, not the label set's.
    :param balanced: weigh the two classes equally in training. None (the
        default) does so without ``sample_weight`` and not with it, since
        the weights already carry the screen's class balance.
    :param reference_cells: full wells containing the labelled cells,
        including unlabelled rows. Required for correct normalization of
        enriched label samples. When omitted, ``cells`` is treated as the
        complete population and a warning explains this assumption.
        Saved training statistics are for inspection only; prediction
        normalizes its own population.
    :param reference_labels: optional boolean truth for every reference
        row. Warn when the labelled fraction differs by at least ten
        percentage points and twofold. Sampling weights provide the
        comparison when this truth is absent; otherwise the population
        fraction is unknown, never inferred from model predictions.
    :returns: the trained bundle: ``model`` (fitted on every labelled cell),
        ``features`` (without those that are empty in every labelled cell,
        such as a feature whose well spread is zero; they are listed in
        ``summary["features_dropped"]``), ``normalise_by``, inspection-only
        ``normalization_reference``, ``threshold``, ``folds`` (one row
        per fold), ``summary`` (mean and spread of every metric, the control
        and the label counts) and ``out_of_fold`` (each cell's held-out
        probability). Save it with :func:`save_mitotic_classifier`.
    :raises ValueError: for mismatched lengths, missing groups, one class
        only, or fewer groups than folds.
    """
    y = np.asarray(labels, bool)
    if len(y) != len(cells):
        raise ValueError(f"labels has {len(y)} entries for {len(cells)} cells")
    if groups is None:
        raise ValueError("groups is required: pass the well or field of every cell, so "
                         "cross-validation never splits one image between folds")
    groups = np.asarray(groups)
    if len(groups) != len(cells):
        raise ValueError(f"groups has {len(groups)} entries for {len(cells)} cells")
    if len(np.unique(y)) < 2:
        raise ValueError("labels must contain both mitotic and non-mitotic cells")
    if len(np.unique(groups)) < n_splits:
        raise ValueError(f"{len(np.unique(groups))} groups cannot make {n_splits} folds")
    features = list(features) if features is not None else mitotic_features(cells.columns)
    if not features:
        raise ValueError("no features to learn from; pass features explicitly")
    from .measurement_schema import (_frame_feature_definitions,
                                     _require_one_feature_definition)

    definitions = _require_one_feature_definition(
        {"cells": _frame_feature_definitions(cells),
         "reference_cells": (set() if reference_cells is None else
                             _frame_feature_definitions(reference_cells))},
        features)
    if normalise_by is not None and normalise_by not in cells:
        raise ValueError(f"normalise_by column {normalise_by!r} is not in the cell table")
    population = cells if reference_cells is None else reference_cells
    reference = None
    if normalise_by is None:
        x = _well_robust_z(cells, features, None)
    else:
        if reference_cells is None:
            import warnings
            from .qt.i18n import tr

            warnings.warn(tr(
                "reference_cells was not supplied; training rows are used as the full "
                "normalization population. For enriched label sets, pass all cells "
                "of the reference wells in reference_cells"), UserWarning, stacklevel=2)
        reference = _fit_population_normalization(population, features, normalise_by)
        x = _apply_population_normalization(cells, reference)
    usable = np.isfinite(x).any(axis=0)
    dropped = [f for f, ok in zip(features, usable) if not ok]
    if not usable.any():
        raise ValueError("every feature is empty after normalisation")
    features = [f for f, ok in zip(features, usable) if ok]
    x = x[:, usable]
    if reference is not None:
        reference["features"] = list(features)
        for stats in reference["groups"].values():
            stats["median"] = stats["median"][usable]
            stats["scale"] = stats["scale"][usable]
    weight = None if sample_weight is None else np.asarray(sample_weight, float)
    if weight is not None and len(weight) != len(y):
        raise ValueError(f"sample_weight has {len(weight)} entries for {len(y)} cells")
    enrichment = _label_enrichment(y, reference_labels, population, weight)
    balanced = (weight is None) if balanced is None else bool(balanced)
    folds, probability = _cross_validate(x, y, groups, model, n_splits, seed, threshold,
                                         weight, balanced)
    summary: Dict[str, Any] = {"cells": int(len(y)), "mitotic": int(y.sum()),
                               "groups": int(len(np.unique(groups))), "folds": int(n_splits),
                               "model": model, "features": len(features),
                               "features_dropped": dropped, **enrichment}
    for metric in FOLD_METRICS:
        summary[metric] = float(folds[metric].mean())
        summary[f"{metric}_sd"] = float(folds[metric].std(ddof=1)) if len(folds) > 1 else 0.0
    summary["majority_class_accuracy"] = float(max(y.mean(), 1 - y.mean()))
    if shuffled_control:
        rng = np.random.default_rng(seed)
        shuffled = y.copy()
        for g in np.unique(groups):
            rows = np.flatnonzero(groups == g)
            shuffled[rows] = rng.permutation(shuffled[rows])
        control, _ = _cross_validate(x, shuffled, groups, model, n_splits, seed, threshold,
                                     weight, balanced)
        for metric in FOLD_METRICS:
            summary[f"shuffled_{metric}"] = float(control[metric].mean())
    summary["weighted"] = weight is not None
    summary["balanced_classes"] = balanced
    fitted = _fit(_model(model, seed, balanced), x, y, weight)
    return {"format": MODEL_FORMAT, "model": fitted, "features": features,
            "feature_definitions": definitions,
            "normalization_reference": reference,
            "normalise_by": normalise_by, "threshold": float(threshold), "folds": folds,
            "summary": summary, "out_of_fold": probability}


def predict_mitotic(bundle: Mapping[str, Any], cells: pd.DataFrame, *,
                    probability: bool = False,
                    reference_cells: Optional[pd.DataFrame] = None,
                    normalization: Optional[Mapping[str, Any]] = None,
                    return_normalization: bool = False):
    """Call cells mitotic with a trained classifier.

    :param bundle: :func:`train_mitotic_classifier` or
        :func:`load_mitotic_classifier` output.
    :param cells: all cells of each prediction well, with the required
        features and ``normalise_by`` column. For subsets, supply the full
        population through ``reference_cells``. New plates are normalized
        using their own wells even when well names match the training set.
    :param probability: return the probability instead of the call.
    :param reference_cells: explicit full prediction wells. This reference
        always takes precedence, including groups with names seen during
        training. When omitted, normalize the complete wells in ``cells``.
        Saved training statistics are never used to transform predictions.
    :param normalization: fitted per-group statistics to apply instead of
        fitting them (item 1207: a frozen per-well scale,
        :func:`scale_normalization`); takes precedence over
        ``reference_cells``.
    :param return_normalization: also return the statistics applied (None
        when the wells were normalised without an explicit reference).
    :returns: a Series over ``cells``: booleans, or probabilities; with
        ``return_normalization``, ``(series, statistics)``.
    :raises ValueError: when required features or explicit reference groups
        are missing.
    """
    missing = [c for c in bundle["features"] if c not in cells]
    group = bundle.get("normalise_by")
    if group is not None and group not in cells:
        missing.append(group)
    if missing:
        raise ValueError(f"the cell table lacks columns the mitotic model needs: {missing}")
    reference = normalization
    if reference is None and reference_cells is not None and group is not None:
        reference = _fit_population_normalization(reference_cells, bundle["features"], group)
    if reference is None:
        x = _well_robust_z(cells, bundle["features"], group)
    else:
        x = _apply_population_normalization(cells, reference)
    p = bundle["model"].predict_proba(x)[:, 1] if len(x) else np.zeros(0)
    if probability:
        out = pd.Series(p, index=cells.index, name="mitotic_probability")
    else:
        out = pd.Series(p >= float(bundle["threshold"]), index=cells.index, name="mitotic")
    return (out, reference) if return_normalization else out


def normalization_scale(reference: Mapping[str, Any], threshold: float) -> pd.DataFrame:
    """A classifier's fitted per-group statistics as a mitotic scale table (item 1207).

    :param reference: :func:`_fit_population_normalization` output.
    :param threshold: the classifier's probability threshold.
    :returns: :data:`spacr.gene_measurement_compare.MITOTIC_SCALE_COLUMNS`
        rows, one per group and feature, ``term`` ``'model'`` and ``rule``
        ``'model:<normalise_by>'``.
    """
    from .gene_measurement_compare import MITOTIC_SCALE_COLUMNS

    rows = []
    for key, stats in reference["groups"].items():
        for j, feature in enumerate(reference["features"]):
            rows.append({"group": str(key), "term": "model", "feature": str(feature),
                         "centre": float(stats["median"][j]),
                         "spread": float(stats["scale"][j]),
                         "reference_cells": int(stats["cells"]),
                         "threshold": float(threshold),
                         "rule": f"model:{reference['group']}"})
    return pd.DataFrame(rows, columns=list(MITOTIC_SCALE_COLUMNS))


def scale_normalization(scale: pd.DataFrame, bundle: Mapping[str, Any]) -> Dict[str, Any]:
    """The per-group statistics :func:`predict_mitotic` applies, from a frozen scale table (item 1207).

    :param scale: :func:`normalization_scale` output, as stored.
    :param bundle: the classifier.
    :returns: the statistics, in the classifier's feature order.
    :raises ValueError: when the scale was not made for this classifier's
        features, grouping and threshold.
    """
    features = [str(f) for f in bundle["features"]]
    group = bundle.get("normalise_by")
    held = sorted(set(scale["feature"].astype(str)))
    rules = sorted(set(scale["rule"].astype(str)))
    thresholds = sorted(set(float(t) for t in scale["threshold"]))
    if (held != sorted(features) or rules != [f"model:{group}"]
            or thresholds != [float(bundle["threshold"])]):
        raise ValueError(
            f"the frozen mitotic scale was made for features {held}, rule {rules} "
            f"and threshold {thresholds}, not this classifier's; rebuild the "
            "scale on purpose to change them")
    groups = {}
    for key, rows in scale.groupby("group", sort=False):
        rows = rows.set_index("feature").reindex(features)
        groups[str(key)] = {"median": rows["centre"].to_numpy(np.float64),
                            "scale": rows["spread"].to_numpy(np.float64),
                            "cells": int(rows["reference_cells"].iloc[0])}
    return {"schema": 1, "group": group, "features": features,
            "reference_cells": int(sum(g["cells"] for g in groups.values())),
            "groups": groups}


def save_mitotic_classifier(bundle: Mapping[str, Any], path: str) -> str:
    """Write a trained classifier to ``path`` (joblib).

    :param bundle: :func:`train_mitotic_classifier` output.
    :param path: the file to write.
    :returns: ``path``.
    """
    import joblib

    keep = {k: bundle[k] for k in ("format", "model", "features", "normalise_by",
                                   "threshold", "summary")}
    if bundle.get("feature_definitions"):
        keep["feature_definitions"] = int(bundle["feature_definitions"])
    if "normalization_reference" in bundle:
        keep["normalization_reference"] = bundle["normalization_reference"]
    keep["folds"] = bundle["folds"].to_dict("records")
    joblib.dump(keep, path)
    return path


def load_mitotic_classifier(path: str) -> Dict[str, Any]:
    """Read a classifier written by :func:`save_mitotic_classifier`.

    :param path: the file.
    :returns: the bundle :func:`predict_mitotic` takes.
    :raises ValueError: when the file is not a spaCR mitotic classifier.

    Older bundles without recorded reference statistics remain usable and
    emit a warning. Prediction still normalizes the current full wells;
    retraining with a full reference is advised for enriched training labels.

    A joblib file can run code when it is loaded, like any pickle; load only
    classifiers you trained or trust.
    """
    import joblib

    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or bundle.get("format") != MODEL_FORMAT:
        raise ValueError(f"{path} is not a spaCR mitotic classifier")
    if bundle.get("normalise_by") is not None and not bundle.get("normalization_reference"):
        import warnings
        from .qt.i18n import tr

        warnings.warn(tr(
            "This mitotic classifier has no recorded population normalization reference. "
            "Predictions use the current full wells; retrain with reference_cells "
            "if the training labels were enriched"), UserWarning, stacklevel=2)
    return bundle


def mitotic_index_agreement(genes: pd.DataFrame, reference: pd.DataFrame, *,
                            min_cells: Sequence[int] = (50, 100, 200, 500),
                            shuffles: int = 200, seed: int = 2) -> pd.DataFrame:
    """Spearman correlation of per-gene mitotic indices with a reference.

    :param genes: ``gene, n_cells, mitotic_index`` (the all-cell gene table).
    :param reference: ``gene, mitotic_index`` rows, such as Funk et al.'s;
        indices above 1 are dropped as damaged rows.
    :param min_cells: the cell-count floors to report.
    :param shuffles: the shuffled-index draws of the control.
    :param seed: the shuffle seed.
    :returns: one row per floor: ``min_cells, genes, spearman,
        shuffled_mean, shuffled_p95_abs``.
    """
    from scipy.stats import spearmanr

    ref = reference[reference["mitotic_index"].notna() & (reference["mitotic_index"] <= 1)]
    merged = genes.merge(ref[["gene", "mitotic_index"]], on="gene", suffixes=("", "_reference"))
    rows = []
    for floor in min_cells:
        sub = merged[merged["n_cells"] >= floor]
        if len(sub) < 10:
            continue
        rho = spearmanr(sub["mitotic_index"], sub["mitotic_index_reference"]).correlation
        rng = np.random.default_rng(seed)
        null = [spearmanr(rng.permutation(sub["mitotic_index"].to_numpy()),
                          sub["mitotic_index_reference"]).correlation for _ in range(shuffles)]
        rows.append({"min_cells": int(floor), "genes": int(len(sub)), "spearman": float(rho),
                     "shuffled_mean": float(np.mean(null)) if null else float("nan"),
                     "shuffled_p95_abs": float(np.percentile(np.abs(null), 95))
                     if null else float("nan")})
    return pd.DataFrame(rows, columns=["min_cells", "genes", "spearman", "shuffled_mean",
                                       "shuffled_p95_abs"])


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values, clipped to [0, 1]; NaN p stay NaN."""
    from .multiple_testing import adjust_p_values

    return adjust_p_values(p, "fdr_bh")[0]


def published_mitotic_index(table: pd.DataFrame, *, guides: int = 4) -> pd.Series:
    """Per-gene mitotic index of a published table with per-guide cell counts.

    :param table: one row per gene with ``gene_symbol`` and
        ``sgRNA_<k>_mitotic_cells`` / ``sgRNA_<k>_interphase_cells`` for
        ``k = 1 .. guides`` (Funk et al. 2022's gene table); duplicate genes
        keep the first row.
    :param guides: the guides per gene.
    :returns: mitotic / (mitotic + interphase) cells summed over the
        guides, indexed by gene.
    """
    table = table.drop_duplicates("gene_symbol")
    mitotic = table[[f"sgRNA_{k}_mitotic_cells" for k in range(1, guides + 1)]].sum(1)
    interphase = table[[f"sgRNA_{k}_interphase_cells" for k in range(1, guides + 1)]].sum(1)
    return pd.Series((mitotic / (mitotic + interphase)).to_numpy(), index=table["gene_symbol"])


def mitotic_index_table(cells: pd.DataFrame, *, call: str = "clf", rule: Optional[str] = "rule",
                        reference: Optional[pd.Series] = None, min_cells: int = 50,
                        shuffles: int = 200, seed: int = 0,
                        control_prefix: str = "nontargeting"
                        ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Per-gene mitotic index tested against the non-targeting cells (item 914).

    :param cells: one row per genotyped cell with ``gene``, ``sgRNA`` and
        the boolean ``call`` (and ``rule``, a second call compared alongside).
    :param call: the column of the mitotic call tested.
    :param rule: a second call column reported as ``rule_index``, or None.
    :param reference: a published per-gene mitotic index
        (:func:`published_mitotic_index`) for the agreement rows, or None.
    :param min_cells: genes with fewer cells are left out of the agreement.
    :param shuffles: gene-label shuffles of the agreement control.
    :param seed: the shuffle seed of :func:`numpy.random.default_rng`.
    :param control_prefix: genes starting with it (any case) are the
        controls.
    :returns: ``(per_gene, nt_guides, summary)``. Per gene: ``cells``,
        ``mitotic``, ``mitotic_index``, the two-sided exact binomial ``p``
        against the pooled control rate, ``z`` and BH ``q`` (genes only),
        sorted by ``z``; per control guide the same without ``q``, the
        control. The summary has the control rate, the genes at q < 0.05
        up and down, the share of control guides at p < 0.05, and with a
        reference Spearman rho of each call against it with the 95th
        percentile of ``|rho|`` over the shuffles.
    """
    from scipy.stats import binomtest, spearmanr

    control = cells["gene"].astype(str).str.lower().str.startswith(control_prefix.lower())
    rate = float(cells[call][control].mean())
    agg = {"cells": (call, "size"), "mitotic": (call, "sum")}
    if rule:
        agg["rule_mitotic"] = (rule, "sum")
    genes = cells[~control].groupby("gene").agg(**agg)
    guides = cells[control].groupby("sgRNA").agg(cells=(call, "size"), mitotic=(call, "sum"))
    for table in (genes, guides):
        table["mitotic_index"] = table.mitotic / table.cells
        table["p"] = [binomtest(int(k), int(n), rate).pvalue for k, n in zip(table.mitotic, table.cells)]
        table["z"] = (table.mitotic_index - rate) / np.sqrt(rate * (1 - rate) / table.cells)
    genes["q"] = _bh(genes.p.to_numpy())
    if rule:
        genes["rule_index"] = genes.rule_mitotic / genes.cells
    summary: Dict[str, Any] = {
        "nt_rate": rate, "genes": int(len(genes)), "genes_q05": int((genes.q < 0.05).sum()),
        "genes_q05_up": int(((genes.q < 0.05) & (genes.z > 0)).sum()),
        "genes_q05_down": int(((genes.q < 0.05) & (genes.z < 0)).sum()),
        "nt_guides": int(len(guides)), "nt_guides_p05_pct": 100 * float((guides.p < 0.05).mean()),
        "median_mitotic_cells_per_gene": float(genes.mitotic.median())}
    if reference is not None:
        joined = genes[genes.cells >= min_cells].join(reference.rename("reference_index"), how="inner").dropna()
        rng = np.random.default_rng(seed)
        for column in ("mitotic_index", "rule_index") if rule else ("mitotic_index",):
            rho = spearmanr(joined[column], joined.reference_index).statistic
            null = [abs(spearmanr(rng.permutation(joined[column].to_numpy()), joined.reference_index).statistic)
                    for _ in range(int(shuffles))]
            summary[f"rho_{column}_vs_reference"] = float(rho)
            summary[f"shuffled_p95_{column}"] = float(np.percentile(null, 95))
        summary["genes_rho"] = int(len(joined))
    summary["matching"] = ("every gene and control guide is tested against the same pooled control rate "
                           "with the same call; the agreement uses the same genes for every call")
    return genes.sort_values("z", ascending=False), guides, summary
