"""Provide statistical tests and multiple-comparison helpers.

Group-comparison functions delegate test selection to
:mod:`spacr.figures.stats` while preserving this module's established call
signatures and result keys. Two groups use Student's t, Welch's t, or
Mann–Whitney U as supported by the data; larger designs use one-way ANOVA,
Welch's ANOVA, or Kruskal–Wallis. Results identify the selected test and
include the assumption checks used to select it.

:func:`perform_normality_tests` reports underpowered checks as uninformative,
and :func:`perform_levene_test` uses the median-centred Brown–Forsythe
statistic. Imports of the plotting-backed statistical engine remain local so
callers that only need adjustment or contingency-table helpers avoid loading
the plotting stack.

Arrayed-screen hit statistics
-----------------------------

:func:`score_arrayed_screen` scores every well of an arrayed screen against
its negative control: robust z (median/MAD), SSMD with the method-of-moments,
UMVUE and robust estimators for designs with and without replicates (Zhang
2011, J Biomol Screen 16:775), and the B-score (Brideau et al. 2003), whose
row and column effects come from :func:`median_polish`, a port of R's
``stats::medpolish``. Scores are computed per plate or against the pooled
negative control, hits are called at chosen thresholds, and
:func:`write_hit_report` writes the ranked hit table as CSV and one plate
heatmap per statistic through :func:`spacr.plot.save_figure`. Wells are
located by :mod:`spacr.plate_qc` and controls named in the
:mod:`spacr.well_spec` notation, and the per-plate Z' comes from the
control-chart screen's own :func:`~spacr.qt.widgets.control_chart.zprime_frame`.

The constants: ``MAD_SCALE`` is ``1 / Phi^-1(0.75)`` = 1.4826, which makes
the MAD of a normal sample estimate its standard deviation. B-scores use
R's rounded factor 1.4826 to match cellHTS2. ``SSMD_ESTIMATORS`` are ``mm``
(method of moments), ``umvue`` (uniformly minimal variance unbiased) and ``robust``
(median/MAD, SSMD*). ``DEFAULT_HIT_THRESHOLDS`` are 3 for every statistic:
SSMD 3 is Zhang's "strong" effect, and 3 robust sigma is the usual cut-off
for robust z and the B-score. ``MEDIAN_POLISH_MAX_ITER`` and
``MEDIAN_POLISH_EPS`` are R's ``medpolish`` defaults (10 and 0.01) for
general median polish. B-scores use cellHTS2's tighter stopping settings:
200 iterations and a tolerance of 1e-5.

Image-based profiling
---------------------

The profiling helpers turn Measure's per-object tables into well and
treatment profiles and score them, following pycytominer and copairs so the
numbers agree with those tools on the same features. Each object table is
aggregated to a per-well median, a plate map adds the treatment annotations,
features are normalised plate by plate against the negative-control wells
(robust MAD by default), uninformative and redundant features are removed
(variance, frequency, correlation, missing values and outliers), and
replicate wells are collapsed into consensus profiles. Replicate
reproducibility is scored as mean average precision (mAP) with copairs'
permutation null and Benjamini-Hochberg correction: phenotypic activity
(replicates against controls) and, given a phenotype label, phenotypic
consistency (treatments that share the label). Percent replicating is
reported beside it. Profiles are written as CSV and Parquet with
``Metadata_`` columns, the consensus also as GCT, with an mAP plot and a
consensus-similarity heatmap. Measure runs the whole recipe at the end of a
run when ``profiling`` is on.

Feature QC
----------

:func:`flag_degenerate_features` finds per-object feature columns that carry
no usable signal: all or mostly missing, numerically zero, constant, or
spike-dominated (a bulk with no spread and a few extreme rows, as the first
Zernike moment shows: ~1e-15 with rare ~3e-3 values, which after per-plate
scaling dominates every similarity). Measure reports the flagged columns at
the end of every complete run, beside ``measurements.db``, and removes them
from the object tables only when ``feature_qc_drop`` is on.
"""

from dataclasses import dataclass, field as _field
import inspect as _inspect
from math import lgamma as _lgamma
from statistics import NormalDist as _NormalDist
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import warnings as _warnings

from statsmodels.stats.multicomp import pairwise_tukeyhsd
import scikit_posthocs as sp
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact
import itertools
import re
from .multiple_testing import _multipletests, _posthoc_dunn
from .batch_correction import MAD_SCALE_ROUNDED, _center as _frame_center, _scale as _frame_scale

_ENGINE_TEST_NAMES = {
    "Student's t": 'T-test',
    "Welch's t": "Welch's T-test",
    'paired t': 'Paired T-test',
    'Wilcoxon signed-rank': 'Paired Wilcoxon test',
    'Mann-Whitney U': 'Mann-Whitney U test',
    'one-way ANOVA': 'One-way ANOVA',
    "Welch's ANOVA": "Welch's ANOVA",
    'Kruskal-Wallis': 'Kruskal-Wallis test',
}


def _grouped_values(df, grouping_column, data_column):
    """``{group: finite values}`` in the frame's own group order.

    Order matters: the sign of a t statistic is the sign of group 0 minus
    group 1, so the order the caller's frame presents the groups in is the
    order the result is reported in.

    Cleaning is delegated to the engine's own ``_clean`` rather than repeated
    here. Two spellings of "which values count" is the same class of defect as
    two spellings of "which test applies".
    """
    from .figures.stats import _clean

    return {group: _clean(df.loc[df[grouping_column] == group, data_column])
            for group in df[grouping_column].unique()}


def choose_p_adjust_method(num_groups, num_data_points):
    """Recommend a multiple-comparison correction method for the given design.

    :param num_groups: Number of unique groups being compared.
    :param num_data_points: Number of data points per group (balanced groups assumed).
    :returns: One of ``'holm'``, ``'fdr_bh'``, ``'sidak'``, or ``'bonferroni'``.
    """
    num_comparisons = (num_groups * (num_groups - 1)) // 2

    if num_comparisons <= 10 and num_data_points > 5:
        return 'holm'
    elif num_comparisons > 10 and num_data_points <= 5:
        return 'fdr_bh'
    elif num_comparisons <= 10:
        return 'sidak'
    else:
        return 'bonferroni'

def perform_normality_tests(df, grouping_column, data_columns):
    """Report per-group normality, and say when the check had no power.

    The verdict and the reported rows both come from
    :func:`spacr.figures.stats.check_normality`, so the summary and the detail
    cannot drift apart. That check is Shapiro-Wilk against a Bonferroni
    threshold across the groups, and it refuses -- reporting NaN and
    ``Informative=False`` -- when the smallest group is below
    :data:`spacr.figures.stats.MIN_N_FOR_ASSUMPTIONS`. A row whose statistic is
    NaN is not a failed computation; it means the group was too small to test.

    "Not rejected" is not read as "normal": on three replicates the data cannot
    support that decision.

    Groups with fewer than three observations are still reported as
    ``'Skipped'``: Shapiro-Wilk cannot run on two points.

    :param df: Input DataFrame containing the grouping and value columns.
    :param grouping_column: Column name identifying the group of each row.
    :param data_columns: Iterable of numeric column names to test.
    :returns: Tuple ``(is_normal, results)``. ``is_normal`` is True only when
        every requested column passes. ``results`` is a list of per-group dicts
        carrying ``Comparison``, ``Test Statistic``, ``p-value``, ``Test
        Name``, ``Column``, ``n``, ``Informative`` and ``Verdict``.
    """
    from .figures.stats import check_normality

    normality_results = []
    column_verdicts = []

    for column in data_columns:
        groups = _grouped_values(df, grouping_column, column)
        for group, data in groups.items():
            n_samples = int(data.size)

            if n_samples < 3:
                print(f"Skipping normality test for group '{group}' on column '{column}' - Not enough data.")
                normality_results.append({
                    'Comparison': f'Normality test for {group} on {column}',
                    'Test Statistic': None,
                    'p-value': None,
                    'Test Name': 'Skipped',
                    'Column': column,
                    'n': n_samples,
                    'Informative': False,
                    'Verdict': (f'{n_samples} observations, too few to run a '
                                f'normality test at all'),
                })
                continue

            check = check_normality([data])
            normality_results.append({
                'Comparison': f'Normality test for {group} on {column}',
                'Test Statistic': check.statistic,
                'p-value': check.p_value,
                'Test Name': check.name,
                'Column': column,
                'n': n_samples,
                'Informative': check.informative,
                'Verdict': check.verdict,
            })

        column_verdicts.append(
            check_normality(list(groups.values())).passed)

    is_normal = bool(column_verdicts) and all(column_verdicts)
    return is_normal, normality_results


def perform_levene_test(df, grouping_column, data_column):
    """Levene's test for equal variance, median-centred.

    Delegates to :func:`spacr.figures.stats.check_equal_variance`. Two of its
    rules affect the numbers a caller writes into a CSV:

    * The centring is the median (Brown-Forsythe), not SciPy's default mean.
      Median centring is less sensitive to non-normal data, and this function
      is called before the normality verdict is known.
    * Below :data:`spacr.figures.stats.MIN_N_FOR_ASSUMPTIONS` observations in
      the smallest group the result is ``(nan, nan)``. On three replicates
      Levene has almost no power, so "p = 0.7, variances are equal" means "we
      could not tell", and a printed 0.7 would invite that reading.

    :param df: Input DataFrame containing the grouping and value columns.
    :param grouping_column: Column name identifying the group of each row.
    :param data_column: Numeric column to test.
    :returns: Tuple ``(statistic, p_value)``, both NaN when the check had no
        power.
    """
    from .figures.stats import check_equal_variance

    groups = _grouped_values(df, grouping_column, data_column)
    check = check_equal_variance(list(groups.values()))
    return check.statistic, check.p_value


def perform_statistical_tests(df, grouping_column, data_columns, paired=False):
    """Run a supported group comparison for each data column.

    Parameters
    ----------
    df : pandas.DataFrame
        Data containing the grouping and numeric value columns.
    grouping_column : str
        Column identifying each observation's group.
    data_columns : iterable of str
        Numeric columns to test.
    paired : bool, default=False
        Request paired analysis. Paired analysis is not implemented; when
        enabled, no result rows are returned.

    Returns
    -------
    list of dict
        Per-column test name, statistic, p-value, sample counts, effect size,
        and selection rationale. Refused comparisons use
        ``Test Name='not testable'`` and include the reason.

    Notes
    -----
    :func:`spacr.figures.stats.compare` selects Student's t, Welch's t,
    Mann-Whitney U, one-way ANOVA, Welch's ANOVA, or Kruskal-Wallis from the
    available groups and informative assumption checks.
    """
    from .figures.stats import compare

    unique_groups = df[grouping_column].unique()
    test_results = []

    for column in data_columns:
        if paired:
            print("Performing paired tests (not implemented in this template).")
            continue

        groups = _grouped_values(df, grouping_column, column)
        counts = ' / '.join(str(int(values.size)) for values in groups.values())
        try:
            result = compare(groups)
        except ValueError as refusal:
            test_results.append({
                'Column': column,
                'Test Name': 'not testable',
                'Test Statistic': float('nan'),
                'p-value': float('nan'),
                'Groups': len(unique_groups),
                'n': counts,
                'Effect Size': float('nan'),
                'Effect': '',
                'Why This Test': str(refusal),
            })
            continue

        test_results.append({
            'Column': column,
            'Test Name': _ENGINE_TEST_NAMES.get(result.test, result.test),
            'Test Statistic': result.statistic,
            'p-value': result.p_value,
            'Groups': len(unique_groups),
            'n': ' / '.join(str(value) for value in result.n),
            'Effect Size': result.effect_size,
            'Effect': result.effect_name,
            'Why This Test': result.reason,
        })

    return test_results


def perform_posthoc_tests(df, grouping_column, data_column, is_normal):
    """Run pairwise post-hoc tests across groups with p-value adjustment.

    Uses Tukey HSD when data is normal, Dunn's test otherwise with a correction
    method chosen by :func:`choose_p_adjust_method`.

    ``is_normal`` should come from :func:`perform_normality_tests`, which is
    the one engine's verdict. Passing a hand-computed one puts the omnibus test
    and the pairwise tests on different footing -- Kruskal-Wallis across the
    groups followed by Tukey between them is two different assumptions about
    one dataset.

    :param df: Input DataFrame containing the grouping and value columns.
    :param grouping_column: Column name identifying the group of each row.
    :param data_column: Numeric column to compare across groups.
    :param is_normal: Whether the data satisfy the normality assumption.
    :returns: List of dicts with pairwise comparison metadata and p-values.
    """
    unique_groups = df[grouping_column].unique()
    posthoc_results = []

    if len(unique_groups) > 2:
        num_groups = len(unique_groups)
        num_data_points = len(df[data_column].dropna()) // num_groups
        p_adjust_method = choose_p_adjust_method(num_groups, num_data_points)

        if is_normal:
            measured = df[np.isfinite(df[data_column].astype(float))]
            tukey_result = pairwise_tukeyhsd(measured[data_column], measured[grouping_column], alpha=0.05)
            for comparison, p_value in zip(tukey_result._results_table.data[1:], tukey_result.pvalues):
                posthoc_results.append({
                    'Comparison': f"{comparison[0]} vs {comparison[1]}",
                    'Original p-value': None,
                    'Adjusted p-value': p_value,
                    'Adjusted Method': 'Tukey HSD',
                    'Test Name': 'Tukey HSD'
                })
        else:
            raw_dunn_result = sp.posthoc_dunn(df, val_col=data_column, group_col=grouping_column, p_adjust=None)
            adjusted_dunn_result = _posthoc_dunn(df, val_col=data_column, group_col=grouping_column, p_adjust=p_adjust_method)
            for i, group_a in enumerate(adjusted_dunn_result.index):
                for j, group_b in enumerate(adjusted_dunn_result.columns):
                    if i < j:
                        posthoc_results.append({
                            'Comparison': f"{group_a} vs {group_b}",
                            'Original p-value': raw_dunn_result.iloc[i, j],
                            'Adjusted p-value': adjusted_dunn_result.iloc[i, j],
                            'Adjusted Method': p_adjust_method,
                            'Test Name': "Dunn's Post-hoc"
                        })

    return posthoc_results

def chi_pairwise(raw_counts, verbose=False):
    """Run pairwise chi-square (or Fisher's exact) tests across group pairs.

    Uses Fisher's exact for 2x2 contingency tables and chi-square otherwise,
    then applies a multiple-comparison correction selected via
    :func:`choose_p_adjust_method`.

    Two degenerate inputs are routine for a sparse per-well contingency table
    and are reported rather than raised:

    * **Fewer than two groups.** There is no pair to compare, so an empty
      result frame is returned.
    * **A category no group observed**, or a group with no observations at all.
      ``chi2_contingency`` computes an expected frequency of zero and raises
      ``ValueError``. A category with zero counts on both sides of a pair
      carries no information about that pair, so it is dropped before testing,
      which is the standard handling. If dropping leaves fewer than two
      categories, or either group is empty, the test is undefined and the pair
      is reported with a NaN p-value and a reason instead of being silently
      omitted.

    :param raw_counts: Contingency-table DataFrame indexed by group.
    :param verbose: When True, print the resulting DataFrame.
    :returns: DataFrame with Group 1, Group 2, Test Name, p-value,
        p-value_adj, adj and note. Empty (with those columns) when there is
        no pair to compare.
    """
    columns = ['Group 1', 'Group 2', 'Test Name', 'p-value', 'p-value_adj',
               'adj', 'note']
    pairwise_results = []
    groups = raw_counts.index.unique()
    raw_p_values = []

    num_groups = len(groups)
    num_data_points = raw_counts.sum(axis=1).mean()

    if num_groups < 2:
        if verbose:
            print(f"\nPairwise Frequency Analysis: {num_groups} group(s), "
                  f"so there is no pair to compare.")
        return pd.DataFrame(columns=columns)

    p_adjust_method = choose_p_adjust_method(num_groups, num_data_points)

    for group1, group2 in itertools.combinations(groups, 2):
        pair = raw_counts.loc[[group1, group2]]
        kept = pair.loc[:, (pair != 0).any(axis=0)]
        contingency_table = kept.values
        note = ''
        n_dropped = pair.shape[1] - kept.shape[1]
        if n_dropped:
            note = f"{n_dropped} empty categor{'y' if n_dropped == 1 else 'ies'} dropped"

        if contingency_table.shape[1] < 2 or (contingency_table.sum(axis=1) == 0).any():
            empty_groups = [g for g, total in zip((group1, group2),
                                                  contingency_table.sum(axis=1))
                            if total == 0]
            reason = (f"no observations for {', '.join(map(str, empty_groups))}"
                      if empty_groups else
                      "fewer than two categories with any counts")
            pairwise_results.append({
                'Group 1': group1, 'Group 2': group2,
                'Test Name': 'not testable', 'p-value': float('nan'),
                'note': reason,
            })
            raw_p_values.append(float('nan'))
            continue

        if contingency_table.shape[1] == 2:
            oddsratio, p_value = fisher_exact(contingency_table)
            test_name = "Fisher's Exact Test"
        else:
            chi2_stat, p_value, _, _ = chi2_contingency(contingency_table)
            test_name = 'Pairwise Chi-Square Test'

        pairwise_results.append({
            'Group 1': group1,
            'Group 2': group2,
            'Test Name': test_name,
            'p-value': p_value,
            'note': note,
        })
        raw_p_values.append(p_value)

    raw = np.asarray(raw_p_values, dtype=float)
    testable = ~np.isnan(raw)
    corrected_p_values = np.full(raw.shape, np.nan)
    if testable.any():
        corrected_p_values[testable] = _multipletests(
            raw[testable], method=p_adjust_method)[1]

    for i, result in enumerate(pairwise_results):
        result['p-value_adj'] = corrected_p_values[i]

    pairwise_df = pd.DataFrame(pairwise_results)

    pairwise_df['adj'] = p_adjust_method
    pairwise_df = pairwise_df.reindex(columns=columns)

    if verbose:
        print("\nPairwise Frequency Analysis Results:")
        print(pairwise_df.to_string(index=False))

    return pairwise_df


MAD_SCALE = 1.0 / _NormalDist().inv_cdf(0.75)
HIT_METHODS = ("ssmd", "robust_z", "b_score")
HIT_METHOD_LABELS = {
    "ssmd": "SSMD",
    "robust_z": "robust z",
    "b_score": "B-score",
}

SSMD_ESTIMATORS = ("mm", "umvue", "robust")
HIT_DIRECTIONS = ("both", "up", "down")
HIT_SCOPES = ("plate", "pooled")

ROLE_NEGATIVE = "negative"
ROLE_POSITIVE = "positive"
ROLE_SAMPLE = "sample"
WELL_ROLES = (ROLE_NEGATIVE, ROLE_POSITIVE, ROLE_SAMPLE)

DEFAULT_HIT_THRESHOLDS = {"ssmd": 3.0, "robust_z": 3.0, "b_score": 3.0}
MEDIAN_POLISH_MAX_ITER = 10
MEDIAN_POLISH_EPS = 0.01
_BSCORE_MAD_SCALE = 1.4826


class HitScoringError(ValueError):
    """Raised when a screen cannot be scored; the message gives the remedy."""


def _finite(values) -> np.ndarray:
    """Return the finite entries of ``values`` as a flat float array."""
    array = np.asarray(values, dtype=float).ravel()
    return array[np.isfinite(array)]


def mad(values, *, scale: bool = True) -> float:
    """Median absolute deviation of the finite entries of ``values``.

    :param values: numbers; NaN and infinities are ignored.
    :param scale: multiply by :data:`MAD_SCALE` so the result estimates a
        normal standard deviation, as R's ``mad()`` does.
    :returns: the MAD, or NaN with no finite value.
    """
    data = _finite(values)
    if not data.size:
        return float("nan")
    return float(_frame_scale(data, True, constant=MAD_SCALE if scale else 1.0,
                              skipna=False, zero_scale="keep"))


def robust_z_scores(values, reference) -> np.ndarray:
    """Robust z against a reference: ``(x - median) / (1.4826 MAD)``.

    With the negative-control wells as ``reference`` this is Zhang's z*
    score: how far a well is from the negative control, in robust standard
    deviations of the negative control.

    :param values: the wells to score.
    :param reference: the reference wells, normally the negative controls.
    :returns: one score per value; NaN everywhere when the reference has
        fewer than two finite wells or no spread.
    """
    values = np.asarray(values, dtype=float)
    ref = _finite(reference)
    if ref.size < 2:
        return np.full(values.shape, np.nan)
    spread = mad(ref)
    if not np.isfinite(spread) or spread <= 0:
        return np.full(values.shape, np.nan)
    return (values - float(np.median(ref))) / spread


def _gamma_ratio(n: int) -> float:
    """``Gamma((n-1)/2) / Gamma((n-2)/2)``, through log-gamma for large n."""
    return float(np.exp(_lgamma((n - 1) / 2.0) - _lgamma((n - 2) / 2.0)))


def _check_estimator(estimator: str) -> None:
    """Refuse an SSMD estimator that is not one of :data:`SSMD_ESTIMATORS`."""
    if estimator not in SSMD_ESTIMATORS:
        raise HitScoringError(
            f"unknown SSMD estimator {estimator!r}; choose one of "
            f"{', '.join(SSMD_ESTIMATORS)}")


def ssmd_unreplicated(values, reference, estimator: str = "mm") -> np.ndarray:
    """SSMD of single wells against a negative reference, without replicates.

    Zhang (2011), assuming a tested well has the variability of the negative
    reference ``N``:

    * ``mm``: ``(x - mean_N) / (sqrt(2) s_N)``;
    * ``umvue``: ``(x - mean_N) / (sqrt(2 (n_N - 1) / K) s_N)`` with
      ``K = 2 (Gamma((n_N-1)/2) / Gamma((n_N-2)/2))^2``, needing ``n_N >= 3``;
    * ``robust`` (SSMD*): ``(x - median_N) / (1.4826 sqrt(2) MAD_N)``.

    :param values: the wells to score.
    :param reference: the negative-reference wells.
    :param estimator: one of :data:`SSMD_ESTIMATORS`.
    :returns: one SSMD per value; NaN where the reference cannot support the
        estimator (too few wells, or no spread).
    :raises HitScoringError: for an unknown estimator.
    """
    _check_estimator(estimator)
    values = np.asarray(values, dtype=float)
    if estimator == "robust":
        return robust_z_scores(values, reference) / np.sqrt(2.0)
    ref = _finite(reference)
    n = ref.size
    empty = np.full(values.shape, np.nan)
    if n < (3 if estimator == "umvue" else 2):
        return empty
    sd = float(ref.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        return empty
    ssmd = (values - float(ref.mean())) / (np.sqrt(2.0) * sd)
    if estimator == "umvue":
        k = 2.0 * _gamma_ratio(n) ** 2
        ssmd = ssmd * np.sqrt(k / (n - 1.0))
    return ssmd


def ssmd_replicated(differences, estimator: str = "umvue") -> float:
    """SSMD of one treatment from its replicate paired differences.

    ``differences`` are ``D_j = x_j - median(negative reference)`` for each
    replicate ``j``, the reference taken on the replicate's own plate (Zhang
    2011, screens with replicates):

    * ``mm``: ``mean(D) / sd(D)``;
    * ``umvue``: ``sqrt(2/(n-1)) Gamma((n-1)/2) / Gamma((n-2)/2) mean(D) /
      sd(D)``, needing ``n >= 3``;
    * ``robust``: ``median(D) / (1.4826 MAD(D))``.

    :param differences: the replicate differences of one treatment.
    :param estimator: one of :data:`SSMD_ESTIMATORS`.
    :returns: the SSMD, or NaN with too few replicates or no spread.
    :raises HitScoringError: for an unknown estimator.
    """
    _check_estimator(estimator)
    d = _finite(differences)
    n = d.size
    if estimator == "robust":
        spread = mad(d) if n >= 2 else float("nan")
        if not np.isfinite(spread) or spread <= 0:
            return float("nan")
        return float(np.median(d)) / spread
    if n < (3 if estimator == "umvue" else 2):
        return float("nan")
    sd = float(d.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        return float("nan")
    ssmd = float(d.mean()) / sd
    if estimator == "umvue":
        ssmd *= np.sqrt(2.0 / (n - 1.0)) * _gamma_ratio(n)
    return float(ssmd)


@dataclass
class MedianPolish:
    """Tukey's median polish of one plate: ``x = overall + row + column + residual``.

    :param overall: the fitted grand effect.
    :param row: one effect per plate row; NaN for a row with no fitted well.
    :param column: one effect per plate column; NaN likewise.
    :param residuals: the residual matrix; NaN where the input was NaN.
    :param iterations: sweeps run.
    :param converged: whether the relative change fell under the tolerance.
    """

    overall: float
    row: np.ndarray
    column: np.ndarray
    residuals: np.ndarray
    iterations: int
    converged: bool

    def fitted(self) -> np.ndarray:
        """The additive fit ``overall + row + column`` on the full grid."""
        return self.overall + self.row[:, None] + self.column[None, :]


def _nanmedian(array, axis=None):
    """``np.nanmedian`` returning NaN for an all-NaN slice, without a warning."""
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(array, axis=axis)


def median_polish(matrix, *, max_iter: int = MEDIAN_POLISH_MAX_ITER,
                  eps: float = MEDIAN_POLISH_EPS) -> MedianPolish:
    """Tukey's two-way median polish, NaN-aware, following R's ``medpolish``.

    The sweep order, the centring of the effects and the stopping rule are
    R's, so the fit matches ``stats::medpolish(x, na.rm = TRUE)`` and the
    cellHTS2 B-score built on it. A row or column with no finite well gets a
    NaN effect instead of a guessed one.

    :param matrix: 2-D array, NaN for a well left out of the fit.
    :param max_iter: most sweeps.
    :param eps: stop when ``|sum|r| - previous| < eps * sum|r|``.
    :returns: the :class:`MedianPolish`.
    :raises HitScoringError: for an input that is not two-dimensional.
    """
    z = np.array(matrix, dtype=float, copy=True)
    if z.ndim != 2:
        raise HitScoringError("median polish needs a two-dimensional plate")
    n_rows, n_cols = z.shape
    present = np.isfinite(z)
    z[~present] = np.nan
    row = np.zeros(n_rows)
    col = np.zeros(n_cols)
    overall = 0.0
    old = 0.0
    converged = False
    iterations = 0
    for iterations in range(1, int(max_iter) + 1):
        delta_r = np.nan_to_num(_nanmedian(z, axis=1))
        z = z - delta_r[:, None]
        row = row + delta_r
        delta = float(np.nan_to_num(_nanmedian(col)))
        col = col - delta
        overall += delta
        delta_c = np.nan_to_num(_nanmedian(z, axis=0))
        z = z - delta_c[None, :]
        col = col + delta_c
        delta = float(np.nan_to_num(_nanmedian(row)))
        row = row - delta
        overall += delta
        new = float(np.nansum(np.abs(z)))
        converged = new == 0 or abs(new - old) < eps * new
        if converged:
            break
        old = new
    row = np.where(present.any(axis=1), row, np.nan)
    col = np.where(present.any(axis=0), col, np.nan)
    return MedianPolish(overall=float(overall), row=row, column=col,
                        residuals=z, iterations=iterations,
                        converged=bool(converged))


def b_scores(matrix, *, fit_mask=None, scale: Optional[float] = None
             ) -> Tuple[np.ndarray, MedianPolish, float]:
    """B-score of every well on one plate (Brideau et al. 2003).

    Row and column effects are fitted by :func:`median_polish` on the wells
    in ``fit_mask`` (normally the sample wells, so a control column does not
    become a column effect), then removed from every well on the plate. The
    residuals are divided by the scaled MAD of the fitted wells' residuals,
    as cellHTS2 does; Brideau's unscaled MAD differs by the constant 1.4826
    only and ranks the wells identically. A row or column with no fitted
    well, such as a column holding only controls, has no effect to remove,
    so its wells are scored against the overall and the other effect alone.

    :param matrix: the plate, NaN for an absent well.
    :param fit_mask: boolean matrix of the wells the effects are fitted on;
        ``None`` fits on every finite well.
    :param scale: divide by this instead of the plate's own residual MAD,
        which is how the pooled scope applies the screen-wide MAD.
    :returns: ``(scores, polish, scale_used)``; a score is NaN for an absent
        well, and everywhere when the fitted residuals have no spread.

    The cellHTS2 Bscore settings override the looser stats::medpolish defaults.
    """
    values = np.asarray(matrix, dtype=float)
    fit = np.isfinite(values)
    if fit_mask is not None:
        fit &= np.asarray(fit_mask, dtype=bool)
    polish = median_polish(np.where(fit, values, np.nan),
                           max_iter=200, eps=1e-5)
    residuals = values - (polish.overall
                          + np.nan_to_num(polish.row)[:, None]
                          + np.nan_to_num(polish.column)[None, :])
    if scale is None:
        scale = mad(residuals[fit], scale=False) * _BSCORE_MAD_SCALE
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0:
        return np.full(values.shape, np.nan), polish, scale
    return residuals / scale, polish, scale


def call_hits(scores, threshold: float, direction: str = "both") -> np.ndarray:
    """Which scores pass ``threshold`` in ``direction``. NaN is never a hit.

    :param scores: the statistic per well.
    :param threshold: the cut-off; its sign is ignored.
    :param direction: ``both`` (``|s| >= t``), ``up`` (``s >= t``) or ``down``
        (``s <= -t``).
    :returns: a boolean array.
    :raises HitScoringError: for an unknown direction.
    """
    if direction not in HIT_DIRECTIONS:
        raise HitScoringError(
            f"unknown direction {direction!r}; choose one of "
            f"{', '.join(HIT_DIRECTIONS)}")
    s = np.asarray(scores, dtype=float)
    t = abs(float(threshold))
    finite = np.isfinite(s)
    filled = np.where(finite, s, 0.0)
    if direction == "up":
        hit = filled >= t
    elif direction == "down":
        hit = filled <= -t
    else:
        hit = np.abs(filled) >= t
    return hit & finite


def _levels(values) -> Tuple[str, ...]:
    """Normalise a level or a list of levels to a tuple of non-empty strings."""
    if values is None:
        return ()
    if isinstance(values, str):
        values = [values]
    return tuple(str(v) for v in values if str(v).strip())


def _well_mode(series: pd.Series) -> Any:
    """The most common non-null value among a well's objects, or None."""
    clean = series.dropna()
    if not len(clean):
        return None
    return clean.astype(str).mode().iloc[0]


def _layout_for(n_rows: int, n_cols: int) -> int:
    """The smallest :mod:`spacr.well_spec` layout holding an observed extent."""
    from . import well_spec

    for wells in sorted(well_spec.LAYOUTS):
        rows, cols = well_spec.LAYOUTS[wells]
        if n_rows <= rows and n_cols <= cols:
            return wells
    return max(well_spec.LAYOUTS)


def screen_wells(frame: pd.DataFrame, value_col: str, *,
                 plate_column: Optional[str] = None,
                 control_column: Optional[str] = None,
                 negative_levels=(), positive_levels=(),
                 negative_wells=None, positive_wells=None,
                 treatment_column: Optional[str] = None,
                 grouping: str = "mean", min_count: int = 0) -> pd.DataFrame:
    """Collapse a measurement table to one row per well, with each well's role.

    Wells are located by the plate-QC reader (:mod:`spacr.plate_qc`: ``prc``,
    a rowID/columnID pair or a ``well`` column), so this and the Plate Viewer
    agree about where every object sits. Controls are named by a column and
    its levels, as the control-chart screen names them, or by plate position
    in the ``negative_control_wells`` / ``positive_control_wells`` notation of
    :mod:`spacr.well_spec` (``c1``, ``r1``, ``A01``), or both.

    :param frame: per-object or per-well table.
    :param value_col: the measurement to score.
    :param plate_column: column naming the plate; default the reader's choice.
    :param control_column: column holding the control labels.
    :param negative_levels: level(s) of ``control_column`` that are the
        negative control.
    :param positive_levels: level(s) that are the positive control.
    :param negative_wells: well spec of the negative-control wells.
    :param positive_wells: well spec of the positive-control wells.
    :param treatment_column: column naming what is in each well, for the
        replicate SSMD; each well keeps its most common value.
    :param grouping: ``mean`` or ``median`` of the objects in a well.
    :param min_count: drop wells with fewer objects than this.
    :returns: one row per well: ``plateID``, ``well``, ``row_index``,
        ``column_index``, ``prc``, ``n``, ``value``, ``role`` and, when asked,
        ``treatment``.
    :raises HitScoringError: when the table cannot be scored.
    """
    from . import plate_qc, schema, well_spec

    if grouping not in ("mean", "median"):
        raise HitScoringError(
            f"grouping must be 'mean' or 'median', not {grouping!r}")
    if frame is None or not len(frame):
        raise HitScoringError("the table is empty")
    if value_col not in frame.columns:
        raise HitScoringError(f"the table has no column {value_col!r}")
    for label, column in (("control", control_column),
                          ("treatment", treatment_column),
                          ("plate", plate_column)):
        if column and column not in frame.columns:
            raise HitScoringError(
                f"the {label} column {column!r} is not in the table")
    negative_levels = _levels(negative_levels)
    positive_levels = _levels(positive_levels)
    overlap = set(negative_levels) & set(positive_levels)
    if overlap:
        raise HitScoringError(
            f"{', '.join(sorted(overlap))} is named both negative and "
            f"positive control")
    if (negative_levels or positive_levels) and not control_column:
        raise HitScoringError(
            "control levels are named but no control column to find them in")

    try:
        located, _notes = plate_qc._identify_wells(frame)
    except ValueError as exc:
        raise HitScoringError(str(exc)) from exc
    if plate_column:
        located["plateID"] = frame[plate_column].astype(str).to_numpy()
    located["row_index"] = located["rowID"].map(plate_qc.parse_row_label)
    located["column_index"] = located["columnID"].map(
        plate_qc.parse_column_label)
    located = located.dropna(subset=["row_index", "column_index"])
    if not len(located):
        raise HitScoringError("no row of the table sits in a readable well")
    located["row_index"] = located["row_index"].astype(int)
    located["column_index"] = located["column_index"].astype(int)
    located["plateID"] = located["plateID"].astype(str)
    located["__value__"] = pd.to_numeric(located[value_col], errors="coerce")

    keys = ["plateID", "row_index", "column_index"]
    grouped = located.groupby(keys, sort=True, observed=True)
    wells = grouped["__value__"].agg(grouping).rename("value").to_frame()
    wells["n"] = grouped.size()
    if control_column:
        wells["__label__"] = grouped[control_column].agg(_well_mode)
    if treatment_column:
        wells["treatment"] = grouped[treatment_column].agg(_well_mode)
    wells = wells.reset_index()
    if min_count and int(min_count) > 0:
        wells = wells[wells["n"] >= int(min_count)].reset_index(drop=True)
    if not len(wells):
        raise HitScoringError(
            f"no well has {int(min_count)} or more objects; lower min_count")

    negative = np.zeros(len(wells), dtype=bool)
    positive = np.zeros(len(wells), dtype=bool)
    if control_column:
        labels = wells["__label__"].astype(str).to_numpy()
        negative |= np.isin(labels, list(negative_levels))
        positive |= np.isin(labels, list(positive_levels))
        wells = wells.drop(columns="__label__")
    if negative_wells or positive_wells:
        layout = _layout_for(int(wells["row_index"].max()),
                             int(wells["column_index"].max()))
        cells = list(zip(wells["row_index"].astype(int),
                         wells["column_index"].astype(int)))
        try:
            neg_cells = well_spec.parse(negative_wells, layout)
            pos_cells = well_spec.parse(positive_wells, layout)
        except well_spec.WellSpecError as exc:
            raise HitScoringError(str(exc)) from exc
        negative |= np.asarray([c in neg_cells for c in cells], dtype=bool)
        positive |= np.asarray([c in pos_cells for c in cells], dtype=bool)
    clash = negative & positive
    if clash.any():
        raise HitScoringError(
            f"{int(clash.sum())} well(s) are named both negative and "
            f"positive control")
    role = np.full(len(wells), ROLE_SAMPLE, dtype=object)
    role[negative] = ROLE_NEGATIVE
    role[positive] = ROLE_POSITIVE
    wells["role"] = role
    wells["well"] = [plate_qc.well_id(r, c) for r, c in
                     zip(wells["row_index"], wells["column_index"])]
    wells["prc"] = [schema.compose_prc(p, int(r), int(c)) for p, r, c in
                    zip(wells["plateID"], wells["row_index"],
                        wells["column_index"])]
    order = ["plateID", "well", "row_index", "column_index", "prc", "n",
             "value", "role"] + (["treatment"] if treatment_column else [])
    wells = wells[order]
    wells.attrs = {"value_col": value_col, "grouping": grouping,
                   "min_count": int(min_count or 0)}
    return wells


def _plate_grid(rows: np.ndarray, cols: np.ndarray, values) -> np.ndarray:
    """Place per-well values onto the plate's nominal grid, NaN elsewhere."""
    from . import plate_qc

    _fmt, n_rows, n_cols = plate_qc.infer_plate_format(int(rows.max()),
                                                        int(cols.max()))
    grid = np.full((n_rows, n_cols), np.nan)
    grid[rows - 1, cols - 1] = np.asarray(values, dtype=float)
    return grid


@dataclass
class ArrayedHitResult:
    """Per-well scores, per-treatment SSMD and per-plate QC of one screen.

    :param wells: one row per well with ``robust_z``, ``ssmd``, ``b_score``,
        ``difference``, the ``hit_<method>`` flags, ``hit`` (by
        ``options['rank_by']``) and ``rank``.
    :param treatments: replicate SSMD per treatment; empty without a
        treatment column.
    :param plates: per-plate summary including Z'.
    :param options: the settings the scores were computed with.
    :param notes: sentences about what could not be scored and why.
    """

    wells: pd.DataFrame
    treatments: pd.DataFrame
    plates: pd.DataFrame
    options: Dict[str, Any]
    notes: List[str] = _field(default_factory=list)

    def hits(self) -> pd.DataFrame:
        """The called sample wells, strongest first."""
        return hit_table(self.wells)

    def report(self) -> str:
        """The result in sentences, for a text panel or a log."""
        o = self.options
        method = HIT_METHOD_LABELS.get(o["rank_by"], o["rank_by"])
        samples = int((self.wells["role"] == ROLE_SAMPLE).sum())
        lines = [
            f"Hit scoring of {o['value_col']} over {len(self.plates)} "
            f"plate(s) and {samples} sample well(s), against the negative "
            f"control ({o['scope']} scope, SSMD estimator "
            f"{o['ssmd_estimator']}).",
            f"Hits called by {method} at {o['thresholds'][o['rank_by']]:g} "
            f"({o['direction']}): {int(self.wells['hit'].sum())}.",
        ]
        for name in HIT_METHODS:
            count = int(self.wells[f"hit_{name}"].sum())
            lines.append(
                f"  {HIT_METHOD_LABELS[name]} at {o['thresholds'][name]:g}: "
                f"{count} well(s)")
        if len(self.treatments):
            lines.append(
                f"Replicate SSMD ({o['replicate_estimator']}) over "
                f"{len(self.treatments)} treatment(s): "
                f"{int(self.treatments['hit'].sum())} called.")
        for _, row in self.plates.iterrows():
            z = row.get("zprime")
            if z is not None and np.isfinite(z):
                lines.append(f"  plate {row['plateID']}: Z' = {z:.2f}")
        lines.extend(self.notes)
        return "\n".join(lines)


def score_screen(wells: pd.DataFrame, *, scope: str = "plate",
                 ssmd_estimator: str = "mm",
                 replicate_estimator: str = "umvue",
                 thresholds: Optional[Dict[str, float]] = None,
                 direction: str = "both", rank_by: str = "ssmd"
                 ) -> ArrayedHitResult:
    """Score every well of an arrayed screen against its negative control.

    Robust z and SSMD are taken against the negative-control wells of the
    well's own plate (``scope='plate'``) or of every plate together
    (``scope='pooled'``). The B-score is always fitted per plate, because row
    and column effects belong to a plate; the pooled scope divides by the
    screen-wide residual MAD instead of each plate's own. Controls are scored
    too, which is how a positive control shows the assay window, but only
    sample wells are called as hits.

    :param wells: the table :func:`screen_wells` returns.
    :param scope: one of :data:`HIT_SCOPES`.
    :param ssmd_estimator: per-well SSMD estimator, one of
        :data:`SSMD_ESTIMATORS`.
    :param replicate_estimator: SSMD estimator for treatments with
        replicates.
    :param thresholds: cut-off per method; missing ones use
        :data:`DEFAULT_HIT_THRESHOLDS`.
    :param direction: one of :data:`HIT_DIRECTIONS`.
    :param rank_by: the method that decides ``hit`` and ``rank``.
    :returns: an :class:`ArrayedHitResult`.
    :raises HitScoringError: for an unknown option or a screen without
        negative-control wells.
    """
    if scope not in HIT_SCOPES:
        raise HitScoringError(
            f"unknown scope {scope!r}; choose one of {', '.join(HIT_SCOPES)}")
    if rank_by not in HIT_METHODS:
        raise HitScoringError(
            f"unknown method {rank_by!r}; choose one of "
            f"{', '.join(HIT_METHODS)}")
    _check_estimator(ssmd_estimator)
    _check_estimator(replicate_estimator)
    if direction not in HIT_DIRECTIONS:
        raise HitScoringError(
            f"unknown direction {direction!r}; choose one of "
            f"{', '.join(HIT_DIRECTIONS)}")
    cuts = dict(DEFAULT_HIT_THRESHOLDS)
    cuts.update({k: abs(float(v)) for k, v in (thresholds or {}).items()
                 if k in HIT_METHODS and v is not None})

    out = wells.copy().reset_index(drop=True)
    notes: List[str] = []
    values = out["value"].to_numpy(dtype=float)
    plates_col = out["plateID"].astype(str).to_numpy()
    role = out["role"].to_numpy()
    negative = role == ROLE_NEGATIVE
    sample = role == ROLE_SAMPLE
    if not negative.any():
        raise HitScoringError(
            "no negative-control well: robust z and SSMD are distances from "
            "the negative control. Name its level or its wells.")

    plate_names = list(dict.fromkeys(plates_col))
    robust = np.full(len(out), np.nan)
    ssmd = np.full(len(out), np.nan)
    diff = np.full(len(out), np.nan)
    pooled_ref = values[negative]
    for plate in plate_names:
        on = plates_col == plate
        ref = pooled_ref if scope == "pooled" else values[on & negative]
        if _finite(ref).size < 2:
            notes.append(
                f"plate {plate}: fewer than two negative-control wells with a "
                f"value, so robust z and SSMD are not defined there")
            continue
        robust[on] = robust_z_scores(values[on], ref)
        ssmd[on] = ssmd_unreplicated(values[on], ref, ssmd_estimator)
        diff[on] = values[on] - float(np.median(_finite(ref)))
        if not np.isfinite(ssmd[on]).any():
            notes.append(
                f"plate {plate}: the negative control cannot support the "
                f"{ssmd_estimator} SSMD (too few wells or no spread)")

    grids = {}
    residual_pool: List[np.ndarray] = []
    row_index = out["row_index"].to_numpy(dtype=int)
    column_index = out["column_index"].to_numpy(dtype=int)
    for plate in plate_names:
        on = np.flatnonzero(plates_col == plate)
        rows, cols = row_index[on], column_index[on]
        grid = _plate_grid(rows, cols, values[on])
        fit = _plate_grid(rows, cols, sample[on].astype(float)) == 1.0
        _scores, polish, _scale = b_scores(grid, fit_mask=fit)
        grids[plate] = (on, rows, cols, grid, fit)
        residuals = grid - polish.fitted()
        residual_pool.append(residuals[fit & np.isfinite(residuals)])
    pooled_scale = (mad(np.concatenate(residual_pool), scale=False)
                    * _BSCORE_MAD_SCALE if residual_pool
                    else float("nan"))
    b = np.full(len(out), np.nan)
    polishes: Dict[str, Tuple[MedianPolish, float]] = {}
    for plate in plate_names:
        on, rows, cols, grid, fit = grids[plate]
        scores, polish, scale = b_scores(
            grid, fit_mask=fit,
            scale=pooled_scale if scope == "pooled" else None)
        polishes[plate] = (polish, scale)
        b[on] = scores[rows - 1, cols - 1]
        if not np.isfinite(scores).any():
            notes.append(f"plate {plate}: too few sample wells for a B-score")

    out["robust_z"] = robust
    out["ssmd"] = ssmd
    out["b_score"] = b
    out["difference"] = diff
    for name in HIT_METHODS:
        out[f"hit_{name}"] = call_hits(out[name], cuts[name], direction) & sample
    out["n_methods_called"] = out[[f"hit_{m}" for m in HIT_METHODS]].sum(
        axis=1).astype(int)
    out["hit"] = out[f"hit_{rank_by}"]
    out["rank"] = _rank(out[rank_by].to_numpy(dtype=float), sample, direction)

    options = {"value_col": wells.attrs.get("value_col", "value"),
               "scope": scope, "ssmd_estimator": ssmd_estimator,
               "replicate_estimator": replicate_estimator,
               "thresholds": cuts, "direction": direction,
               "rank_by": rank_by}
    treatments = treatment_ssmd(out, estimator=replicate_estimator,
                                threshold=cuts["ssmd"], direction=direction)
    plates = _plate_summary(out, plate_names, polishes)
    return ArrayedHitResult(wells=out, treatments=treatments, plates=plates,
                            options=options, notes=notes)


def _rank(scores: np.ndarray, eligible: np.ndarray, direction: str
          ) -> np.ndarray:
    """1-based rank of each eligible finite score, strongest first; NaN else."""
    if direction == "both":
        key = np.abs(scores)
    elif direction == "up":
        key = scores
    else:
        key = -scores
    ok = np.asarray(eligible, dtype=bool) & np.isfinite(key)
    rank = np.full(scores.shape, np.nan)
    order = np.flatnonzero(ok)[np.argsort(-key[ok], kind="stable")]
    rank[order] = np.arange(1, order.size + 1)
    return rank


def treatment_ssmd(scored: pd.DataFrame, *, estimator: str = "umvue",
                   threshold: float = DEFAULT_HIT_THRESHOLDS["ssmd"],
                   direction: str = "both") -> pd.DataFrame:
    """Replicate SSMD per treatment from the sample wells' paired differences.

    :param scored: the ``wells`` of an :class:`ArrayedHitResult`; without a
        ``treatment`` column the result is empty.
    :param estimator: one of :data:`SSMD_ESTIMATORS`.
    :param threshold: SSMD cut-off for the ``hit`` call.
    :param direction: one of :data:`HIT_DIRECTIONS`.
    :returns: one row per treatment, strongest first: ``treatment``,
        ``n_replicates``, ``plates``, ``mean_difference``, ``ssmd_mm``,
        ``ssmd_umvue``, ``ssmd_robust``, ``ssmd`` (the chosen estimator),
        ``median_robust_z``, ``median_b_score``, ``hit`` and ``rank``.
    """
    _check_estimator(estimator)
    columns = ["treatment", "n_replicates", "plates", "mean_difference",
               "ssmd_mm", "ssmd_umvue", "ssmd_robust", "ssmd",
               "median_robust_z", "median_b_score", "hit", "rank"]
    if "treatment" not in scored.columns:
        return pd.DataFrame(columns=columns)
    rows = scored[(scored["role"] == ROLE_SAMPLE)
                  & scored["treatment"].notna()]
    records = []
    for name, group in rows.groupby("treatment", sort=True):
        d = group["difference"].to_numpy(dtype=float)
        finite = np.isfinite(d)
        record = {
            "treatment": name,
            "n_replicates": int(finite.sum()),
            "plates": ",".join(sorted(set(group["plateID"].astype(str)))),
            "mean_difference": float(d[finite].mean()) if finite.any()
            else float("nan"),
        }
        for est in SSMD_ESTIMATORS:
            record[f"ssmd_{est}"] = ssmd_replicated(d, est)
        record["ssmd"] = record[f"ssmd_{estimator}"]
        record["median_robust_z"] = float(_nanmedian(
            group["robust_z"].to_numpy(dtype=float)))
        record["median_b_score"] = float(_nanmedian(
            group["b_score"].to_numpy(dtype=float)))
        records.append(record)
    if not records:
        return pd.DataFrame(columns=columns)
    table = pd.DataFrame(records)
    table["hit"] = call_hits(table["ssmd"], threshold, direction)
    table["rank"] = _rank(table["ssmd"].to_numpy(dtype=float),
                          np.ones(len(table), dtype=bool), direction)
    return table.sort_values("rank", na_position="last",
                             ignore_index=True)[columns]


def _plate_summary(scored: pd.DataFrame, plate_names: Sequence[str],
                   polishes: Dict[str, Tuple[MedianPolish, float]]
                   ) -> pd.DataFrame:
    """One row per plate: control counts and spread, Z', hits, polish state.

    Z' comes from :func:`spacr.qt.widgets.control_chart.zprime_frame` on the
    well values, the function the control-chart screen charts, so the two
    never disagree about a plate's assay window.
    """
    records = []
    for plate in plate_names:
        on = scored[scored["plateID"].astype(str) == plate]
        neg = _finite(on.loc[on["role"] == ROLE_NEGATIVE, "value"])
        pos = on[on["role"] == ROLE_POSITIVE]
        polish, scale = polishes[plate]
        record = {
            "plateID": plate,
            "n_wells": int(len(on)),
            "n_sample": int((on["role"] == ROLE_SAMPLE).sum()),
            "n_negative": int(neg.size),
            "n_positive": int(len(pos)),
            "negative_median": float(np.median(neg)) if neg.size
            else float("nan"),
            "negative_mad": mad(neg),
            "negative_mean": float(neg.mean()) if neg.size else float("nan"),
            "negative_sd": float(neg.std(ddof=1)) if neg.size > 1
            else float("nan"),
            "positive_median_ssmd": float(_nanmedian(
                pos["ssmd"].to_numpy(dtype=float))) if len(pos)
            else float("nan"),
            "b_score_scale": scale,
            "polish_iterations": polish.iterations,
            "polish_converged": polish.converged,
        }
        for method in HIT_METHODS:
            record[f"hits_{method}"] = int(on[f"hit_{method}"].sum())
        records.append(record)
    table = pd.DataFrame(records)
    table["zprime"] = np.nan
    try:
        from .qt.widgets.control_chart import (ControlChartSpec,
                                               ZPRIME_PLATE, ZPRIME_VALUE,
                                               zprime_frame)
        spec = ControlChartSpec(
            value="value", plate="plateID", control_column="role",
            control_levels=(ROLE_POSITIVE, ROLE_NEGATIVE),
            positive_levels=(ROLE_POSITIVE,),
            negative_levels=(ROLE_NEGATIVE,))
        zp = zprime_frame(scored, spec)
        mapping = dict(zip(zp[ZPRIME_PLATE].astype(str), zp[ZPRIME_VALUE]))
        table["zprime"] = table["plateID"].map(mapping).astype(float)
    except (ImportError, ValueError):
        pass
    return table


def hit_table(scored: pd.DataFrame, *, hits_only: bool = True
              ) -> pd.DataFrame:
    """The ranked hit table: sample wells, strongest first.

    :param scored: the ``wells`` of an :class:`ArrayedHitResult`.
    :param hits_only: keep only the called wells.
    :returns: the ranked rows with the identifying columns first.
    """
    rows = scored[scored["role"] == ROLE_SAMPLE]
    if hits_only:
        rows = rows[rows["hit"].astype(bool)]
    lead = ["rank", "plateID", "well", "prc"] + (
        ["treatment"] if "treatment" in rows.columns else []) + [
        "n", "value", "ssmd", "robust_z", "b_score", "n_methods_called"]
    rest = [c for c in rows.columns if c not in lead]
    return rows.sort_values("rank", na_position="last",
                            ignore_index=True)[lead + rest]


def score_arrayed_screen(frame: pd.DataFrame, value_col: str, *,
                         plate_column: Optional[str] = None,
                         control_column: Optional[str] = None,
                         negative_levels=(), positive_levels=(),
                         negative_wells=None, positive_wells=None,
                         treatment_column: Optional[str] = None,
                         grouping: str = "mean", min_count: int = 0,
                         **options) -> ArrayedHitResult:
    """:func:`screen_wells` then :func:`score_screen`, in one call.

    Example:
        .. code-block:: python

            from spacr.sp_stats import score_arrayed_screen, write_hit_report
            result = score_arrayed_screen(
                df, 'cell_area', negative_wells='c1', positive_wells='c24',
                treatment_column='gene', rank_by='ssmd', scope='plate')
            write_hit_report(result, 'results/hits')

    :param frame: the measurement table.
    :param value_col: the measurement to score.
    :param options: passed to :func:`score_screen` (``scope``,
        ``ssmd_estimator``, ``replicate_estimator``, ``thresholds``,
        ``direction``, ``rank_by``).
    :returns: an :class:`ArrayedHitResult`.
    """
    wells = screen_wells(
        frame, value_col, plate_column=plate_column,
        control_column=control_column, negative_levels=negative_levels,
        positive_levels=positive_levels, negative_wells=negative_wells,
        positive_wells=positive_wells, treatment_column=treatment_column,
        grouping=grouping, min_count=min_count)
    return score_screen(wells, **options)


def hit_heatmap(result: ArrayedHitResult, method: str, *,
                target: Optional[str] = None):
    """Every plate's ``method`` scores on one diverging scale, hits outlined.

    Drawn by :func:`spacr.figures.plates.build_plates`, the house plate small
    multiple, with :func:`spacr.figures.plates.score_ramp` and a scale
    symmetric about zero, so the same colour is the same score on every plate
    and on either side of the negative control.

    :param result: the scored screen.
    :param method: one of :data:`HIT_METHODS`.
    :param target: ``'screen'`` or ``'print'``; default the preference.
    :returns: ``(figure, panel)`` as ``build_plates`` returns them.
    :raises HitScoringError: for an unknown method.
    """
    from .figures.plates import build_plates, score_ramp
    from .figures.style import theme_target

    if method not in HIT_METHODS:
        raise HitScoringError(
            f"unknown method {method!r}; choose one of "
            f"{', '.join(HIT_METHODS)}")
    target = target or theme_target()
    frame = result.wells[["prc", method]].copy()
    frame[f"hit_{method}"] = result.wells[f"hit_{method}"].astype(float)
    scores = _finite(frame[method])
    cut = float(result.options["thresholds"][method])
    span = cut
    if scores.size:
        span = max(cut, float(np.quantile(np.abs(scores), 0.98)))
    return build_plates(frame, method, grouping="mean",
                        cmap=score_ramp(target), limits=(-span, span),
                        target=target, outline=f"hit_{method}")


def write_hit_report(result: ArrayedHitResult, out_dir, *,
                     methods: Sequence[str] = HIT_METHODS,
                     target: Optional[str] = None) -> Dict[str, str]:
    """Write the scored screen: CSV tables and one plate heatmap per method.

    Figures go through :func:`spacr.plot.save_figure`, so their format,
    resolution and print repaint follow the user's figure preferences. The
    low-contrast colour warning is off for these: the centre of a diverging
    score map is near the page colour on purpose, because a score of zero
    is the negative control and is meant to recede.

    :param result: the scored screen.
    :param out_dir: folder to write into; created if absent.
    :param methods: which heatmaps to draw.
    :param target: figure target passed to :func:`hit_heatmap`.
    :returns: ``{name: path}`` of everything written: ``hit_table`` (the
        ranked hits), ``hit_scores_wells``, ``hit_plates``,
        ``hit_treatments`` with a treatment column, and
        ``hit_heatmap_<method>`` per figure.
    """
    import os

    from .figures.plates import plate_figure_name
    from .plot import save_figure
    from .tabular import write_table

    os.makedirs(out_dir, exist_ok=True)
    written: Dict[str, str] = {}
    tables = {"hit_table": hit_table(result.wells),
              "hit_scores_wells": result.wells,
              "hit_plates": result.plates}
    if len(result.treatments):
        tables["hit_treatments"] = result.treatments
    for name, table in tables.items():
        path = os.path.join(str(out_dir), f"{name}.csv")
        write_table(table, path, canonicalise=False)
        written[name] = path
    for method in methods:
        figure, panel = hit_heatmap(result, method, target=target)
        if not panel.drawn:
            import matplotlib.pyplot as plt

            plt.close(figure)
            continue
        path = os.path.join(str(out_dir),
                            plate_figure_name(method, prefix="hit_heatmap"))
        written[f"hit_heatmap_{method}"] = save_figure(
            figure, path, close=True, announce_colours=False)
    return written


_RDKIT_INSTALL = (
    "Drawing structures and clustering compounds needs RDKit, and {module} "
    "could not be imported. Install it into the spaCR environment with "
    "'pip install rdkit' (or 'conda install -c conda-forge rdkit') and "
    "reopen spaCR.")
_SMILES_COLUMNS = ("smiles", "canonical_smiles", "isomeric_smiles")
_COMPOUND_COLUMNS = ("compound", "compound_id", "compound_name", "name",
                     "treatment", "id")
_CHEMISTRY_SIMILARITY = 0.6
_MORGAN_RADIUS = 2
_MORGAN_BITS = 2048
_STRUCTURE_LIMIT = 24


def _rdkit():
    """RDKit's ``Chem``, ``DataStructs`` and ``Draw``, imported on first use.

    :returns: ``(Chem, DataStructs, Draw)``.
    :raises ImportError: with the install instructions when RDKit is absent.
    """
    from .tabular import _require_optional

    chem = _require_optional("rdkit.Chem", _RDKIT_INSTALL)
    data_structs = _require_optional("rdkit.DataStructs", _RDKIT_INSTALL)
    draw = _require_optional("rdkit.Chem.Draw", _RDKIT_INSTALL)
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    return chem, data_structs, draw


def _rdkit_available() -> bool:
    """Whether RDKit can be imported, without importing it twice."""
    try:
        _rdkit()
    except ImportError:
        return False
    return True


def _column_named(frame: pd.DataFrame, names: Sequence[str]) -> Optional[str]:
    """The first column of ``frame`` whose name matches ``names``, any case."""
    lower = {str(column).lower(): column for column in frame.columns}
    for name in names:
        if name in lower:
            return lower[name]
    return None


def _read_compound_map(source) -> pd.DataFrame:
    """A compound table: which compound, with which SMILES, is in which well.

    Read through :func:`spacr.tabular.read_table` (CSV, TSV, Excel, Parquet)
    or taken as a frame. A SMILES column is required (``smiles``,
    ``canonical_smiles`` or ``isomeric_smiles``, any case). The compound is
    named by ``compound``, ``compound_id``, ``compound_name``, ``name``,
    ``treatment`` or ``id``, and is the SMILES itself when none is present.
    Wells are placed by a well column (``A01``), a ``prc`` or a row and
    column pair, with an optional plate column; a table without well
    positions is joined to the screen by compound name instead.

    :param source: a path or a DataFrame; a frame this function returned
        is passed through unchanged.
    :returns: ``compound``, ``smiles`` and, when the table places wells,
        ``row_index`` and ``column_index``, plus ``plateID`` when it names
        plates.
    :raises HitScoringError: without a SMILES column or any SMILES.
    """
    from . import plate_qc
    from .tabular import read_table

    frame = (source.copy() if isinstance(source, pd.DataFrame)
             else read_table(source, report=None))
    if frame.attrs.get("compound_map"):
        return frame
    smiles_col = _column_named(frame, _SMILES_COLUMNS)
    if smiles_col is None:
        raise HitScoringError(
            "the compound table has no SMILES column; name one 'smiles'")
    name_col = _column_named(frame, _COMPOUND_COLUMNS)
    out = pd.DataFrame({"smiles": frame[smiles_col].astype(str).str.strip()})
    out["compound"] = (frame[name_col].astype(str).str.strip() if name_col
                       else out["smiles"])
    keep = out["smiles"].ne("") & frame[smiles_col].notna()
    if "wellID" in frame.columns and "well" not in frame.columns:
        frame = frame.rename(columns={"wellID": "well"})
    try:
        located, _notes = plate_qc._identify_wells(frame)
    except ValueError:
        located = None
    if located is not None:
        rows = located["rowID"].map(plate_qc.parse_row_label)
        cols = located["columnID"].map(plate_qc.parse_column_label)
        if (rows.notna() & cols.notna()).any():
            out["row_index"] = rows
            out["column_index"] = cols
            keep &= rows.notna() & cols.notna()
            if plate_qc._first_column(frame, ("plateID", "plate_name",
                                              "plate")) or (
                    "prc" in frame.columns):
                out["plateID"] = located["plateID"].astype(str)
    out = out[keep].reset_index(drop=True)
    if not len(out):
        raise HitScoringError("the compound table lists no SMILES")
    for column in ("row_index", "column_index"):
        if column in out.columns:
            out[column] = out[column].astype(int)
    out.attrs["compound_map"] = True
    return out


def _attach_compounds(wells: pd.DataFrame, compounds: pd.DataFrame
                      ) -> pd.DataFrame:
    """The scored wells with each well's ``compound`` and ``smiles``.

    Joined by plate position when the compound table places wells (on every
    plate alike when it names none), otherwise by compound name against the
    screen's ``treatment`` column.

    :param wells: the ``wells`` of an :class:`ArrayedHitResult`.
    :param compounds: from :func:`_read_compound_map`.
    :returns: ``wells`` with ``compound`` and ``smiles``; wells without a
        compound keep them empty.
    :raises HitScoringError: when the two tables share no key.
    """
    base = wells.drop(columns=[c for c in ("compound", "smiles")
                               if c in wells.columns])
    if "row_index" in compounds.columns:
        keys = ["row_index", "column_index"]
        if "plateID" in compounds.columns:
            keys = ["plateID"] + keys
        table = compounds.drop_duplicates(keys)[keys + ["compound", "smiles"]]
        right = table.assign(**({"plateID": table["plateID"].astype(str)}
                                if "plateID" in keys else {}))
        left = base.assign(**({"plateID": base["plateID"].astype(str)}
                              if "plateID" in keys else {}))
        joined = left.merge(right, on=keys, how="left")
        joined["plateID"] = base["plateID"].to_numpy()
    elif "treatment" in base.columns:
        table = compounds.drop_duplicates("compound")[["compound", "smiles"]]
        joined = base.assign(compound=base["treatment"].astype(str)).merge(
            table, on="compound", how="left")
        joined.loc[joined["smiles"].isna(), "compound"] = None
    else:
        raise HitScoringError(
            "the compound table places no wells, so it is joined by compound "
            "name: pick the Treatment column that names each well's compound")
    joined.index = wells.index
    joined.attrs = dict(wells.attrs)
    return joined


def _fingerprints(smiles: Sequence[str]):
    """Morgan fingerprints (radius 2, 2048 bits) and canonical SMILES.

    :param smiles: SMILES strings.
    :returns: ``(fingerprints, canonical)``, each ``None`` where the SMILES
        does not parse.
    :raises ImportError: with the install instructions without RDKit.
    """
    chem, _data_structs, _draw = _rdkit()
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=_MORGAN_RADIUS, fpSize=_MORGAN_BITS)
    prints, canonical = [], []
    for text in smiles:
        mol = chem.MolFromSmiles(str(text)) if text else None
        prints.append(None if mol is None else generator.GetFingerprint(mol))
        canonical.append(None if mol is None else chem.MolToSmiles(mol))
    return prints, canonical


def _butina(prints: Sequence, similarity: float) -> List[Tuple[int, ...]]:
    """Butina clustering on Tanimoto similarity.

    Every compound whose similarity to a centroid reaches ``similarity``
    joins it; centroids are taken in order of how many neighbours they have,
    ties by position, so the result does not depend on the platform.

    :param prints: fingerprints, all valid.
    :param similarity: the Tanimoto similarity a member needs to its
        centroid, between 0 and 1.
    :returns: clusters as index tuples, centroid first, largest first.
    """
    _chem, data_structs, _draw = _rdkit()
    n = len(prints)
    neighbours = []
    for i in range(n):
        sims = np.asarray(data_structs.BulkTanimotoSimilarity(prints[i],
                                                              list(prints)))
        neighbours.append(set(np.flatnonzero(sims >= similarity).tolist()))
    left = set(range(n))
    clusters = []
    for centroid in sorted(range(n), key=lambda i: (-len(neighbours[i]), i)):
        if centroid not in left:
            continue
        members = sorted(neighbours[centroid] & left - {centroid})
        clusters.append((centroid, *members))
        left -= {centroid, *members}
    return clusters


@dataclass
class _ChemistryResult:
    """A scored compound screen with structures, clusters and SAR tables.

    :param sar: one row per compound: SMILES, cluster, potency, phenotype
        and host toxicity.
    :param clusters: one row per cluster of hit compounds.
    :param wells: the scored wells with ``compound`` and ``smiles``.
    :param options: the options the hits were scored with.
    :param similarity: the Tanimoto similarity that joined a cluster.
    :param notes: sentences about what could not be done and why.
    :param clustered: whether RDKit clustered the compounds.
    """

    sar: pd.DataFrame
    clusters: pd.DataFrame
    wells: pd.DataFrame
    options: Dict[str, Any]
    similarity: float = _CHEMISTRY_SIMILARITY
    notes: List[str] = _field(default_factory=list)
    clustered: bool = False

    def report(self) -> str:
        """The result in sentences, for a text panel or a log."""
        hits = int(self.sar["hit"].sum()) if len(self.sar) else 0
        lines = [f"{len(self.sar)} compound(s), {hits} hit compound(s)."]
        if self.clustered:
            lines.append(
                f"{len(self.clusters)} cluster(s) of hits at Tanimoto "
                f"{self.similarity:g} (Morgan radius "
                f"{_MORGAN_RADIUS}, {_MORGAN_BITS} bits).")
        lines.extend(self.notes)
        return "\n".join(lines)


def _host_toxicity(source) -> Tuple[Optional[pd.DataFrame],
                                    Optional[pd.DataFrame]]:
    """The per-well host viability and per-compound selectivity of a run.

    Read from the ``viability_well`` and ``viability_selectivity`` tables
    that Measure's viability step writes into ``measurements.db``.

    :param source: the database path, or ``None``.
    :returns: ``(wells, selectivity)``, each ``None`` when absent.
    """
    import os

    from .tabular import database_tables, read_table

    if not source or not os.path.isfile(str(source)):
        return None, None
    try:
        tables = database_tables(source)
    except Exception:
        return None, None
    wells = selectivity = None
    if "viability_well" in tables:
        wells = read_table(source, table="viability_well", report=None)
    if "viability_selectivity" in tables:
        selectivity = read_table(source, table="viability_selectivity",
                                 report=None)
    return wells, selectivity


def _host_by_well(scored: pd.DataFrame, host: Optional[pd.DataFrame]
                  ) -> pd.DataFrame:
    """``viability`` and ``cytotoxicity_index`` for each scored well.

    :param scored: wells with ``plateID``, ``row_index`` and ``column_index``.
    :param host: per-well host toxicity keyed by plate, row and column, or
        ``None``.
    :returns: ``scored`` with the host columns joined, NaN where unmeasured.
    """
    from . import plate_qc

    columns = [c for c in ("viability", "cytotoxicity_index")
               if host is not None and c in host.columns]
    if not columns:
        return scored
    try:
        located, _notes = plate_qc._identify_wells(host)
    except ValueError:
        return scored
    table = pd.DataFrame({
        "plateID": located["plateID"].astype(str),
        "row_index": located["rowID"].map(plate_qc.parse_row_label),
        "column_index": located["columnID"].map(plate_qc.parse_column_label),
        **{c: pd.to_numeric(located[c], errors="coerce") for c in columns}})
    table = table.dropna(subset=["row_index", "column_index"])
    table = table.groupby(["plateID", "row_index", "column_index"],
                          as_index=False)[columns].mean()
    left = scored.drop(columns=[c for c in columns if c in scored.columns])
    left = left.assign(plateID=left["plateID"].astype(str))
    joined = left.merge(table, on=["plateID", "row_index", "column_index"],
                        how="left")
    joined.index = scored.index
    joined["plateID"] = scored["plateID"].to_numpy()
    return joined


def _structure_activity(result: ArrayedHitResult, compounds, *,
                        host: Optional[pd.DataFrame] = None,
                        selectivity: Optional[pd.DataFrame] = None,
                        similarity: float = _CHEMISTRY_SIMILARITY,
                        cluster: Optional[bool] = None) -> _ChemistryResult:
    """Link the hits of a compound screen to their structures.

    Each sample well gets its compound and SMILES; wells of one compound are
    pooled into a structure-activity row with its potency (the median of the
    ranking statistic, and the best rank), its phenotype (the median of the
    scored measurement), its host toxicity (median viability and
    cytotoxicity index from Measure's viability step, and the selectivity
    index when a dose-response was fitted) and whether any of its wells was
    called. With RDKit the hit compounds are clustered by Butina on Tanimoto
    similarity of Morgan fingerprints; every other compound joins the
    cluster of its most similar hit when it reaches the same similarity, so
    a cluster lists its inactive analogues next to its hits.

    :param result: the scored screen.
    :param compounds: a compound table or its path, see
        :func:`_read_compound_map`.
    :param host: per-well host toxicity (``viability_well``), or ``None``.
    :param selectivity: per-compound selectivity
        (``viability_selectivity``), or ``None``.
    :param similarity: the Tanimoto similarity that joins a cluster.
    :param cluster: cluster with RDKit; ``None`` clusters when RDKit is
        installed and notes the install command when it is not.
    :returns: a :class:`_ChemistryResult`.
    :raises HitScoringError: for a compound table the screen cannot use.
    :raises ImportError: with ``cluster=True`` and no RDKit.
    """
    if not 0.0 < float(similarity) <= 1.0:
        raise HitScoringError("the cluster similarity must be in (0, 1]")
    table = _read_compound_map(compounds)
    wells = _attach_compounds(result.wells, table)
    wells = _host_by_well(wells, host)
    notes: List[str] = []
    samples = wells[(wells["role"] == ROLE_SAMPLE) & wells["compound"].notna()]
    missing = int(((wells["role"] == ROLE_SAMPLE)
                   & wells["compound"].isna()).sum())
    if missing:
        notes.append(f"{missing} sample well(s) have no compound in the "
                     f"compound table.")
    if not len(samples):
        raise HitScoringError(
            "no sample well matched the compound table; check its well or "
            "compound names")
    method = result.options["rank_by"]
    aggregate = {"smiles": ("smiles", "first"),
                 "n_wells": ("prc", "size"),
                 "n_hit_wells": ("hit", "sum"),
                 "potency": (method, "median"),
                 "best_rank": ("rank", "min"),
                 "phenotype": ("value", "median")}
    for column in ("viability", "cytotoxicity_index"):
        if column in samples.columns:
            aggregate[column] = (column, "median")
    sar = samples.assign(hit=samples["hit"].astype(bool)).groupby(
        "compound", sort=False).agg(**aggregate).reset_index()
    sar["n_hit_wells"] = sar["n_hit_wells"].astype(int)
    sar["hit"] = sar["n_hit_wells"] > 0
    sar.insert(sar.columns.get_loc("potency"), "statistic", method)
    sar.insert(sar.columns.get_loc("phenotype"), "measurement",
               result.options.get("value_col", ""))
    if selectivity is not None and "compound" in selectivity.columns:
        extra = selectivity.drop_duplicates("compound").copy()
        extra["compound"] = extra["compound"].astype(str)
        extra = extra.rename(columns={c: f"selectivity_{c}" for c in
                                      extra.columns if c != "compound"})
        sar = sar.merge(extra, on="compound", how="left")
    sar = sar.sort_values(["best_rank", "compound"], na_position="last",
                          ignore_index=True)
    sar["cluster"] = pd.array([pd.NA] * len(sar), dtype="Int64")
    sar["nearest_hit"] = None
    sar["similarity_to_hit"] = np.nan
    sar["smiles_valid"] = pd.array([pd.NA] * len(sar), dtype="boolean")
    clusters = pd.DataFrame(columns=["cluster", "centroid", "centroid_smiles",
                                     "n_hits", "n_analogues", "best_potency",
                                     "best_rank", "median_cytotoxicity_index",
                                     "members"])
    clustered = False
    if cluster is None:
        cluster = _rdkit_available()
        if not cluster:
            notes.append(_RDKIT_INSTALL.format(module="rdkit"))
    if cluster:
        sar, clusters = _cluster_sar(sar, float(similarity), notes)
        clustered = True
    sar.attrs = {"statistic": method,
                 "measurement": result.options.get("value_col", "")}
    return _ChemistryResult(sar=sar, clusters=clusters, wells=wells,
                            options=dict(result.options),
                            similarity=float(similarity), notes=notes,
                            clustered=clustered)


def _cluster_sar(sar: pd.DataFrame, similarity: float, notes: List[str]):
    """Fill the cluster columns of a SAR table and summarise the clusters.

    :param sar: the SAR table, strongest first.
    :param similarity: the Tanimoto similarity that joins a cluster.
    :param notes: appended to with unparsed SMILES.
    :returns: ``(sar, clusters)``; clusters are numbered from 1 in order of
        their strongest hit.
    """
    _chem, data_structs, _draw = _rdkit()
    sar = sar.copy()
    prints, canonical = _fingerprints(sar["smiles"].tolist())
    valid = np.asarray([p is not None for p in prints])
    sar["smiles_valid"] = pd.array(valid, dtype="boolean")
    sar["canonical_smiles"] = canonical
    if (~valid).any():
        bad = sar.loc[~valid, "compound"].astype(str).tolist()
        notes.append(f"{len(bad)} SMILES could not be read and are not "
                     f"clustered: {', '.join(bad[:5])}"
                     + (" ..." if len(bad) > 5 else ""))
    hit_rows = np.flatnonzero(valid & sar["hit"].to_numpy(dtype=bool))
    groups = _butina([prints[i] for i in hit_rows], similarity)
    groups = sorted(groups, key=lambda g: min(hit_rows[i] for i in g))
    label = np.zeros(len(sar), dtype=int)
    centroid_of = {}
    for number, group in enumerate(groups, start=1):
        for i in group:
            label[hit_rows[i]] = number
        centroid_of[number] = hit_rows[group[0]]
    hit_prints = [prints[i] for i in hit_rows]
    nearest = [None] * len(sar)
    best = np.full(len(sar), np.nan)
    for row in np.flatnonzero(valid):
        if not hit_prints:
            break
        sims = np.asarray(data_structs.BulkTanimotoSimilarity(prints[row],
                                                              hit_prints))
        if label[row]:
            sims[list(hit_rows).index(row)] = -1.0
        top = int(np.argmax(sims))
        if sims[top] < 0:
            continue
        nearest[row] = str(sar.at[hit_rows[top], "compound"])
        best[row] = float(sims[top])
        if not label[row] and sims[top] >= similarity:
            label[row] = label[hit_rows[top]]
    sar["cluster"] = pd.array([v if v else pd.NA for v in label],
                              dtype="Int64")
    sar["nearest_hit"] = pd.Series(nearest, index=sar.index, dtype=object)
    sar["similarity_to_hit"] = best
    rows = []
    for number in range(1, len(groups) + 1):
        members = sar[sar["cluster"] == number]
        hits = members[members["hit"]]
        centre = sar.loc[centroid_of[number]]
        rows.append({
            "cluster": number, "centroid": centre["compound"],
            "centroid_smiles": centre["smiles"], "n_hits": len(hits),
            "n_analogues": int((~members["hit"]).sum()),
            "best_potency": hits["potency"].iloc[0] if len(hits) else np.nan,
            "best_rank": hits["best_rank"].min(),
            "median_cytotoxicity_index": (
                members["cytotoxicity_index"].median()
                if "cytotoxicity_index" in members.columns else np.nan),
            "members": ";".join(members["compound"].astype(str))})
    return sar, pd.DataFrame(rows, columns=[
        "cluster", "centroid", "centroid_smiles", "n_hits", "n_analogues",
        "best_potency", "best_rank", "median_cytotoxicity_index", "members"])


def _draw_hit_structures(figure, chemistry: _ChemistryResult, *,
                         limit: int = _STRUCTURE_LIMIT,
                         target: str = "screen") -> int:
    """Draw the hit compounds' structures into ``figure``, grouped by cluster.

    One tile per hit compound, strongest cluster first, each labelled with
    its name, cluster, potency and, when measured, cytotoxicity index, and
    framed in its cluster's colour.

    :param figure: a matplotlib figure; it is cleared first.
    :param chemistry: the result to draw.
    :param limit: the most tiles drawn.
    :param target: ``'screen'`` or ``'print'``, for the label ink.
    :returns: how many structures were drawn; 0 draws a sentence instead.

    The automatic figure ground is transparent in both themes, so the theme
    target cannot tell a light canvas from a dark one; headless installations
    may not include Qt at all. A Qt canvas gets its final geometry only after
    this worker result is installed, so the layout is recomputed on every draw
    and resize: a one-shot tight_layout can leave negative spacing and
    overlapping molecule tiles.
    """
    from matplotlib import colormaps

    from .figures.style import resolve_ink

    figure.clear()
    ink = resolve_ink(target)
    if target == "screen":
        try:
            from .qt.preferences import get_figure_colors
            ink = get_figure_colors()[1]
        except ImportError:
            pass
    sar = chemistry.sar
    hits = sar[sar["hit"]]
    if "smiles_valid" in hits.columns:
        hits = hits[hits["smiles_valid"].fillna(False).astype(bool)]
    if len(hits) and chemistry.clustered:
        hits = hits.sort_values(["cluster", "best_rank"], na_position="last")
    hits = hits.head(int(limit))
    if not chemistry.clustered or not len(hits):
        ax = figure.add_subplot(111)
        ax.set_axis_off()
        text = (_RDKIT_INSTALL.format(module="rdkit")
                if not chemistry.clustered else "No hit compound to draw.")
        ax.text(0.5, 0.5, text, ha="center", va="center", wrap=True,
                fontsize=9, color=ink, transform=ax.transAxes)
        return 0
    chem, _data_structs, draw = _rdkit()
    ncols = min(6, len(hits))
    nrows = int(np.ceil(len(hits) / ncols))
    palette = colormaps["tab10"]
    statistic = HIT_METHOD_LABELS.get(sar.attrs.get("statistic", ""),
                                      sar.attrs.get("statistic", "score"))
    for slot, (_i, row) in enumerate(hits.iterrows()):
        ax = figure.add_subplot(nrows, ncols, slot + 1)
        image = draw.MolToImage(chem.MolFromSmiles(row["smiles"]),
                                size=(300, 300))
        ax.imshow(np.asarray(image))
        ax.set_xticks([])
        ax.set_yticks([])
        colour = palette((int(row["cluster"]) - 1) % 10)
        for spine in ax.spines.values():
            spine.set_edgecolor(colour)
            spine.set_linewidth(2.0)
        caption = (f"cluster {int(row['cluster'])} · "
                   f"{statistic} {row['potency']:.3g}")
        tox = row.get("cytotoxicity_index")
        if tox is not None and pd.notna(tox):
            caption += f"\ncytotoxicity {tox:.3g}"
        ax.set_title(str(row["compound"]), fontsize=8, color=ink)
        ax.set_xlabel(caption, fontsize=7, color=ink)
    figure.set_layout_engine("constrained", w_pad=0.06, h_pad=0.06)
    return len(hits)


def _write_sar_report(chemistry: _ChemistryResult, out_dir, *,
                      target: Optional[str] = None) -> Dict[str, str]:
    """Write the structure-activity tables and the hit structure sheet.

    :param chemistry: the result to write.
    :param out_dir: folder to write into; created if absent.
    :param target: ``'screen'`` or ``'print'``; default the preference.
    :returns: ``{name: path}``: ``sar_table`` (one row per compound),
        ``sar_wells`` (every well with its compound), ``sar_clusters`` when
        clustered, and ``hit_structures`` plus ``hit_structures_svg`` when
        a structure was drawn. The SVG contains vector bonds, editable text
        and full compound metadata; the existing image export is retained.
    """
    import os

    from matplotlib.figure import Figure

    from .figures.style import theme_target
    from .plot import save_figure
    from .tabular import write_table

    os.makedirs(out_dir, exist_ok=True)
    written: Dict[str, str] = {}
    tables = {"sar_table": chemistry.sar, "sar_wells": chemistry.wells}
    if chemistry.clustered:
        tables["sar_clusters"] = chemistry.clusters
    for name, table in tables.items():
        path = os.path.join(str(out_dir), f"{name}.csv")
        write_table(table, path, canonicalise=False)
        written[name] = path
    if chemistry.clustered:
        count = int(chemistry.sar["hit"].sum())
        ncols = max(1, min(6, count))
        nrows = max(1, int(np.ceil(min(count, _STRUCTURE_LIMIT) / ncols)))
        figure = Figure(figsize=(2.0 * ncols, 2.3 * nrows))
        from .figures.bundle import _register_figure_data
        _register_figure_data(figure, None, kind="image", title="Hit structures")
        if _draw_hit_structures(figure, chemistry,
                                target=target or theme_target()):
            written["hit_structures"] = save_figure(
                figure, os.path.join(str(out_dir), "hit_structures.png"),
                close=True, announce_colours=False)
            vector_path = _write_hit_structures_svg(chemistry, out_dir)
            if vector_path is not None:
                written["hit_structures_svg"] = vector_path
    return written


def _write_hit_structures_svg(chemistry, out_dir):
    """Export the displayed hit structures as editable vector artwork.

    RDKit emits empty glyph paths for spaces; those harmless paths are dropped
    so SVG renderers do not warn about truncated paths. Full names and exact
    numeric values are kept even when a tile label is shortened.
    """
    import json
    import os
    import tempfile
    import textwrap
    import xml.etree.ElementTree as ET
    from contextlib import ExitStack
    from pathlib import Path

    hits = chemistry.sar[chemistry.sar["hit"]]
    if "smiles_valid" in hits.columns:
        hits = hits[hits["smiles_valid"].fillna(False).astype(bool)]
    if not chemistry.clustered or hits.empty:
        return None
    hits = hits.sort_values(["cluster", "best_rank"], na_position="last").head(_STRUCTURE_LIMIT)
    chem, _data_structs, draw = _rdkit()
    statistic = HIT_METHOD_LABELS.get(chemistry.sar.attrs.get("statistic", ""),
                                     chemistry.sar.attrs.get("statistic", "score"))
    molecules, labels, records = [], [], []
    for _, row in hits.iterrows():
        molecule = chem.MolFromSmiles(row["smiles"])
        if molecule is None:
            continue
        name = str(row["compound"])
        name_lines = textwrap.wrap(textwrap.shorten(name, width=60, placeholder="…"), width=30)
        if len(name_lines) > 2:
            name_lines = [name_lines[0], textwrap.shorten(
                " ".join(name_lines[1:]), width=30, placeholder="…")]
        caption = f"cluster {int(row['cluster'])} · {statistic} {row['potency']:.3g}"
        toxicity = row.get("cytotoxicity_index")
        toxicity_text = (f"cytotoxicity {toxicity:.3g}" if toxicity is not None
                         and pd.notna(toxicity) else "")
        molecules.append(molecule)
        labels.append((name_lines, caption, toxicity_text))
        records.append({"compound": name, "smiles": str(row["smiles"]),
                        "cluster": int(row["cluster"]), "statistic": str(statistic),
                        "potency": float(row["potency"]),
                        "cytotoxicity_index": (float(toxicity) if toxicity is not None
                                                and pd.notna(toxicity) else None)})
    if not molecules:
        return None
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    namespace = "{http://www.w3.org/2000/svg}"
    columns = min(6, len(molecules))
    width, height = columns * 300, int(np.ceil(len(molecules) / columns)) * 400
    document = ET.Element(namespace + "svg", {"width": str(width), "height": str(height),
                                               "viewBox": f"0 0 {width} {height}"})
    ET.SubElement(document, namespace + "rect", {"width": "100%", "height": "100%", "fill": "white"})
    for index, (molecule, label, record) in enumerate(zip(molecules, labels, records)):
        tile = ET.SubElement(document, namespace + "g", {
            "transform": f"translate({index % columns * 300},{index // columns * 400})"})
        ET.SubElement(tile, namespace + "title").text = record["compound"]
        drawer = draw.rdMolDraw2D.MolDraw2DSVG(300, 300)
        draw.rdMolDraw2D.PrepareAndDrawMolecule(drawer, molecule)
        drawer.FinishDrawing()
        artwork = ET.fromstring(drawer.GetDrawingText())
        for parent in artwork.iter():
            for child in list(parent):
                if child.tag == namespace + "path" and not child.get("d", "").strip():
                    parent.remove(child)
        tile.extend(list(artwork))
        colour = to_hex(colormaps["tab10"]((record["cluster"] - 1) % 10))
        ET.SubElement(tile, namespace + "rect", {
            "x": "2", "y": "2", "width": "296", "height": "396",
            "fill": "none", "stroke": colour, "stroke-width": "2"})
        name_lines, caption, toxicity_text = label
        lines = [(318 + n * 17, line) for n, line in enumerate(name_lines)]
        lines += [(359, caption), (380, toxicity_text)]
        for y, line in lines:
            ET.SubElement(tile, namespace + "text", {
                "x": "150", "y": str(y), "text-anchor": "middle", "fill": "#231F20",
                "font-family": "sans-serif", "font-size": "13"}).text = line
    metadata = ET.SubElement(document, "{http://www.w3.org/2000/svg}metadata")
    metadata.text = json.dumps({"structures": records}, ensure_ascii=False, allow_nan=False)
    destination = Path(out_dir) / "hit_structures.svg"
    with ExitStack() as cleanup:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".svg", delete=False) as handle:
            temporary = Path(handle.name)
            cleanup.callback(temporary.unlink, missing_ok=True)
            handle.write(ET.tostring(document, encoding="utf-8", xml_declaration=True))
        os.replace(temporary, destination)
    return str(destination)


_PROFILE_KEYS = ("plateID", "rowID", "columnID")
_PROFILE_TABLES = ("cell", "cytoplasm", "nucleus", "pathogen")
_PROFILE_AGGREGATIONS = ("median", "mean")
_PROFILE_NORMALIZATIONS = ("mad_robustize", "standardize", "robustize",
                           "ljosa_percentile", "none")
_PROFILE_SELECTIONS = ("coarse_granularity", "variance_threshold",
                       "frequency_threshold", "correlation_threshold",
                       "drop_na_columns", "drop_outliers")
_PROFILE_DEFAULT_SELECTIONS = ("variance_threshold", "frequency_threshold",
                               "correlation_threshold", "drop_na_columns",
                               "drop_outliers")
_PROFILE_CONSENSUS = ("median", "mean", "modz")
_PROFILE_SIMILARITIES = ("cosine", "correlation", "abs_cosine", "euclidean")
_PROFILE_NULL_SIZE = 10000
_PROFILE_DB_TABLES = ("profile_wells", "profile_consensus", "profile_map")
_SQLITE_COLUMN_LIMIT = 1999
_WELL_NAME_COLUMNS = ("wellID", "well", "Metadata_Well", "well_position")
_PLATE_NAME_COLUMNS = ("plateID", "Metadata_Plate")
_POSITION_FEATURE = re.compile(r"(?:centroid(?:_weighted)?|bbox)-\d+$")


class _ProfilingError(ValueError):
    """Raised when profiles cannot be built, with the reason and the way out."""


@dataclass
class _ProfilingResult:
    """Everything one profiling run produced.

    :param wells: one row per well: the aggregated per-object measurements
        with their annotations, before normalisation.
    :param normalized: the same wells after per-plate normalisation.
    :param selected: the normalised wells restricted to the kept features.
    :param consensus: one row per treatment, the consensus of its replicate
        wells over the kept features, with ``n_replicates``.
    :param features: every feature column the wells carry.
    :param kept: the feature columns feature selection kept.
    :param excluded: ``{operation: [feature, ...]}``, what each selection
        step removed, in the order the steps ran.
    :param group_columns: the annotation columns that name a treatment.
    :param metadata: every non-feature column of the well tables.
    :param activity: one row per non-control well: its average precision at
        retrieving its own replicates against the negative controls.
    :param activity_map: one row per treatment: mean average precision,
        permutation p value, Benjamini-Hochberg corrected p value and calls.
    :param consistency: per-treatment average precision at retrieving the
        treatments that share its phenotype label, or an empty frame.
    :param consistency_map: one row per phenotype label, or an empty frame.
    :param replicating: one row per treatment with two or more replicates:
        the median correlation between its replicates and whether it clears
        the null.
    :param percent_replicating: the share of those treatments, in percent,
        whose replicate correlation exceeds the null quantile.
    :param options: the settings the run used.
    :param notes: what the run decided on its own, for the log.
    """

    wells: pd.DataFrame
    normalized: pd.DataFrame
    selected: pd.DataFrame
    consensus: pd.DataFrame
    features: List[str]
    kept: List[str]
    excluded: Dict[str, List[str]]
    group_columns: List[str]
    metadata: List[str]
    activity: pd.DataFrame
    activity_map: pd.DataFrame
    consistency: pd.DataFrame = _field(default_factory=pd.DataFrame)
    consistency_map: pd.DataFrame = _field(default_factory=pd.DataFrame)
    replicating: pd.DataFrame = _field(default_factory=pd.DataFrame)
    percent_replicating: float = float("nan")
    options: Dict[str, Any] = _field(default_factory=dict)
    notes: List[str] = _field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        """A JSON-ready digest: counts, the headline metrics and the options.

        :returns: a plain dict.
        """
        significant = 0
        if len(self.activity_map) and "below_corrected_p" in self.activity_map:
            significant = int(self.activity_map["below_corrected_p"].sum())
        plates = sorted({str(v) for v in self.wells.get("plateID", [])})
        consistent = None
        if len(self.consistency_map):
            consistent = int(self.consistency_map["below_corrected_p"].sum())
        return {
            "plates": plates,
            "wells": int(len(self.wells)),
            "treatments": int(len(self.consensus)),
            "features": int(len(self.features)),
            "kept_features": int(len(self.kept)),
            "excluded": {op: len(names) for op, names in self.excluded.items()},
            "group_columns": list(self.group_columns),
            "mean_average_precision": (
                float(self.activity_map["mean_average_precision"].mean())
                if len(self.activity_map) else None),
            "phenotypically_active": significant,
            "treatments_scored": int(len(self.activity_map)),
            "phenotypically_consistent": consistent,
            "percent_replicating": (
                None if not np.isfinite(self.percent_replicating)
                else float(self.percent_replicating)),
            "options": dict(self.options),
            "notes": list(self.notes),
        }


def _profile_features(frame: pd.DataFrame, exclude: Sequence[str] = ()
                      ) -> List[str]:
    """The numeric measurement columns of ``frame``, in column order.

    A column is a feature when it is numeric, is not identity or provenance
    (:func:`spacr.schema.is_provenance_column`, the boundary every model path
    uses), is not a position in the image (an absolute centroid or bounding
    box coordinate, which says where an object was rather than what it
    looked like), does not start with ``Metadata_`` and is not in
    ``exclude``.

    :param frame: a per-object or per-well table.
    :param exclude: further columns to leave out.
    :returns: the feature column names.
    """
    from .schema import is_provenance_column

    skip = set(exclude)
    names = []
    for name in frame.columns:
        text = str(name)
        if text in skip or text.startswith("Metadata_"):
            continue
        if _POSITION_FEATURE.search(text):
            continue
        if not pd.api.types.is_numeric_dtype(frame[name]):
            continue
        if pd.api.types.is_bool_dtype(frame[name]):
            continue
        if is_provenance_column(text):
            continue
        names.append(text)
    return names


def _aggregate_profiles(frame: pd.DataFrame, features: Sequence[str], *,
                        strata: Sequence[str] = _PROFILE_KEYS,
                        operation: str = "median",
                        count_column: Optional[str] = None) -> pd.DataFrame:
    """Collapse per-object rows to one row per stratum, usually per well.

    Each feature is summarised separately over the objects of a stratum,
    skipping missing values, as pycytominer's ``aggregate`` does. A stratum
    with a missing key is kept as its own group rather than dropped.

    :param frame: per-object rows.
    :param features: the feature columns to summarise.
    :param strata: the columns that name a group.
    :param operation: ``'median'`` or ``'mean'``.
    :param count_column: when given, a column of this name holds the number
        of objects in each group.
    :returns: the strata, the optional count, then the features.
    :raises _ProfilingError: for an unknown operation or a missing stratum.
    """
    if operation not in _PROFILE_AGGREGATIONS:
        raise _ProfilingError(
            f"unknown aggregation {operation!r}; choose "
            f"{' or '.join(_PROFILE_AGGREGATIONS)}")
    missing = [name for name in strata if name not in frame.columns]
    if missing:
        raise _ProfilingError(
            f"the table has no {', '.join(missing)} column, so its objects "
            "cannot be grouped into wells")
    values = frame.loc[:, list(features)].astype(float)
    values = pd.concat([frame.loc[:, list(strata)], values], axis=1)
    grouped = values.groupby(list(strata), dropna=False, sort=True)
    out = (grouped.median() if operation == "median"
           else grouped.mean()).reset_index()
    if count_column:
        counts = grouped.size().reset_index(name=count_column)
        out = counts.merge(out, on=list(strata), how="right")
    return out


_FEATURE_QC_REASONS = ("all_missing", "mostly_missing", "numerical_zero",
                      "constant", "spike_dominated")
_FEATURE_QC_FILES = ("feature_qc.csv", "feature_qc.json")
_FEATURE_QC_COLUMNS = ("table", "feature", "reason", "n", "n_finite",
                       "missing_fraction", "median", "mad", "max_abs",
                       "max_deviation", "spike_fraction")
_FEATURE_QC_CHUNK = 32


def flag_degenerate_features(frame: pd.DataFrame,
                             features: Optional[Sequence[str]] = None, *,
                             missing_fraction: float = 0.5,
                             zero_tolerance: float = 1e-12,
                             relative_tolerance: float = 1e-6,
                             spike_fraction: float = 0.05,
                             min_values: int = 10) -> pd.DataFrame:
    """Flag the feature columns of a per-object table that carry no signal.

    Every column is judged on its finite values; NaN and infinity count as
    missing. The first matching reason is reported, in this order:

    * ``all_missing``: no finite value.
    * ``mostly_missing``: more than ``missing_fraction`` of the rows are
      missing.
    * ``numerical_zero``: every finite value is within ``zero_tolerance``
      of zero, float noise rather than a measurement.
    * ``constant``: no finite value differs from the median by more than
      ``relative_tolerance`` times the column's largest magnitude.
    * ``spike_dominated``: the median absolute deviation (MAD) is below
      ``relative_tolerance`` times the largest deviation, and at most
      ``spike_fraction`` of the values deviate at all, so a few extreme rows
      carry the whole spread. Needs ``min_values`` finite values.

    A count that is zero in most objects is not spike-dominated as long as
    more than ``spike_fraction`` of them are non-zero.

    :param frame: one row per object.
    :param features: the columns to judge; ``None`` judges every numeric
        measurement column (:func:`_profile_features`).
    :param missing_fraction: the largest missing share a column may have.
    :param zero_tolerance: the magnitude below which a value is zero.
    :param relative_tolerance: the spread, relative to the column's scale,
        below which values are taken as equal.
    :param spike_fraction: the largest share of deviating values that still
        counts as spikes.
    :param min_values: the fewest finite values needed to call a spike.
    :returns: one row per flagged column with ``feature``, ``reason``,
        ``n``, ``n_finite``, ``missing_fraction``, ``median``, ``mad``,
        ``max_abs``, ``max_deviation`` and ``spike_fraction``; empty when
        nothing is flagged.
    """
    names = _profile_features(frame) if features is None else list(features)
    rows = []
    for name in names:
        values = pd.to_numeric(frame[name], errors="coerce").to_numpy(
            dtype=float)
        row = _feature_qc_row(values, missing_fraction=missing_fraction,
                              zero_tolerance=zero_tolerance,
                              relative_tolerance=relative_tolerance,
                              spike_fraction=spike_fraction,
                              min_values=min_values)
        if row is not None:
            rows.append({"feature": str(name), **row})
    return pd.DataFrame(rows, columns=list(_FEATURE_QC_COLUMNS[1:]))


_FEATURE_QC_DEFAULTS = {
    name: parameter.default for name, parameter in
    _inspect.signature(flag_degenerate_features).parameters.items()
    if parameter.kind is parameter.KEYWORD_ONLY}


def _feature_qc_row(values: np.ndarray, *, missing_fraction: float,
                    zero_tolerance: float, relative_tolerance: float,
                    spike_fraction: float, min_values: int
                    ) -> Optional[Dict[str, Any]]:
    """The QC verdict on one column, or ``None`` when it is well behaved.

    :param values: the column as floats.
    :returns: the reason and its statistics, as
        :func:`flag_degenerate_features` reports them.
    """
    n = int(values.size)
    finite = values[np.isfinite(values)]
    missing = 1.0 - finite.size / n if n else 1.0
    stats: Dict[str, Any] = {"n": n, "n_finite": int(finite.size),
                             "missing_fraction": float(missing),
                             "median": np.nan, "mad": np.nan,
                             "max_abs": np.nan, "max_deviation": np.nan,
                             "spike_fraction": np.nan}
    if not finite.size:
        return {"reason": "all_missing", **stats}
    median = float(np.median(finite))
    deviation = np.abs(finite - median)
    max_deviation = float(deviation.max())
    max_abs = float(np.abs(finite).max())
    mad_value = float(np.median(deviation))
    deviating = (float(np.mean(deviation > relative_tolerance * max_deviation))
                 if max_deviation > 0 else 0.0)
    stats.update(median=median, mad=mad_value, max_abs=max_abs,
                 max_deviation=max_deviation, spike_fraction=deviating)
    if missing > missing_fraction:
        return {"reason": "mostly_missing", **stats}
    if max_abs <= zero_tolerance:
        return {"reason": "numerical_zero", **stats}
    if max_deviation <= relative_tolerance * max_abs:
        return {"reason": "constant", **stats}
    if (finite.size >= min_values
            and mad_value < relative_tolerance * max_deviation
            and deviating <= spike_fraction):
        return {"reason": "spike_dominated", **stats}
    return None


def _feature_qc_database(db_path: str, *,
                         tables: Sequence[str] = _PROFILE_TABLES,
                         **options) -> pd.DataFrame:
    """Run :func:`flag_degenerate_features` over a ``measurements.db``.

    Each object table is read a few columns at a time, read-only, so a plate
    with millions of objects is never held whole.

    :param db_path: the run's ``measurements.db``.
    :param tables: the object tables to judge; absent ones are skipped.
    :param options: passed to :func:`flag_degenerate_features`.
    :returns: the flagged columns with their ``table``, in table order.
    """
    from pathlib import Path

    from . import store

    frames = []
    opened = store.shared(Path(db_path).resolve())
    present = set(opened.tables())
    for table in tables:
        if table not in present:
            continue
        quoted = '"' + table.replace('"', '""') + '"'
        sample = store.read_frame(opened, f"SELECT * FROM {quoted} LIMIT 1000")
        if sample.empty:
            continue
        empty = [c for c in sample.columns if sample[c].isna().all()]
        sample[empty] = sample[empty].astype(float)
        names = _profile_features(sample)
        for start in range(0, len(names), _FEATURE_QC_CHUNK):
            chunk = names[start:start + _FEATURE_QC_CHUNK]
            columns = ", ".join(
                '"' + str(c).replace('"', '""') + '"' for c in chunk)
            values = store.read_frame(opened, f"SELECT {columns} FROM {quoted}")
            flagged = flag_degenerate_features(values, chunk, **options)
            if not flagged.empty:
                flagged.insert(0, "table", table)
                frames.append(flagged)
    if not frames:
        return pd.DataFrame(columns=list(_FEATURE_QC_COLUMNS))
    return pd.concat(frames, ignore_index=True)


def _drop_feature_columns(db_path: str, flagged: pd.DataFrame) -> List[str]:
    """Remove the flagged columns from their object tables in place.

    Uses SQLite's ``ALTER TABLE ... DROP COLUMN``; a column SQLite refuses
    to drop, such as one in an index, is kept and left out of the result.

    :param db_path: the run's ``measurements.db``.
    :param flagged: the frame :func:`_feature_qc_database` returned.
    :returns: ``table.feature`` for every column that was removed.
    """
    import sqlite3
    from contextlib import closing

    dropped = []
    with closing(sqlite3.connect(db_path, timeout=30.0)) as connection, \
            connection:
        for table, feature in flagged.loc[:, ["table", "feature"]].itertuples(
                index=False):
            quoted = '"' + str(table).replace('"', '""') + '"'
            column = '"' + str(feature).replace('"', '""') + '"'
            try:
                connection.execute(
                    f"ALTER TABLE {quoted} DROP COLUMN {column}")
            except sqlite3.OperationalError:
                continue
            dropped.append(f"{table}.{feature}")
    return dropped


def _feature_qc_report(db_path: str, *, drop: bool = False,
                       **options) -> Tuple[pd.DataFrame, Dict[str, str],
                                           List[str]]:
    """Judge a finished run's features and write the report beside it.

    Writes ``feature_qc.csv`` (one row per flagged column) and
    ``feature_qc.json`` (the thresholds, the counts per reason and the
    dropped columns) next to ``measurements.db``. The object tables are left
    untouched unless ``drop`` is true.

    :param db_path: the run's ``measurements.db``.
    :param drop: remove the flagged columns from the object tables.
    :param options: passed to :func:`flag_degenerate_features`.
    :returns: ``(flagged, written, dropped)``: the flagged columns, the
        report paths by kind and the removed ``table.feature`` names.
    """
    import json
    import os

    from .tabular import write_table

    flagged = _feature_qc_database(db_path, **options)
    dropped = _drop_feature_columns(db_path, flagged) if (
        drop and not flagged.empty) else []
    folder = os.path.dirname(os.path.abspath(db_path))
    csv_path, json_path = (os.path.join(folder, name)
                           for name in _FEATURE_QC_FILES)
    write_table(flagged, csv_path, canonicalise=False)
    counts = flagged["reason"].value_counts() if not flagged.empty else {}
    summary = {
        "database": os.path.abspath(db_path),
        "flagged": int(len(flagged)),
        "reasons": {reason: int(counts.get(reason, 0))
                    for reason in _FEATURE_QC_REASONS},
        "options": {**_FEATURE_QC_DEFAULTS, **options},
        "drop": bool(drop),
        "dropped": dropped,
    }
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return flagged, {"csv": csv_path, "json": json_path}, dropped


_PER_CELL_NUCLEUS = ("largest", "mean", "median")
_PER_CELL_TABLES = ("cell", "cytoplasm", "nucleus")
_PER_CELL_LOCATION = re.compile(
    r"(?:centroid(?:_weighted)?-[01]|bbox-[0-3]|distance_to_field_edge)$")
_PER_CELL_FORMATS = ("parquet", "csv")
_PER_CELL_COUNTS = ("n_vacuoles", "n_pathogens", "n_nuclei", "nucleus_count")


def _per_cell_features(frame: pd.DataFrame, table: str) -> List[str]:
    """The measured columns of one object table that go into the export.

    Numeric, not boolean, not identity or provenance
    (:func:`spacr.schema.is_provenance_column`) and not ``Metadata_``.
    Positions are kept here and renamed ``Location_*`` later.

    :param frame: the object table as read.
    :param table: its name, used to refuse a column without its prefix.
    :returns: the column names, in table order.
    :raises ValueError: when a measured column does not start with the
        table's name, so the joined table would hold it twice.
    """
    from .schema import is_provenance_column

    names = []
    for name in frame.columns:
        text = str(name)
        if text.startswith("Metadata_") or is_provenance_column(text):
            continue
        if table == "cell" and text in _PER_CELL_COUNTS:
            continue
        if (not pd.api.types.is_numeric_dtype(frame[name])
                or pd.api.types.is_bool_dtype(frame[name])):
            continue
        if not text.startswith(f"{table}_"):
            raise ValueError(
                f"the {table} table has a measured column {text!r} without "
                f"the {table}_ prefix, so the per-cell table cannot tell it "
                "apart from the other objects' columns")
        names.append(text)
    return names


def _per_cell_values(frame: pd.DataFrame, table: str,
                     dtype: Optional[str]) -> pd.DataFrame:
    """The measured columns of one object table, renumbered from 0.

    :param frame: the object table as read.
    :param table: its name (:func:`_per_cell_features`).
    :param dtype: the type to cast to, or ``None`` to keep it.
    :returns: the columns :func:`_per_cell_features` names.
    """
    measured = frame.loc[:, _per_cell_features(frame, table)]
    if dtype is not None:
        measured = measured.astype(dtype)
    return measured.reset_index(drop=True)

def _per_cell_site(fields: pd.Series) -> pd.Series:
    """The field number of each row, as an integer when every id has one.

    :param fields: ``fieldID`` values such as ``'f3'``.
    :returns: the numbers, or the ids unchanged when one does not parse.
    """
    numbers = pd.to_numeric(fields.astype(str).str.lstrip("f"),
                            errors="coerce")
    if numbers.isna().any() or (numbers % 1 != 0).any():
        return fields.reset_index(drop=True)
    return numbers.astype("int32").reset_index(drop=True)


def _per_cell_wells(rows: pd.Series, columns: pd.Series) -> pd.Series:
    """Plate-map well names (``'B02'``) for row and column ids.

    :param rows: ``rowID`` values.
    :param columns: ``columnID`` values.
    :returns: the names; a pair with no well name gets a missing value.
    """
    from .schema import KeyParseError, well_id

    names: Dict[Tuple[str, str], Any] = {}
    pairs = list(zip(rows.astype(str), columns.astype(str)))
    for pair in set(pairs):
        try:
            names[pair] = well_id(*pair)
        except (KeyParseError, ValueError, TypeError):
            names[pair] = None
    return pd.Series([names[pair] for pair in pairs], dtype=object)


def per_cell_table(db_path: str, *, nucleus: str = "largest",
                   dtype: Optional[str] = "float32") -> pd.DataFrame:
    """Join cell, cytoplasm and nucleus into one row per cell.

    Every cell of the ``cell`` table gives one row, in table order. Its
    cytoplasm (same field and ``object_label``) is joined one to one. Its
    nuclei are the ``nucleus`` rows whose ``cell_id`` names it: with
    ``nucleus="largest"`` the nucleus with the largest ``nucleus_area``
    supplies the nucleus columns (ties go to the lower label), with
    ``"mean"`` or ``"median"`` each nucleus column is that statistic over
    the cell's nuclei. ``Metadata_n_nuclei`` counts them; a cell without a
    nucleus has 0 and missing (NaN) nucleus columns. Nuclei outside every
    cell are left out and counted in ``attrs``.

    Metadata columns come first: ``Metadata_Plate``, ``Metadata_Well``,
    ``Metadata_Site``, ``Metadata_timeID`` (timelapse only),
    ``Metadata_cell_id`` and ``Metadata_n_nuclei``, as pycytominer expects
    them. Then come the ``cell_*``, ``cytoplasm_*`` and ``nucleus_*``
    measurements. Absolute positions (centroids, bounding boxes and the
    distance to the field edge) are kept as ``Location_*``, which says where
    a cell was rather than what it looked like, so profiling tools that skip
    CellProfiler's ``Location_*`` skip them too. Identity and provenance
    columns are dropped.

    :param db_path: a ``measurements.db`` with a ``cell`` table, read
        read-only through :func:`spacr.tabular.read_database`.
    :param nucleus: ``"largest"``, ``"mean"`` or ``"median"``, how a cell
        with several nuclei gets its nucleus columns.
    :param dtype: the type of the measurement columns, ``"float32"`` to
        halve the file size, or ``None`` to keep them as stored.
    :returns: one row per cell. ``attrs["per_cell"]`` holds ``n_cells``,
        ``n_nuclei``, ``nuclei_without_cell``, ``cells_without_nucleus``,
        ``cells_multi_nucleus``, ``nucleus`` and ``tables``.
    :raises ValueError: for an unknown ``nucleus``, a database without a
        cell table, missing key columns, duplicate cell or cytoplasm rows,
        or a measured column without its object's prefix.
    """
    from .tabular import database_tables, read_database

    if nucleus not in _PER_CELL_NUCLEUS:
        raise ValueError(f"unknown nucleus choice {nucleus!r}; choose "
                         f"{', '.join(_PER_CELL_NUCLEUS)}")
    present = set(database_tables(db_path))
    if "cell" not in present:
        raise ValueError(f"{db_path} has no cell table, so there is no cell "
                         "to give a row; measure with a cell mask first")
    names = [table for table in _PER_CELL_TABLES if table in present]
    frames = dict(zip(names, read_database(
        db_path, names, report=None, read_only=True, migrate=False)))
    cell = frames["cell"]
    keys = ["prcf"] + (["timeID"] if all(
        "timeID" in frame.columns for frame in frames.values()) else [])
    for table, frame in frames.items():
        needed = keys + ["object_label"] + (
            ["cell_id"] if table == "nucleus" else [])
        missing = [name for name in needed if name not in frame.columns]
        if missing:
            raise ValueError(f"the {table} table has no "
                             f"{', '.join(missing)} column to join on")
    label = keys + ["object_label"]
    if cell.duplicated(label).any():
        raise ValueError("the cell table has two rows for one cell "
                         "(same field and object_label)")

    joined = pd.concat([cell.loc[:, label].reset_index(drop=True),
                        _per_cell_values(cell, "cell", dtype)], axis=1)
    if "cytoplasm" in frames:
        cytoplasm = frames["cytoplasm"]
        if cytoplasm.duplicated(label).any():
            raise ValueError("the cytoplasm table has two rows for one cell "
                             "(same field and object_label)")
        joined = joined.merge(
            pd.concat([cytoplasm.loc[:, label].reset_index(drop=True),
                       _per_cell_values(cytoplasm, "cytoplasm", dtype)], axis=1),
            on=label, how="left", validate="one_to_one")
    summary: Dict[str, Any] = {"n_cells": int(len(cell)), "nucleus": nucleus,
                               "tables": names}
    if "nucleus" in frames:
        nuclei = frames["nucleus"]
        linked = nuclei.loc[nuclei["cell_id"].notna()].copy()
        linked["object_label"] = pd.to_numeric(linked["cell_id"]).astype(
            cell["object_label"].dtype)
        measured = _per_cell_values(linked, "nucleus", dtype)
        if nucleus == "largest" and "nucleus_area" not in measured.columns:
            raise ValueError("the nucleus table has no nucleus_area, so the "
                             "largest nucleus cannot be chosen; use mean or "
                             "median")
        nucleus_rows = pd.concat([
            linked.loc[:, label].reset_index(drop=True),
            pd.Series(np.arange(len(linked)), name="_order"), measured],
            axis=1)
        grouped = nucleus_rows.groupby(label, dropna=False, sort=False)
        counts = grouped.size().rename("Metadata_n_nuclei").reset_index()
        features = list(measured.columns)
        if nucleus == "largest":
            area = pd.to_numeric(nucleus_rows["nucleus_area"]).fillna(-np.inf)
            chosen = (nucleus_rows.assign(_area=-area)
                      .sort_values(label + ["_area", "_order"], kind="mergesort")
                      .drop_duplicates(label, keep="first"))
            chosen = chosen.loc[:, label + features]
        else:
            chosen = getattr(grouped[features], nucleus)().reset_index()
            if dtype is not None:
                chosen[features] = chosen[features].astype(dtype)
        chosen = chosen.merge(counts, on=label, validate="one_to_one")
        joined = joined.merge(chosen, on=label, how="left",
                              validate="one_to_one")
        joined["Metadata_n_nuclei"] = (joined["Metadata_n_nuclei"]
                                       .fillna(0).astype("int32"))
        summary.update(
            n_nuclei=int(len(nuclei)),
            nuclei_without_cell=int(nuclei["cell_id"].isna().sum()),
            cells_without_nucleus=int((joined["Metadata_n_nuclei"] == 0).sum()),
            cells_multi_nucleus=int((joined["Metadata_n_nuclei"] > 1).sum()))
    metadata = pd.DataFrame(index=pd.RangeIndex(len(joined)))
    if "plateID" in cell.columns:
        metadata["Metadata_Plate"] = cell["plateID"].to_numpy()
    if {"rowID", "columnID"} <= set(cell.columns):
        metadata["Metadata_Well"] = _per_cell_wells(
            cell["rowID"], cell["columnID"]).to_numpy()
    if "fieldID" in cell.columns:
        metadata["Metadata_Site"] = _per_cell_site(cell["fieldID"]).to_numpy()
    if "timeID" in keys:
        metadata["Metadata_timeID"] = joined["timeID"].to_numpy()
    metadata["Metadata_cell_id"] = joined["object_label"].to_numpy()
    if "Metadata_n_nuclei" in joined.columns:
        metadata["Metadata_n_nuclei"] = joined.pop(
            "Metadata_n_nuclei").to_numpy()
    for count in _PER_CELL_COUNTS:
        if count in cell.columns:
            metadata[f"Metadata_{count}"] = joined[["prcf", "object_label"]].merge(
                cell.loc[:, ["prcf", "object_label", count]].drop_duplicates(
                    ["prcf", "object_label"]), on=["prcf", "object_label"],
                how="left")[count].to_numpy()
    measured = joined.drop(columns=label)
    measured = measured.rename(columns={
        name: f"Location_{name}" for name in measured.columns
        if _PER_CELL_LOCATION.search(name)})
    out = pd.concat([metadata, measured.reset_index(drop=True)], axis=1)
    out.attrs["per_cell"] = summary
    return out


def export_per_cell(db_path: str, out_dir: Optional[str] = None, *,
                    name: str = "per_cell", nucleus: str = "largest",
                    formats: Sequence[str] = _PER_CELL_FORMATS,
                    drop_flagged: bool = False,
                    dtype: Optional[str] = "float32") -> Dict[str, str]:
    """Write the one-row-per-cell table of a run as Parquet and CSV.

    Builds the table with :func:`per_cell_table`, runs Feature QC
    (:func:`flag_degenerate_features`) on its measurement columns and
    writes ``<name>_feature_qc.csv``, then the table itself through
    :func:`spacr.tabular.write_table`, and ``<name>.json`` with the counts
    (cells, nuclei, cells without or with several nuclei, nuclei outside
    every cell), the options and the flagged and dropped columns. A Parquet
    file is skipped, and said so in the JSON, when pyarrow is missing.

    :param db_path: the run's ``measurements.db``.
    :param out_dir: the folder to write into; ``None`` writes beside
        ``measurements.db``.
    :param name: the file name stem.
    :param nucleus: ``"largest"``, ``"mean"`` or ``"median"``, see
        :func:`per_cell_table`.
    :param formats: any of ``"parquet"`` and ``"csv"``.
    :param drop_flagged: leave the columns Feature QC flags out of the
        written table.
    :param dtype: the type of the measurement columns, see
        :func:`per_cell_table`.
    :returns: ``{kind: path}`` of everything written: ``parquet``, ``csv``,
        ``feature_qc`` and ``summary``.
    :raises ValueError: for an unknown format, or anything
        :func:`per_cell_table` refuses.
    """
    import json
    import os

    from .tabular import write_table

    unknown = [kind for kind in formats if kind not in _PER_CELL_FORMATS]
    if unknown:
        raise ValueError(f"unknown format {', '.join(map(str, unknown))}; "
                         f"choose from {', '.join(_PER_CELL_FORMATS)}")
    table = per_cell_table(db_path, nucleus=nucleus, dtype=dtype)
    summary = dict(table.attrs.get("per_cell", {}))
    folder = out_dir or os.path.dirname(os.path.abspath(db_path))
    features = [column for column in table.columns
                if not str(column).startswith(("Metadata_", "Location_"))]
    flagged = flag_degenerate_features(table, features)
    written: Dict[str, str] = {}
    written["feature_qc"] = write_table(
        flagged, os.path.join(folder, f"{name}_feature_qc.csv"),
        canonicalise=False)
    dropped = list(flagged["feature"]) if drop_flagged else []
    if dropped:
        table = table.drop(columns=dropped)
    skipped = []
    for kind in formats:
        try:
            written[kind] = write_table(
                table, os.path.join(folder, f"{name}.{kind}"),
                canonicalise=False)
        except ImportError as exc:
            skipped.append(f"{kind}: {exc}")
    summary.update(
        database=os.path.abspath(db_path), n_rows=int(len(table)),
        n_features=int(sum(1 for column in table.columns if not str(
            column).startswith(("Metadata_", "Location_")))),
        flagged=int(len(flagged)), dropped=dropped, skipped=skipped,
        options={"nucleus": nucleus, "formats": list(formats),
                 "drop_flagged": bool(drop_flagged), "dtype": dtype},
        files={kind: path for kind, path in written.items()})
    path = os.path.join(folder, f"{name}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    written["summary"] = path
    return written


def _read_well_profiles(databases: Sequence[Any], *,
                        tables: Optional[Sequence[str]] = None,
                        operation: str = "median",
                        report=print) -> Tuple[pd.DataFrame, List[str]]:
    """Aggregate every object table of one or more measurement databases.

    Each object table (cell, cytoplasm, nucleus, pathogen, and any table
    named in ``tables``) is read through :func:`spacr.tabular.read_database`,
    reduced to one row per well, and the compartments are joined on
    plate, row and column. A feature that does not already start with its
    table's name is prefixed with it, so compartments never collide. The
    object count of each compartment is kept as ``n_<table>``, and wells are
    ordered by plate, row and column number (A2 before A10).

    :param databases: ``measurements.db`` paths, one per plate or more.
    :param tables: object tables to use; ``None`` uses the default four that
        each database has.
    :param operation: ``'median'`` or ``'mean'`` over the objects of a well.
    :param report: called with one progress line per table; ``None`` is quiet.
    :returns: ``(wells, features)``.
    :raises _ProfilingError: when no database holds an object table, or when
        two databases carry the same plate.
    """
    from .tabular import database_tables, read_database

    frames = []
    seen_plates: Dict[str, str] = {}
    for db in databases:
        present = set(database_tables(db))
        wanted = [t for t in (tables or _PROFILE_TABLES) if t in present]
        if tables and len(wanted) < len(tables):
            absent = sorted(set(tables) - present)
            raise _ProfilingError(
                f"{db} has no {', '.join(absent)} table; profiling needs the "
                "object tables Measure writes")
        per_db = None
        for table in wanted:
            (objects,) = read_database(db, [table], report=None,
                                       migrate=False, read_only=True)
            if objects.empty:
                continue
            features = _profile_features(objects)
            renamed = {name: (name if name.startswith(f"{table}_")
                              else f"{table}_{name}") for name in features}
            objects = objects.rename(columns=renamed)
            wells = _aggregate_profiles(
                objects, [renamed[name] for name in features],
                operation=operation, count_column=f"n_{table}")
            if report:
                report(f"Profiles: {db} {table}: {len(objects)} objects in "
                       f"{len(wells)} wells, {len(features)} features")
            per_db = wells if per_db is None else per_db.merge(
                wells, on=list(_PROFILE_KEYS), how="outer")
            del objects
        if per_db is None:
            continue
        for plate in per_db["plateID"].dropna().astype(str).unique():
            if plate in seen_plates and seen_plates[plate] != str(db):
                raise _ProfilingError(
                    f"plate {plate!r} is in both {seen_plates[plate]} and "
                    f"{db}; give the plates distinct plateID values before "
                    "profiling them together")
            seen_plates[plate] = str(db)
        frames.append(per_db)
    if not frames:
        raise _ProfilingError(
            "none of the databases holds a cell, cytoplasm, nucleus or "
            "pathogen table with rows; run Measure first")
    wells = pd.concat(frames, ignore_index=True, sort=False)
    where = _well_coordinates(wells)
    order = pd.DataFrame({"plate": wells["plateID"].astype(str),
                          "row": where["_row"], "col": where["_col"]})
    wells = wells.loc[order.sort_values(["plate", "row", "col"],
                                        kind="stable").index]
    wells = wells.reset_index(drop=True)
    counts = [c for c in wells.columns if c.startswith("n_")
              and c[2:] in set(tables or _PROFILE_TABLES)]
    features = [c for c in wells.columns
                if c not in _PROFILE_KEYS and c not in counts]
    wells = wells.loc[:, list(_PROFILE_KEYS) + counts + features]
    return wells, features


def _well_coordinates(frame: pd.DataFrame) -> pd.DataFrame:
    """Plate, 1-based row and 1-based column of every row of ``frame``.

    Rows and columns may be spelled any way :mod:`spacr.plate_qc` reads
    (``r3``/``C``/``3`` and ``c7``/``7``), or given as one well column
    (``wellID``, ``well``, ``Metadata_Well`` or ``well_position``) such as
    ``C07``. The plate comes from ``plateID`` or ``Metadata_Plate`` and is
    ``None`` when the frame has neither.

    :param frame: a well table or a plate map.
    :returns: a frame with ``_plate``, ``_row`` and ``_col``, aligned to
        ``frame``.
    :raises _ProfilingError: when nothing in the frame names a well.
    """
    from .plate_qc import _parse_well_label, parse_column_label, parse_row_label

    out = pd.DataFrame(index=frame.index)
    well = next((c for c in _WELL_NAME_COLUMNS if c in frame.columns), None)
    plate = next((c for c in _PLATE_NAME_COLUMNS if c in frame.columns), None)
    if "rowID" in frame.columns and "columnID" in frame.columns:
        out["_row"] = frame["rowID"].map(parse_row_label)
        out["_col"] = frame["columnID"].map(parse_column_label)
    elif well is not None:
        parsed = frame[well].map(_parse_well_label)
        out["_row"] = [p[0] if p else None for p in parsed]
        out["_col"] = [p[1] if p else None for p in parsed]
    else:
        raise _ProfilingError(
            "the plate map names no well: give it rowID and columnID columns, "
            "or a well column such as A01")
    out["_plate"] = frame[plate].astype(str) if plate else None
    return out


def _annotate_profiles(wells: pd.DataFrame, plate_map: pd.DataFrame, *,
                       report=print) -> Tuple[pd.DataFrame, List[str]]:
    """Join a plate map's annotations onto the well profiles.

    A plate map with a plate column is matched plate by plate; one without
    applies to every plate, the usual case when every plate has the same
    layout. Wells the map does not cover keep empty annotations.

    :param wells: one row per well, with plate, row and column.
    :param plate_map: one row per well position, with any annotation
        columns (treatment, dose, gene, phenotype label ...).
    :param report: called with a line naming unmatched wells; ``None`` is
        quiet.
    :returns: ``(annotated wells, annotation column names)``.
    :raises _ProfilingError: when the map names no well, or one well twice.
    """
    keys = ({"rowID", "columnID", "prc", "prcf", "fieldID"}
            | set(_WELL_NAME_COLUMNS) | set(_PLATE_NAME_COLUMNS))
    annotations = [c for c in plate_map.columns if c not in keys]
    where = _well_coordinates(plate_map)
    by_plate = bool(where["_plate"].notna().all()) and any(
        c in plate_map.columns for c in _PLATE_NAME_COLUMNS)
    join = ["_plate", "_row", "_col"] if by_plate else ["_row", "_col"]
    mapped = pd.concat([where[join], plate_map[annotations]], axis=1)
    duplicated = mapped.duplicated(subset=join, keep=False)
    if duplicated.any():
        raise _ProfilingError(
            f"the plate map lists {int(duplicated.sum())} well position(s) "
            "more than once; give each well one row")
    located = pd.concat([wells.drop(columns=[c for c in annotations
                                             if c in wells.columns]),
                         _well_coordinates(wells)], axis=1)
    out = located.merge(mapped, on=join, how="left")
    unmatched = int(out[annotations].isna().all(axis=1).sum()) if annotations else 0
    if unmatched and report:
        report(f"Profiles: the plate map does not cover {unmatched} of "
               f"{len(out)} wells; their annotations are empty")
    return out.drop(columns=["_plate", "_row", "_col"]), annotations


def _add_well_names(frame: pd.DataFrame) -> pd.DataFrame:
    """Add a ``wellID`` column (``C07``) from rowID and columnID.

    :param frame: a well table.
    :returns: a copy with ``wellID`` set; unparseable positions stay empty.
    """
    from .plate_qc import well_id

    where = _well_coordinates(frame)
    names = [well_id(int(r), int(c)) if pd.notna(r) and pd.notna(c) else None
             for r, c in zip(where["_row"], where["_col"])]
    out = frame.copy()
    out["wellID"] = names
    return out


def _normalize_profiles(frame: pd.DataFrame, features: Sequence[str], *,
                        method: str = "mad_robustize",
                        by: Optional[str] = "plateID",
                        reference: Optional[pd.Series] = None,
                        epsilon: float = 1e-18,
                        percentiles: Optional[Tuple[pd.DataFrame, pd.DataFrame]] = None
                        ) -> pd.DataFrame:
    """Normalise features within each plate against its reference wells.

    The centre and scale are fitted on the reference wells of a plate
    (normally its negative controls; every well when ``reference`` is
    ``None``) and applied to all wells of that plate:

    * ``mad_robustize``: ``(x - median) / (1.4826 MAD + epsilon)``, as
      pycytominer's RobustMAD, with the OPS MAD factor
      (:data:`spacr.batch_correction.MAD_SCALE_ROUNDED`); a feature with no variation at all in the
      reference wells keeps a scale of 1, so a single stray value cannot
      become infinite or astronomically large;
    * ``standardize``: ``(x - mean) / SD``, population SD, a zero SD left
      at 1, as scikit-learn's StandardScaler;
    * ``robustize``: ``(x - median) / IQR``, a zero IQR left at 1, as
      scikit-learn's RobustScaler;
    * ``ljosa_percentile``: ``(x - p1) / (p99 - p1)``, Ljosa et al. 2013's
      scaling, with p1 and p99 the 1st and 99th percentiles of the plate's
      reference cells when ``percentiles`` gives them
      (:func:`_control_percentiles`), else of its reference wells. A
      feature whose range is zero or not finite on a plate keeps a scale of
      1 and is listed in ``attrs['flat_features']``, so the caller can drop
      it as the BBBC021 reanalysis does;
    * ``none``: unchanged.

    Missing values are skipped when fitting and stay missing.

    :param frame: one row per well.
    :param features: the columns to normalise.
    :param method: one of the four above.
    :param by: the column that names a plate; ``None`` fits once over all
        rows.
    :param reference: boolean mask aligned to ``frame``, true for reference
        wells.
    :param epsilon: added to the MAD, so a constant feature does not divide
        by zero.
    :param percentiles: ``(p1, p99)`` frames indexed by plate with one
        column per feature, for ``ljosa_percentile``; ``None`` takes them
        from the reference wells.
    :returns: a copy of ``frame`` with the features normalised.
    :raises _ProfilingError: for an unknown method, a plate with no
        reference well, or a plate or feature ``percentiles`` lacks.
    """
    if method not in _PROFILE_NORMALIZATIONS:
        raise _ProfilingError(
            f"unknown normalisation {method!r}; choose one of "
            f"{', '.join(_PROFILE_NORMALIZATIONS)}")
    out = frame.copy()
    features = list(features)
    if method == "none" or not features:
        return out
    values = frame.loc[:, features].to_numpy(dtype=float)
    result = values.copy()
    if reference is None:
        reference_mask = np.ones(len(frame), dtype=bool)
    else:
        reference_mask = np.asarray(
            pd.Series(reference).reindex(frame.index).fillna(False),
            dtype=bool)
    if by is None or by not in frame.columns:
        labels = np.zeros(len(frame), dtype=int)
        names = ["all"]
    else:
        codes, names = pd.factorize(frame[by].astype(str), sort=True)
        labels = codes
    tiny = 10 * np.finfo(float).eps
    flat_features: set = set()
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", RuntimeWarning)
        for code, name in enumerate(names):
            rows = labels == code
            fit = values[rows & reference_mask]
            if method == "ljosa_percentile" and percentiles is not None:
                low, high = _plate_percentiles(percentiles, name, features)
                result[rows], flat = _ljosa_scale(values[rows], low, high, tiny)
                flat_features.update(np.asarray(features)[flat])
                continue
            if not len(fit):
                raise _ProfilingError(
                    f"plate {name} has no reference well to normalise "
                    "against; check the negative control, or normalise "
                    "against every well")
            if method == "mad_robustize":
                centre = _frame_center(fit, True)
                spread = _frame_scale(fit, True, centre=centre, constant=MAD_SCALE_ROUNDED,
                                      zero_scale="epsilon", epsilon=epsilon, tiny=tiny)
                result[rows] = (values[rows] - centre) / spread
            elif method == "ljosa_percentile":
                low, high = np.nanpercentile(fit, [1, 99], axis=0)
                result[rows], flat = _ljosa_scale(values[rows], low, high, tiny)
                flat_features.update(np.asarray(features)[flat])
            elif method == "standardize":
                centre = np.nanmean(fit, axis=0)
                spread = np.nanstd(fit, axis=0)
                spread = np.where(spread < tiny, 1.0, spread)
                result[rows] = (values[rows] - centre) / spread
            else:
                centre = np.nanmedian(fit, axis=0)
                q25, q75 = np.nanpercentile(fit, [25, 75], axis=0)
                spread = q75 - q25
                spread = np.where(spread < tiny, 1.0, spread)
                result[rows] = (values[rows] - centre) / spread
    out[features] = result
    if method == "ljosa_percentile":
        out.attrs["flat_features"] = [f for f in features if f in flat_features]
    return out


def _ljosa_scale(values: np.ndarray, low: np.ndarray, high: np.ndarray,
                 tiny: float) -> Tuple[np.ndarray, np.ndarray]:
    """``(x - p1) / (p99 - p1)``, with a scale of 1 where the range is flat.

    :param values: one plate's wells by features.
    :param low: the 1st percentile per feature.
    :param high: the 99th percentile per feature.
    :param tiny: the smallest range that counts as a range.
    :returns: the scaled values and the mask of flat features (a zero or
        non-finite range, or a non-finite 1st percentile).
    """
    spread = high - low
    flat = ~(np.isfinite(spread) & (spread > tiny) & np.isfinite(low))
    centre = np.where(np.isfinite(low), low, 0.0)
    return (values - centre) / np.where(flat, 1.0, spread), flat


def _plate_percentiles(percentiles: Tuple[pd.DataFrame, pd.DataFrame],
                       plate: Any, features: Sequence[str]
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """One plate's 1st and 99th percentiles, in feature order.

    :param percentiles: ``(p1, p99)`` frames indexed by plate.
    :param plate: the plate name.
    :param features: the feature columns.
    :returns: the two percentile vectors.
    :raises _ProfilingError: when the plate or a feature is missing.
    """
    low, high = percentiles
    plate = str(plate)
    index = [str(name) for name in low.index]
    if plate not in index:
        raise _ProfilingError(
            f"no control percentiles for plate {plate}; every plate needs "
            "control cells for ljosa_percentile")
    missing = [f for f in features if f not in low.columns or f not in high.columns]
    if missing:
        raise _ProfilingError(
            f"the control percentiles lack {len(missing)} feature(s), such "
            f"as {missing[0]}")
    row = index.index(plate)
    return (low.iloc[row][list(features)].to_numpy(dtype=float),
            high.iloc[row][list(features)].to_numpy(dtype=float))


def _control_percentiles(objects: pd.DataFrame, features: Sequence[str],
                         reference: Any, *, by: str = "plateID",
                         quantiles: Tuple[float, float] = (0.01, 0.99)
                         ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """The 1st and 99th percentile of every feature over a plate's control cells.

    This is the reference of Ljosa et al. 2013's scaling: percentiles of the
    control (DMSO) cells, not of the control wells, with missing values
    skipped (pandas ``quantile``, linear interpolation).

    :param objects: one row per cell (or other object), with ``by``.
    :param features: the feature columns.
    :param reference: boolean mask aligned to ``objects``, true for cells of
        a control well.
    :param by: the column that names a plate.
    :param quantiles: the two quantiles.
    :returns: ``(p1, p99)`` frames indexed by plate, one column per feature.
    :raises _ProfilingError: when no object is a control.
    """
    mask = np.asarray(pd.Series(reference).fillna(False), dtype=bool)
    controls = objects.loc[mask, [by] + list(features)]
    if controls.empty:
        raise _ProfilingError("no control cell to take percentiles from")
    controls = controls.assign(**{by: controls[by].astype(str)})
    grouped = controls.groupby(by, sort=True)[list(features)]
    return grouped.quantile(quantiles[0]), grouped.quantile(quantiles[1])


def _reference_object_percentiles(databases: Sequence[Any], wells: pd.DataFrame,
                                  reference: pd.Series, *,
                                  tables: Optional[Sequence[str]] = None
                                  ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Control-cell percentiles of every object table, named as the well features.

    Reads each object table again (as :func:`_read_well_profiles` does,
    with the same table prefixes), keeps the objects of the reference
    wells and takes :func:`_control_percentiles` per plate.

    :param databases: the ``measurements.db`` paths.
    :param wells: the well profiles, with plateID, rowID and columnID.
    :param reference: boolean mask of the reference wells, aligned to
        ``wells``.
    :param tables: object tables to use; ``None`` uses the default four.
    :returns: ``(p1, p99)`` frames indexed by plate.
    :raises _ProfilingError: when no control cell is found.
    """
    from .tabular import database_tables, read_database

    keys = list(_PROFILE_KEYS)
    chosen = wells.loc[np.asarray(reference, dtype=bool), keys].astype(str)
    wanted_wells = set(map(tuple, chosen.to_numpy()))
    lows: List[pd.DataFrame] = []
    highs: List[pd.DataFrame] = []
    for db in databases:
        present = set(database_tables(db))
        parts_low, parts_high = [], []
        for table in [t for t in (tables or _PROFILE_TABLES) if t in present]:
            (objects,) = read_database(db, [table], report=None,
                                       migrate=False, read_only=True)
            if objects.empty:
                continue
            features = _profile_features(objects)
            renamed = {name: (name if name.startswith(f"{table}_")
                              else f"{table}_{name}") for name in features}
            objects = objects.rename(columns=renamed)
            inside = objects[keys].astype(str).to_numpy()
            mask = np.fromiter((tuple(row) in wanted_wells for row in inside),
                               bool, count=len(inside))
            if not mask.any():
                continue
            low, high = _control_percentiles(
                objects, [renamed[name] for name in features], mask)
            parts_low.append(low)
            parts_high.append(high)
        if parts_low:
            lows.append(pd.concat(parts_low, axis=1))
            highs.append(pd.concat(parts_high, axis=1))
    if not lows:
        raise _ProfilingError(
            "no object of a negative-control well was found; ljosa_percentile "
            "scales against the control cells")
    return pd.concat(lows), pd.concat(highs)


def _low_variance(values: pd.DataFrame, min_variance: float) -> List[str]:
    """Features whose variance is not above ``min_variance``.

    :param values: the rows the selection is fitted on, features only.
    :param min_variance: the variance a feature must exceed to be kept.
    :returns: the excluded names.
    """
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", RuntimeWarning)
        variance = np.nanvar(values.to_numpy(dtype=float), axis=0)
    keep = variance > float(min_variance)
    return [name for name, ok in zip(values.columns, keep) if not ok]


def _low_frequency(values: pd.DataFrame, freq_cut: float,
                   unique_cut: float) -> List[str]:
    """Near-constant features, by caret's ``nearZeroVar`` rule.

    A feature is excluded when its second most common value is rarer than
    ``freq_cut`` times its most common, or when its distinct values are
    fewer than ``unique_cut`` times the number of rows.

    :param values: the rows the selection is fitted on, features only.
    :param freq_cut: the second-to-first frequency ratio a feature must
        reach.
    :param unique_cut: the distinct-value fraction a feature must reach.
    :returns: the excluded names.
    """
    excluded = []
    rows = len(values)
    for name in values.columns:
        counts = values[name].value_counts()
        ratio = 0.0 if len(counts) < 2 else counts.iloc[1] / counts.iloc[0]
        unique = values[name].nunique() / rows if rows else 0.0
        if ratio < freq_cut or unique < unique_cut:
            excluded.append(name)
    return excluded


def _too_many_missing(values: pd.DataFrame, cutoff: float) -> List[str]:
    """Features missing or infinite in more than ``cutoff`` of the rows.

    :param values: the rows the selection is fitted on, features only.
    :param cutoff: the largest missing fraction a kept feature may have.
    :returns: the excluded names.
    """
    array = values.to_numpy(dtype=float)
    fraction = pd.Series((~np.isfinite(array)).mean(axis=0)
                         if len(array) else np.zeros(array.shape[1]),
                         index=values.columns)
    return fraction[fraction > cutoff].index.tolist()


def _feature_correlation(values: pd.DataFrame, method: str) -> pd.DataFrame:
    """Feature-by-feature correlation matrix.

    Pearson on complete data uses :func:`numpy.corrcoef`; missing values or
    another method use pandas' pairwise-complete correlation.

    :param values: rows by features.
    :param method: ``'pearson'``, ``'spearman'`` or ``'kendall'``.
    :returns: a square frame labelled by feature.
    """
    array = values.to_numpy(dtype=float)
    if method == "pearson" and np.isfinite(array).all():
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)
            return pd.DataFrame(np.corrcoef(array.T), index=values.columns,
                                columns=values.columns)
    return values.corr(method=method)


def _redundant(values: pd.DataFrame, threshold: float,
               method: str = "pearson") -> List[str]:
    """Features correlated above ``threshold`` with another feature.

    Every pair whose correlation exceeds the threshold (signed, as
    pycytominer tests it) loses the member with the larger summed absolute
    correlation to all features, so the more redundant one goes.

    :param values: the rows the selection is fitted on, features only.
    :param threshold: the correlation above which a pair is redundant.
    :param method: the correlation, ``'pearson'`` by default.
    :returns: the excluded names.
    """
    if values.shape[1] < 2:
        return []
    corr = _feature_correlation(values, method)
    order = corr.abs().sum().sort_values(kind="stable").index
    rank = {name: position for position, name in enumerate(order)}
    matrix = corr.to_numpy()
    lower = np.tril(np.ones(matrix.shape, dtype=bool), k=-1)
    with np.errstate(invalid="ignore"):
        hits = np.argwhere(lower & (matrix > threshold))
    names = list(corr.index)
    excluded = set()
    for i, j in hits:
        a, b = names[i], names[j]
        excluded.add(a if rank[a] > rank[b] else b)
    return sorted(excluded, key=names.index)


def _extreme(values: pd.DataFrame, cutoff: float) -> List[str]:
    """Features with any absolute value above ``cutoff``.

    After normalisation to control units a feature this far out is almost
    always a division by a near-zero spread rather than biology.

    :param values: the rows the selection is fitted on, features only.
    :param cutoff: the largest absolute value a kept feature may reach.
    :returns: the excluded names.
    """
    array = values.to_numpy(dtype=float)
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", RuntimeWarning)
        biggest = pd.Series(np.nanmax(np.abs(array), axis=0)
                            if len(array) else np.zeros(array.shape[1]),
                            index=values.columns)
    return biggest[biggest > cutoff].index.tolist()


def _constant_in_reference(frame: pd.DataFrame, features: Sequence[str],
                           reference: Optional[pd.Series] = None,
                           by: Optional[str] = "plateID") -> List[str]:
    """Features that do not vary in the reference wells of some plate.

    A feature with no spread among the controls (every value identical, or
    nothing finite) has no scale to normalise by. The test needs no labels:
    only which wells are the controls.

    :param frame: one row per well, before normalisation.
    :param features: the candidate feature columns.
    :param reference: boolean mask of the reference wells, or ``None`` for
        every well.
    :param by: the column that names a plate.
    :returns: the names that are constant on at least one plate.
    """
    features = list(features)
    if not features:
        return []
    values = frame.loc[:, features].to_numpy(dtype=float)
    mask = (np.ones(len(frame), dtype=bool) if reference is None else
            np.asarray(pd.Series(reference).reindex(frame.index)
                       .fillna(False), dtype=bool))
    plates = (np.zeros(len(frame), dtype=int)
              if by is None or by not in frame.columns
              else pd.factorize(frame[by].astype(str), sort=True)[0])
    flat = np.zeros(len(features), dtype=bool)
    tiny = 10 * np.finfo(float).eps
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", RuntimeWarning)
        for code in np.unique(plates):
            fit = values[(plates == code) & mask]
            fit = np.where(np.isfinite(fit), fit, np.nan)
            spread = np.nanmax(fit, axis=0) - np.nanmin(fit, axis=0) if len(
                fit) else np.full(len(features), np.nan)
            scale = np.maximum(np.nanmax(np.abs(fit), axis=0), 1.0) if len(
                fit) else np.ones(len(features))
            flat |= ~(spread > tiny * scale)
    return [name for name, hit in zip(features, flat) if hit]


def _feature_drop_list(result: "_ProfilingResult") -> pd.DataFrame:
    """Every feature a profiling run dropped, with the rule and the reason.

    One row per dropped feature (the first rule that removed it), with the
    figures the rule looked at, so the list can be audited without the
    labels or the treatments.

    :param result: a finished profiling run.
    :returns: columns ``feature``, ``rule`` and ``reason``.
    """
    options = result.options
    normalized = result.normalized
    rows = []
    for rule, names in result.excluded.items():
        for name in names:
            column = (normalized[name].to_numpy(dtype=float)
                      if name in normalized.columns else np.array([]))
            finite = np.isfinite(column)
            if rule == "constant_in_controls":
                reason = "no variation among the negative-control wells"
            elif rule == "drop_na_columns":
                reason = (f"non-finite in {100 * (1 - finite.mean()):.1f}% of "
                          f"wells (limit {100 * options.get('na_cutoff', 0.05):g}%)"
                          if len(column) else "non-finite")
            elif rule == "drop_outliers":
                biggest = (np.abs(column[finite]).max() if finite.any()
                           else float("nan"))
                reason = (f"largest |normalised value| {biggest:.3g} exceeds "
                          f"{options.get('outlier_cutoff', 500.0):g}")
            elif rule == "variance_threshold":
                reason = (f"variance {np.nanvar(column):.3g} not above "
                          f"{options.get('min_variance', 1e-6):g}"
                          if finite.any() else "variance undefined")
            elif rule == "coarse_granularity":
                reason = "granularity step that describes the field more than the cell"
            elif rule == "frequency_threshold":
                reason = "near-constant: one value dominates the wells"
            else:
                reason = (f"correlated above "
                          f"{options.get('correlation_threshold', 0.9):g} "
                          "with a feature that was kept")
            rows.append({"feature": name, "rule": rule, "reason": reason})
    return pd.DataFrame(rows, columns=["feature", "rule", "reason"])


def _select_profile_features(
        frame: pd.DataFrame, features: Sequence[str],
        operations: Sequence[str] = _PROFILE_DEFAULT_SELECTIONS, *,
        reference: Optional[pd.Series] = None,
        na_cutoff: float = 0.05, corr_threshold: float = 0.9,
        corr_method: str = "pearson", freq_cut: float = 0.05,
        unique_cut: float = 0.01, min_variance: float = 1e-6,
        outlier_cutoff: float = 500.0
) -> Tuple[List[str], Dict[str, List[str]]]:
    """Drop uninformative and redundant features, one step after another.

    The steps run in the order given, each on the features the earlier
    steps kept, and are fitted on the ``reference`` rows (every row when
    ``None``):

    * ``coarse_granularity``: steps 11 to 16 of the granularity spectrum
      (item 1296), by the rule and the default of
      ``ops_profile_left_out_features``
      (:func:`spacr.ops_tvn._without_left_out`);
    * ``variance_threshold``: variance not above ``min_variance``;
    * ``frequency_threshold``: near-constant, by ``freq_cut`` and
      ``unique_cut``;
    * ``correlation_threshold``: the more redundant of every pair
      correlated above ``corr_threshold``;
    * ``drop_na_columns``: missing in more than ``na_cutoff`` of rows;
    * ``drop_outliers``: an absolute value above ``outlier_cutoff``.

    The five default steps match pycytominer's ``feature_select``.

    :param frame: one row per well.
    :param features: the candidate feature columns.
    :param operations: the steps, from those above.
    :param reference: boolean mask of the rows to fit on.
    :param na_cutoff: see ``drop_na_columns``.
    :param corr_threshold: see ``correlation_threshold``.
    :param corr_method: ``'pearson'``, ``'spearman'`` or ``'kendall'``.
    :param freq_cut: see ``frequency_threshold``.
    :param unique_cut: see ``frequency_threshold``.
    :param min_variance: see ``variance_threshold``.
    :param outlier_cutoff: see ``drop_outliers``.
    :returns: ``(kept features, {step: excluded features})``.
    :raises _ProfilingError: for an unknown step.
    """
    unknown = [op for op in operations if op not in _PROFILE_SELECTIONS]
    if unknown:
        raise _ProfilingError(
            f"unknown feature selection {', '.join(map(repr, unknown))}; "
            f"choose from {', '.join(_PROFILE_SELECTIONS)}")
    rows = frame if reference is None else frame.loc[
        pd.Series(reference).reindex(frame.index).fillna(False).astype(bool)]
    kept = list(features)
    excluded: Dict[str, List[str]] = {}
    for op in operations:
        values = rows.loc[:, kept].astype(float)
        if op == "coarse_granularity":
            from .ops_tvn import _without_left_out

            dropped = _without_left_out(kept, {})[1]
        elif op == "variance_threshold":
            dropped = _low_variance(values, min_variance)
        elif op == "frequency_threshold":
            dropped = _low_frequency(values, freq_cut, unique_cut)
        elif op == "correlation_threshold":
            dropped = _redundant(values, corr_threshold, corr_method)
        elif op == "drop_na_columns":
            dropped = _too_many_missing(values, na_cutoff)
        else:
            dropped = _extreme(values, outlier_cutoff)
        excluded[op] = list(dropped)
        gone = set(dropped)
        kept = [name for name in kept if name not in gone]
    return kept, excluded


def _modz(values: pd.DataFrame, *, min_weight: float = 0.01,
          precision: int = 4) -> pd.Series:
    """The moderated z-score consensus of replicate profiles.

    Each replicate is weighted by its mean Spearman correlation with the
    other replicates (negative correlations count as zero, and no weight
    falls below ``min_weight``), the weights are made to sum to one and
    rounded, and the weighted profiles are summed, as pycytominer's MODZ.

    :param values: replicates by features.
    :param min_weight: the smallest weight a replicate can have.
    :param precision: decimals the weights are rounded to.
    :returns: one consensus value per feature.
    """
    if len(values) == 1:
        return values.iloc[0].astype(float)
    transposed = values.transpose()
    corr = transposed.corr(method="spearman").to_numpy(copy=True)
    np.fill_diagonal(corr, np.nan)
    corr = np.clip(corr, 0, None)
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", RuntimeWarning)
        raw = np.nanmean(corr, axis=1)
    raw = np.where(np.isnan(raw), raw, np.maximum(raw, min_weight))
    total = np.nansum(raw)
    weights = (np.full(len(raw), 1.0 / len(raw)) if total == 0
               else raw / total)
    weights = np.round(weights, precision)
    return transposed.mul(weights, axis="columns").sum(axis="columns")


def _consensus_profiles(frame: pd.DataFrame, features: Sequence[str],
                        by: Sequence[str], *,
                        operation: str = "median") -> pd.DataFrame:
    """One profile per treatment from its replicate wells.

    :param frame: one row per well.
    :param features: the feature columns.
    :param by: the annotation columns that name a treatment.
    :param operation: ``'median'``, ``'mean'`` or ``'modz'``.
    :returns: the ``by`` columns, ``n_replicates`` and the features.
    :raises _ProfilingError: for an unknown operation.
    """
    if operation not in _PROFILE_CONSENSUS:
        raise _ProfilingError(
            f"unknown consensus {operation!r}; choose one of "
            f"{', '.join(_PROFILE_CONSENSUS)}")
    by = list(by)
    if operation in ("median", "mean"):
        return _aggregate_profiles(frame, features, strata=by,
                                   operation=operation,
                                   count_column="n_replicates")
    rows = []
    for key, group in frame.groupby(by, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        profile = _modz(group.loc[:, list(features)].astype(float))
        rows.append(dict(zip(by, key), n_replicates=len(group),
                         **profile.to_dict()))
    return pd.DataFrame(rows, columns=by + ["n_replicates"] + list(features))


def _similarity_block(block: np.ndarray, all_rows: np.ndarray,
                      similarity: str) -> np.ndarray:
    """Similarity of each row of ``block`` to each row of ``all_rows``.

    :param block: query rows, already prepared by :func:`_prepare_rows`.
    :param all_rows: every row, prepared the same way.
    :param similarity: one of ``cosine``, ``correlation``, ``abs_cosine``
        or ``euclidean`` (``1 / (1 + distance)``).
    :returns: ``len(block)`` by ``len(all_rows)``.
    """
    if similarity == "euclidean":
        sq = ((block ** 2).sum(axis=1)[:, None]
              + (all_rows ** 2).sum(axis=1)[None, :]
              - 2.0 * block @ all_rows.T)
        return 1.0 / (1.0 + np.sqrt(np.clip(sq, 0.0, None)))
    sims = block @ all_rows.T
    return np.abs(sims) if similarity == "abs_cosine" else sims


def _prepare_rows(values: np.ndarray, similarity: str) -> np.ndarray:
    """Centre and scale rows so a dot product is the chosen similarity.

    :param values: rows by features.
    :param similarity: see :func:`_similarity_block`.
    :returns: the prepared rows.
    """
    rows = np.asarray(values, dtype=float)
    if similarity == "euclidean":
        return rows
    if similarity == "correlation":
        rows = rows - rows.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def _metadata_codes(meta: pd.DataFrame, columns: Sequence[str]
                    ) -> Dict[str, np.ndarray]:
    """Integer codes per column, ``-1`` where the value is missing.

    :param meta: the metadata rows.
    :param columns: the columns to encode.
    :returns: ``{column: codes}``.
    """
    return {c: pd.factorize(meta[c])[0] for c in columns}


def _pair_mask(codes: Dict[str, np.ndarray], i: int, same: Sequence[str],
               diff: Sequence[str]) -> np.ndarray:
    """Rows that share every ``same`` column with row ``i`` and differ in
    every ``diff`` column.

    A missing value neither matches nor differs, as in SQL.

    :param codes: from :func:`_metadata_codes`.
    :param i: the query row.
    :param same: columns that must be equal.
    :param diff: columns that must differ.
    :returns: a boolean mask; row ``i`` itself is always false.
    """
    n = len(next(iter(codes.values()))) if codes else 0
    mask = np.ones(n, dtype=bool)
    for column in same:
        c = codes[column]
        mask &= (c == c[i]) & (c >= 0) & (c[i] >= 0)
    for column in diff:
        c = codes[column]
        mask &= (c != c[i]) & (c >= 0) & (c[i] >= 0)
    mask[i] = False
    return mask


def _expected_ap(positives: int, negatives: int) -> float:
    """Expected average precision of a random ranking.

    :param positives: the number of positives in the ranked list.
    :param negatives: the number of negatives.
    :returns: the expectation, used to normalise an average precision.
    """
    total = positives + negatives
    if total <= 1:
        return 1.0 if positives == 1 else 0.0
    if positives == 0:
        return 0.0
    if positives == total:
        return 1.0
    harmonic = float(np.sum(1.0 / np.arange(1, total + 1)))
    return (1.0 / total) * ((positives - 1.0) / (total - 1.0)
                            * (total - harmonic) + harmonic)


def _profile_average_precision(
        meta: pd.DataFrame, feats: Any, pos_sameby: Sequence[str],
        pos_diffby: Sequence[str] = (), neg_sameby: Sequence[str] = (),
        neg_diffby: Sequence[str] = (), *, similarity: str = "cosine",
        block_size: int = 512) -> pd.DataFrame:
    """Average precision of every profile at retrieving its positives.

    Each profile is a query. Its positives are the profiles that share all
    ``pos_sameby`` columns and differ in all ``pos_diffby`` columns; its
    negatives share all ``neg_sameby`` and differ in all ``neg_diffby``.
    Positives and negatives are ranked together by similarity to the query
    and the average precision of the positives in that ranking is its
    score, as in copairs. Similarities are ranked at single precision, as
    copairs ranks them, and a tie ranks the positive first.

    :param meta: one metadata row per profile.
    :param feats: profiles by features, aligned to ``meta``.
    :param pos_sameby: columns a positive shares with the query.
    :param pos_diffby: columns a positive differs in.
    :param neg_sameby: columns a negative shares with the query.
    :param neg_diffby: columns a negative differs in.
    :param similarity: see :func:`_similarity_block`.
    :param block_size: queries per matrix product, bounding memory.
    :returns: ``meta`` with ``average_precision``, ``n_pos_pairs``,
        ``n_total_pairs`` and ``normalized_average_precision``; a query
        without positives gets no score.
    :raises _ProfilingError: for an unknown similarity, or when no query
        has a positive or none has a negative.
    """
    if similarity not in _PROFILE_SIMILARITIES:
        raise _ProfilingError(
            f"unknown similarity {similarity!r}; choose one of "
            f"{', '.join(_PROFILE_SIMILARITIES)}")
    meta = meta.reset_index(drop=True).copy()
    values = np.asarray(feats, dtype=float)
    columns = list(dict.fromkeys(list(pos_sameby) + list(pos_diffby)
                                 + list(neg_sameby) + list(neg_diffby)))
    codes = _metadata_codes(meta, columns)
    prepared = _prepare_rows(values, similarity)
    n = len(meta)
    ap = np.full(n, np.nan)
    n_pos = np.zeros(n, dtype=int)
    n_total = np.zeros(n, dtype=int)
    any_pos = any_neg = False
    for start in range(0, n, max(1, int(block_size))):
        stop = min(n, start + max(1, int(block_size)))
        sims = _similarity_block(prepared[start:stop], prepared,
                                 similarity).astype(np.float32)
        for offset, i in enumerate(range(start, stop)):
            pos = np.flatnonzero(_pair_mask(codes, i, pos_sameby, pos_diffby))
            neg = np.flatnonzero(_pair_mask(codes, i, neg_sameby, neg_diffby))
            any_pos |= bool(pos.size)
            any_neg |= bool(neg.size)
            n_pos[i] = pos.size
            n_total[i] = pos.size + neg.size
            if not pos.size:
                continue
            ranked = np.concatenate([sims[offset, pos], sims[offset, neg]])
            labels = np.concatenate([np.ones(pos.size), np.zeros(neg.size)])
            order = np.argsort(-ranked, kind="stable")
            hits = labels[order]
            precision = np.cumsum(hits) / np.arange(1, hits.size + 1)
            ap[i] = float((precision * hits).sum() / pos.size)
    if not any_pos:
        raise _ProfilingError(
            "no profile has a replicate to retrieve; average precision needs "
            "at least two wells of some treatment")
    if not any_neg:
        raise _ProfilingError(
            "no profile has a negative to rank against; check the negative "
            "control")
    meta["average_precision"] = ap
    meta["n_pos_pairs"] = n_pos
    meta["n_total_pairs"] = n_total
    normalised = np.full(n, np.nan)
    for i in np.flatnonzero(np.isfinite(ap)):
        mu = _expected_ap(int(n_pos[i]), int(n_total[i] - n_pos[i]))
        normalised[i] = np.clip((ap[i] - mu) / max(1.0 - mu, 1e-10), -1, 1)
    meta["normalized_average_precision"] = normalised
    return meta


def _null_average_precision(null_size: int, positives: int, total: int,
                            seed: int, *, chunk_cells: int = 4_000_000
                            ) -> np.ndarray:
    """Average precisions of random rankings, the null for one list shape.

    Each draw scatters ``positives`` positives at random among ``total``
    ranks and scores the result. The draws use the same generator, seed and
    order as copairs, so the null, and every p value computed from it, is
    the one copairs computes. Draws are made in chunks to bound memory
    without changing them.

    :param null_size: the number of random rankings.
    :param positives: positives in the list.
    :param total: the list length.
    :param seed: the generator seed for this list shape.
    :param chunk_cells: largest ``rows x total`` array made at once.
    :returns: ``null_size`` average precisions, single precision.
    """
    rng = np.random.default_rng(int(seed))
    dtype = np.uint16 if total < 2 ** 16 else np.uint32
    step = max(1, int(chunk_cells) // max(1, int(total)))
    ranks = np.arange(1, positives + 1, dtype=np.float32)
    out = np.empty(int(null_size), dtype=np.float32)
    for start in range(0, int(null_size), step):
        rows = min(step, int(null_size) - start)
        order = np.tile(np.arange(total, dtype=dtype), (rows, 1))
        rng.permuted(order, axis=1, out=order)
        placed = np.sort(order[:, :positives], axis=1)
        precision = ranks / (placed + 1)
        out[start:start + rows] = (precision.sum(axis=1)
                                   / positives).astype(np.float32)
    return out


def _profile_map(ap: pd.DataFrame, sameby: Sequence[str], *,
                 null_size: int = _PROFILE_NULL_SIZE,
                 threshold: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Mean average precision per group, with a permutation p value.

    The queries of a group are averaged into its mAP. Its null is the
    element-wise mean of its queries' random-ranking nulls
    (:func:`_null_average_precision`, one per list shape), the p value is
    ``(1 + draws above the mAP) / (1 + null_size)``, and p values are
    corrected across groups by Benjamini-Hochberg, as copairs'
    ``mean_average_precision`` does.

    :param ap: the output of :func:`_profile_average_precision`.
    :param sameby: the columns that name a group.
    :param null_size: random rankings per list shape; the smallest possible
        p value is ``1 / (1 + null_size)``.
    :param threshold: the level the calls are made at.
    :param seed: the seed the per-shape seeds are drawn from.
    :returns: one row per group: the ``sameby`` columns,
        ``mean_average_precision``, ``mean_normalized_average_precision``,
        ``n_queries``, ``p_value``, ``corrected_p_value``, ``below_p`` and
        ``below_corrected_p``.
    """
    from .multiple_testing import adjust_p_values

    sameby = list(sameby)
    scored = ap[ap["average_precision"].notna()
                & (ap["n_pos_pairs"] > 0)].reset_index(drop=True)
    columns = sameby + ["mean_average_precision",
                        "mean_normalized_average_precision", "n_queries",
                        "p_value", "corrected_p_value", "below_p",
                        "below_corrected_p"]
    if scored.empty:
        return pd.DataFrame(columns=columns)
    shapes = scored[["n_pos_pairs", "n_total_pairs"]].to_numpy(dtype=np.int64)
    unique, inverse = np.unique(shapes, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    seeds = np.random.default_rng(seed).integers(8096, size=len(unique))
    nulls = np.empty((len(unique), int(null_size)), dtype=np.float32)
    for index, (positives, total) in enumerate(unique):
        nulls[index] = _null_average_precision(
            null_size, int(positives), int(total), int(seeds[index]))
    rows = []
    for key, group in scored.groupby(sameby, observed=True, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        score = float(group["average_precision"].mean())
        null = nulls[inverse[group.index.to_numpy()]].mean(axis=0)
        p = (float((null > score).sum()) + 1.0) / (int(null_size) + 1.0)
        rows.append(dict(
            zip(sameby, key), mean_average_precision=score,
            mean_normalized_average_precision=float(
                group["normalized_average_precision"].mean()),
            n_queries=int(len(group)), p_value=p))
    out = pd.DataFrame(rows)
    corrected, _ = adjust_p_values(out["p_value"].to_numpy(), "fdr_bh",
                                   alpha=threshold)
    out["corrected_p_value"] = corrected
    out["below_p"] = out["p_value"] < threshold
    out["below_corrected_p"] = out["corrected_p_value"] < threshold
    return out.loc[:, columns]


#: Random rankings per list shape for gene-gene retrieval p values; the
#: smallest p value is ``1 / 5001``.
PAIR_NULL_SIZE = 5000

_PAIR_NULLS: Dict[Tuple[int, int, int], np.ndarray] = {}


def _pair_average_precision(sims, positive_matrix, candidates
                            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average precision of every row at retrieving its partners.

    Row ``i`` ranks every candidate column except itself by similarity and
    scores the average precision of its partners (``positive_matrix[i]``),
    exactly as :func:`_profile_average_precision` scores a query: the
    similarities are ranked at single precision and a tie ranks the partner
    first. Unlike that function, partners come from a boolean matrix, so a
    gene may sit in several complexes or be a node of a graph.

    :param sims: an ``n x n`` similarity matrix.
    :param positive_matrix: an ``n x n`` boolean matrix of partners.
    :param candidates: a boolean mask of the columns that are ranked.
    :returns: ``(ap, n_pos, n_total)``; ``ap`` is NaN for a row with no
        partner among the candidates.
    """
    sims = np.asarray(sims)
    positives = np.asarray(positive_matrix, dtype=bool)
    n = sims.shape[0]
    ap = np.full(n, np.nan)
    n_pos = np.zeros(n, dtype=int)
    n_total = np.zeros(n, dtype=int)
    columns = np.flatnonzero(np.asarray(candidates, dtype=bool))
    for i in range(n):
        c = columns[columns != i]
        labels = positives[i, c]
        k = int(labels.sum())
        n_pos[i], n_total[i] = k, len(c)
        if k == 0:
            continue
        s = sims[i, c].astype(np.float32)
        hits = labels[np.lexsort((~labels, -s))]
        precision = np.cumsum(hits) / np.arange(1, hits.size + 1)
        ap[i] = float((precision * hits).sum() / k)
    return ap, n_pos, n_total


def _pair_null(positives: int, total: int, null_size: int = PAIR_NULL_SIZE,
               cache_dir: Optional[str] = None) -> np.ndarray:
    """The sorted random-ranking null of one list shape.

    The seed is the md5 of ``"(positives, total)"`` modulo 8096, so every
    shape has its own null and the same shape always gets the same one. The
    draws are those of :func:`_null_average_precision`.

    :param positives: partners in the list.
    :param total: the list length.
    :param null_size: random rankings.
    :param cache_dir: a folder for ``n<null_size>_<positives>_<total>.npy``
        files, read when present and written otherwise; None keeps the null
        in memory only.
    :returns: the null, sorted ascending.
    """
    import hashlib
    import os

    key = (int(positives), int(total))
    memo = (int(null_size),) + key
    if memo in _PAIR_NULLS:
        return _PAIR_NULLS[memo]
    path = (os.path.join(cache_dir, f"n{int(null_size)}_{key[0]}_{key[1]}.npy")
            if cache_dir else None)
    if path and os.path.isfile(path):
        null = np.load(path)
    else:
        seed = int(hashlib.md5(f"{key}".encode()).hexdigest()[:8], 16) % 8096
        null = np.sort(_null_average_precision(int(null_size), key[0], key[1], seed))
        if path:
            os.makedirs(cache_dir, exist_ok=True)
            temporary = f"{path}.{os.getpid()}.tmp.npy"
            np.save(temporary, null)
            os.replace(temporary, path)
    _PAIR_NULLS[memo] = null
    return null


def pair_map(sims, genes: Sequence[Any], positive_matrix, *,
             controls=None, universe=None, null_size: int = PAIR_NULL_SIZE,
             pvalues: bool = True, null_cache: Optional[str] = None
             ) -> pd.DataFrame:
    """Per-gene retrieval of reference partners, scored as copairs scores it.

    Every gene with at least one partner among the non-control genes ranks
    all other such genes by similarity; its average precision
    (:func:`_pair_average_precision`), the normalised AP (against
    :func:`_expected_ap`), a permutation p value from the random-ranking
    null of its list shape (:func:`_pair_null`) and the Benjamini-Hochberg
    q value across genes are reported. Controls are never queries, partners
    or candidates.

    References: copairs (github.com/cytomining/copairs); Benjamini and
    Hochberg 1995.

    :param sims: an ``n x n`` similarity matrix; set the diagonal to
        ``-inf`` or leave it, the query itself is never ranked.
    :param genes: the row names.
    :param positive_matrix: an ``n x n`` boolean matrix of reference
        partners, as :func:`spacr.ops_reference.positive_matrix` builds it.
    :param controls: a boolean mask of control rows; None means none.
    :param universe: a boolean mask of rows allowed to take part; None
        means all.
    :param null_size: random rankings per list shape.
    :param pvalues: compute ``p`` and ``q``.
    :param null_cache: see :func:`_pair_null`.
    :returns: one row per scored gene: ``gene``, ``ap``, ``n_pos``,
        ``n_total``, ``nap``, ``expected_ap`` and, with ``pvalues``, ``p``
        and ``q``.
    """
    from .multiple_testing import adjust_p_values

    genes = np.asarray(genes)
    n = len(genes)
    ok = np.ones(n, dtype=bool) if universe is None else np.asarray(universe, dtype=bool).copy()
    if controls is not None:
        ok &= ~np.asarray(controls, dtype=bool)
    positives = np.asarray(positive_matrix, dtype=bool) & ok[None, :] & ok[:, None]
    candidates = ok & positives.any(1)
    ap, n_pos, n_total = _pair_average_precision(sims, positives, candidates)
    scored = candidates & np.isfinite(ap)
    table = pd.DataFrame({"gene": genes, "ap": ap, "n_pos": n_pos,
                          "n_total": n_total})[scored].reset_index(drop=True)
    expected = np.array([_expected_ap(a, b - a) for a, b in zip(table.n_pos, table.n_total)])
    table["nap"] = np.clip((table.ap - expected) / np.maximum(1 - expected, 1e-10), -1, 1)
    table["expected_ap"] = expected
    if pvalues:
        table["p"] = [(float(null_size - np.searchsorted(
            _pair_null(a, b, null_size, null_cache), s, side="right")) + 1) / (null_size + 1)
            for a, b, s in zip(table.n_pos, table.n_total, table.ap)]
        table["q"] = (adjust_p_values(table.p.to_numpy(), "fdr_bh", alpha=0.05)[0]
                      if len(table) else [])
    return table


def profile_cosine(values) -> np.ndarray:
    """Cosine similarity of every pair of rows, at single precision.

    :param values: rows by features.
    :returns: the ``n x n`` matrix; a zero row has similarity 0 to all.
    """
    x = np.asarray(values, dtype=float)
    x = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)
    return (x @ x.T).astype(np.float32)


def bootstrap_ci(values, n_boot: int = 1000, seed: int = 0, stat=np.mean
                 ) -> Tuple[float, float]:
    """Percentile bootstrap interval of a statistic.

    :param values: the values; non-finite ones are dropped.
    :param n_boot: resamples.
    :param seed: the generator seed.
    :param stat: the statistic.
    :returns: ``(2.5th, 97.5th percentile)``; NaN for no values.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(int(n_boot))]
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def summarize_pair_map(table: pd.DataFrame, n_boot: int = 1000) -> Dict[str, Any]:
    """Mean AP, normalised mAP and the share of significant genes, with CIs.

    :param table: the output of :func:`pair_map`.
    :param n_boot: bootstrap resamples over genes (seeds 0, 1 and 2).
    :returns: ``queries``, ``mAP`` with ``mAP_lo`` and ``mAP_hi``,
        ``mmAP_normalised`` with its interval, ``expected_mAP_random`` and,
        when ``q`` is present, ``frac_sig_q05`` with its interval.
    """
    lo, hi = bootstrap_ci(table.ap, n_boot)
    nlo, nhi = bootstrap_ci(table.nap, n_boot, seed=1)
    out = {"queries": int(len(table)), "mAP": float(table.ap.mean()), "mAP_lo": lo, "mAP_hi": hi,
           "mmAP_normalised": float(table.nap.mean()), "mmAP_lo": nlo, "mmAP_hi": nhi,
           "expected_mAP_random": float(table.expected_ap.mean())}
    if "q" in table:
        flo, fhi = bootstrap_ci((table.q < 0.05).astype(float), n_boot, seed=2)
        out.update({"frac_sig_q05": float((table.q < 0.05).mean()),
                    "frac_sig_lo": flo, "frac_sig_hi": fhi})
    return out


def _gene_symbols(genes: Sequence[Any]) -> np.ndarray:
    """Gene symbols of row names, ``"A&B"`` read as ``A``."""
    from .ops_reference import gene_symbol

    return np.array([gene_symbol(g) for g in genes])


def _first_rows(symbols: np.ndarray, ok: np.ndarray) -> Dict[str, int]:
    """The first allowed row of every symbol."""
    first: Dict[str, int] = {}
    for i, g in enumerate(symbols):
        if ok[i]:
            first.setdefault(g, i)
    return first


def fitness_bins(cells_per_guide, controls=None, n_bins: int = 10) -> np.ndarray:
    """Decile bins of log cells per guide, the in-screen fitness of a gene.

    A low bin holds depleted (fitness) genes. Bin edges are the quantiles of
    the non-control rows.

    :param cells_per_guide: cells per guide of every row.
    :param controls: a boolean mask of control rows, which get bin -1.
    :param n_bins: the number of bins.
    :returns: the bin of every row.
    """
    v = np.log(np.clip(np.asarray(cells_per_guide, dtype=float), 1, None))
    nt = np.zeros(len(v), dtype=bool) if controls is None else np.asarray(controls, dtype=bool)
    bins = np.full(len(v), -1)
    edges = np.quantile(v[~nt], np.linspace(0, 1, n_bins + 1)[1:-1])
    bins[~nt] = np.searchsorted(edges, v[~nt])
    return bins


def fitness_matched_positives(positive_matrix, bins, seed: int = 0) -> np.ndarray:
    """A decoy reference with the fitness profile of the real one.

    Each true partner ``b`` of ``a`` is replaced by a random gene from
    ``b``'s fitness bin that is neither ``a`` nor a true partner of ``a``
    (20 tries). Retrieval of the decoys measures what fitness alone buys.

    :param positive_matrix: the ``n x n`` boolean partner matrix.
    :param bins: the fitness bin of every row (:func:`fitness_bins`).
    :param seed: the generator seed.
    :returns: the decoy partner matrix.
    """
    positives = np.asarray(positive_matrix, dtype=bool)
    bins = np.asarray(bins)
    rng = np.random.default_rng(seed)
    by_bin = {k: np.flatnonzero(bins == k) for k in np.unique(bins) if k >= 0}
    decoys = np.zeros_like(positives)
    for a, b in zip(*np.nonzero(np.triu(positives, 1))):
        pool = by_bin.get(bins[b])
        for _ in range(20):
            c = pool[rng.integers(len(pool))]
            if c != a and not positives[a, c]:
                decoys[a, c] = decoys[c, a] = True
                break
    return decoys


def fitness_matched_retrieval(sims, positive_matrix, bins, *, controls=None,
                              decoys: int = 10, seed: int = 0) -> Dict[str, Any]:
    """Retrieval of partners against fitness-matched non-partners.

    Each query ranks its partners against ``decoys`` random non-partners
    per partner, drawn from that partner's fitness bin. A profile that only
    tracks fitness scores the random expectation; mAP above it is
    partner-specific signal.

    :param sims: the ``n x n`` similarity matrix.
    :param positive_matrix: the ``n x n`` boolean partner matrix.
    :param bins: the fitness bin of every row.
    :param controls: a boolean mask of control rows.
    :param decoys: non-partners per partner.
    :param seed: the generator seed.
    :returns: ``queries``, ``mAP``, ``mAP_lo``, ``mAP_hi`` (500 resamples),
        ``expected_mAP_random`` and ``excess_over_random``.
    """
    sims = np.asarray(sims)
    bins = np.asarray(bins)
    ok = np.ones(len(bins), dtype=bool) if controls is None else ~np.asarray(controls, dtype=bool)
    positives = np.asarray(positive_matrix, dtype=bool) & ok[None, :] & ok[:, None]
    rng = np.random.default_rng(seed)
    by_bin = {b: np.flatnonzero((bins == b) & ok) for b in np.unique(bins) if b >= 0}
    aps, expected = [], []
    for i in np.flatnonzero(positives.any(1)):
        pos = np.flatnonzero(positives[i])
        neg = []
        for p in pos:
            pool = by_bin[bins[p]]
            c = rng.choice(pool, min(len(pool), 3 * decoys), replace=False)
            neg.append(c[(c != i) & ~positives[i, c]][:decoys])
        neg = np.unique(np.concatenate(neg))
        if not len(neg):
            continue
        s = np.concatenate([sims[i, pos], sims[i, neg]]).astype(np.float32)
        labels = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
        hits = labels[np.lexsort((~labels, -s))]
        aps.append(float(((np.cumsum(hits) / np.arange(1, len(hits) + 1)) * hits).sum() / len(pos)))
        expected.append(_expected_ap(len(pos), len(neg)))
    aps, expected = np.array(aps), np.array(expected)
    lo, hi = bootstrap_ci(aps, 500)
    return {"queries": int(len(aps)), "mAP": float(aps.mean()) if len(aps) else np.nan,
            "mAP_lo": lo, "mAP_hi": hi,
            "expected_mAP_random": float(expected.mean()) if len(aps) else np.nan,
            "excess_over_random": float(aps.mean() - expected.mean()) if len(aps) else np.nan}


#: Decoys drawn per known pair by :func:`degree_matched_decoys` (AUROC chance 0.5, precision floor 1/6).
DECOYS = 5


def degree_matched_decoys(P, known, n_genes, rng, per_positive=DECOYS):
    """Decoy pairs that keep the first gene and swap the second for one of the same degree bin.

    Matches ParaScape ``evidence_combinations.degree_matched_decoys``. The degree of a gene is the number of
    known pairs it is in (over ALL known pairs); bins are ``digitize(degree, [1, 2, 4, 8, 16, 32, 64])`` so bin 0
    is degree 0. A decoy is never a known pair or a self pair; after 20 failed tries a decoy is dropped (no
    random fallback, no padding), so fewer than ``per_positive * len(P)`` rows come back when that happens.

    :param P: ``m x 2`` int positions of the positive pairs.
    :param known: set of every known pair as ``(min, max)`` tuples.
    :param n_genes: number of genes.
    :param rng: a ``numpy.random.Generator``.
    :param per_positive: decoys per positive.
    :returns: int array ``k x 2``.
    """
    degree = np.zeros(n_genes, int)
    for a, b in known:
        degree[a] += 1
        degree[b] += 1
    bins = np.digitize(degree, [1, 2, 4, 8, 16, 32, 64])
    allg = np.arange(n_genes)
    by_bin = {k: allg[bins == k] for k in np.unique(bins)}
    out = []
    for a, b in np.asarray(P, int):
        pool = by_bin.get(bins[b], allg)
        for _ in range(per_positive):
            for _try in range(20):
                c = int(pool[rng.integers(len(pool))])
                if c != a and (min(a, c), max(a, c)) not in known:
                    out.append((a, c))
                    break
    return np.array(out, int).reshape(-1, 2)


def heldout_pair_mask(P, dev_genes) -> np.ndarray:
    """Pairs held out by gene: a pair is held out only if it touches no development gene.

    :param P: ``m x 2`` int positions of pairs.
    :param dev_genes: boolean mask over genes, True for development genes.
    :returns: boolean mask over the pairs.
    """
    P = np.asarray(P, int).reshape(-1, 2)
    dev = np.asarray(dev_genes, bool)
    return ~(dev[P[:, 0]] | dev[P[:, 1]])


def degree_matched_pair_test(sims, positive_matrix, *, controls=None, dev_genes=None,
                             per_positive: int = DECOYS, seed: int = 0) -> Dict[str, Any]:
    """Recovery of known gene pairs against degree-matched decoy pairs.

    Every known pair of non-control genes is a positive; each gets ``per_positive`` decoys
    (:func:`degree_matched_decoys`). The score is the similarity of the pair: AUROC (chance 0.5) and precision
    among the ``n_positive`` best-scoring pairs (floor ``1 / (1 + per_positive)`` = 1/6 at 5 decoys). With
    ``dev_genes`` the same is reported for the pairs held out by gene (touching no development gene; their decoys
    are limited the same way).

    :param sims: the ``n x n`` similarity matrix.
    :param positive_matrix: the ``n x n`` boolean partner matrix.
    :param controls: a boolean mask of control rows (never scored).
    :param dev_genes: boolean mask of development genes over the rows; None skips the held-out figures.
    :param per_positive: decoys per positive.
    :param seed: the generator seed.
    :returns: ``pairs``, ``decoys``, ``AUROC``, ``precision``, ``chance_auroc``, ``precision_floor`` and, with
        ``dev_genes``, ``heldout_pairs``, ``heldout_decoys``, ``heldout_AUROC``, ``heldout_precision``.
    """
    from sklearn.metrics import roc_auc_score

    sims = np.asarray(sims)
    n = sims.shape[0]
    ok = np.ones(n, bool) if controls is None else ~np.asarray(controls, bool)
    idx = np.flatnonzero(ok)
    pos = np.asarray(positive_matrix, bool)[np.ix_(idx, idx)]
    P = np.argwhere(np.triu(pos, 1))
    known = {(int(a), int(b)) for a, b in P}
    rng = np.random.default_rng(seed)
    D = degree_matched_decoys(P, known, len(idx), rng, per_positive)
    S = np.nan_to_num(sims[np.ix_(idx, idx)].astype(float), nan=0.0, posinf=1e9, neginf=-1e9)

    def score(Pp, Dd):
        """Return AUROC and precision at the number of positives for known vs decoy pairs.

        :param Pp: Known pairs as an (n, 2) index array.
        :param Dd: Degree-matched decoy pairs as an (m, 2) index array.
        :returns: ``(auroc, precision)``, or two NaN when either set is empty.
        """
        if not len(Pp) or not len(Dd):
            return np.nan, np.nan
        y = np.r_[np.ones(len(Pp)), np.zeros(len(Dd))]
        s = np.r_[S[Pp[:, 0], Pp[:, 1]], S[Dd[:, 0], Dd[:, 1]]]
        top = np.argsort(-s, kind="stable")[:len(Pp)]
        return float(roc_auc_score(y, s)), float(y[top].mean())

    auc, prec = score(P, D)
    out = {"pairs": int(len(P)), "decoys": int(len(D)), "AUROC": auc, "precision": prec,
           "chance_auroc": 0.5, "precision_floor": 1.0 / (1 + per_positive)}
    if dev_genes is not None:
        dev = np.asarray(dev_genes, bool)[idx]
        Ph, Dh = P[heldout_pair_mask(P, dev)], D[heldout_pair_mask(D, dev)]
        a, p = score(Ph, Dh)
        out.update({"heldout_pairs": int(len(Ph)), "heldout_decoys": int(len(Dh)),
                    "heldout_AUROC": a, "heldout_precision": p})
    return out


def pair_auprc(sims, positive_matrix, *, controls=None, universe=None,
               n_boot: int = 0, seed: int = 0) -> Dict[str, Any]:
    """Area under the precision-recall curve of all gene pairs.

    Every pair of non-control genes is ranked by similarity and the
    reference pairs are the positives. The interval resamples genes: a pair
    is weighted by the product of how often each of its genes was drawn.

    :param sims: the ``n x n`` similarity matrix (finite).
    :param positive_matrix: the ``n x n`` boolean partner matrix.
    :param controls: a boolean mask of control rows.
    :param universe: a boolean mask of rows allowed to take part.
    :param n_boot: gene resamples; 0 skips the interval.
    :param seed: the resampling seed.
    :returns: ``AUPRC``, ``base_rate``, ``pairs`` and, with ``n_boot``,
        ``AUPRC_lo`` and ``AUPRC_hi``.
    """
    from sklearn.metrics import average_precision_score

    sims = np.asarray(sims)
    n = sims.shape[0]
    ok = np.ones(n, dtype=bool) if universe is None else np.asarray(universe, dtype=bool).copy()
    if controls is not None:
        ok &= ~np.asarray(controls, dtype=bool)
    idx = np.flatnonzero(ok)
    upper = np.triu_indices(len(idx), 1)
    s = sims[np.ix_(idx, idx)][upper]
    labels = np.asarray(positive_matrix, dtype=bool)[np.ix_(idx, idx)][upper]
    out = {"AUPRC": float(average_precision_score(labels, s)), "base_rate": float(labels.mean()),
           "pairs": int(len(labels))}
    if n_boot:
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(int(n_boot)):
            w = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx)).astype(float)
            ww = w[upper[0]] * w[upper[1]]
            k = ww > 0
            draws.append(average_precision_score(labels[k], s[k], sample_weight=ww[k]))
        out["AUPRC_lo"] = float(np.percentile(draws, 2.5))
        out["AUPRC_hi"] = float(np.percentile(draws, 97.5))
    return out


def heldout_complex_members(sims, genes: Sequence[Any], bins, groups: Dict[str, Sequence[str]], *,
                            controls=None, min_members: int = 5, folds: int = 5,
                            decoys: int = 10, seed: int = 0, n_boot: int = 500
                            ) -> Dict[str, Any]:
    """Can a complex's hidden members be told from fitness-matched genes?

    The members of every complex with at least ``min_members`` present are
    split into ``folds`` folds; each hidden member is scored by its mean
    similarity to the complex's other members, as are ``decoys`` random
    genes of its fitness bin that are not in the complex. AUROC and AP are
    pooled over complexes, with intervals from resampling complexes.

    :param sims: the ``n x n`` similarity matrix (finite).
    :param genes: the row names.
    :param bins: the fitness bin of every row.
    :param groups: ``{complex: member symbols}``, e.g. CORUM from
        :func:`spacr.ops_reference.reference_groups`.
    :param controls: a boolean mask of control rows.
    :param min_members: members a complex needs.
    :param folds: folds within each complex.
    :param decoys: decoys per hidden member.
    :param seed: the split and decoy seed; ``seed + 1`` resamples.
    :param n_boot: complex resamples.
    :returns: ``complexes``, ``hidden``, ``decoys``, ``AUROC``, ``AP``,
        ``AP_random`` and the intervals ``AUROC_lo``, ``AUROC_hi``,
        ``AP_lo``, ``AP_hi``.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    sims = np.asarray(sims)
    bins = np.asarray(bins)
    symbols = _gene_symbols(genes)
    ok = np.ones(len(symbols), dtype=bool) if controls is None else ~np.asarray(controls, dtype=bool)
    first = _first_rows(symbols, ok)
    by_bin = {k: np.flatnonzero((bins == k) & ok) for k in np.unique(bins) if k >= 0}
    rng = np.random.default_rng(seed)
    rows = []
    for name, members in groups.items():
        m = np.array(sorted({first[g] for g in members if g in first}))
        if len(m) < min_members:
            continue
        member_set = set(m.tolist())
        perm = rng.permutation(m)
        for f in range(folds):
            hidden = perm[f::folds]
            kept = np.setdiff1d(m, hidden)
            if len(hidden) == 0 or len(kept) < 2:
                continue
            for h in hidden:
                rows.append((name, 1, float(sims[h, kept].mean())))
                pool = [c for c in by_bin.get(bins[h], []) if c not in member_set]
                for c in rng.choice(pool, size=min(decoys, len(pool)), replace=False):
                    rows.append((name, 0, float(sims[c, kept].mean())))
    d = pd.DataFrame(rows, columns=["complex", "label", "score"])
    if d.empty or d.label.nunique() < 2:
        return {"complexes": 0, "hidden": 0, "decoys": 0, "AUROC": np.nan, "AP": np.nan, "AP_random": np.nan,
                "AUROC_lo": np.nan, "AUROC_hi": np.nan, "AP_lo": np.nan, "AP_hi": np.nan}
    out = {"complexes": int(d.complex.nunique()), "hidden": int(d.label.sum()),
           "decoys": int((d.label == 0).sum()), "AUROC": float(roc_auc_score(d.label, d.score)),
           "AP": float(average_precision_score(d.label, d.score)), "AP_random": float(d.label.mean())}
    names = d.complex.unique()
    by_complex = {c: g for c, g in d.groupby("complex")}
    auroc, aps = [], []
    resample = np.random.default_rng(seed + 1)
    for _ in range(int(n_boot)):
        s = pd.concat([by_complex[c] for c in resample.choice(names, len(names))])
        auroc.append(roc_auc_score(s.label, s.score))
        aps.append(average_precision_score(s.label, s.score))
    out.update({"AUROC_lo": float(np.percentile(auroc, 2.5)), "AUROC_hi": float(np.percentile(auroc, 97.5)),
                "AP_lo": float(np.percentile(aps, 2.5)), "AP_hi": float(np.percentile(aps, 97.5))})
    return out


def complex_identification(sims, genes: Sequence[Any], groups: Dict[str, Sequence[str]], *,
                           controls=None, min_size: int = 3) -> Dict[str, Any]:
    """Does a gene's profile pick out its own complex among all others?

    For every member of every complex with at least ``min_size`` members
    present, the complex's leave-one-out mean similarity to the gene is
    ranked against the mean similarity of every complex without the gene.

    :param sims: the ``n x n`` similarity matrix, finite, zero diagonal.
    :param genes: the row names.
    :param groups: ``{complex: member symbols}``.
    :param controls: a boolean mask of control rows.
    :param min_size: members a complex needs.
    :returns: ``complexes``, ``members``, ``top1``, ``top5`` (shares of
        members whose own complex ranks first or in the first five),
        ``random_top1`` and ``margin`` (own minus median other complex).
    """
    sims = np.asarray(sims)
    symbols = _gene_symbols(genes)
    ok = np.ones(len(symbols), dtype=bool) if controls is None else ~np.asarray(controls, dtype=bool)
    first = _first_rows(symbols, ok)
    complexes = {n: np.array(sorted({first[g] for g in m if g in first})) for n, m in groups.items()}
    complexes = {n: v for n, v in complexes.items() if len(v) >= min_size}
    names = list(complexes)
    if len(names) < 6:
        return {"complexes": len(names), "members": 0, "top1": np.nan, "top5": np.nan, "margin": np.nan}
    member = np.zeros((len(names), sims.shape[0]), dtype=bool)
    for k, n in enumerate(names):
        member[k, complexes[n]] = True
    finite = np.where(np.isfinite(sims), sims, 0.0)
    sums = member.astype(np.float32) @ finite.T
    sizes = member.sum(1)
    top1 = top5 = count = 0
    margins = []
    for k, name in enumerate(names):
        for i in complexes[name]:
            own = (sums[k, i] - finite[i, i]) / (sizes[k] - 1)
            others = ~member[:, i]
            scores = sums[others, i] / sizes[others]
            rank = int((scores > own).sum())
            top1 += rank == 0
            top5 += rank < 5
            margins.append(own - np.median(scores))
            count += 1
    return {"complexes": len(names), "members": count, "top1": top1 / count, "top5": top5 / count,
            "random_top1": float(np.mean([1 / (1 + (~member[:, i]).sum())
                                          for i in np.flatnonzero(member.any(0))])),
            "margin": float(np.mean(margins))}


def time_split_pairs(sims, genes: Sequence[Any], bins, old_pairs, new_pairs, *,
                     controls=None, top: Sequence[int] = (500, 2000), seed: int = 0
                     ) -> List[Dict[str, Any]]:
    """Are the most similar unknown pairs confirmed by later evidence?

    The ``N`` most similar gene pairs with no link in the old references
    are called; the share of them found in the evidence added later is
    compared with random unlinked pairs drawn with the same fitness-bin
    pairing (five draws, 20 tries per pair), with a one-sided binomial test.

    :param sims: the ``n x n`` similarity matrix (finite).
    :param genes: the row names.
    :param bins: the fitness bin of every row.
    :param old_pairs: pairs known before the split.
    :param new_pairs: pairs added after it.
    :param controls: a boolean mask of control rows.
    :param top: the call counts ``N``.
    :param seed: the control's generator seed.
    :returns: one row per ``N``: ``calls``, ``confirmed_later``,
        ``confirmed_count``, the control share, ``enrichment`` and
        ``p_binomial_vs_control``.
    """
    from scipy.stats import binomtest

    old, new = set(old_pairs), set(new_pairs)
    sims = np.asarray(sims)
    bins = np.asarray(bins)
    symbols = _gene_symbols(genes)
    nt = np.zeros(len(symbols), dtype=bool) if controls is None else np.asarray(controls, dtype=bool)
    targeting = np.flatnonzero(~nt)
    upper = np.triu_indices(len(targeting), 1)
    order = np.argsort(-sims[np.ix_(targeting, targeting)][upper], kind="stable")
    out = []
    rng = np.random.default_rng(seed)
    for n_calls in top:
        calls, call_bins = [], []
        for k in order:
            i, j = targeting[upper[0][k]], targeting[upper[1][k]]
            a, b = symbols[i], symbols[j]
            key = (min(a, b), max(a, b))
            if a == b or key in old:
                continue
            calls.append(key)
            call_bins.append((bins[i], bins[j]))
            if len(calls) == n_calls:
                break
        confirmed = float(np.mean([c in new for c in calls])) if calls else np.nan
        by_bin: Dict[Any, List[int]] = {}
        for i in targeting:
            by_bin.setdefault(bins[i], []).append(i)
        control = []
        for _ in range(5):
            hits = drawn = 0
            for ba, bb in call_bins:
                for _try in range(20):
                    i, j = rng.choice(by_bin[ba]), rng.choice(by_bin[bb])
                    key = (min(symbols[i], symbols[j]), max(symbols[i], symbols[j]))
                    if i != j and key not in old:
                        hits += key in new
                        drawn += 1
                        break
            control.append(hits / max(drawn, 1))
        k_confirmed = int(round(confirmed * len(calls))) if calls else 0
        p_control = max(float(np.mean(control)), 1e-6)
        p = (float(binomtest(k_confirmed, len(calls), p_control, alternative="greater").pvalue)
             if calls else np.nan)
        out.append({"p_binomial_vs_control": p, "confirmed_count": k_confirmed,
                    "metric_set": "time split",
                    "reference": "added after 2022 (STRING v12 new >= 0.7 | BioGRID new | CORUM new)",
                    "control": "", "calls": n_calls, "confirmed_later": confirmed,
                    "confirmed_later_fitness_matched_random (control)": float(np.mean(control)),
                    "enrichment": confirmed / max(float(np.mean(control)), 1e-9)})
    return out


#: Gene names left out of a cross-screen comparison by default: ribosomal
#: and tubulin genes, whose profiles agree in every screen for reasons
#: unrelated to function.
CROSS_SCREEN_EXCLUDE = r"^(RPL\d|RPLP|RPS\d|RPSA|MRPL|MRPS|TUBA|TUBB|TUBG|TUBD|TUBE)"

#: The settings of :func:`cross_screen_similarity` and their defaults.
CROSS_SCREEN_DEFAULTS: Dict[str, Any] = {
    "cross_screen_profiles_a": None, "cross_screen_profiles_b": None, "cross_screen_nt_b": None,
    "cross_screen_modality": None, "cross_screen_gene_key": "gene", "cross_screen_metric": "cosine",
    "cross_screen_permutations": 999, "cross_screen_seed": 0, "cross_screen_top_pairs": 0.01,
    "cross_screen_string": None, "cross_screen_biogrid": None, "cross_screen_corum": None,
    "cross_screen_flagged": None, "cross_screen_exclude": CROSS_SCREEN_EXCLUDE,
    "cross_screen_generic_axes": [False], "cross_screen_pairs": None,
    "cross_screen_pair_draws": 9999, "cross_screen_pair_seed": 1, "cross_screen_compounds": None,
    "cross_screen_compound_targets": None, "cross_screen_compound_nt": None, "cross_screen_dst": None,
}

_CROSS_STATISTICS = ("Mantel Spearman r", "partial Mantel r (OPS fitness + JUMP strength removed)",
                     "neighbour overlap@10", "fraction STRING>=0.7 among top-1 %-in-both pairs",
                     "n top-1 %-in-both pairs")


def _unit_rows(values) -> np.ndarray:
    """Rows scaled to unit length (a zero row stays zero)."""
    x = np.asarray(values, dtype=float)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _cross_cosine(a, b=None) -> np.ndarray:
    """Cosine of the rows of ``a`` with the rows of ``b`` (or of ``a``)."""
    ua = _unit_rows(a)
    return ua @ (ua if b is None else _unit_rows(b)).T


def remove_generic_axes(values, axes) -> np.ndarray:
    """Project the rows of ``values`` off the span of ``axes``.

    :param values: rows by features.
    :param axes: directions, one per row.
    :returns: the residual rows.
    """
    q, _ = np.linalg.qr(np.asarray(axes, dtype=float).T)
    return values - (values @ q) @ q.T


def _generic_axes_removed(a: pd.DataFrame, fitness: pd.Series, b: pd.DataFrame
                          ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Both screens with their generic axes removed.

    Screen A loses the mean profile of its 5 % least fit genes and its
    first principal component; screen B its first principal component and
    the mean profile of its 5 % strongest genes.
    """
    xa = a.to_numpy(float)
    sick = xa[fitness.loc[a.index].to_numpy() <= np.quantile(fitness, 0.05)].mean(0)
    pc_a = np.linalg.svd(xa - xa.mean(0), full_matrices=False)[2][0]
    xb = b.to_numpy(float)
    norm = np.linalg.norm(xb, axis=1)
    strong = xb[norm >= np.quantile(norm, 0.95)].mean(0)
    pc_b = np.linalg.svd(xb - xb.mean(0), full_matrices=False)[2][0]
    return (pd.DataFrame(remove_generic_axes(xa, [sick, pc_a]), index=a.index, columns=a.columns),
            pd.DataFrame(remove_generic_axes(xb, [strong, pc_b]), index=b.index, columns=b.columns))


def stratified_permutation(bins, rng) -> np.ndarray:
    """A permutation that only swaps positions within the same bin.

    :param bins: the bin of every position.
    :param rng: a numpy generator, consumed bin by bin in sorted bin order.
    :returns: the permutation.
    """
    bins = np.asarray(bins)
    p = np.arange(len(bins))
    for b in np.unique(bins):
        idx = np.where(bins == b)[0]
        p[idx] = idx[rng.permutation(len(idx))]
    return p


def cross_screen_concordance(sims_a, sims_b, fitness_a, strength_b, degree, known_pairs, genes, *,
                             n_perm: int = 999, seed: int = 0, top_fraction: float = 0.01, k: int = 10
                             ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """How alike two screens find the same gene pairs, against four nulls.

    Statistics, on the upper triangle of the two gene x gene similarity
    matrices: the Mantel statistic (Spearman, i.e. Pearson of tie-averaged
    ranks; Mantel 1967); the partial Mantel statistic after both rank
    vectors are residualised on the rank similarity of screen A's fitness
    and of screen B's profile strength; the overlap of the ``k`` nearest
    neighbours; and, of the pairs in the top ``top_fraction`` of both
    screens, their number and the share that are known (STRING >= 0.7).
    Each is recomputed for ``n_perm`` relabellings of screen A's genes:
    unrestricted, then within fitness deciles, within STRING-degree deciles
    and within strength deciles, all drawn from one ``default_rng(seed)``
    in that order. ``p = (1 + draws >= observed) / (1 + draws)``.

    :param sims_a: screen A's ``n x n`` similarities.
    :param sims_b: screen B's.
    :param fitness_a: screen A's fitness percentile of every gene, in (0, 1].
    :param strength_b: screen B's profile norm of every gene.
    :param degree: the STRING degree of every gene.
    :param known_pairs: known pairs, as frozensets of two names.
    :param genes: the gene names in matrix order.
    :param n_perm: relabellings per null.
    :param seed: the generator seed.
    :param top_fraction: the share of pairs called top in each screen.
    :param k: neighbours compared.
    :returns: ``(rows, draws)``: one row per statistic and group (``real``
        and the four controls with mean, 95 % interval, maximum and p) and
        every null draw.
    """
    from scipy.stats import rankdata

    genes = list(genes)
    so = np.asarray(sims_a, dtype=np.float32)
    sj = np.asarray(sims_b, dtype=np.float32)
    n = len(genes)
    iu0, iu1 = np.triu_indices(n, 1)
    uo, uj = so[iu0, iu1], sj[iu0, iu1]
    ro = rankdata(uo).astype(np.float32)
    rj = rankdata(uj).astype(np.float32)
    ranks = np.zeros((n, n), np.float32)
    ranks[iu0, iu1] = ro
    ranks = ranks + ranks.T
    zj = (rj - rj.mean()) / rj.std()
    f = np.asarray(fitness_a, dtype=float)
    jn = np.asarray(strength_b, dtype=float)
    design = np.c_[np.ones(len(uo)), rankdata(-np.abs(f[iu0] - f[iu1])),
                   rankdata(-np.abs(jn[iu0] - jn[iu1]))].astype(np.float64)
    projector = np.linalg.solve(design.T @ design, design.T)

    def resid(y):
        """``y`` minus its least-squares fit on the design."""
        y = y.astype(np.float64)
        return y - design @ (projector @ y)

    ej = resid(rj)
    ej = (ej - ej.mean()) / ej.std()
    s1, s2 = so.copy(), sj.copy()
    np.fill_diagonal(s1, -np.inf)
    np.fill_diagonal(s2, -np.inf)
    no = np.argpartition(-s1, k, axis=1)[:, :k]
    nj = np.argpartition(-s2, k, axis=1)[:, :k]
    njset = np.zeros((n, n), bool)
    njset[np.arange(n)[:, None], nj] = True
    top = int(round(top_fraction * len(uo)))
    top_o = np.argpartition(-uo, top)[:top]
    top_j = np.argpartition(-uj, top)[:top]

    def code(a, b):
        """One integer per unordered pair of positions."""
        return np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)

    jcodes = np.sort(code(iu0[top_j], iu1[top_j]))
    known = np.array([frozenset((genes[a], genes[b])) in known_pairs for a, b in zip(iu0[top_j], iu1[top_j])],
                     dtype=bool)
    kcodes = set(code(iu0[top_j], iu1[top_j])[known].tolist())
    oa, ob = iu0[top_o], iu1[top_o]

    def stats(p):
        """The five statistics with screen A's gene at position i being p[i]."""
        pin = np.empty(n, int)
        pin[p] = np.arange(n)
        r_ = ranks[p[iu0], p[iu1]]
        mantel = float(((r_ - r_.mean()) / r_.std() * zj).mean())
        e = resid(r_)
        e = (e - e.mean()) / e.std()
        partial = float((e * ej).mean())
        overlap = float(njset[np.arange(n)[:, None], pin[no[p]]].sum() / (k * n))
        both = np.intersect1d(code(pin[oa], pin[ob]), jcodes, assume_unique=False)
        share = float(np.mean([x in kcodes for x in both.tolist()])) if len(both) else np.nan
        return mantel, partial, overlap, share, len(both)

    observed = stats(np.arange(n))
    rng = np.random.default_rng(seed)
    fitness_bins = np.minimum((f * 10).astype(int), 9)
    degree_bins = pd.qcut(rankdata(np.asarray(degree, dtype=float), method="ordinal"), 10, labels=False)
    strength_bins = pd.qcut(rankdata(jn, method="ordinal"), 10, labels=False)
    rows = [dict(statistic=name, group="real", value=observed[j]) for j, name in enumerate(_CROSS_STATISTICS)]
    draws = []
    for group, make in (("control: shuffled gene labels", lambda: rng.permutation(n)),
                        ("control: fitness-stratified shuffle", lambda: stratified_permutation(fitness_bins, rng)),
                        ("control: STRING-degree-stratified shuffle",
                         lambda: stratified_permutation(degree_bins, rng)),
                        ("control: JUMP-strength-stratified shuffle",
                         lambda: stratified_permutation(strength_bins, rng))):
        values = np.array([stats(make()) for _ in range(int(n_perm))], dtype=float)
        for j, name in enumerate(_CROSS_STATISTICS):
            v = values[:, j]
            v = v[np.isfinite(v)]
            if not len(v):
                rows.append(dict(statistic=name, group=group, value=np.nan, n_perm=0))
                continue
            rows.append(dict(statistic=name, group=group, value=float(v.mean()),
                             ci_lo=float(np.quantile(v, 0.025)), ci_hi=float(np.quantile(v, 0.975)),
                             null_max=float(v.max()), n_perm=len(v),
                             p_perm=float((1 + (v >= observed[j]).sum()) / (1 + len(v)))))
        draws.append(pd.DataFrame(values, columns=["mantel", "partial", "overlap10", "string_frac_topboth",
                                                   "n_topboth"]).assign(group=group))
    return pd.DataFrame(rows), pd.concat(draws, ignore_index=True)


def cross_screen_pairs(sims_a, sims_b, genes, *, top_fraction: float = 0.01, nt_threshold: float = -np.inf,
                       string_scores: Optional[Dict[frozenset, float]] = None, biogrid=(), corum=(),
                       flagged=(), exclude: Optional[str] = CROSS_SCREEN_EXCLUDE,
                       fitness: Optional[pd.Series] = None) -> pd.DataFrame:
    """Gene pairs in the top ``top_fraction`` of both screens, annotated.

    :param sims_a: screen A's similarities.
    :param sims_b: screen B's (absolute values for an overexpression screen).
    :param genes: the gene names in matrix order.
    :param top_fraction: each screen's quantile cut is ``1 - top_fraction``.
    :param nt_threshold: screen B's 99th percentile of gene-to-control
        similarity; a pair above it is distinguishable from controls.
    :param string_scores: ``{frozenset pair: combined score}``.
    :param biogrid: known physical pairs, as frozensets.
    :param corum: CORUM pairs, as frozensets.
    :param flagged: genes whose guides are flagged.
    :param exclude: a regular expression of genes such as ribosomal ones.
    :param fitness: screen A's fitness percentile by gene.
    :returns: one row per pair, most similar in screen A first, with
        ``known`` (STRING >= 0.4, BioGRID or CORUM) and ``new_clean`` (none
        of those, no flag, no excluded gene, not both in the lowest fitness
        decile, above the control threshold, no gene in more than ten pairs).
    """
    import re

    genes = np.asarray(genes)
    upper = np.triu_indices(len(genes), 1)
    uo, uj = np.asarray(sims_a)[upper], np.asarray(sims_b)[upper]
    keep = (uo >= np.quantile(uo, 1 - top_fraction)) & (uj >= np.quantile(uj, 1 - top_fraction))
    df = pd.DataFrame(dict(gene_a=genes[upper[0][keep]], gene_b=genes[upper[1][keep]], ops_cos=uo[keep],
                           jump_cos=uj[keep]))
    pairs = [frozenset(p) for p in zip(df.gene_a, df.gene_b)]
    pattern = re.compile(exclude) if exclude else None
    flagged = set(flagged)
    fitness = pd.Series(dtype=float) if fitness is None else fitness
    df["jump_cos_above_nt99"] = df.jump_cos > nt_threshold
    df["string_v12"] = [(string_scores or {}).get(p, 0) / 1000 for p in pairs]
    df["biogrid_physical"] = [p in biogrid for p in pairs]
    df["corum"] = [p in corum for p in pairs]
    df["known"] = (df.string_v12 >= 0.4) | df.biogrid_physical | df.corum
    df["guide_flag"] = [x in flagged or y in flagged for x, y in zip(df.gene_a, df.gene_b)]
    df["ribo_or_tubulin"] = [bool(pattern and (pattern.match(x) or pattern.match(y)))
                             for x, y in zip(df.gene_a, df.gene_b)]
    df["fitness_a"] = fitness.reindex(df.gene_a).to_numpy()
    df["fitness_b"] = fitness.reindex(df.gene_b).to_numpy()
    df["both_essential_decile"] = (df.fitness_a < 0.1) & (df.fitness_b < 0.1)
    degree = pd.concat([df.gene_a, df.gene_b]).value_counts()
    df["hub_max_degree"] = [max(degree[x], degree[y]) for x, y in zip(df.gene_a, df.gene_b)]
    df["new_clean"] = (~df.known & ~df.guide_flag & ~df.ribo_or_tubulin & ~df.both_essential_decile
                       & df.jump_cos_above_nt99 & (df.hub_max_degree <= 10))
    return df.sort_values("ops_cos", ascending=False)


class _Representations:
    """Every screen-B modality's genes, controls and null pools for named-pair tests."""

    def __init__(self, genes: Dict[str, pd.DataFrame], controls: Dict[str, pd.DataFrame],
                 fitness: Optional[pd.Series] = None, compounds: Optional[pd.DataFrame] = None,
                 compound_targets: Optional[pd.Series] = None, compound_controls: Optional[pd.DataFrame] = None):
        """Index the modalities.

        :param genes: ``{modality: genes x features}``.
        :param controls: ``{modality: control pseudo-profiles x features}``.
        :param fitness: screen A's fitness percentile by gene.
        :param compounds: compounds x features; a compound represents each
            gene of its ``|``-separated target list when it has at most five.
        :param compound_targets: the target list of every compound.
        :param compound_controls: control pseudo-profiles of the compounds.
        """
        self.src = {("G", m): g for m, g in genes.items()}
        self.src.update({("NT", m): x for m, x in controls.items()})
        self.compound_targets = None
        if compounds is not None:
            self.src[("G", "compound")], self.src[("NT", "compound")] = compounds, compound_controls
            self.compound_targets = compound_targets
        self.genes = genes
        norms = {m: pd.Series(np.linalg.norm(g.to_numpy(), axis=1), index=g.index) for m, g in genes.items()}
        self.strength = {m: pd.Series(pd.qcut(v.rank(method="first"), 10, labels=False), index=v.index)
                         for m, v in norms.items()}
        self.fitness = (fitness * 10).astype(int).clip(0, 9) if fitness is not None else pd.Series(dtype=int)
        self._unit, self._pool = {}, {}

    def common(self, ma: str, mb: str) -> List[str]:
        """Features two modalities are compared on: all within one, at least 20 shared named ones across."""
        ca, cb = self.src[("G", ma)].columns, self.src[("G", mb)].columns
        if ma == mb:
            return list(ca)
        if str(ca[0]).startswith("X_") or str(cb[0]).startswith("X_"):
            return []
        shared = list(ca.intersection(cb))
        return shared if len(shared) >= 20 else []

    def unit(self, source: str, m: str, partner: str) -> Optional[np.ndarray]:
        """Unit rows of one table on the features shared with ``partner``."""
        key = (source, m, partner)
        if key not in self._unit:
            columns = self.common(m, partner)
            self._unit[key] = _unit_rows(self.src[(source, m)][columns].to_numpy(float)) if columns else None
        return self._unit[key]

    def reps(self, gene: str) -> List[Tuple[str, str]]:
        """``(modality, gene)`` for every modality that profiled ``gene``."""
        out = [(m, gene) for m, g in self.genes.items() if gene in g.index]
        if self.compound_targets is not None:
            for compound, targets in self.compound_targets.items():
                listed = str(targets).split("|")
                if gene in listed and len(listed) <= 5:
                    out.append(("compound", compound))
        return out

    def pool(self, m: str, gene: str, kind: str) -> pd.Index:
        """The genes a null draws from: strength- or fitness-matched, or all."""
        key = (m, kind, gene if kind in ("strength", "fitness") else None)
        if key not in self._pool:
            index = self.src[("G", m)].index
            if m != "compound" and kind == "strength":
                chosen = self.strength[m].index[self.strength[m] == self.strength[m].get(gene, 5)]
            elif m != "compound" and kind == "fitness" and gene in self.fitness.index:
                chosen = index.intersection(self.fitness.index[self.fitness == self.fitness[gene]])
            else:
                chosen = index
            self._pool[key] = chosen
        return self._pool[key]


def _pair_values(reps: _Representations, query, partner_rows, sources):
    """Mean similarity of the query's representations to each partner row set."""
    total, count = None, 0
    for ma, ia in query:
        for (mb, ib, rows), source in zip(partner_rows, sources):
            if ia == ib:
                continue
            ua, ub = reps.unit("G", ma, mb), reps.unit(source, mb, ma)
            if ua is None or ub is None:
                continue
            v = ub[rows] @ ua[reps.src[("G", ma)].index.get_loc(ia)]
            if ma != mb and "orf" in (ma, mb):
                v = np.abs(v)
            total = v if total is None else total + v
            count += 1
    return (total / count if count else None), count


def named_pair_support(reps: _Representations, gene_a: Sequence[str], partners: Sequence[str], rng, *,
                       n: int = 9999, max_partner_reps: int = 60) -> Dict[str, Any]:
    """Is a named gene's similarity to its partners above four nulls?

    The observed value is the mean cosine between the representations of
    ``gene_a`` and of the partners (absolute across an overexpression
    modality). Each null replaces every partner by ``n`` draws: control
    pseudo-profiles, random genes, genes of the same profile-strength
    decile and genes of the same screen-A fitness decile, none of them a
    named gene. ``p = (1 + draws >= observed) / (1 + n)``.

    :param reps: the representations (:class:`_Representations`).
    :param gene_a: the query gene or genes.
    :param partners: the partner genes.
    :param rng: a numpy generator, consumed partner by partner per null.
    :param n: draws per null.
    :param max_partner_reps: partner representations used at most.
    :returns: ``observed``, ``n_rep_pairs`` and ``<null>_null_p95`` and
        ``p_<null>`` for ``nt``, ``random``, ``strength`` and ``fitness``.
    """
    query = [x for g in gene_a for x in reps.reps(g)]
    targets = [x for g in partners for x in reps.reps(g)][:max_partner_reps]
    exclude = list(set(gene_a) | set(partners))
    rows = [(m, i, np.array([reps.src[("G", m)].index.get_loc(i)])) for m, i in targets]
    observed, pairs = _pair_values(reps, query, rows, ["G"] * len(targets))
    if observed is None:
        return dict(observed=np.nan, n_rep_pairs=0)
    observed = float(observed[0])
    out = dict(observed=observed, n_rep_pairs=pairs)
    for kind in ("nt", "random", "strength", "fitness"):
        drawn, sources = [], []
        for m, i in targets:
            if kind == "nt":
                drawn.append((m, "nt", rng.integers(len(reps.src[("NT", m)]), size=n)))
                sources.append("NT")
            else:
                pool = reps.pool(m, i, kind).difference(exclude)
                pick = pool[rng.integers(len(pool), size=n)]
                drawn.append((m, "rand", reps.src[("G", m)].index.get_indexer(pick)))
                sources.append("G")
        v, _ = _pair_values(reps, query, drawn, sources)
        out[f"{kind}_null_p95"] = float(np.quantile(v, 0.95))
        out[f"p_{kind}"] = float((1 + (v >= observed).sum()) / (1 + n))
    return out


def _gene_table(source, gene_key: str = "gene") -> pd.DataFrame:
    """A gene-level profile table indexed by gene, read when given as a path."""
    from .tabular import read_table

    table = read_table(source, canonicalise=False, report=None) if isinstance(source, str) else source
    return table.set_index(gene_key) if gene_key in table.columns else table


def _screen_a(table: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Screen A's gene profiles and fitness percentile.

    Control rows (``NTpseudo*``, ``nontargeting``) are dropped, features
    present in more than 99 % of genes are kept with gaps set to 0, and the
    fitness is the percentile rank of the gene's cell count.
    """
    features = [c for c in table.columns if c not in ("n_guides", "n_cells", "guide")
                and pd.api.types.is_numeric_dtype(table[c])]
    names = table.index.astype(str)
    genes = table.loc[~(names.str.startswith("NTpseudo") | (names == "nontargeting")), features].astype(float)
    genes = genes.replace([np.inf, -np.inf], np.nan)
    genes = genes[genes.columns[genes.notna().mean() > 0.99]].fillna(0.0)
    return genes, table.loc[genes.index, "n_cells"].astype(float).rank(pct=True)


def _pair_set(source) -> set:
    """Unordered pairs of the first two columns of a pair table."""
    from .tabular import read_table

    if not source:
        return set()
    table = read_table(source, canonicalise=False, report=None)
    a, b = table.columns[:2]
    return set(map(frozenset, zip(table[a], table[b])))


def cross_screen_similarity(profiles_a, profiles_b, settings: Optional[Dict[str, Any]] = None
                            ) -> Dict[str, Any]:
    """Compare the gene-gene similarity of the same genes in two screens.

    Typically an optical pooled screen (A) and the JUMP consensus gene
    profiles (B). For each ``cross_screen_generic_axes`` choice the genes
    both screens profiled, less the guide-flagged ones and those matching
    ``cross_screen_exclude``, are compared by :func:`cross_screen_concordance`
    on the first (or ``cross_screen_modality``) modality of B; every
    modality's top pairs in both screens are listed by
    :func:`cross_screen_pairs` (absolute similarity for ``orf``); and each
    entry of ``cross_screen_pairs`` is tested by :func:`named_pair_support`
    with one ``default_rng(cross_screen_pair_seed)`` taken in list order.

    :param profiles_a: screen A's gene table (``gene``, ``n_cells`` and
        features, control rows allowed), or its path.
    :param profiles_b: screen B's gene table or path, or ``{modality: table
        or path}``.
    :param settings: :data:`CROSS_SCREEN_DEFAULTS` keys. ``cross_screen_nt_b``
        gives B's control pseudo-profiles in the same shape;
        ``cross_screen_string`` (STRING pairs with ``combined_score``),
        ``cross_screen_biogrid`` and ``cross_screen_corum`` are pair tables;
        ``cross_screen_flagged`` a table with ``gene`` and
        ``specificity_flag``; ``cross_screen_pairs`` a list of
        ``{"item", "gene_a", "partners"}`` (names or lists of names);
        ``cross_screen_compounds``, ``cross_screen_compound_targets`` (a
        ``target_list`` column) and ``cross_screen_compound_nt`` add
        compounds as representations of their target genes.
    :returns: ``{"concordance", "draws", "pairs", "pairs_summary",
        "named_pairs", "record"}`` as tables, and the inputs' md5 in
        ``record``.
    :raises ValueError: for a metric other than cosine or an unknown
        modality.
    """
    import os
    import re

    from .checkpoint import file_hash
    from .tabular import read_table

    options = {**CROSS_SCREEN_DEFAULTS, **(settings or {})}
    if options["cross_screen_metric"] != "cosine":
        raise ValueError(f"cross_screen_metric must be 'cosine'; got {options['cross_screen_metric']!r}")
    key = options["cross_screen_gene_key"]
    a, fitness = _screen_a(_gene_table(profiles_a, key))
    b = {m: _gene_table(t, key) for m, t in (profiles_b.items() if isinstance(profiles_b, dict)
                                             else [("crispr", profiles_b)])}
    nt_source = {} if options["cross_screen_nt_b"] is None else options["cross_screen_nt_b"]
    nt = {m: _gene_table(t, key) for m, t in (nt_source.items() if isinstance(nt_source, dict)
                                              else [(next(iter(b)), nt_source)])}
    modality = options["cross_screen_modality"] or next(iter(b))
    if modality not in b:
        raise ValueError(f"cross_screen_modality {modality!r} is not one of {list(b)}")
    string = (read_table(options["cross_screen_string"], canonicalise=False, report=None)
              if options["cross_screen_string"] else pd.DataFrame(columns=["a", "b", "combined_score"]))
    scores = {frozenset(k): v for k, v in zip(zip(string.a, string.b), string.combined_score)}
    known = set(map(frozenset, zip(string.a[string.combined_score >= 700], string.b[string.combined_score >= 700])))
    degree = pd.concat([string.a, string.b]).value_counts()
    flagged = set()
    if options["cross_screen_flagged"]:
        table = read_table(options["cross_screen_flagged"], canonicalise=False, report=None)
        flagged = set(table.gene[table.specificity_flag.astype(bool)])
    pattern = re.compile(options["cross_screen_exclude"]) if options["cross_screen_exclude"] else None
    biogrid, corum = _pair_set(options["cross_screen_biogrid"]), _pair_set(options["cross_screen_corum"])
    top = float(options["cross_screen_top_pairs"])
    concordance, draws, pairs, summary = [], [], [], []
    for axes in [bool(x) for x in options["cross_screen_generic_axes"]]:
        oa, ga = _generic_axes_removed(a, fitness, b[modality]) if axes else (a, b[modality])
        genes = [g for g in sorted(set(b[modality].index) & set(a.index))
                 if g not in flagged and not (pattern and pattern.match(g))]
        so = _cross_cosine(oa.loc[genes].to_numpy()).astype(np.float32)
        sj = _cross_cosine(ga.loc[genes].to_numpy()).astype(np.float32)
        rows, null = cross_screen_concordance(
            so, sj, fitness.loc[genes].to_numpy(), np.linalg.norm(ga.loc[genes].to_numpy(), axis=1),
            degree.reindex(genes).fillna(0).to_numpy(), known, genes,
            n_perm=int(options["cross_screen_permutations"]), seed=int(options["cross_screen_seed"]),
            top_fraction=top)
        label = dict(modality=modality, generic_axes_removed=axes, n_genes=len(genes))
        concordance.append(rows.assign(**label))
        draws.append(null.assign(**label))
        for m, table in b.items():
            oa, ga = _generic_axes_removed(a, fitness, table) if axes else (a, table)
            genes = sorted(set(table.index) & set(a.index))
            so = _cross_cosine(oa.loc[genes].to_numpy())
            sj = _cross_cosine(ga.loc[genes].to_numpy())
            if m == "orf":
                sj = np.abs(sj)
            threshold = -np.inf
            if not axes and m in nt:
                controls = _cross_cosine(ga.loc[genes].to_numpy(), nt[m].to_numpy())
                threshold = float(np.quantile(np.abs(controls) if m == "orf" else controls, 0.99))
            found = cross_screen_pairs(so, sj, genes, top_fraction=top, nt_threshold=threshold,
                                       string_scores=scores, biogrid=biogrid, corum=corum, flagged=flagged,
                                       exclude=options["cross_screen_exclude"], fitness=fitness)
            pairs.append(found.assign(modality=m, generic_axes_removed=axes))
            n_pairs = len(genes) * (len(genes) - 1) // 2
            summary.append(dict(modality=m, generic_axes_removed=axes, n_genes=len(genes), n_pairs_total=n_pairs,
                                top_fraction=top, n_top_both=len(found), expected_if_independent=n_pairs * top * top,
                                n_known=int(found.known.sum()), n_guide_flagged=int(found.guide_flag.sum()),
                                n_ribo_tub=int(found.ribo_or_tubulin.sum()),
                                n_both_essential=int(found.both_essential_decile.sum()),
                                n_new_clean=int(found.new_clean.sum()), jump_nt99=threshold))
    named = []
    if options["cross_screen_pairs"]:
        compounds = targets = compound_nt = None
        if options["cross_screen_compounds"] is not None:
            compounds = _gene_table(options["cross_screen_compounds"], "compound")
            targets = _gene_table(options["cross_screen_compound_targets"], "compound").target_list
            compound_nt = _gene_table(options["cross_screen_compound_nt"], "compound")
        reps = _Representations(b, nt, fitness=fitness, compounds=compounds, compound_targets=targets,
                                compound_controls=compound_nt)
        rng = np.random.default_rng(int(options["cross_screen_pair_seed"]))
        for entry in options["cross_screen_pairs"]:
            gene_a = [entry["gene_a"]] if isinstance(entry["gene_a"], str) else list(entry["gene_a"])
            partners = [entry["partners"]] if isinstance(entry["partners"], str) else list(entry["partners"])
            query = [x for g in gene_a for x in reps.reps(g)]
            result = named_pair_support(reps, gene_a, partners, rng, n=int(options["cross_screen_pair_draws"]))
            named.append(dict(item=entry.get("item", f"{'+'.join(gene_a)} vs {len(partners)} partners"),
                              representations=";".join(f"{m}:{i}" for m, i in query),
                              n_partner_reps=sum(len(reps.reps(g)) for g in partners), **result))
    record = {k: (file_hash(v, "md5") if isinstance(v, str) and os.path.isfile(v) else None)
              for k, v in (("profiles_a", profiles_a), ("string", options["cross_screen_string"]),
                           ("biogrid", options["cross_screen_biogrid"]), ("corum", options["cross_screen_corum"]))}
    return {"concordance": pd.concat(concordance, ignore_index=True), "draws": pd.concat(draws, ignore_index=True),
            "pairs": pd.concat(pairs, ignore_index=True), "pairs_summary": pd.DataFrame(summary),
            "named_pairs": pd.DataFrame(named), "record": record}


def write_cross_screen(result: Dict[str, Any], folder: str) -> Dict[str, str]:
    """Write a :func:`cross_screen_similarity` result.

    :param result: its output.
    :param folder: e.g. ``results/cross_screen``.
    :returns: the paths of ``summary.json``, ``concordance.csv``,
        ``null_draws.csv.gz``, ``pairs.csv``, ``pairs_summary.csv`` and
        ``named_pairs.csv``.
    """
    import json
    import os

    from .tabular import write_table

    os.makedirs(folder, exist_ok=True)
    out = {}
    for name, key in (("concordance.csv", "concordance"), ("null_draws.csv.gz", "draws"), ("pairs.csv", "pairs"),
                      ("pairs_summary.csv", "pairs_summary"), ("named_pairs.csv", "named_pairs")):
        out[name] = write_table(result[key], os.path.join(folder, name), canonicalise=False)
    real = result["concordance"]
    summary = {"real": real[real.group == "real"].to_dict("records"),
               "controls": real[real.group != "real"].to_dict("records"), "inputs_md5": result["record"]}
    out["summary.json"] = os.path.join(folder, "summary.json")
    with open(out["summary.json"], "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1, default=float)
    return out


#: The settings of :func:`profile_retrieval` and their defaults.
PROFILE_RETRIEVAL_DEFAULTS: Dict[str, Any] = {
    "retrieval_profiles": None, "retrieval_perturbation_key": "Metadata_JCP2022",
    "retrieval_type_key": "Metadata_perturbation_type", "retrieval_modality_key": "modality",
    "retrieval_plate_key": "plateID", "retrieval_modalities": ["compound", "crispr", "orf"],
    "retrieval_negcon": "negcon", "retrieval_normalisation": "mad_robustize",
    "retrieval_feature_select": True, "retrieval_corr_threshold": 0.9, "retrieval_null_size": 100000,
    "retrieval_seed": 0, "retrieval_matching": "compound_gene", "retrieval_target_map": None,
    "retrieval_plate_effect": True, "retrieval_dst": None,
}


def shuffle_within_plate(wells: pd.DataFrame, column: str, rng, *, type_key: str = "control_type",
                         negcon: str = "negcon", plate: str = "plateID") -> pd.DataFrame:
    """A copy of ``wells`` with ``column`` permuted among the non-control wells of each plate.

    :param wells: one row per well.
    :param column: the label to shuffle.
    :param rng: a numpy generator, consumed plate by plate.
    :param type_key: the column naming the well type.
    :param negcon: the negative-control type, which keeps its labels.
    :param plate: the plate column.
    :returns: the shuffled copy.
    """
    out = wells.copy()
    treated = ~out[type_key].eq(negcon)
    for _, index in out[treated].groupby(plate).groups.items():
        index = np.asarray(list(index))
        out.loc[index, column] = out.loc[rng.permutation(index), column].to_numpy()
    return out


def replicate_retrieval(wells: pd.DataFrame, features: Sequence[str], *, perturbation: str = "broad_sample",
                        type_key: str = "control_type", negcon: str = "negcon", plate: str = "plateID",
                        null_size: int = 100000, seed: int = 0, label: str = "real"
                        ) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Replicate retrieval per perturbation, as Chandrasekaran et al. 2024 score it.

    Each well of a perturbation ranks its replicate wells against the
    negative-control wells of its own plate; the perturbation's mAP gets a
    copairs null and a BH q (:func:`_profile_map`). Percent replicating
    (:func:`_percent_replicating`) is reported beside it.

    :param wells: one normalised row per well, with ``perturbation``,
        ``type_key`` and ``plate`` columns.
    :param features: the feature columns.
    :param perturbation: the column naming a perturbation.
    :param type_key: the column naming the well type (``trt`` for a
        treatment).
    :param negcon: the negative-control type.
    :param plate: the plate column.
    :param null_size: random rankings per list shape.
    :param seed: the null seed.
    :param label: the ``label`` of the summary row.
    :returns: ``(summary, per-perturbation table)``.
    """
    neg = wells[type_key].eq(negcon)
    meta = wells[[plate, "wellID", perturbation, type_key]].copy() if "wellID" in wells else \
        wells[[plate, perturbation, type_key]].copy()
    meta["is_neg"] = np.where(neg, "neg", "pert")
    ap = _profile_average_precision(meta, wells[list(features)], [perturbation, "is_neg"], (), [plate], ["is_neg"])
    ap = ap[~neg.to_numpy()].reset_index(drop=True)
    mapped = _profile_map(ap, [perturbation], null_size=null_size, seed=seed)
    kinds = wells[~neg].groupby(perturbation)[type_key].first()
    mapped[type_key] = mapped[perturbation].map(kinds)
    _, percent = _percent_replicating(wells, list(features), [perturbation], exclude=neg, seed=seed)
    treated = mapped[mapped[type_key] == "trt"]
    summary = dict(label=label, n_perturbations=int(len(mapped)), mAP_mean=float(mapped.mean_average_precision.mean()),
                   fraction_retrieved=float(mapped.below_corrected_p.mean()),
                   fraction_retrieved_nominal=float(mapped.below_p.mean()), n_trt=int(len(treated)),
                   mAP_mean_trt=float(treated.mean_average_precision.mean()),
                   fraction_retrieved_trt=float(treated.below_corrected_p.mean()),
                   percent_replicating=float(percent), n_features=len(features))
    return summary, mapped


def target_matching(compounds: pd.DataFrame, compound_gene: pd.Series, compound_targets: pd.Series,
                    genes: pd.DataFrame, *, use_abs: bool = False, rng=None, use_target_list: bool = False,
                    null_size: int = 100000, seed: int = 0, label: str = "real"
                    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Does each compound's profile retrieve its target gene's profile?

    Every compound consensus profile ranks every gene consensus profile by
    cosine (absolute with ``use_abs``) on the features both tables carry;
    positives are the annotated target gene or genes (``A|B``). With ``rng``
    the compound-to-gene annotation is permuted first: the shuffled control.

    :param compounds: compounds x features.
    :param compound_gene: the target gene of each compound.
    :param compound_targets: the ``|``-separated target list of each.
    :param genes: genes x features.
    :param use_abs: rank by absolute cosine.
    :param rng: a numpy generator for the shuffled control, or None.
    :param use_target_list: positives from ``compound_targets`` rather
        than ``compound_gene``.
    :param null_size: random rankings per list shape.
    :param seed: the null seed.
    :param label: the ``label`` of the summary row.
    :returns: ``(summary, per-compound table)``.
    """
    common = [c for c in compounds.columns if c in genes.columns]
    sim = (_unit_rows(compounds[common].to_numpy(float)) @ _unit_rows(genes[common].to_numpy(float)).T
           ).astype(np.float32)
    if use_abs:
        sim = np.abs(sim)
    names = np.asarray(genes.index)
    targets = compound_targets if use_target_list else compound_gene
    if rng is not None:
        targets = pd.Series(rng.permutation(targets.to_numpy()), index=targets.index)
    rows = []
    for i, cid in enumerate(compounds.index):
        wanted = set(str(targets[cid]).split("|")) if pd.notna(targets[cid]) else set()
        lab = np.isin(names, list(wanted)).astype(float)
        positives = int(lab.sum())
        if positives == 0:
            continue
        hits = lab[np.argsort(-sim[i], kind="stable")]
        precision = np.cumsum(hits) / np.arange(1, hits.size + 1)
        rows.append(dict(broad_sample=cid, gene=compound_gene[cid],
                         average_precision=float((precision * hits).sum() / positives), n_pos_pairs=positives,
                         n_total_pairs=int(hits.size), normalized_average_precision=np.nan,
                         best_positive_similarity=float(sim[i][lab > 0].max())))
    ap = pd.DataFrame(rows)
    mapped = _profile_map(ap, ["broad_sample"], null_size=null_size, seed=seed)
    mapped = mapped.merge(ap[["broad_sample", "gene", "best_positive_similarity"]], on="broad_sample")
    summary = dict(label=label, n_compounds=int(len(mapped)), mAP_mean=float(mapped.mean_average_precision.mean()),
                   fraction_matched=float(mapped.below_corrected_p.mean()),
                   fraction_matched_uncorrected=float(mapped.below_p.mean()), n_common_features=len(common))
    return summary, mapped


def plate_effect(wells: pd.DataFrame, features: Sequence[str], *, type_key: str = "control_type",
                 negcon: str = "negcon", plate: str = "plateID", rng=None, label: str = "real"
                 ) -> Dict[str, Any]:
    """How much the negative-control wells are grouped by plate.

    Two numbers on the negative-control wells: the mAP of retrieving wells
    of the same plate, and the share of the variance of the ten leading
    principal components (of the standardised features) explained by the
    plate, weighted by each component's variance. With ``rng`` the plate
    labels are permuted first: the control.

    :param wells: one row per well.
    :param features: the feature columns.
    :param type_key: the well-type column.
    :param negcon: the negative-control type.
    :param plate: the plate column.
    :param rng: a numpy generator for the control, or None.
    :param label: the ``label`` of the row.
    :returns: ``label``, ``n_negcon_wells``, ``n_plates``,
        ``plate_retrieval_mAP`` and ``plate_R2_top10PC_weighted``.
    """
    neg = wells[wells[type_key] == negcon].reset_index(drop=True)
    meta = neg[[plate]].copy()
    if rng is not None:
        meta[plate] = rng.permutation(meta[plate].to_numpy())
    ap = _profile_average_precision(meta, neg[list(features)], [plate], (), (), [plate])
    x = neg[list(features)].to_numpy(float)
    x = (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    pcs = u[:, :10] * s[:10]
    groups = meta[plate].to_numpy()
    r2 = []
    for k in range(pcs.shape[1]):
        y = pcs[:, k]
        means = pd.Series(y).groupby(groups).transform("mean").to_numpy()
        r2.append(1 - ((y - means) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))
    return dict(label=label, n_negcon_wells=int(len(neg)), n_plates=int(neg[plate].nunique()),
                plate_retrieval_mAP=float(np.nanmean(ap.average_precision)),
                plate_R2_top10PC_weighted=float(np.average(r2, weights=s[:10] ** 2)))


def _retrieval_prepare(wells: pd.DataFrame, features: Sequence[str], options: Dict[str, Any], normalise: bool
                       ) -> Dict[str, Tuple[pd.DataFrame, List[str], Dict[str, int]]]:
    """Per modality: normalised wells, kept features and the exclusion counts."""
    type_key, plate = options["retrieval_type_key"], options["retrieval_plate_key"]
    out = {}
    for modality in options["retrieval_modalities"]:
        m = wells[wells[options["retrieval_modality_key"]] == modality].reset_index(drop=True)
        neg = m[type_key].eq(options["retrieval_negcon"])
        excluded: Dict[str, Any] = {}
        kept = list(features)
        if normalise:
            m = _normalize_profiles(m, list(features), method=options["retrieval_normalisation"], by=plate,
                                    reference=neg)
            if options["retrieval_feature_select"]:
                kept, excluded = _select_profile_features(m, list(features), reference=None,
                                                          corr_threshold=float(options["retrieval_corr_threshold"]))
        m[kept] = m[kept].fillna(0.0)
        out[modality] = (m, kept, {k: len(v) for k, v in excluded.items()})
    return out


def profile_retrieval(wells: pd.DataFrame, features: Sequence[str], settings: Optional[Dict[str, Any]] = None
                      ) -> Dict[str, pd.DataFrame]:
    """Replicate retrieval, compound-gene matching and plate effect of well profiles.

    The procedure of the JUMP CPJUMP1 benchmark (Chandrasekaran et al.
    2024). Per modality the wells are normalised per plate against the
    negative controls and feature-selected; replicate retrieval is scored
    on the real labels and on labels shuffled within plates, and the plate
    effect on the real and on permuted plate labels, all from one
    ``default_rng(retrieval_seed)`` in that order; the plate effect is
    then scored before normalisation. Compound consensus profiles are
    matched to the CRISPR and ORF gene consensus profiles on the features
    every modality kept, for all treatments and for replicable ones only,
    by cosine and absolute cosine, each with a shuffled-annotation control
    (``default_rng(retrieval_seed + 1)``).

    :param wells: one row per well with the plate, well (``wellID``),
        perturbation, type and modality columns, ``gene`` and
        ``target_list`` for matching, and the features. Wells of type
        ``empty`` are dropped.
    :param features: the feature columns.
    :param settings: :data:`PROFILE_RETRIEVAL_DEFAULTS` keys.
    :returns: ``{"activity", "summary", "matching", "matching_per_compound",
        "plate_effect"}``.
    :raises ValueError: for an unknown matching mode.
    """
    import json

    options = {**PROFILE_RETRIEVAL_DEFAULTS, **(settings or {})}
    if options["retrieval_matching"] not in ("compound_gene", None):
        raise ValueError(f"retrieval_matching must be 'compound_gene' or None; got {options['retrieval_matching']!r}")
    key, type_key = options["retrieval_perturbation_key"], options["retrieval_type_key"]
    plate, negcon = options["retrieval_plate_key"], options["retrieval_negcon"]
    seed, null_size = int(options["retrieval_seed"]), int(options["retrieval_null_size"])
    wells = wells[wells[type_key] != "empty"].reset_index(drop=True)
    common_kw = dict(type_key=type_key, negcon=negcon, plate=plate)
    rng = np.random.default_rng(seed)
    normalise = options["retrieval_normalisation"] not in (None, "none")
    prepared = _retrieval_prepare(wells, features, options, normalise)
    summary, tables, effect = [], [], []
    for modality, (m, kept, excluded) in prepared.items():
        row, table = replicate_retrieval(m, kept, perturbation=key, null_size=null_size, seed=seed, **common_kw)
        row.update(modality=modality, excluded=json.dumps(excluded))
        summary.append(row)
        tables.append(table.assign(modality=modality))
        row, _ = replicate_retrieval(shuffle_within_plate(m, key, rng, **common_kw), kept, perturbation=key,
                                     null_size=null_size, seed=seed, label="shuffled labels (control)", **common_kw)
        summary.append({**row, "modality": modality})
        if options["retrieval_plate_effect"]:
            for label, r in (("real", None), ("shuffled plates (control)", rng)):
                effect.append({**plate_effect(m, kept, rng=r, label=label, **common_kw), "modality": modality,
                               "stage": "normalised"})
    if options["retrieval_plate_effect"]:
        for modality, (m, kept, _) in _retrieval_prepare(wells, features, options, False).items():
            good = [c for c in kept if np.isfinite(m[c]).all() and m[c].std() > 0]
            for label, r in (("real", None), ("shuffled plates (control)", rng)):
                effect.append({**plate_effect(m, good, rng=r, label=label, **common_kw), "modality": modality,
                               "stage": "raw"})
    matching, per_compound = [], []
    if options["retrieval_matching"] == "compound_gene" and {"compound", "crispr", "orf"} <= set(prepared):
        common = sorted(set(prepared["compound"][1]) & set(prepared["crispr"][1]) & set(prepared["orf"][1]))
        replicable = {t.modality.iat[0]: set(t.loc[t.below_corrected_p, key]) for t in tables}
        for subset in ("all treatments", "replicable only"):
            def consensus(modality, by):
                """Median profile of the treatment wells, by ``by``."""
                t = prepared[modality][0]
                t = t[t[type_key] == "trt"].dropna(subset=["gene"])
                if subset == "replicable only":
                    t = t[t[key].isin(replicable[modality])]
                return t, t.groupby(by)[common].median()
            treated, compounds = consensus("compound", key)
            compound_gene = treated.groupby(key).gene.first()
            compound_targets = treated.groupby(key).target_list.first() if "target_list" in treated else compound_gene
            for gene_modality in ("crispr", "orf"):
                _, genes = consensus(gene_modality, "gene")
                for use_abs in (False, True):
                    similarity = "|cosine|" if use_abs else "cosine"
                    for label, r in (("real", None),
                                     ("shuffled compound-gene labels (control)", np.random.default_rng(seed + 1))):
                        row, table = target_matching(compounds, compound_gene, compound_targets, genes,
                                                     use_abs=use_abs, rng=r, null_size=null_size, seed=seed,
                                                     label=label)
                        row.update(gene_modality=gene_modality, similarity=similarity, subset=subset,
                                   n_genes=len(genes))
                        matching.append(row)
                        if r is None:
                            per_compound.append(table.assign(gene_modality=gene_modality, similarity=similarity,
                                                             subset=subset))
    return {"activity": pd.concat(tables, ignore_index=True), "summary": pd.DataFrame(summary),
            "matching": pd.DataFrame(matching),
            "matching_per_compound": pd.concat(per_compound, ignore_index=True) if per_compound else pd.DataFrame(),
            "plate_effect": pd.DataFrame(effect)}


def write_profile_retrieval(result: Dict[str, pd.DataFrame], folder: str) -> Dict[str, str]:
    """Write a :func:`profile_retrieval` result.

    :param result: its output.
    :param folder: e.g. ``results/profiling_retrieval``.
    :returns: the paths of ``activity.csv``, ``summary.csv``,
        ``matching.csv``, ``matching_per_compound.csv`` and
        ``plate_effect.csv``.
    """
    import os

    from .tabular import write_table

    return {f"{name}.csv": write_table(result[name], os.path.join(folder, f"{name}.csv"), canonicalise=False)
            for name in ("activity", "summary", "matching", "matching_per_compound", "plate_effect")}


def _phenotypic_activity(frame: pd.DataFrame, features: Sequence[str],
                         group_columns: Sequence[str], negative: pd.Series, *,
                         similarity: str = "cosine",
                         null_size: int = _PROFILE_NULL_SIZE,
                         threshold: float = 0.05, seed: int = 0
                         ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """How well each treatment's replicates find each other among controls.

    Every non-control well ranks its replicates (same treatment) against
    the negative-control wells; controls are not queries and are never
    positives of each other. A treatment whose mAP beats the null is
    phenotypically active: its replicates agree and differ from control.
    This is copairs' phenotypic-activity recipe.

    :param frame: one row per well, normalised and feature-selected.
    :param features: the feature columns.
    :param group_columns: the annotation columns that name a treatment.
    :param negative: boolean mask, true for negative-control wells.
    :param similarity: see :func:`_similarity_block`.
    :param null_size: see :func:`_profile_map`.
    :param threshold: see :func:`_profile_map`.
    :param seed: see :func:`_profile_map`.
    :returns: ``(per-well average precision, per-treatment mAP)``.
    """
    group_columns = list(group_columns)
    meta = frame.loc[:, [c for c in dict.fromkeys(
        group_columns + ["plateID", "wellID"]) if c in frame.columns]].copy()
    is_negative = np.asarray(
        pd.Series(negative).reindex(frame.index).fillna(False), dtype=bool)
    reference = np.where(is_negative, np.arange(len(frame)), -1)
    meta["_reference"] = reference
    ap = _profile_average_precision(
        meta, frame.loc[:, list(features)], group_columns + ["_reference"],
        (), (), group_columns + ["_reference"], similarity=similarity)
    ap = ap.loc[~is_negative].drop(columns=["_reference"])
    mapped = _profile_map(ap, group_columns, null_size=null_size,
                          threshold=threshold, seed=seed)
    return ap.reset_index(drop=True), mapped


def _phenotypic_consistency(consensus: pd.DataFrame, features: Sequence[str],
                            label: str, *, similarity: str = "cosine",
                            null_size: int = _PROFILE_NULL_SIZE,
                            threshold: float = 0.05, seed: int = 0
                            ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """How well treatments that share a phenotype label find each other.

    Each consensus profile ranks the other treatments with its label
    against the treatments with other labels, and a label whose mAP beats
    the null is phenotypically consistent: copairs' consistency recipe, as
    used to retrieve compounds of one mechanism or genes of one pathway.

    :param consensus: one row per treatment.
    :param features: the feature columns.
    :param label: the annotation column holding the phenotype label.
    :param similarity: see :func:`_similarity_block`.
    :param null_size: see :func:`_profile_map`.
    :param threshold: see :func:`_profile_map`.
    :param seed: see :func:`_profile_map`.
    :returns: ``(per-treatment average precision, per-label mAP)``.
    """
    labelled = consensus.loc[consensus[label].notna()].reset_index(drop=True)
    ap = _profile_average_precision(
        labelled.drop(columns=list(features)), labelled.loc[:, list(features)],
        [label], (), (), [label], similarity=similarity)
    return ap, _profile_map(ap, [label], null_size=null_size,
                            threshold=threshold, seed=seed)


def _percent_replicating(frame: pd.DataFrame, features: Sequence[str],
                         group_columns: Sequence[str], *,
                         exclude: Optional[pd.Series] = None,
                         n_null: int = 1000, quantile: float = 0.95,
                         seed: int = 0) -> Tuple[pd.DataFrame, float]:
    """Percent replicating: treatments whose replicates correlate above chance.

    For each treatment with two or more wells, the median Pearson
    correlation between its replicate wells is compared with the
    ``quantile`` of a null built as copairs' ``correlation_test`` builds
    it: each of ``n_null`` draws is the median correlation of ``k`` random
    pairs of wells from different treatments, where ``k`` is one less than
    the median replicate count (at most 50).

    :param frame: one row per well.
    :param features: the feature columns.
    :param group_columns: the annotation columns that name a treatment.
    :param exclude: boolean mask of wells to leave out, normally the
        negative controls.
    :param n_null: the number of null draws.
    :param quantile: the null quantile a treatment must exceed.
    :param seed: the random seed.
    :returns: ``(per-treatment table, percent replicating)``; the percent
        is NaN when no treatment has replicates.
    """
    keep = np.ones(len(frame), dtype=bool)
    if exclude is not None:
        keep &= ~np.asarray(pd.Series(exclude).reindex(frame.index)
                            .fillna(False), dtype=bool)
    wells = frame.loc[keep].reset_index(drop=True)
    columns = list(group_columns) + ["n_replicates",
                                     "median_replicate_correlation",
                                     "above_null"]
    if wells.empty:
        return pd.DataFrame(columns=columns), float("nan")
    prepared = _prepare_rows(wells.loc[:, list(features)].to_numpy(float),
                             "correlation")
    corr = prepared @ prepared.T
    group_code = pd.factorize(pd.MultiIndex.from_frame(
        wells.loc[:, list(group_columns)].astype(str)))[0]
    rows = []
    sizes = []
    for key, members in wells.groupby(list(group_columns), sort=True).groups.items():
        members = np.asarray(list(members))
        if members.size < 2:
            continue
        upper = np.triu_indices(members.size, k=1)
        rows.append((key if isinstance(key, tuple) else (key,), members.size,
                     float(np.nanmedian(corr[np.ix_(members, members)][upper]))))
        sizes.append(members.size)
    if not rows:
        return pd.DataFrame(columns=columns), float("nan")
    k = int(min(max(int(np.median(sizes)) - 1, 1), 50))
    rng = np.random.default_rng(seed)
    null = np.array([])
    if len(np.unique(group_code)) > 1:
        first = rng.integers(len(wells), size=int(n_null) * k)
        second = rng.integers(len(wells), size=first.size)
        clash = group_code[first] == group_code[second]
        while clash.any():
            second[clash] = rng.integers(len(wells), size=int(clash.sum()))
            clash = group_code[first] == group_code[second]
        null = np.nanmedian(corr[first, second].reshape(int(n_null), k),
                            axis=1)
    cut = (float(np.nanquantile(null, quantile)) if null.size
           else float("nan"))
    table = pd.DataFrame(
        [dict(zip(group_columns, key), n_replicates=n,
              median_replicate_correlation=value,
              above_null=bool(np.isfinite(cut) and value > cut))
         for key, n, value in rows], columns=columns)
    percent = (100.0 * float(table["above_null"].mean())
               if np.isfinite(cut) else float("nan"))
    return table, percent


def _external_profiles(frame: pd.DataFrame, metadata: Sequence[str]
                       ) -> pd.DataFrame:
    """Rename metadata the way pycytominer and copairs expect it.

    Every non-feature column gets the ``Metadata_`` prefix; plateID and
    wellID become ``Metadata_Plate`` and ``Metadata_Well``. Feature names are left
    as they are, so ``features=`` lists written for spaCR still apply.

    :param frame: a well or consensus table.
    :param metadata: its non-feature columns.
    :returns: a renamed copy.
    """
    special = {"plateID": "Metadata_Plate", "wellID": "Metadata_Well"}
    mapping = {}
    for name in metadata:
        if name not in frame.columns or str(name).startswith("Metadata_"):
            continue
        mapping[name] = special.get(name, f"Metadata_{name}")
    return frame.rename(columns=mapping)


def _write_gct(frame: pd.DataFrame, features: Sequence[str],
               metadata: Sequence[str], path: str) -> str:
    """Write profiles as a GCT 1.3 file, the format Morpheus opens.

    Features are rows and profiles are columns, with the metadata as column
    annotations.

    :param frame: one profile per row.
    :param features: the feature columns.
    :param metadata: the annotation columns.
    :param path: the destination.
    :returns: the path written.
    """
    import csv
    import os

    metadata = [m for m in metadata if m in frame.columns]
    ids = [f"profile_{i + 1}" for i in range(len(frame))]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["#1.3"])
        writer.writerow([len(features), len(frame), 0, len(metadata)])
        writer.writerow(["id"] + ids)
        for name in metadata:
            writer.writerow([name] + ["" if pd.isna(v) else str(v)
                                      for v in frame[name]])
        values = frame.loc[:, list(features)].to_numpy(dtype=float)
        for column, name in enumerate(features):
            writer.writerow([name] + ["" if not np.isfinite(v) else repr(float(v))
                                      for v in values[:, column]])
    return path


def _map_figure(mapped: pd.DataFrame, label: str, threshold: float):
    """mAP against significance, one point per group, calls coloured.

    :param mapped: the output of :func:`_profile_map`.
    :param label: what a point is, for the title.
    :param threshold: the corrected p value line.
    :returns: the matplotlib figure.
    """
    import matplotlib.pyplot as plt

    from .figures.style import figure_style, theme_target

    with figure_style(theme_target()):
        figure, axis = plt.subplots(figsize=(4.2, 3.6))
        from .figures.bundle import _register_figure_data
        _register_figure_data(figure, mapped, x="mean_average_precision", y="corrected_p_value", kind="scatter")
        p = mapped["corrected_p_value"].astype(float).clip(lower=1e-300)
        y = -np.log10(p)
        called = mapped["below_corrected_p"].astype(bool).to_numpy()
        axis.scatter(mapped.loc[~called, "mean_average_precision"],
                     y[~called], s=14, color="0.6", label="not significant")
        axis.scatter(mapped.loc[called, "mean_average_precision"],
                     y[called], s=14, color="#b5471b", label="significant")
        axis.axhline(-np.log10(threshold), color="0.4", lw=0.8, ls="--")
        axis.set_xlim(-0.02, 1.02)
        axis.set_xlabel("mean average precision")
        axis.set_ylabel("-log10 corrected p")
        axis.set_title(f"{label}\n{int(called.sum())} of {len(called)} "
                       "significant", fontsize=9)
        axis.legend(frameon=False, fontsize=7, loc="upper left")
        figure.tight_layout()
    return figure


def _similarity_figure(consensus: pd.DataFrame, features: Sequence[str],
                       labels: Sequence[str]):
    """Cosine similarity between consensus profiles, as a heatmap.

    Treatments are ordered by average-linkage clustering, so similar
    profiles sit together; names are shown when there are 60 or fewer.

    :param consensus: one row per treatment.
    :param features: the feature columns.
    :param labels: one name per row.
    :returns: the matplotlib figure.
    """
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import leaves_list, linkage

    from .figures.style import figure_style, theme_target

    prepared = _prepare_rows(consensus.loc[:, list(features)].to_numpy(float),
                             "cosine")
    prepared = np.nan_to_num(prepared)
    sims = np.clip(prepared @ prepared.T, -1, 1)
    order = np.arange(len(sims))
    if len(sims) > 2 and np.linalg.norm(prepared, axis=1).min() > 0:
        order = leaves_list(linkage(prepared, method="average",
                                    metric="cosine"))
    sims = sims[np.ix_(order, order)]
    with figure_style(theme_target()):
        side = min(9.0, 3.0 + 0.09 * len(sims))
        figure, axis = plt.subplots(figsize=(side + 1.0, side))
        from .figures.bundle import _register_figure_data
        _register_figure_data(figure, lambda: pd.DataFrame(sims, index=[str(v) for v in labels], columns=[str(v) for v in labels]), kind="heatmap", matrix=True)
        image = axis.imshow(sims, cmap="RdBu_r", vmin=-1, vmax=1,
                            interpolation="nearest")
        if len(sims) <= 60:
            names = [str(labels[i]) for i in order]
            axis.set_xticks(range(len(sims)), names, rotation=90, fontsize=6)
            axis.set_yticks(range(len(sims)), names, fontsize=6)
        else:
            axis.set_xticks([])
            axis.set_yticks([])
        axis.set_title("consensus profile similarity (cosine)")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        figure.tight_layout()
    return figure


def _group_labels(frame: pd.DataFrame, group_columns: Sequence[str]
                  ) -> List[str]:
    """One printable name per row from its treatment columns.

    :param frame: a consensus table.
    :param group_columns: the treatment columns.
    :returns: the names, the column values joined by ``' | '``.
    """
    return [" | ".join(str(v) for v in row)
            for row in frame.loc[:, list(group_columns)].itertuples(
                index=False, name=None)]


def _write_profiles(result: _ProfilingResult, out_dir: str, *,
                    db_path: Optional[str] = None,
                    figures: bool = True) -> Dict[str, str]:
    """Write a profiling run: tables other tools read, figures and a summary.

    Well, normalised, feature-selected and consensus profiles are written
    as CSV and Parquet with pycytominer-style ``Metadata_`` columns (so
    pycytominer, copairs and pandas read them as they are), the consensus
    also as GCT for Morpheus, the average-precision and mAP tables and
    percent replicating as CSV, ``feature_qc_dropped.csv`` (every dropped
    feature with the rule and the reason) and ``profiling_summary.json``. Tables are
    written through :func:`spacr.tabular.write_table` and figures through
    :func:`spacr.plot.save_figure`; the similarity map's pale middle is
    zero similarity and is meant to recede, so its low-contrast colour
    warning is off. With ``db_path``, the selected well
    profiles, the consensus and the mAP table also go into that database as
    ``profile_wells``, ``profile_consensus`` and ``profile_map``, replacing
    earlier ones; a table wider than SQLite allows is left out of it.

    :param result: the run.
    :param out_dir: the folder to write into; created if absent.
    :param db_path: a ``measurements.db`` to add the tables to, or None.
    :param figures: draw the mAP and similarity figures.
    :returns: ``{name: path}`` of everything written.
    """
    import json
    import os

    from .plot import save_figure
    from .tabular import write_database, write_table

    os.makedirs(out_dir, exist_ok=True)
    written: Dict[str, str] = {}
    meta = [c for c in result.metadata if c in result.wells.columns]
    profiles = {
        "well_profiles": (result.wells, result.features, meta),
        "well_profiles_normalized": (result.normalized, result.features, meta),
        "well_profiles_feature_select": (result.selected, result.kept, meta),
        "consensus_profiles": (
            result.consensus, result.kept,
            list(result.group_columns) + ["n_replicates"]),
    }
    for name, (frame, features, columns) in profiles.items():
        external = _external_profiles(frame, columns)
        for suffix in (".csv", ".parquet"):
            path = os.path.join(out_dir, name + suffix)
            try:
                written[name + suffix] = write_table(
                    external, path, canonicalise=False)
            except ImportError:
                continue
    written["consensus_profiles.gct"] = _write_gct(
        result.consensus, result.kept,
        list(result.group_columns) + ["n_replicates"],
        os.path.join(out_dir, "consensus_profiles.gct"))
    tables = {"average_precision_activity": result.activity,
              "map_activity": result.activity_map,
              "average_precision_consistency": result.consistency,
              "map_consistency": result.consistency_map,
              "percent_replicating": result.replicating}
    for name, table in tables.items():
        if table is None or not len(table.columns):
            continue
        written[name] = write_table(table, os.path.join(out_dir, name + ".csv"),
                                    canonicalise=False)
    written["feature_qc_dropped"] = write_table(
        _feature_drop_list(result), os.path.join(out_dir, "feature_qc_dropped.csv"),
        canonicalise=False)
    path = os.path.join(out_dir, "profiling_summary.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result.summary(), handle, indent=2, default=str)
    written["summary"] = path
    if figures and len(result.activity_map):
        figure = _map_figure(result.activity_map, "phenotypic activity",
                             float(result.options.get("threshold", 0.05)))
        written["map_activity_figure"] = save_figure(
            figure, os.path.join(out_dir, "map_activity.pdf"), close=True)
    if figures and len(result.consistency_map):
        figure = _map_figure(result.consistency_map, "phenotypic consistency",
                             float(result.options.get("threshold", 0.05)))
        written["map_consistency_figure"] = save_figure(
            figure, os.path.join(out_dir, "map_consistency.pdf"), close=True)
    if figures and len(result.consensus) >= 2 and result.kept:
        figure = _similarity_figure(
            result.consensus, result.kept,
            _group_labels(result.consensus, result.group_columns))
        written["similarity_figure"] = save_figure(
            figure, os.path.join(out_dir, "consensus_similarity.pdf"),
            close=True, announce_colours=False)
    if db_path:
        for table, frame in zip(_PROFILE_DB_TABLES, (
                result.selected.loc[:, meta + result.kept],
                result.consensus, result.activity_map)):
            if frame.shape[1] > _SQLITE_COLUMN_LIMIT or not len(frame.columns):
                continue
            write_database(frame, db_path, table, if_exists="replace")
            written[f"db:{table}"] = f"{db_path}:{table}"
    return written


def _as_list(value: Any) -> List[str]:
    """A setting that may be blank, one value or a list, as a list of text.

    :param value: the setting.
    :returns: the non-empty entries as strings.
    """
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("[") and text.endswith("]"):
            import ast

            try:
                return _as_list(ast.literal_eval(text))
            except (ValueError, SyntaxError):
                pass
        return [part.strip() for part in text.split(",") if part.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value)]


def _profile_wells(wells: pd.DataFrame, features: Sequence[str], *,
                   group_columns: Sequence[str],
                   negative_controls: Sequence[str] = (),
                   normalization: str = "mad_robustize",
                   feature_selection: Sequence[str] = _PROFILE_DEFAULT_SELECTIONS,
                   correlation_threshold: float = 0.9,
                   na_cutoff: float = 0.05,
                   outlier_cutoff: float = 500.0,
                   min_variance: float = 1e-6,
                   consensus: str = "median",
                   phenotype_column: Optional[str] = None,
                   similarity: str = "cosine",
                   null_size: int = _PROFILE_NULL_SIZE,
                   threshold: float = 0.05, seed: int = 0,
                   tvn_epsilon: float = 1e-6,
                   reference_percentiles: Optional[Tuple[pd.DataFrame, pd.DataFrame]] = None,
                   report=print) -> _ProfilingResult:
    """Normalise, select, build consensus profiles and score them.

    The whole profiling recipe on well-level profiles: per-plate
    normalisation against the negative-control wells (every well when no
    control is named), feature selection fitted on all wells, consensus
    profiles per treatment, phenotypic activity mAP of every treatment
    against the controls, phenotypic consistency mAP when a phenotype label
    is given, and percent replicating.

    :param wells: one row per well, with plateID and the annotation columns.
    :param features: its feature columns.
    :param group_columns: the annotation columns that name a treatment;
        wells that share them are replicates.
    :param negative_controls: values of the first group column that mark a
        negative-control well.
    :param normalization: see :func:`_normalize_profiles`, or ``'tvn'``:
        ``mad_robustize`` per plate, then, after feature selection, the kept
        features are whitened on the negative-control wells of all plates
        (typical variation normalisation, pycytominer's ZCA-cor sphering,
        the order JUMP uses). The whitening is
        :func:`spacr.batch_correction.spherize_features` with
        ``n_components='auto'``, which takes its eigenbasis from spaCR's one
        TVN core (:func:`spacr.ops_tvn._control_basis`). It needs named
        negative controls.
    :param feature_selection: see :func:`_select_profile_features`.
    :param correlation_threshold: see :func:`_select_profile_features`.
    :param na_cutoff: the largest fraction of wells a feature may be
        non-finite in.
    :param outlier_cutoff: the largest absolute normalised value a feature
        may reach.
    :param min_variance: the variance a feature must exceed.
    :param consensus: see :func:`_consensus_profiles`.
    :param phenotype_column: annotation column with a phenotype label, or
        None to skip the consistency score.
    :param similarity: see :func:`_similarity_block`.
    :param null_size: see :func:`_profile_map`.
    :param threshold: the level mAP calls are made at.
    :param seed: the random seed for the nulls.
    :param tvn_epsilon: the eigenvalue regularisation of the ``'tvn'``
        whitening (pycytominer's 1e-6 by default; 0 is the exact sphering).
    :param reference_percentiles: for ``'ljosa_percentile'``, the
        ``(p1, p99)`` of the control cells per plate
        (:func:`_control_percentiles`); ``None`` takes the percentiles of
        the reference wells. Features with no range on some plate are
        dropped as ``zero_percentile_range``.
    :param report: called with progress lines; ``None`` is quiet.
    :returns: the :class:`_ProfilingResult`.
    :raises _ProfilingError: when a group column is missing, a named
        control matches no well, too few features survive, or ``'tvn'`` is
        asked for without negative controls.
    """
    group_columns = list(group_columns)
    missing = [c for c in group_columns if c not in wells.columns]
    if missing or not group_columns:
        raise _ProfilingError(
            f"no {', '.join(missing) or 'treatment'} column among the well "
            "annotations; name the column that says which treatment each "
            "well received")
    notes: List[str] = []
    wells = _add_well_names(wells.reset_index(drop=True))
    controls = [str(v) for v in negative_controls]
    negative = wells[group_columns[0]].astype(str).isin(controls)
    if controls and not negative.any():
        present = sorted(wells[group_columns[0]].dropna().astype(str).unique())
        raise _ProfilingError(
            f"no well has {group_columns[0]} {' or '.join(controls)}; the "
            f"column holds {', '.join(present[:12])}"
            + (" and more" if len(present) > 12 else ""))
    reference = negative if controls else None
    tvn = str(normalization).strip().lower() == "tvn"
    if tvn and not controls:
        raise _ProfilingError(
            "profiling_normalization 'tvn' whitens on the negative-control "
            "wells; name them in profiling_negative_control")
    if not controls:
        notes.append("No negative control named: each plate is normalised "
                     "against all of its wells and activity is not scored.")
    normalized = _normalize_profiles(
        wells, features, method="mad_robustize" if tvn else normalization,
        reference=reference, percentiles=reference_percentiles)
    no_range = list(normalized.attrs.get("flat_features", ()))
    flat = (_constant_in_reference(wells, features, reference)
            if len(feature_selection) else [])
    candidates = [name for name in features
                  if name not in set(flat) | set(no_range)]
    kept, excluded = _select_profile_features(
        normalized, candidates, feature_selection,
        corr_threshold=correlation_threshold, na_cutoff=na_cutoff,
        outlier_cutoff=outlier_cutoff, min_variance=min_variance)
    if flat:
        excluded = {"constant_in_controls": flat, **excluded}
    if no_range:
        excluded = {"zero_percentile_range": no_range, **excluded}
    if len(kept) < 2:
        raise _ProfilingError(
            f"feature selection kept {len(kept)} of {len(features)} "
            "features; loosen it or measure more features")
    if report:
        report(f"Profiles: {len(wells)} wells, {len(kept)} of "
               f"{len(features)} features kept after "
               f"{', '.join(feature_selection) or 'no selection'}")
    metadata = [c for c in wells.columns if c not in set(features)]
    selected = normalized.loc[:, metadata + kept]
    finite = np.isfinite(selected.loc[:, kept].to_numpy(float)).all(axis=1)
    if not finite.all():
        notes.append(f"{int((~finite).sum())} well(s) with a missing kept "
                     "feature were left out of the scores.")
    if tvn:
        selected = _whiten_profiles(selected, kept, finite,
                                    negative.to_numpy(bool), tvn_epsilon,
                                    notes)
    scoring = selected.loc[finite].reset_index(drop=True)
    grouped = scoring.dropna(subset=group_columns)
    consensus_frame = _consensus_profiles(grouped, kept, group_columns,
                                          operation=consensus)
    if phenotype_column:
        labels = (grouped.groupby(group_columns, sort=True)[phenotype_column]
                  .first().reset_index())
        consensus_frame = consensus_frame.merge(labels, on=group_columns,
                                                how="left")
    activity = pd.DataFrame()
    activity_map = pd.DataFrame()
    if controls:
        is_negative = grouped[group_columns[0]].astype(str).isin(controls)
        try:
            activity, activity_map = _phenotypic_activity(
                grouped.reset_index(drop=True), kept, group_columns,
                is_negative.reset_index(drop=True), similarity=similarity,
                null_size=null_size, threshold=threshold, seed=seed)
        except _ProfilingError as exc:
            notes.append(f"Phenotypic activity was not scored: {exc}.")
    consistency = pd.DataFrame()
    consistency_map = pd.DataFrame()
    if phenotype_column:
        pool = consensus_frame
        if controls:
            pool = pool.loc[~pool[group_columns[0]].astype(str).isin(controls)]
        try:
            consistency, consistency_map = _phenotypic_consistency(
                pool.reset_index(drop=True), kept, phenotype_column,
                similarity=similarity, null_size=null_size,
                threshold=threshold, seed=seed)
        except _ProfilingError as exc:
            notes.append(f"Phenotypic consistency was not scored: {exc}.")
    exclude = (grouped[group_columns[0]].astype(str).isin(controls)
               if controls else None)
    replicating, percent = _percent_replicating(
        grouped.reset_index(drop=True), kept, group_columns,
        exclude=None if exclude is None else exclude.reset_index(drop=True),
        seed=seed)
    return _ProfilingResult(
        wells=wells, normalized=normalized, selected=selected,
        consensus=consensus_frame, features=list(features), kept=kept,
        excluded=excluded, group_columns=group_columns, metadata=metadata,
        activity=activity, activity_map=activity_map,
        consistency=consistency, consistency_map=consistency_map,
        replicating=replicating, percent_replicating=percent,
        options=dict(group_columns=group_columns,
                     negative_controls=controls,
                     normalization=normalization,
                     feature_selection=list(feature_selection),
                     correlation_threshold=correlation_threshold,
                     na_cutoff=na_cutoff, outlier_cutoff=outlier_cutoff,
                     min_variance=min_variance, consensus=consensus, phenotype_column=phenotype_column,
                     similarity=similarity, null_size=null_size,
                     threshold=threshold, seed=seed,
                     tvn_epsilon=tvn_epsilon if tvn else None),
        notes=notes)


def _whiten_profiles(selected: pd.DataFrame, kept: Sequence[str],
                     finite: np.ndarray, negative: np.ndarray,
                     epsilon: float, notes: List[str]) -> pd.DataFrame:
    """The ``'tvn'`` step of :func:`_profile_wells`: whiten the kept features
    of the complete wells on the negative-control wells.

    :param selected: the normalised wells, metadata and kept features.
    :param kept: the kept feature columns.
    :param finite: wells whose kept features are all finite; only these are
        whitened (the others are left out of the scores anyway).
    :param negative: the negative-control wells.
    :param epsilon: the eigenvalue regularisation.
    :param notes: receives a line on what was done.
    :returns: a copy of ``selected`` with the kept features whitened.
    :raises _ProfilingError: when fewer than two complete control wells
        remain, or the whitening refuses the controls.
    """
    from .batch_correction import spherize_features

    reference = negative & finite
    if int(reference.sum()) < 2:
        raise _ProfilingError(
            f"tvn needs at least 2 negative-control wells with every kept "
            f"feature; {int(reference.sum())} have them")
    block = selected.loc[finite, list(kept)]
    try:
        whitened, info = spherize_features(
            block, pd.Series(reference[finite], index=block.index),
            method="ZCA-cor", epsilon=float(epsilon), n_components="auto")
    except ValueError as exc:
        raise _ProfilingError(str(exc)) from exc
    out = selected.copy()
    out.loc[finite, list(kept)] = whitened.to_numpy()
    notes.append(
        f"TVN: the {len(kept)} kept features were whitened (ZCA-cor) on "
        f"{info['n_reference']} negative-control wells, keeping the "
        f"{info['n_components']} directions they span, epsilon {epsilon:g}.")
    notes.extend(info["warnings"])
    return out


def _profile_measurements(settings: Dict[str, Any], db_path: str, *,
                          report=print) -> Tuple[_ProfilingResult,
                                                 Dict[str, str]]:
    """Profile a finished Measure run and write the results beside it.

    Reads the run's ``measurements.db`` and any further databases named in
    ``profiling_databases``, aggregates each well, joins the plate map in
    ``profiling_metadata``, runs :func:`_profile_wells` with the
    ``profiling_*`` settings and writes everything with
    :func:`_write_profiles` into a ``profiles`` folder next to the database.

    :param settings: the run's settings.
    :param db_path: the run's ``measurements.db``.
    :param report: called with progress lines; ``None`` is quiet.
    :returns: ``(result, {name: path})``.
    :raises _ProfilingError: when the profiles cannot be built.
    """
    import os

    from .tabular import read_table

    databases = [db_path] + [p for p in _as_list(
        settings.get("profiling_databases")) if os.path.abspath(p)
        != os.path.abspath(db_path)]
    wells, features = _read_well_profiles(databases, report=report)
    plate_map = str(settings.get("profiling_metadata") or "").strip()
    if plate_map:
        wells, _ = _annotate_profiles(
            wells, read_table(plate_map, report=None), report=report)
    group_columns = _as_list(settings.get("profiling_treatment_column")
                             or "columnID")
    phenotype = str(settings.get("profiling_phenotype_column") or "").strip()
    normalization = str(settings.get("profiling_normalization")
                        or "mad_robustize")
    controls = _as_list(settings.get("profiling_negative_control"))
    percentiles = None
    if (normalization.strip().lower() == "ljosa_percentile" and controls
            and group_columns[0] in wells.columns):
        percentiles = _reference_object_percentiles(
            databases, wells,
            wells[group_columns[0]].astype(str).isin(controls))
    result = _profile_wells(
        wells, features, group_columns=group_columns,
        negative_controls=controls, normalization=normalization,
        feature_selection=(
            ("coarse_granularity", *_PROFILE_DEFAULT_SELECTIONS)
            if settings.get("profiling_feature_selection") is None
            else _as_list(settings.get("profiling_feature_selection"))),
        correlation_threshold=float(
            settings.get("profiling_correlation_threshold", 0.9)),
        na_cutoff=float(settings.get("profiling_na_cutoff", 0.05)),
        outlier_cutoff=float(settings.get("profiling_outlier_cutoff", 500.0)),
        min_variance=float(settings.get("profiling_min_variance", 1e-6)),
        phenotype_column=phenotype or None,
        tvn_epsilon=float(1e-6 if settings.get("profiling_tvn_epsilon") is None
                          else settings["profiling_tvn_epsilon"]),
        reference_percentiles=percentiles, report=report)
    out_dir = os.path.join(os.path.dirname(os.path.abspath(db_path)),
                           "profiles")
    written = _write_profiles(result, out_dir, db_path=db_path,
                              figures=True)
    return result, written


_SURVIVAL_ENGINES = ('lifelines', 'builtin')


def _survival_engine(engine=None):
    """The engine the time-to-event estimators run on.

    ``lifelines`` when it can be imported, because it is the reference the
    built-in estimators are checked against; otherwise ``builtin``: the
    Kaplan-Meier and log-rank estimators here and statsmodels' Cox
    regression with Efron ties. The two agree to the precision the tests
    pin, so a table does not depend on which one ran.

    :param engine: ``'lifelines'``, ``'builtin'`` or None for the first
        available.
    :returns: the engine name.
    :raises ImportError: ``'lifelines'`` asked for and not installed.
    :raises ValueError: an unknown engine.
    """
    from importlib.util import find_spec

    if engine not in (None, *_SURVIVAL_ENGINES):
        raise ValueError(f"unknown survival engine {engine!r}; expected one "
                         f"of {_SURVIVAL_ENGINES}")
    if engine == 'builtin':
        return engine
    if find_spec('lifelines') is None:
        if engine == 'lifelines':
            raise ImportError("the lifelines engine needs lifelines: "
                              "pip install lifelines")
        return 'builtin'
    return 'lifelines'


def _survival_arrays(durations, events):
    """Durations and event flags as validated arrays.

    :param durations: time to the event or to censoring, non-negative.
    :param events: truthy where the event was observed, falsy where the
        observation was censored.
    :returns: ``(durations, events)`` as float and bool arrays.
    :raises ValueError: mismatched lengths, no rows, or a missing or
        negative duration.
    """
    times = np.asarray(durations, dtype=float).ravel()
    observed = np.asarray(events).astype(bool).ravel()
    if times.shape != observed.shape:
        raise ValueError(f"{times.size} durations but {observed.size} "
                         f"event flags")
    if not times.size:
        raise ValueError("no observations to estimate survival from")
    if not np.all(np.isfinite(times)) or (times < 0).any():
        raise ValueError("durations must be finite and non-negative")
    return times, observed


def _kaplan_meier(durations, events, *, alpha=0.05, engine=None):
    """The Kaplan-Meier survival curve with its pointwise confidence band.

    The band is the exponential Greenwood interval, symmetric on the
    log(-log) scale so it stays between 0 and 1; lifelines and R's
    ``survfit(conf.type = "log-log")`` use the same. The timeline starts at
    0 and has one row per distinct duration, event or censoring.

    :param durations: time to the event or to censoring.
    :param events: truthy where the event was observed.
    :param alpha: one minus the band's coverage.
    :param engine: see :func:`_survival_engine`.
    :returns: a frame with ``time``, ``at_risk``, ``events``, ``censored``,
        ``survival``, ``ci_lower`` and ``ci_upper``.
    """
    times, observed = _survival_arrays(durations, events)
    if _survival_engine(engine) == 'lifelines':
        from lifelines import KaplanMeierFitter

        fitter = KaplanMeierFitter(alpha=alpha).fit(times, observed)
        table = fitter.event_table
        band = fitter.confidence_interval_survival_function_
        return pd.DataFrame({
            'time': table.index.to_numpy(dtype=float),
            'at_risk': table['at_risk'].to_numpy(dtype=int),
            'events': table['observed'].to_numpy(dtype=int),
            'censored': table['censored'].to_numpy(dtype=int),
            'survival': fitter.survival_function_.iloc[:, 0].to_numpy(),
            'ci_lower': band.iloc[:, 0].to_numpy(),
            'ci_upper': band.iloc[:, 1].to_numpy()})
    timeline = np.unique(np.concatenate([[0.0], times]))
    at_risk = times.size - np.searchsorted(np.sort(times), timeline,
                                           side='left')
    index = np.searchsorted(timeline, times)
    died = np.bincount(index[observed], minlength=timeline.size)
    censored = np.bincount(index[~observed], minlength=timeline.size)
    z = _NormalDist().inv_cdf(1.0 - alpha / 2.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        survival = np.cumprod(1.0 - died / at_risk)
        greenwood = np.cumsum(np.where(
            died > 0, died / (at_risk * (at_risk - died)), 0.0))
        log_s = np.log(survival)
        spread = z * np.sqrt(greenwood) / log_s
        lower = np.exp(-np.exp(np.log(-log_s) - spread))
        upper = np.exp(-np.exp(np.log(-log_s) + spread))
    flat = survival >= 1.0
    lower[flat] = 1.0
    upper[flat] = 1.0
    return pd.DataFrame({'time': timeline, 'at_risk': at_risk.astype(int),
                         'events': died.astype(int),
                         'censored': censored.astype(int),
                         'survival': survival, 'ci_lower': lower,
                         'ci_upper': upper})


def _first_time_at_or_below(times, values, level=0.5):
    """The first time a survival curve reaches ``level``, or NaN if never.

    :param times: the curve's timeline.
    :param values: the curve, or one of its bands, on that timeline.
    :param level: the survival level asked about. A curve within 1e-9 of
        it counts as there: a product of Kaplan-Meier factors that is one
        half exactly on paper comes out as 0.5000000000000001 in floating
        point, and the median must not move to the next event for that.
    :returns: the time as a float.
    """
    hit = np.flatnonzero(np.asarray(values, dtype=float) <= level + 1e-9)
    return (float(np.asarray(times, dtype=float)[hit[0]]) if hit.size
            else np.nan)


def _median_survival(curve):
    """The median time to event of a Kaplan-Meier curve and its interval.

    The median is the first time the curve is at or below one half; the
    interval runs from where the lower band reaches one half to where the
    upper band does, the Brookmeyer-Crowley construction lifelines reports.
    A curve that never falls to one half has no median: it and any
    unreached bound are NaN.

    :param curve: a frame from :func:`_kaplan_meier`.
    :returns: ``(median, lower, upper)``.
    """
    times = curve['time']
    return (_first_time_at_or_below(times, curve['survival']),
            _first_time_at_or_below(times, curve['ci_lower']),
            _first_time_at_or_below(times, curve['ci_upper']))


def _logrank(durations, events, groups, *, engine=None):
    """The log-rank test that the groups share one survival curve.

    With k groups the statistic is the k-sample Mantel-Haenszel chi-square
    on k - 1 degrees of freedom, comparing observed with expected events at
    every event time, all times weighted equally; with two groups it is the
    ordinary log-rank test.

    :param durations: time to the event or to censoring.
    :param events: truthy where the event was observed.
    :param groups: the group of each observation.
    :param engine: see :func:`_survival_engine`.
    :returns: a dict with ``statistic``, ``df``, ``p_value``, ``groups``
        and, keyed by group, ``observed`` and ``expected`` events.
    :raises ValueError: fewer than two groups.
    """
    from scipy.stats import chi2

    times, observed = _survival_arrays(durations, events)
    labels = np.asarray(groups, dtype=object).ravel()
    if labels.shape != times.shape:
        raise ValueError(f"{times.size} durations but {labels.size} groups")
    names = sorted(pd.unique(labels), key=str)
    if len(names) < 2:
        raise ValueError("the log-rank test needs at least two groups")
    member = np.stack([labels == name for name in names])
    k = len(names)
    obs = np.zeros(k)
    exp = np.zeros(k)
    cov = np.zeros((k, k))
    for t in np.unique(times[observed]):
        risk = member[:, times >= t].sum(axis=1).astype(float)
        dead = member[:, (times == t) & observed].sum(axis=1).astype(float)
        n, d = risk.sum(), dead.sum()
        obs += dead
        exp += d * risk / n
        if n > 1:
            share = risk / n
            cov += (d * (n - d) / (n - 1)) * (np.diag(share)
                                              - np.outer(share, share))
    if _survival_engine(engine) == 'lifelines':
        from lifelines.statistics import multivariate_logrank_test

        result = multivariate_logrank_test(times, labels, observed)
        statistic, p_value = float(result.test_statistic), float(
            result.p_value)
    else:
        diff = (obs - exp)[:-1]
        statistic = float(diff @ np.linalg.pinv(cov[:-1, :-1]) @ diff)
        p_value = float(chi2.sf(statistic, k - 1))
    return {'statistic': statistic, 'df': k - 1, 'p_value': p_value,
            'groups': tuple(names),
            'observed': dict(zip(names, obs.tolist())),
            'expected': dict(zip(names, exp.tolist()))}


def _cox_regression(frame, duration, event, covariates, *, alpha=0.05,
                    engine=None):
    """A Cox proportional-hazards fit with Efron's handling of ties.

    :param frame: one row per observation.
    :param duration: the column holding the time to event or censoring.
    :param event: the column flagging an observed event.
    :param covariates: the numeric columns to regress on; a condition
        arrives already coded as 0/1 indicator columns.
    :param alpha: one minus the coverage of the hazard-ratio intervals.
    :param engine: see :func:`_survival_engine`.
    :returns: ``(coefficients, model)``: a frame with one row per covariate
        (``covariate``, ``coef``, ``hazard_ratio``, ``se``, ``hr_lower``,
        ``hr_upper``, ``z``, ``p_value``) and a dict with ``n``,
        ``events``, ``log_likelihood``, the likelihood-ratio test against
        the model without covariates (``lr_statistic``, ``lr_df``,
        ``lr_p_value``) and the ``engine``.
    :raises ValueError: no covariates, or a covariate that is missing or
        not finite on some row.
    """
    from scipy.stats import chi2, norm

    covariates = list(covariates)
    if not covariates:
        raise ValueError("a Cox model needs at least one covariate")
    data = frame[[duration, event, *covariates]].astype(float)
    if not np.all(np.isfinite(data.to_numpy())):
        raise ValueError("Cox covariates must be finite on every row; drop "
                         "or fill the rows that are not")
    times, observed = _survival_arrays(data[duration], data[event])
    engine = _survival_engine(engine)
    if engine == 'lifelines':
        from lifelines import CoxPHFitter

        fitter = CoxPHFitter(alpha=alpha).fit(data, duration, event)
        summary = fitter.summary.loc[covariates]
        coef = summary['coef'].to_numpy(dtype=float)
        se = summary['se(coef)'].to_numpy(dtype=float)
        loglik = float(fitter.log_likelihood_)
        lr_statistic = float(
            fitter.log_likelihood_ratio_test().test_statistic)
    else:
        from statsmodels.duration.hazard_regression import PHReg

        model = PHReg(times, data[covariates].to_numpy(), status=observed,
                      ties='efron')
        with _warnings.catch_warnings():
            _warnings.simplefilter('ignore')
            fitted = model.fit(method='newton', maxiter=200, gtol=1e-10)
        coef = np.asarray(fitted.params, dtype=float)
        se = np.asarray(fitted.bse, dtype=float)
        loglik = float(model.loglike(coef))
        lr_statistic = float(2.0 * (loglik - model.loglike(
            np.zeros(len(covariates)))))
    z = _NormalDist().inv_cdf(1.0 - alpha / 2.0)
    zscore = coef / se
    table = pd.DataFrame({
        'covariate': covariates, 'coef': coef, 'hazard_ratio': np.exp(coef),
        'se': se, 'hr_lower': np.exp(coef - z * se),
        'hr_upper': np.exp(coef + z * se), 'z': zscore,
        'p_value': 2.0 * norm.sf(np.abs(zscore))})
    return table, {'n': int(times.size), 'events': int(observed.sum()),
                   'log_likelihood': loglik, 'lr_statistic': lr_statistic,
                   'lr_df': len(covariates),
                   'lr_p_value': float(chi2.sf(lr_statistic,
                                               len(covariates))),
                   'engine': engine}


_NESTED_LEVELS = ('replicate', 'replicate_condition', 'well', 'field', 'cell')

#: Readouts the arrayed planner models: a per-cell measurement analysed on its
#: own scale, a per-cell 0/1 call whose mean is a proportion, and a per-cell
#: count whose variance grows with its mean.
_ARRAYED_READOUTS = ('continuous', 'proportion', 'count')


def _pooled_variance(values: pd.Series, groups) -> Tuple[float, int]:
    """Pool the within-group sample variance of ``values`` over ``groups``.

    Groups with a single member carry no information and are skipped.

    :param values: the numbers.
    :param groups: grouping keys aligned with ``values``.
    :returns: ``(variance, degrees of freedom)``; ``(nan, 0)`` when no group
        has two members.
    """
    grouped = values.groupby(groups, sort=False)
    counts = grouped.count()
    variances = grouped.var(ddof=1)
    keep = counts > 1
    dof = int((counts[keep] - 1).sum())
    if dof == 0:
        return float('nan'), 0
    return float(((counts[keep] - 1) * variances[keep]).sum() / dof), dof


def _additive_residual_variance(means: pd.Series, rows: pd.Series,
                                columns: pd.Series) -> Tuple[float, int]:
    """Residual mean square of a two-way additive fit without replication.

    Fits ``mean ~ row + column`` by least squares to one value per
    (replicate, condition) cell, keeping only replicates seen under at
    least two conditions, and returns the residual variance: what the
    replicate-by-condition interaction and the noise below it add.

    :param means: one value per (replicate, condition) cell.
    :param rows: the replicate of each value.
    :param columns: the condition of each value.
    :returns: ``(residual mean square, residual degrees of freedom)``;
        ``(nan, 0)`` when the fit leaves no residual degrees of freedom.
    """
    frame = pd.DataFrame({'y': np.asarray(means, dtype=float),
                          'r': np.asarray(rows), 'c': np.asarray(columns)})
    seen = frame.groupby('r')['c'].transform('nunique')
    frame = frame[seen >= 2]
    if frame.empty:
        return float('nan'), 0
    design = pd.get_dummies(frame[['r', 'c']].astype(str), drop_first=True,
                            dtype=float)
    design.insert(0, 'intercept', 1.0)
    x = design.to_numpy()
    rank = int(np.linalg.matrix_rank(x))
    dof = len(frame) - rank
    if dof <= 0:
        return float('nan'), 0
    coef, *_ = np.linalg.lstsq(x, frame['y'].to_numpy(), rcond=None)
    residual = frame['y'].to_numpy() - x @ coef
    return float(residual @ residual / dof), dof


def _nested_variance_components(frame: pd.DataFrame, value: str, *,
                                well: str = 'prc', field: str = 'fieldID',
                                replicate: Optional[str] = None,
                                condition: Optional[str] = None
                                ) -> Dict[str, Any]:
    """Split a pilot plate's per-cell variance into nested components.

    Cells sit in fields, fields in wells and wells in biological replicates.
    Each level's variance is estimated by the method of moments: the pooled
    variance of that level's unweighted means within the level above, minus
    the share the levels below contribute to those means. Estimates below
    zero are set to zero. Unbiased for balanced pilots and close for mildly
    unbalanced ones. When ``condition`` is given every level is pooled
    within conditions, so treatment differences do not inflate the
    components.

    With both ``replicate`` and ``condition`` the replicate-by-condition
    interaction (how much the treatment effect itself moves from replicate
    to replicate) is estimated from the residual of a two-way additive fit
    to the replicate-by-condition means, and taken out of the replicate
    component. Without both it is not estimated: it is then folded into the
    replicate component, or absent from a one-replicate pilot.

    Proportion readouts (one 0 or 1 per cell) and count readouts use the
    same split on the measurement's own scale; the planner then models how
    their cell-level variance changes with the mean.

    :param frame: one row per cell.
    :param value: the per-cell measurement column.
    :param well: the column naming the well, unique across plates.
    :param field: the column naming the field within its well.
    :param replicate: the column naming the biological replicate, or None
        when the pilot has one; the replicate component is then not
        estimated and reported as NaN.
    :param condition: an optional treatment column to pool within.
    :returns: a dict with ``replicate``, ``replicate_condition``, ``well``,
        ``field`` and ``cell`` variances, ``mean``, ``cells_per_field``,
        ``cells_per_field_effective`` (the harmonic mean, which sets how
        much cells average out when fields hold unequal numbers),
        ``fields_per_well``, ``wells_per_replicate``, ``n_replicates``,
        ``n_conditions``, ``n_wells``, ``n_cells`` and ``estimated`` (level
        -> whether the pilot could estimate it).
    :raises KeyError: when a named column is missing.
    :raises ValueError: when no finite values remain.
    """
    columns = list(dict.fromkeys(
        c for c in (value, well, field, replicate, condition) if c))
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise KeyError(f'columns not in the table: {missing}')
    data = frame[columns].copy()
    data[value] = pd.to_numeric(data[value], errors='coerce')
    data = data[np.isfinite(data[value])]
    if data.empty:
        raise ValueError(f'no finite values in {value!r}')
    top = [condition] if condition else []
    rep = top + ([replicate] if replicate else [])
    well_key = rep + [well]
    field_key = well_key + [field]
    for name, key in (('_c', top), ('_r', rep), ('_w', well_key),
                      ('_f', field_key)):
        data[name] = (data[key].astype(str).agg('|'.join, axis=1)
                      if key else '')
    data['_rid'] = data[replicate].astype(str) if replicate else ''

    cell_var, _ = _pooled_variance(data[value], data['_f'])
    fields = data.groupby('_f', sort=False).agg(
        mean=(value, 'mean'), n=(value, 'size'), w=('_w', 'first'),
        r=('_r', 'first'), c=('_c', 'first'), rid=('_rid', 'first'))
    fields['q'] = (0.0 if not np.isfinite(cell_var) else cell_var) / fields['n']
    field_obs, _ = _pooled_variance(fields['mean'], fields['w'])
    field_var = (max(0.0, field_obs - float(fields['q'].mean()))
                 if np.isfinite(field_obs) else float('nan'))
    below_field = 0.0 if not np.isfinite(field_var) else field_var

    wells = fields.groupby('w', sort=False).agg(
        mean=('mean', 'mean'), k=('mean', 'size'), qsum=('q', 'sum'),
        r=('r', 'first'), c=('c', 'first'), rid=('rid', 'first'))
    wells['q'] = below_field / wells['k'] + wells['qsum'] / wells['k'] ** 2
    well_obs, _ = _pooled_variance(wells['mean'], wells['r'])
    well_var = (max(0.0, well_obs - float(wells['q'].mean()))
                if np.isfinite(well_obs) else float('nan'))
    below_well = 0.0 if not np.isfinite(well_var) else well_var

    rep_var = float('nan')
    rc_var = float('nan')
    reps = wells.groupby('r', sort=False).agg(
        mean=('mean', 'mean'), k=('mean', 'size'), qsum=('q', 'sum'),
        c=('c', 'first'), rid=('rid', 'first'))
    if replicate:
        reps['q'] = below_well / reps['k'] + reps['qsum'] / reps['k'] ** 2
        noise = float(reps['q'].mean())
        if condition:
            resid, _ = _additive_residual_variance(reps['mean'], reps['rid'],
                                                   reps['c'])
            if np.isfinite(resid):
                rc_var = max(0.0, resid - noise)
        rep_obs, _ = _pooled_variance(reps['mean'], reps['c'])
        if np.isfinite(rep_obs):
            rep_var = max(0.0, rep_obs - noise
                          - (rc_var if np.isfinite(rc_var) else 0.0))
    components = {'replicate': rep_var, 'replicate_condition': rc_var,
                  'well': well_var, 'field': field_var, 'cell': cell_var}
    return {
        **components,
        'mean': float(data[value].mean()),
        'cells_per_field': float(fields['n'].mean()),
        'cells_per_field_effective': float(1.0 / (1.0 / fields['n']).mean()),
        'fields_per_well': float(wells['k'].mean()),
        'wells_per_replicate': float(reps['k'].mean()),
        'n_replicates': (int(data['_rid'].nunique()) if replicate else 1),
        'n_conditions': (int(data['_c'].nunique()) if condition else 1),
        'n_wells': int(len(wells)),
        'n_cells': int(len(data)),
        'estimated': {k: bool(np.isfinite(v)) for k, v in components.items()},
    }


def _component(components: Dict[str, Any], level: str) -> float:
    """One variance component, with an unestimated level counted as zero."""
    value = components.get(level, 0.0)
    value = float(0.0 if value is None else value)
    return value if np.isfinite(value) else 0.0


def _default_cells(components: Dict[str, Any]) -> float:
    """Cells per field the planner assumes when none is given.

    The pilot's harmonic mean of cells per field when known: an unweighted
    average of fields holding ``n`` cells each has cell variance
    ``cell * mean(1 / n)``, so sparse fields weigh more than the plain mean
    suggests. Otherwise the plain mean, and 1 when neither is known.
    """
    for key in ('cells_per_field_effective', 'cells_per_field'):
        value = components.get(key)
        if value is not None and np.isfinite(float(value)) and value > 0:
            return float(value)
    return 1.0


def _upper_variance(components: Dict[str, Any]) -> float:
    """Variance of a field's true mean: every component above the cell."""
    return sum(_component(components, k)
               for k in ('replicate', 'replicate_condition', 'well', 'field'))


def _count_dispersion(components: Dict[str, Any], baseline: float) -> float:
    """Cell variance over the mean of a count readout, at least Poisson's 1."""
    return max(1.0, _component(components, 'cell') / baseline)


def _condition_cell_variances(components: Dict[str, Any], effect: float,
                              readout: str = 'continuous',
                              baseline: Optional[float] = None
                              ) -> Tuple[float, float]:
    """Cell-level variance in the control and the treated condition.

    ``continuous`` keeps the pilot's cell variance in both. ``proportion``
    takes each cell as 0 or 1: its variance within a field is the binomial
    ``p (1 - p)`` less the spread of the field proportions above it, with
    ``p`` the baseline in the control and ``baseline + effect`` in the
    treated condition. ``count`` takes cells as counts overdispersed by the
    pilot's ratio of cell variance to mean (at least 1, Poisson), so the
    variance scales with ``baseline`` and ``baseline + effect``.

    :param components: variance components.
    :param effect: the signed change of the treated condition's mean.
    :param readout: one of :data:`_ARRAYED_READOUTS`.
    :param baseline: the control mean; the pilot's mean when None.
    :returns: ``(control cell variance, treated cell variance)``.
    :raises ValueError: for an unknown readout or a mean outside the
        readout's range.
    """
    if readout not in _ARRAYED_READOUTS:
        raise ValueError(f'unknown readout {readout!r}; '
                         f'use one of {_ARRAYED_READOUTS}')
    cell = _component(components, 'cell')
    if readout == 'continuous':
        return cell, cell
    base = float(components.get('mean') if baseline is None else baseline)
    treated = base + float(effect)
    if readout == 'proportion':
        if not (0.0 < base < 1.0 and 0.0 <= treated <= 1.0):
            raise ValueError('a proportion readout needs a baseline between '
                             '0 and 1 and a treated proportion within 0-1')
        upper = _upper_variance(components)
        return (max(0.0, base * (1.0 - base) - upper),
                max(0.0, treated * (1.0 - treated) - upper))
    if not (base > 0.0 and treated >= 0.0):
        raise ValueError('a count readout needs a positive baseline and a '
                         'treated mean of at least 0')
    phi = _count_dispersion(components, base)
    return phi * base, phi * treated


def _replicate_mean_variance(components: Dict[str, Any], wells: int,
                             fields: int, cells: float, *,
                             paired: bool = False,
                             cell: Optional[float] = None) -> float:
    """Variance of one condition's mean within one biological replicate.

    That mean averages ``cells`` per field, ``fields`` per well and
    ``wells`` per condition. In a paired design both conditions share the
    replicate, so its component cancels from their difference and is left
    out here; the replicate-by-condition component never cancels.

    :param components: variance components.
    :param wells: wells per condition per replicate.
    :param fields: fields per well.
    :param cells: cells per field.
    :param paired: leave the shared replicate component out.
    :param cell: the cell-level variance to use instead of the pilot's.
    :returns: the variance.
    """
    cell_var = _component(components, 'cell') if cell is None else cell
    var = (_component(components, 'replicate_condition')
           + _component(components, 'well') / wells
           + _component(components, 'field') / (wells * fields)
           + cell_var / (wells * fields * cells))
    if not paired:
        var += _component(components, 'replicate')
    return var


def _arrayed_power(components: Dict[str, Any], effect: float, *,
                   replicates: int, wells: int, fields: int,
                   cells: Optional[float] = None, alpha: float = 0.05,
                   paired: bool = False, readout: str = 'continuous',
                   baseline: Optional[float] = None) -> float:
    """Power of a two-sided t-test on replicate means for two conditions.

    Each biological replicate contributes one mean per condition. Unpaired,
    the test is a two-sample t-test with ``2 * replicates - 2`` degrees of
    freedom; paired (both conditions on every replicate), a paired t-test
    with ``replicates - 1``. Power comes from the noncentral t distribution
    with noncentrality ``effect / sqrt((v0 + v1) / replicates)``, where
    ``v0`` and ``v1`` are the two conditions' replicate-mean variances;
    they differ only for proportion and count readouts, whose cell
    variance follows the mean (:func:`_condition_cell_variances`).

    :param components: variance components from
        :func:`_nested_variance_components`.
    :param effect: the difference between condition means to detect, in the
        measurement's units; signed for proportion and count readouts.
    :param replicates: biological replicates per condition.
    :param wells: wells per condition per replicate.
    :param fields: fields imaged per well.
    :param cells: cells per field; the pilot's harmonic mean when None.
    :param alpha: two-sided significance level.
    :param paired: analyse replicates as pairs.
    :param readout: ``continuous``, ``proportion`` or ``count``.
    :param baseline: the control mean for proportion and count readouts;
        the pilot's mean when None.
    :returns: the probability of a significant result, from 0 to 1.

    A noncentral T(df, ncp) reflected about zero is T(df, -ncp). The mirrored
    survival tail avoids SciPy's unstable negative-argument CDF at low degrees
    of freedom without dropping a legitimate small tail.
    """
    from scipy.stats import nct, t as student_t

    if cells is None:
        cells = _default_cells(components)
    replicates = int(replicates)
    if replicates < 2:
        return float('nan')
    cell0, cell1 = _condition_cell_variances(components, effect, readout,
                                             baseline)
    var = sum(_replicate_mean_variance(components, wells, fields, cells,
                                       paired=paired, cell=c)
              for c in (cell0, cell1))
    dof = replicates - 1 if paired else 2 * replicates - 2
    if var <= 0:
        return 1.0 if effect else alpha
    ncp = abs(float(effect)) / np.sqrt(var / replicates)
    crit = student_t.ppf(1.0 - alpha / 2.0, dof)
    with _warnings.catch_warnings():
        _warnings.simplefilter('ignore', RuntimeWarning)
        achieved = nct.sf(crit, dof, ncp) + nct.sf(crit, dof, -ncp)
    if not np.isfinite(achieved):
        raise ValueError('noncentral t power could not be computed reliably')
    return float(min(1.0, achieved))


def _plan_arrayed_design(components: Dict[str, Any], effect: float, *,
                         power: float = 0.8, alpha: float = 0.05,
                         cells: Optional[float] = None, paired: bool = False,
                         max_replicates: int = 12, max_wells: int = 12,
                         max_fields: int = 25,
                         costs: Tuple[float, float, float] = (20.0, 1.0, 0.1),
                         readout: str = 'continuous',
                         baseline: Optional[float] = None) -> pd.DataFrame:
    """Designs that reach the target power, cheapest first.

    For every wells-per-condition and fields-per-well pair the smallest
    number of biological replicates that reaches ``power`` is found. Cost
    per condition is ``replicates * (replicate + wells * (well + fields *
    field))`` in the units of ``costs``.

    :param components: variance components from
        :func:`_nested_variance_components`.
    :param effect: the difference between condition means to detect.
    :param power: the target power.
    :param alpha: two-sided significance level.
    :param cells: cells per field; the pilot's harmonic mean when None.
    :param paired: analyse replicates as pairs.
    :param max_replicates: largest replicate count considered.
    :param max_wells: largest wells-per-condition count considered.
    :param max_fields: largest fields-per-well count considered.
    :param costs: cost of one replicate, one well and one field.
    :param readout: ``continuous``, ``proportion`` or ``count``.
    :param baseline: the control mean for proportion and count readouts;
        the pilot's mean when None.
    :returns: one row per reachable design with ``replicates``, ``wells``,
        ``fields``, ``cells_per_field``, ``cells_per_condition``, ``power``
        and ``cost``, sorted by cost then total cells; empty when nothing
        within the limits reaches the target.
    :raises ValueError: for an unknown readout or an impossible mean.
    """
    if cells is None:
        cells = _default_cells(components)
    _condition_cell_variances(components, effect, readout, baseline)
    rep_cost, well_cost, field_cost = (float(c) for c in costs)
    rows = []
    for wells in range(1, int(max_wells) + 1):
        for fields in range(1, int(max_fields) + 1):
            for replicates in range(2, int(max_replicates) + 1):
                achieved = _arrayed_power(
                    components, effect, replicates=replicates, wells=wells,
                    fields=fields, cells=cells, alpha=alpha, paired=paired,
                    readout=readout, baseline=baseline)
                if achieved >= power:
                    rows.append({
                        'replicates': replicates, 'wells': wells,
                        'fields': fields, 'cells_per_field': cells,
                        'cells_per_condition':
                            replicates * wells * fields * cells,
                        'power': achieved,
                        'cost': replicates * (rep_cost + wells * (
                            well_cost + fields * field_cost))})
                    break
    columns = ['replicates', 'wells', 'fields', 'cells_per_field',
               'cells_per_condition', 'power', 'cost']
    if not rows:
        return pd.DataFrame(columns=columns)
    return (pd.DataFrame(rows, columns=columns)
            .sort_values(['cost', 'cells_per_condition'], kind='stable')
            .reset_index(drop=True))


def _simulated_field_means(rng, true_means: np.ndarray, cells: int,
                           readout: str, cell_sd: float,
                           dispersion: float) -> np.ndarray:
    """Draw the mean of ``cells`` cells in every field.

    ``continuous`` cells are normal around the field's true mean;
    ``proportion`` cells are 0/1 draws with the field's true mean (clipped
    to 0-1) as probability; ``count`` cells are Poisson, or negative
    binomial with variance ``dispersion`` times the mean, around the
    field's true mean clipped at 0. The sum of the cells is drawn directly,
    which has the same distribution as drawing each cell.

    :param rng: a numpy random generator.
    :param true_means: each field's true mean.
    :param cells: cells per field.
    :param readout: ``continuous``, ``proportion`` or ``count``.
    :param cell_sd: the cell standard deviation of a continuous readout.
    :param dispersion: variance over mean of a count readout, at least 1.
    :returns: the observed field means, shaped like ``true_means``.

    A negative binomial with n = lam / (phi - 1) and p = 1 / phi has mean lam
    and variance phi * lam; a sum over cells adds the n values.
    """
    if readout == 'continuous':
        return true_means + rng.normal(0.0, cell_sd / np.sqrt(cells),
                                       true_means.shape)
    if readout == 'proportion':
        return rng.binomial(cells, np.clip(true_means, 0.0, 1.0)) / cells
    lam = np.clip(true_means, 0.0, None)
    if dispersion <= 1.0 + 1e-9:
        return rng.poisson(cells * lam) / cells
    n = np.maximum(cells * lam / (dispersion - 1.0), 1e-12)
    draws = rng.negative_binomial(n, 1.0 / dispersion)
    return np.where(lam > 0, draws, 0) / cells


def _simulate_arrayed_power(components: Dict[str, Any], effect: float, *,
                            replicates: int, wells: int, fields: int,
                            cells: Optional[float] = None,
                            alpha: float = 0.05, paired: bool = False,
                            n_sim: int = 1000, seed: int = 0,
                            chunk_cells: int = 4_000_000,
                            readout: str = 'continuous',
                            baseline: Optional[float] = None) -> float:
    """Estimate the same power by simulating whole experiments.

    Every simulated experiment draws replicate, replicate-by-condition,
    well and field effects from normal distributions with the given
    variances, draws each field's cells around the resulting true mean
    (normal, 0/1 or count, see :func:`_simulated_field_means`), averages
    fields to wells and wells to one mean per condition per replicate, and
    runs the same t-test on those means as :func:`_arrayed_power` assumes.
    Replicate effects are shared by both conditions when ``paired`` and
    drawn separately otherwise; replicate-by-condition effects are always
    drawn separately.

    :param components: variance components.
    :param effect: the true difference between condition means.
    :param replicates: biological replicates per condition.
    :param wells: wells per condition per replicate.
    :param fields: fields per well.
    :param cells: cells per field, rounded to a whole number; the pilot's
        harmonic mean when None.
    :param alpha: two-sided significance level.
    :param paired: share replicate effects and use a paired test.
    :param n_sim: simulated experiments.
    :param seed: random seed.
    :param chunk_cells: simulated fields held in memory at once.
    :param readout: ``continuous``, ``proportion`` or ``count``.
    :param baseline: the control mean for proportion and count readouts;
        the pilot's mean when None.
    :returns: the fraction of simulated experiments that were significant.
    """
    from scipy.stats import ttest_ind, ttest_rel

    _condition_cell_variances(components, effect, readout, baseline)
    if cells is None:
        cells = _default_cells(components)
    cells = max(1, int(round(cells)))
    sd = {k: np.sqrt(_component(components, k)) for k in _NESTED_LEVELS}
    base = float(components.get('mean', 0.0) if baseline is None
                 else baseline)
    if readout == 'continuous':
        base = 0.0
    dispersion = (_count_dispersion(components, base)
                  if readout == 'count' else 1.0)
    rng = np.random.default_rng(seed)
    per_sim = 2 * replicates * wells * fields
    step = max(1, int(chunk_cells) // per_sim)
    hits = 0
    done = 0
    shift = np.array([base, base + float(effect)])[None, :, None]
    while done < n_sim:
        n = min(step, n_sim - done)
        rep = rng.normal(0.0, sd['replicate'],
                         (n, 1 if paired else 2, replicates))
        rep = np.broadcast_to(rep, (n, 2, replicates))
        top = (rep + shift
               + rng.normal(0.0, sd['replicate_condition'],
                            (n, 2, replicates)))
        well = top[..., None] + rng.normal(0.0, sd['well'],
                                           (n, 2, replicates, wells))
        truth = well[..., None] + rng.normal(
            0.0, sd['field'], (n, 2, replicates, wells, fields))
        field_means = _simulated_field_means(rng, truth, cells, readout,
                                             sd['cell'], dispersion)
        means = field_means.mean(axis=-1).mean(axis=-1)
        with _warnings.catch_warnings():
            _warnings.simplefilter('ignore', RuntimeWarning)
            if paired:
                p = ttest_rel(means[:, 1], means[:, 0], axis=1).pvalue
            else:
                p = ttest_ind(means[:, 1], means[:, 0], axis=1).pvalue
        hits += int(np.count_nonzero(p < alpha))
        done += n
    return hits / float(n_sim)


def _resample_arrayed_power(frame: pd.DataFrame, value: str,
                            effect: float, *, replicates: int, wells: int,
                            fields: int, well: str = 'prc',
                            field: str = 'fieldID', replicate: str = 'plateID',
                            alpha: float = 0.05, paired: bool = False,
                            readout: str = 'continuous', n_sim: int = 1000,
                            seed: int = 0, chunk_fields: int = 2_000_000,
                            replace: bool = False) -> float:
    """Power of a design by resampling a real pilot instead of a model.

    A check on :func:`_arrayed_power` that assumes nothing about the shape
    of the pilot's distributions. Each simulated experiment draws, per
    replicate, a pilot replicate for each condition (with replacement; the
    same one for both conditions when ``paired``), ``wells`` distinct wells
    per condition from it (never a well both conditions use) and
    ``fields`` distinct whole fields from each well; only wells with at
    least ``fields`` fields are drawn from. Fields keep their own cells, so
    the real spread of cells per field is kept too.

    Neither way of resampling a finite pilot is exact, and the two bracket
    the truth: drawing distinct wells and fields (the default) leaves out
    the variation of wells and fields the pilot never had, so it is
    optimistic, most of all when a design uses most of a well's fields;
    drawing them with replacement (``replace=True``) counts each pilot
    field's own noise once for the pilot and again for every repeat, so it
    is pessimistic.

    The treated condition is then shifted by ``effect``: added to a
    continuous readout, cells turned 0 to 1 at random (1 to 0 for a
    negative effect) at the rate that moves a proportion by ``effect``, or
    Poisson extra counts averaging ``effect`` per cell (a negative effect
    removes each count at the matching rate). The same t-test as the
    planner runs on the replicate means of the unweighted field means. The
    pilot should hold one condition, such as the controls.

    :param frame: one row per pilot cell.
    :param value: the per-cell measurement column.
    :param effect: the change of the treated condition's mean.
    :param replicates: biological replicates per condition.
    :param wells: wells per condition per replicate.
    :param fields: fields per well.
    :param well: the column naming the well.
    :param field: the column naming the field within its well.
    :param replicate: the column naming the biological replicate.
    :param alpha: two-sided significance level.
    :param paired: draw both conditions from the same replicates and use a
        paired test.
    :param readout: ``continuous``, ``proportion`` or ``count``.
    :param n_sim: simulated experiments.
    :param seed: random seed.
    :param chunk_fields: simulated fields held in memory at once.
    :param replace: draw wells and fields with replacement.
    :returns: the fraction of simulated experiments that were significant.
    :raises ValueError: for an unknown readout, or when (without
        replacement) a pilot replicate has fewer than ``2 * wells`` wells
        with ``fields`` fields.

    Wells are ordered by replicate: the k-th well of replicate r sits at
    rep_first[r] + k in a random order drawn per resample, and distinct fields
    are drawn within each chosen well.
    """
    from scipy.stats import ttest_ind, ttest_rel

    if readout not in _ARRAYED_READOUTS:
        raise ValueError(f'unknown readout {readout!r}; '
                         f'use one of {_ARRAYED_READOUTS}')
    data = frame[[value, well, field, replicate]].copy()
    data[value] = pd.to_numeric(data[value], errors='coerce')
    data = data[np.isfinite(data[value])]
    level_mean = float(data[value].mean())
    per_field = (data.groupby([replicate, well, field], sort=True)[value]
                 .agg(['size', 'sum']).reset_index())
    per_field['k'] = per_field.groupby([replicate, well])['size'].transform(
        'size')
    if not replace:
        per_field = per_field[per_field['k'] >= fields].reset_index(
            drop=True)
    size = per_field['size'].to_numpy(dtype=float)
    total = per_field['sum'].to_numpy(dtype=float)
    heads = per_field.drop_duplicates([replicate, well])
    well_start = heads.index.to_numpy()
    well_len = heads['k'].to_numpy()
    well_rep = heads[replicate].astype(str).to_numpy()
    rep_names, well_rep = np.unique(well_rep, return_inverse=True)
    per_rep = np.bincount(well_rep, minlength=len(rep_names))
    if len(rep_names) == 0 or (not replace and per_rep.min() < 2 * wells):
        raise ValueError(
            f'every pilot replicate needs {2 * wells} wells with at least '
            f'{fields} fields; the fewest has '
            f'{int(per_rep.min()) if len(per_rep) else 0}')
    rep_first = np.r_[0, np.cumsum(per_rep)[:-1]]
    n_wells = len(well_start)
    k_max = int(well_len.max())

    rng = np.random.default_rng(seed)
    per_sim = 2 * replicates * wells * max(fields, k_max)
    step = max(1, int(chunk_fields) // per_sim)
    hits = done = 0
    while done < n_sim:
        n = min(step, n_sim - done)
        reps = rng.integers(0, len(rep_names),
                            (n, 1 if paired else 2, replicates))
        reps = np.broadcast_to(reps, (n, 2, replicates))
        if replace:
            chosen = rep_first[reps][..., None] + (
                rng.random((n, 2, replicates, wells))
                * per_rep[reps][..., None]).astype(np.int64)
            order = np.argsort(well_rep, kind='stable')
            chosen = order[chosen]
            pick = (rng.random(chosen.shape + (fields,))
                    * well_len[chosen][..., None]).astype(np.int64)
        else:
            order = np.argsort(
                well_rep + rng.random((n, replicates, n_wells)), axis=-1,
                kind='stable')
            rank = (np.arange(wells)[None, None, None, :]
                    + np.array([0, wells])[None, :, None, None])
            slot = rep_first[reps][..., None] + rank
            chosen = np.take_along_axis(
                np.broadcast_to(order[:, None], (n, 2, replicates, n_wells)),
                slot, axis=-1)
            u = rng.random(chosen.shape + (k_max,))
            u[np.arange(k_max) >= well_len[chosen][..., None]] = np.inf
            pick = np.argsort(u, axis=-1)[..., :fields]
        f = well_start[chosen][..., None] + pick
        cells, sums = size[f], total[f].copy()
        treated = sums[:, 1]
        if readout == 'continuous':
            treated += effect * cells[:, 1]
        elif readout == 'proportion':
            ones = np.round(treated).astype(np.int64)
            zeros = np.round(cells[:, 1]).astype(np.int64) - ones
            if effect >= 0:
                rate = min(1.0, effect / max(1e-12, 1.0 - level_mean))
                treated += rng.binomial(zeros, rate)
            else:
                rate = min(1.0, -effect / max(1e-12, level_mean))
                treated -= rng.binomial(ones, rate)
        elif effect >= 0:
            treated += rng.poisson(effect * cells[:, 1])
        else:
            keep = max(0.0, 1.0 + effect / max(1e-12, level_mean))
            treated[...] = rng.binomial(
                np.round(treated).astype(np.int64), keep)
        means = (sums / cells).mean(axis=(-1, -2))
        with _warnings.catch_warnings():
            _warnings.simplefilter('ignore', RuntimeWarning)
            if paired:
                p = ttest_rel(means[:, 1], means[:, 0], axis=1).pvalue
            else:
                p = ttest_ind(means[:, 1], means[:, 0], axis=1).pvalue
        hits += int(np.count_nonzero(p < alpha))
        done += n
    return hits / float(n_sim)


_ANOMALY_METHODS = ("mahalanobis", "knn", "iforest", "gmm")
_ANOMALY_METHOD_LABELS = {
    "mahalanobis": "Robust Mahalanobis",
    "knn": "k-nearest-neighbour distance",
    "iforest": "Isolation forest",
    "gmm": "Gaussian mixture density",
}
_ANOMALY_ID_COLUMNS = ("prcfo", "prcf", "object_label", "cell_id", "objectID",
                       "label", "png_path")
_ANOMALY_MIN_CONTROLS = 20
_ANOMALY_REVIEW_LIMIT = 24


@dataclass
class _AnomalyResult:
    """Every object and every well scored for how unlike the negative
    control it is.

    ``cells`` has one row per object: ``plateID``, ``well``, ``role``,
    ``score`` (the larger of the object's control percentiles inside and
    off the controls' principal subspace; larger is less like the
    controls), ``control_percentile``
    (the share of control objects scoring lower), ``outlier`` (beyond the
    controls' ``quantile``), ``pc1``/``pc2`` (the first two principal
    components of the control population) and ``source_row`` (the row of
    the input table), plus whichever identity columns the input carried.
    ``wells`` has one row per well: ``n``, ``mean_percentile`` (the mean
    control percentile of its objects, 0.5 for a control-like well),
    ``median_score``,
    ``outlier_fraction``, ``enrichment`` (outlier fraction over the rate
    expected in controls), ``anomaly_z`` (robust z of the median score
    against the control wells), ``known_hit`` and ``rank`` (non-control
    wells by ``mean_percentile``, most unlike the controls first).
    """

    cells: pd.DataFrame
    wells: pd.DataFrame
    method: str
    features: Tuple[str, ...]
    quantile: float
    threshold: float
    n_reference: int
    auroc: Optional[float] = None
    cell_auroc: Optional[float] = None

    def ranked_wells(self) -> pd.DataFrame:
        """The non-control wells, most unlike the controls first."""
        ranked = self.wells[self.wells["rank"].notna()]
        return ranked.sort_values("rank").reset_index(drop=True)

    def top_outliers(self, n: int = _ANOMALY_REVIEW_LIMIT) -> pd.DataFrame:
        """The ``n`` highest-scoring objects outside the negative control."""
        others = self.cells[self.cells["role"] != ROLE_NEGATIVE]
        return (others.sort_values("score", ascending=False)
                .head(int(n)).reset_index(drop=True))

    def report(self) -> str:
        """A few plain sentences: reference, threshold, top well, AUROC."""
        label = _ANOMALY_METHOD_LABELS.get(self.method, self.method)
        lines = [
            f"{label} on {len(self.features)} feature(s), with "
            f"{self.n_reference} negative-control object(s) as reference; "
            f"{len(self.cells)} object(s) in {len(self.wells)} well(s).",
            f"An object is an outlier beyond the controls' "
            f"{self.quantile:.3g} quantile (score {self.threshold:.3g}), so "
            f"about {100 * (1 - self.quantile):.2g}% of control objects are "
            f"outliers by construction.",
        ]
        ranked = self.ranked_wells()
        if len(ranked):
            top = ranked.iloc[0]
            lines.append(
                f"Most unlike the controls: {top['plateID']} {top['well']}, "
                f"mean control percentile {top['mean_percentile']:.2f}, "
                f"{100 * top['outlier_fraction']:.1f}% outliers "
                f"({top['enrichment']:.2g}x the control rate).")
        if self.auroc is not None:
            hits = int(self.wells["known_hit"].sum())
            lines.append(
                f"Known hits against controls: well AUROC {self.auroc:.3f} "
                f"over {hits} hit well(s); object AUROC "
                f"{self.cell_auroc:.3f}.")
        return "\n".join(lines)


def _anomaly_features(frame: pd.DataFrame, exclude: Sequence[str]
                      ) -> List[str]:
    """Embedding columns when the table has them, else measurement features.

    :param frame: the per-object table.
    :param exclude: columns never used as features.
    :returns: the feature column names.
    """
    from .embeddings import EMBEDDING_PREFIX

    embedded = [str(c) for c in frame.columns
                if str(c).startswith(EMBEDDING_PREFIX)
                and pd.api.types.is_numeric_dtype(frame[c])]
    if embedded:
        return embedded
    return _profile_features(frame, exclude=exclude)


def _anomaly_detector(method: str, reference: np.ndarray, *,
                      neighbours: int, seed: int):
    """Fit a detector on control objects; return a scoring function.

    Every score is larger for an object less like the reference.

    :param method: one of ``_ANOMALY_METHODS``.
    :param reference: the control objects, one row each.
    :param neighbours: ``k`` of the k-nearest-neighbour distance.
    :param seed: random state of the randomised detectors.
    :returns: ``score(points) -> 1-D array``.
    """
    if method == "mahalanobis":
        from sklearn.covariance import MinCovDet

        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)
            model = MinCovDet(random_state=seed).fit(reference)
        return lambda points: np.sqrt(np.maximum(
            model.mahalanobis(points), 0.0))
    if method == "knn":
        from sklearn.neighbors import NearestNeighbors

        k = max(1, min(int(neighbours), len(reference) - 1))
        model = NearestNeighbors(n_neighbors=k).fit(reference)
        return lambda points: model.kneighbors(points)[0].mean(axis=1)
    if method == "iforest":
        from sklearn.ensemble import IsolationForest

        model = IsolationForest(n_estimators=200, random_state=seed)
        model.fit(reference)
        return lambda points: -model.score_samples(points)
    from sklearn.mixture import GaussianMixture

    parts = int(max(1, min(4, len(reference) // 100)))
    model = GaussianMixture(n_components=parts, covariance_type="full",
                            reg_covar=1e-3, random_state=seed)
    model.fit(reference)
    return lambda points: -model.score_samples(points)


def _anomaly_halves(control_index: np.ndarray, plates, rows, cols,
                    rng) -> Tuple[np.ndarray, np.ndarray]:
    """Split the control objects in two for cross-fitting, whole wells apart.

    Objects of one well share its image, focus and density, so a well split
    across both halves would let a model see a control's well-mates. Wells
    are dealt, largest first in random order, to the half with fewer
    objects. With a single control well, or when whole wells leave a half
    with fewer than two objects, the objects are split at random instead.

    :param control_index: row positions of the control objects.
    :param plates: plate of every row.
    :param rows: plate row of every row.
    :param cols: plate column of every row.
    :param rng: a numpy random generator.
    :returns: the two halves as sorted row positions.
    """
    keys = np.asarray([f"{plates[i]}|{rows[i]}|{cols[i]}"
                       for i in control_index], dtype=object)
    names, counts = np.unique(keys, return_counts=True)
    if len(names) >= 2:
        order = rng.permutation(len(names))
        order = order[np.argsort(-counts[order], kind="stable")]
        side = {}
        sizes = [0, 0]
        for position in order:
            half = 0 if sizes[0] <= sizes[1] else 1
            side[names[position]] = half
            sizes[half] += int(counts[position])
        first = np.asarray([side[k] == 0 for k in keys], dtype=bool)
        if min(sizes) >= 2:
            return (np.sort(control_index[first]),
                    np.sort(control_index[~first]))
    shuffled = rng.permutation(control_index)
    return (np.sort(shuffled[: len(shuffled) // 2]),
            np.sort(shuffled[len(shuffled) // 2:]))


def _auroc(positive: np.ndarray, negative: np.ndarray) -> Optional[float]:
    """Area under the ROC curve of ``positive`` scored above ``negative``.

    :returns: the AUROC, or ``None`` when either group is empty.
    """
    positive = np.asarray(positive, dtype=float)
    negative = np.asarray(negative, dtype=float)
    positive = positive[np.isfinite(positive)]
    negative = negative[np.isfinite(negative)]
    if not len(positive) or not len(negative):
        return None
    from scipy.stats import rankdata

    ranks = rankdata(np.concatenate([positive, negative]))
    total = ranks[:len(positive)].sum()
    n_pos, n_neg = len(positive), len(negative)
    return float((total - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _score_anomalies(frame: pd.DataFrame, *,
                     control_column: Optional[str] = None,
                     negative_levels=(), positive_levels=(),
                     negative_wells=None, known_hits=(),
                     plate_column: Optional[str] = None,
                     treatment_column: Optional[str] = None,
                     method: str = "mahalanobis",
                     features: Optional[Sequence[str]] = None,
                     quantile: float = 0.99, neighbours: int = 10,
                     components: int = 20, max_reference: int = 20000,
                     seed: int = 0) -> _AnomalyResult:
    """Score every object and well for how unlike the negative control it is.

    The negative-control objects are the model of normal. Features are
    centred on each plate's own controls (when a plate has enough of them)
    and scaled by the controls' median absolute deviation, so plate offsets
    are not mistaken for phenotypes; principal components fitted on the
    controls then set the space the detector works in. Embedding columns
    (``emb_...``) are used when the table has them, measurement features
    otherwise.

    Each object gets two scores: the detector's, inside the controls'
    principal subspace, and its distance off that subspace (the part of the
    object the controls' components cannot reconstruct), because a
    phenotype can change features the controls hardly vary in. The object's
    ``score`` is the larger of its two control percentiles, so it lies in
    [0, 1] and a control-like object sits near 0.5; ties between objects
    beyond every control are broken by their distances.

    The control objects are scored cross-fitted: the control wells are split
    in two (objects are split when there is a single control well), the
    principal components and a detector are fitted on each half and each
    half is scored by the other half's model, so a control is never scored
    by a model that saw it or its well-mates. Every other object gets the
    mean of the two models' scores. The outlier threshold is the
    ``quantile`` of the cross-fitted control scores, which makes the control
    outlier rate ``1 - quantile`` by construction and every well's
    ``enrichment`` a ratio to that rate.

    Wells are ranked by the mean control percentile of their objects
    (``mean_percentile``; 0.5 for a well like the controls), then by median
    score. The mean uses every object, so it separates wells more reliably
    than the outlier fraction when a well has a few dozen objects. Known
    hits (positive-control wells, and wells whose well name, ``prc``,
    treatment or control label is in ``known_hits``) give the AUROC of the
    ranking against the negative-control wells.

    All detectors are classical and run on the CPU: ``mahalanobis`` (a
    minimum-covariance-determinant robust Mahalanobis distance), ``knn``
    (mean distance to the ``neighbours`` nearest control objects),
    ``iforest`` (isolation forest) and ``gmm`` (negative log density under a
    Gaussian mixture).

    :param frame: per-object table with well positions (``prc``, a
        rowID/columnID pair or a ``well`` column).
    :param control_column: column holding the control labels.
    :param negative_levels: level(s) of ``control_column`` that are the
        negative control.
    :param positive_levels: level(s) that are the positive control; their
        wells count as known hits.
    :param negative_wells: well spec of the negative-control wells.
    :param known_hits: well names, ``prc`` values or labels of known hits.
    :param plate_column: column naming the plate; default the reader's.
    :param treatment_column: column naming what is in each well.
    :param method: one of ``mahalanobis``, ``knn``, ``iforest``, ``gmm``.
    :param features: feature columns; default embeddings or measurements.
    :param quantile: control quantile beyond which an object is an outlier.
    :param neighbours: ``k`` of the ``knn`` detector.
    :param components: most principal components kept.
    :param max_reference: most control objects the detectors are fitted on.
    :param seed: random state of subsampling and randomised detectors.
    :returns: the :class:`_AnomalyResult`.
    :raises HitScoringError: when the table cannot be scored.
    """
    from sklearn.decomposition import PCA

    from . import plate_qc, schema, well_spec

    if method not in _ANOMALY_METHODS:
        raise HitScoringError(
            f"method must be one of {', '.join(_ANOMALY_METHODS)}, "
            f"not {method!r}")
    if not 0.5 <= float(quantile) < 1.0:
        raise HitScoringError("quantile must be at least 0.5 and below 1")
    if frame is None or not len(frame):
        raise HitScoringError("the table is empty")
    for label, column in (("control", control_column),
                          ("treatment", treatment_column),
                          ("plate", plate_column)):
        if column and column not in frame.columns:
            raise HitScoringError(
                f"the {label} column {column!r} is not in the table")
    negative_levels = _levels(negative_levels)
    positive_levels = _levels(positive_levels)
    if (negative_levels or positive_levels) and not control_column:
        raise HitScoringError(
            "control levels are named but no control column to find them in")
    if not negative_levels and not negative_wells:
        raise HitScoringError("name the negative control to score against")
    try:
        located, _notes = plate_qc._identify_wells(frame)
    except ValueError as exc:
        raise HitScoringError(str(exc)) from exc
    if plate_column:
        located["plateID"] = frame[plate_column].astype(str).to_numpy()
    located["__source_row__"] = np.arange(len(located))
    rows = located["rowID"].map(plate_qc.parse_row_label)
    cols = located["columnID"].map(plate_qc.parse_column_label)
    keep = rows.notna() & cols.notna()
    located = located[keep.to_numpy()]
    if not len(located):
        raise HitScoringError("no row of the table sits in a readable well")
    rows = rows[keep].astype(int).to_numpy()
    cols = cols[keep].astype(int).to_numpy()
    plates = located["plateID"].astype(str).to_numpy()

    exclude = [c for c in (control_column, treatment_column, plate_column,
                           "rowID", "columnID", "row_index", "column_index")
               if c]
    names = (list(features) if features is not None
             else _anomaly_features(frame, exclude))
    missing = [c for c in names if c not in located.columns]
    if missing:
        raise HitScoringError(
            f"the table has no feature column {missing[0]!r}")
    if not names:
        raise HitScoringError("the table has no numeric feature to score")
    values = located[names].apply(pd.to_numeric, errors="coerce")
    values = values.to_numpy(dtype=float)

    negative = np.zeros(len(located), dtype=bool)
    positive = np.zeros(len(located), dtype=bool)
    if control_column:
        labels = located[control_column].astype(str).to_numpy()
        negative |= np.isin(labels, list(negative_levels))
        positive |= np.isin(labels, list(positive_levels))
    if negative_wells:
        layout = _layout_for(int(rows.max()), int(cols.max()))
        try:
            cells_spec = well_spec.parse(negative_wells, layout)
        except well_spec.WellSpecError as exc:
            raise HitScoringError(str(exc)) from exc
        negative |= np.asarray([(r, c) in cells_spec
                                for r, c in zip(rows, cols)], dtype=bool)
    positive &= ~negative
    if int(negative.sum()) < _ANOMALY_MIN_CONTROLS:
        raise HitScoringError(
            f"{int(negative.sum())} negative-control object(s); at least "
            f"{_ANOMALY_MIN_CONTROLS} are needed as the reference")

    control_values = values[negative]
    usable = np.isfinite(control_values).mean(axis=0) >= 0.5
    values, control_values = values[:, usable], control_values[:, usable]
    names = [n for n, ok in zip(names, usable) if ok]
    fill = np.nanmedian(control_values, axis=0)
    values = np.where(np.isfinite(values), values, fill[None, :])
    centred = values - fill[None, :]
    for plate in np.unique(plates):
        on_plate = plates == plate
        plate_controls = on_plate & negative
        if int(plate_controls.sum()) >= _ANOMALY_MIN_CONTROLS:
            centred[on_plate] = (values[on_plate]
                                 - np.median(values[plate_controls], axis=0))
    spread = _frame_scale(centred[negative], True, centre=0.0, skipna=False,
                          constant=MAD_SCALE_ROUNDED, zero_scale="sd")
    informative = spread > 0
    if not informative.any():
        raise HitScoringError(
            "every feature is constant across the negative control")
    names = [n for n, ok in zip(names, informative) if ok]
    scaled = centred[:, informative] / spread[informative][None, :]

    rng = np.random.default_rng(seed)
    control_index = np.flatnonzero(negative)
    if len(control_index) > int(max_reference):
        control_index = np.sort(rng.choice(control_index, int(max_reference),
                                           replace=False))
    view = PCA(n_components=int(min(2, scaled.shape[1])),
               random_state=seed).fit(scaled[control_index])
    embedded = view.transform(scaled)

    halves = _anomaly_halves(control_index, plates, rows, cols, rng)
    n_keep = int(max(1, min(int(components), scaled.shape[1],
                            min(len(h) for h in halves) - 1)))
    squared = np.einsum("ij,ij->i", scaled, scaled)
    inside, outside = [], []
    for half in halves:
        pca = PCA(n_components=n_keep, random_state=seed).fit(scaled[half])
        coords = pca.transform(scaled)
        detector = _anomaly_detector(method, coords[half],
                                     neighbours=neighbours, seed=seed)
        inside.append(detector(coords))
        mean = pca.mean_
        off = (squared - 2.0 * scaled @ mean + float(mean @ mean)
               - np.einsum("ij,ij->i", coords, coords))
        outside.append(np.sqrt(np.maximum(off, 0.0)))

    def _cross_fitted(pair):
        """Join two half fits so each half is scored by the fit of the other half."""
        joined = 0.5 * (pair[0] + pair[1])
        joined[halves[1]] = pair[0][halves[1]]
        joined[halves[0]] = pair[1][halves[0]]
        return joined

    parts = [_cross_fitted(inside), _cross_fitted(outside)]
    ranked_parts = []
    beyond = np.zeros(len(scaled))
    for part in parts:
        reference = np.sort(part[control_index])
        ranked_parts.append(np.searchsorted(reference, part, side="left")
                            / float(len(reference)))
        top = float(reference[-1])
        spread_part = top - float(np.median(reference))
        excess = (part - top) / (spread_part if spread_part > 0 else 1.0)
        beyond = np.maximum(beyond, np.maximum(excess, 0.0))
    scores = (np.maximum(ranked_parts[0], ranked_parts[1])
              + 1e-6 * beyond / (1.0 + beyond))
    reference_scores = np.sort(scores[control_index])
    threshold = float(np.quantile(reference_scores, float(quantile)))
    percentile = (np.searchsorted(reference_scores, scores, side="left")
                  / float(len(reference_scores)))

    role = np.full(len(located), ROLE_SAMPLE, dtype=object)
    role[negative] = ROLE_NEGATIVE
    role[positive] = ROLE_POSITIVE
    wells_named = np.asarray([plate_qc.well_id(r, c)
                              for r, c in zip(rows, cols)], dtype=object)
    cells = pd.DataFrame({
        "plateID": plates, "well": wells_named, "role": role,
        "score": scores, "control_percentile": percentile,
        "outlier": scores > threshold,
        "pc1": embedded[:, 0],
        "pc2": embedded[:, 1] if embedded.shape[1] > 1 else 0.0,
        "source_row": located["__source_row__"].to_numpy(),
    })
    cells["prc"] = [schema.compose_prc(p, int(r), int(c))
                    for p, r, c in zip(plates, rows, cols)]
    if treatment_column:
        cells["treatment"] = located[treatment_column].astype(str).to_numpy()
    if control_column:
        cells["control"] = located[control_column].astype(str).to_numpy()
    for column in _ANOMALY_ID_COLUMNS:
        if column in located.columns and column not in cells.columns:
            cells[column] = located[column].to_numpy()

    grouped = cells.groupby(["plateID", "well"], sort=True)
    wells = pd.DataFrame({
        "prc": grouped["prc"].first(),
        "n": grouped.size(),
        "role": grouped["role"].agg(_well_mode),
        "mean_percentile": grouped["control_percentile"].mean(),
        "median_score": grouped["score"].median(),
        "outlier_fraction": grouped["outlier"].mean(),
    })
    if treatment_column:
        wells["treatment"] = grouped["treatment"].agg(_well_mode)
    if control_column:
        wells["control"] = grouped["control"].agg(_well_mode)
    wells = wells.reset_index()
    wells["enrichment"] = wells["outlier_fraction"] / (1.0 - float(quantile))
    is_negative = (wells["role"] == ROLE_NEGATIVE).to_numpy()
    control_medians = wells.loc[is_negative, "median_score"].to_numpy()
    centre = float(np.median(control_medians))
    scale = 1.4826 * float(np.median(np.abs(control_medians - centre)))
    if not scale > 0:
        scale = float(np.std(control_medians)) or 1.0
    wells["anomaly_z"] = (wells["median_score"] - centre) / scale
    wanted = {str(v) for v in (known_hits or ())}
    known = (wells["role"] == ROLE_POSITIVE).to_numpy(copy=True)
    if wanted:
        for column in ("well", "prc", "treatment", "control"):
            if column in wells.columns:
                known |= wells[column].astype(str).isin(wanted).to_numpy()
    wells["known_hit"] = known & ~is_negative
    order = (wells[~is_negative]
             .sort_values(["mean_percentile", "median_score"],
                          ascending=False).index)
    wells["rank"] = np.nan
    wells.loc[order, "rank"] = np.arange(1, len(order) + 1, dtype=float)

    well_key = pd.Series(np.lexsort((wells["median_score"].to_numpy(),
                                     wells["mean_percentile"].to_numpy()))
                         .argsort().astype(float), index=wells.index)
    auroc = _auroc(well_key[wells["known_hit"]], well_key[is_negative])
    cell_auroc = None
    if auroc is not None:
        hit_prc = set(wells.loc[wells["known_hit"], "prc"])
        in_hit = cells["prc"].isin(hit_prc).to_numpy()
        cell_auroc = _auroc(scores[in_hit], scores[negative])
    cells.attrs = {"method": method, "quantile": float(quantile)}
    return _AnomalyResult(
        cells=cells, wells=wells, method=method, features=tuple(names),
        quantile=float(quantile), threshold=threshold,
        n_reference=int(len(control_index)), auroc=auroc,
        cell_auroc=cell_auroc)


def _review_crop(path) -> Optional[np.ndarray]:
    """An object's image crop read for review, or ``None`` when unreadable."""
    if not isinstance(path, str) or not path:
        return None
    import os

    if not os.path.isfile(path):
        return None
    try:
        from PIL import Image

        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"))
    except (OSError, ValueError):
        return None


def _draw_anomaly_review(figure, result: _AnomalyResult, *,
                         limit: int = _ANOMALY_REVIEW_LIMIT,
                         target: str = "screen") -> int:
    """Draw the top outlier objects of ``result`` for review.

    With image crops (a ``png_path`` column pointing at readable files) one
    tile per outlier, labelled with plate, well and score. Without them the
    outliers are marked by rank on the controls' first two principal
    components, over the control objects in grey and every other object.

    :param figure: a matplotlib figure; it is cleared first.
    :param result: the scored table.
    :param limit: the most outliers drawn.
    :param target: ``'screen'`` or ``'print'``, for the label ink.
    :returns: how many outliers were drawn.
    """
    from .figures.style import resolve_ink

    figure.clear()
    ink = resolve_ink(target)
    top = result.top_outliers(limit)
    crops = ([_review_crop(p) for p in top["png_path"]]
             if "png_path" in top.columns else [])
    if crops and any(c is not None for c in crops):
        shown = [(row, crop) for (_i, row), crop
                 in zip(top.iterrows(), crops) if crop is not None]
        ncols = min(6, len(shown))
        nrows = int(np.ceil(len(shown) / ncols))
        for slot, (row, crop) in enumerate(shown):
            ax = figure.add_subplot(nrows, ncols, slot + 1)
            ax.imshow(crop)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{row['plateID']} {row['well']}", fontsize=7,
                         color=ink)
            ax.set_xlabel(f"score {row['score']:.3g}", fontsize=7, color=ink)
        figure.tight_layout(pad=0.6)
        return len(shown)
    ax = figure.add_subplot(111)
    cells = result.cells
    control = (cells["role"] == ROLE_NEGATIVE).to_numpy()
    ax.scatter(cells.loc[~control, "pc1"], cells.loc[~control, "pc2"], s=4,
               color="#4c78a8", alpha=0.35, linewidths=0, label="Other")
    ax.scatter(cells.loc[control, "pc1"], cells.loc[control, "pc2"], s=4,
               color="#9d9d9d", alpha=0.5, linewidths=0,
               label="Negative control")
    ax.scatter(top["pc1"], top["pc2"], s=26, facecolors="none",
               edgecolors="#e45756", linewidths=1.2, label="Top outlier")
    for rank, (_i, row) in enumerate(top.head(12).iterrows(), start=1):
        ax.annotate(f"{rank}", (row["pc1"], row["pc2"]), fontsize=7,
                    color=ink, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Control PC 1", color=ink)
    ax.set_ylabel("Control PC 2", color=ink)
    ax.tick_params(colors=ink, labelsize=7)
    ax.legend(fontsize=7, frameon=False, labelcolor=ink)
    figure.tight_layout(pad=0.6)
    return int(len(top))


def _write_anomaly_report(result: _AnomalyResult, out_dir, *,
                          target: Optional[str] = None) -> Dict[str, str]:
    """Write the anomaly scores and the outlier review sheet.

    :param result: the scored table.
    :param out_dir: folder to write into; created if absent.
    :param target: ``'screen'`` or ``'print'``; default the preference.
    :returns: ``{name: path}``: ``anomaly_wells`` (ranked wells),
        ``anomaly_cells`` (every object), ``anomaly_top_outliers`` and
        ``anomaly_review`` (the figure).
    """
    import os

    from matplotlib.figure import Figure

    from .figures.style import theme_target
    from .plot import save_figure
    from .tabular import write_table

    os.makedirs(out_dir, exist_ok=True)
    written: Dict[str, str] = {}
    wells = result.wells.sort_values("rank", na_position="last")
    tables = {"anomaly_wells": wells, "anomaly_cells": result.cells,
              "anomaly_top_outliers": result.top_outliers()}
    for name, table in tables.items():
        path = os.path.join(str(out_dir), f"{name}.csv")
        write_table(table, path, canonicalise=False)
        written[name] = path
    figure = Figure(figsize=(9.0, 6.0))
    from .figures.bundle import _register_figure_data
    _register_figure_data(figure, lambda: result.ranked_wells(), kind="bar")
    if _draw_anomaly_review(figure, result,
                            target=target or theme_target()):
        written["anomaly_review"] = save_figure(
            figure, os.path.join(str(out_dir), "anomaly_review.png"),
            close=True, announce_colours=False)
    return written


_IMAGE_IDENTITY_COLUMNS = ('plate', 'well', 'row', 'column', 'field', 'field_id', 'time_id',
                           'z_id', 'time_index', 'z_index', 'height_px', 'width_px')
_IMAGE_COMPARISON_UNITS = ('image', 'well')
_REPRESENTATIVE_METHODS = ('median', 'medoid', 'pca_centroid', 'measurement', 'typical_in_focus')


def _image_measurement_columns(frame: pd.DataFrame) -> List[str]:
    """Numeric per-image measurement columns of an overview ``fov`` frame.

    :param frame: rows from :func:`spacr.measure._image_measurement_frame`.
    :returns: names starting with ``channel_``, ``channels_`` or a mask
        role's ``_objects_`` prefix, excluding identity, provenance and
        settings columns such as saturation levels and downsampling steps.
    """
    names = []
    for name in frame.columns:
        if name in _IMAGE_IDENTITY_COLUMNS or not pd.api.types.is_numeric_dtype(frame[name]):
            continue
        if pd.api.types.is_bool_dtype(frame[name]):
            continue
        if not (name.startswith('channel_') or name.startswith('channels_') or '_objects_' in name):
            continue
        if name.endswith(('_saturation_level', '_downsample', '_solidity_sampled', '_pixel_count')):
            continue
        names.append(name)
    return names


def _image_group_label(values: Sequence[Any]) -> str:
    """Readable group label joining annotation values, for example ``HeLa + WT``."""
    return ' + '.join(str(value) for value in values)


def _image_group_names(groups: Sequence[Dict[str, Any]],
                       names: Optional[Sequence[Any]] = None) -> List[str]:
    """The label of each explicit group: the user's name, else its values.

    :param groups: ``{column: value}`` definitions.
    :param names: one name per group; ``None`` or a blank name falls back
        to :func:`_image_group_label` of the group's values.
    :returns: the labels, in order.
    :raises ValueError: when ``names`` has another length or two labels match.
    """
    groups = list(groups or ())
    names = [None] * len(groups) if names is None else list(names)
    if len(names) != len(groups):
        raise ValueError(f'{len(names)} group names for {len(groups)} groups')
    labels = [str(name).strip() if name is not None and str(name).strip() else
              _image_group_label(definition.values()) for name, definition in zip(names, groups)]
    repeated = sorted({label for label in labels if labels.count(label) > 1})
    if repeated:
        raise ValueError(f'Two groups share the label {repeated[0]!r}')
    return labels


def _image_groups(frame: pd.DataFrame, dimensions: Sequence[str], *,
                  groups: Optional[Sequence[Dict[str, Any]]] = None,
                  levels: Optional[Dict[str, Sequence[Any]]] = None,
                  within: Optional[Sequence[str]] = None,
                  group_names: Optional[Sequence[Any]] = None) -> List[Dict[str, Any]]:
    """Split annotated images into the groups a comparison should test.

    Without ``groups``, every observed combination of ``dimensions`` is a
    group (``replicate`` alone gives 1 vs 2 vs 3; ``cell_type`` and
    ``pathogen_type`` together give HeLa + WT, HeLa + Ku80, HFF + WT...).
    ``levels`` keeps only chosen values per dimension. ``groups`` names
    explicit combinations instead, each a ``{dimension: value}`` mapping; a
    dimension left out of a mapping matches any value. ``within`` repeats the
    comparison inside every stratum of other annotation columns, for example
    HFF vs HeLa within each replicate. ``group_names`` gives the explicit groups
    the user's own names, used as their labels in every table and figure.

    :param frame: one row per image with annotation columns.
    :param dimensions: annotation columns that define the groups.
    :returns: list of strata, each ``dict(stratum={column: value},
        groups={label: row index})``; images missing a needed annotation are
        left out, never assigned to a group.
    :raises ValueError: for an unknown column or an empty definition.
    """
    dimensions = list(dimensions or ())
    within = list(within or ())
    missing = [name for name in dimensions + within if name not in frame.columns]
    if missing:
        raise ValueError(f'Unknown annotation columns: {missing}')
    if not dimensions and not groups:
        raise ValueError('Choose at least one annotation dimension')
    if set(dimensions) & set(within):
        raise ValueError('A dimension cannot also stratify the comparison')
    usable = frame
    for name, allowed in dict(levels or {}).items():
        if name not in frame.columns:
            raise ValueError(f'Unknown annotation column: {name}')
        usable = usable[usable[name].astype(str).isin([str(value) for value in allowed])]
    needed = dimensions + within
    if groups:
        labels = _image_group_names(groups, group_names)
        for definition in groups:
            unknown = [name for name in definition if name not in frame.columns]
            if unknown:
                raise ValueError(f'Unknown annotation columns: {unknown}')
        needed = sorted(set(within) | {name for definition in groups for name in definition})
    usable = usable.dropna(subset=needed)
    usable = usable[(usable[needed].astype(str) != '').all(axis=1)] if needed else usable
    if within:
        strata = [(dict(zip(within, key if isinstance(key, tuple) else (key,))), block)
                  for key, block in usable.groupby(within, sort=True)]
    else:
        strata = [({}, usable)]
    result = []
    for stratum, block in strata:
        members: Dict[str, Any] = {}
        if groups:
            for label, definition in zip(labels, groups):
                mask = np.ones(len(block), dtype=bool)
                for name, value in definition.items():
                    mask &= (block[name].astype(str) == str(value)).to_numpy()
                members[label] = block.index[mask]
        else:
            for key, part in block.groupby(dimensions, sort=True):
                members[_image_group_label(key if isinstance(key, tuple) else (key,))] = part.index
        result.append(dict(stratum=stratum, groups=members))
    return result


def _image_unit_values(frame: pd.DataFrame, index, measurement: str, unit: str) -> np.ndarray:
    """Finite values of one group, per image or averaged per well first."""
    if unit not in _IMAGE_COMPARISON_UNITS:
        raise ValueError(f'unit must be one of {_IMAGE_COMPARISON_UNITS}')
    part = frame.loc[index]
    if unit == 'well':
        values = part.groupby(['plate', 'well'], sort=True)[measurement].mean()
    else:
        values = part[measurement]
    values = pd.to_numeric(values, errors='coerce').to_numpy(dtype=float)
    return values[np.isfinite(values)]


def _compare_image_groups(frame: pd.DataFrame, measurements: Sequence[str],
                          dimensions: Sequence[str], *,
                          groups: Optional[Sequence[Dict[str, Any]]] = None,
                          levels: Optional[Dict[str, Sequence[Any]]] = None,
                          within: Optional[Sequence[str]] = None,
                          group_names: Optional[Sequence[Any]] = None,
                          unit: str = 'image', pairwise: bool = True,
                          correction: str = 'holm', family: str = 'measurement'
                          ) -> Dict[str, pd.DataFrame]:
    """Summarise and test measurements across any combination of annotated groups.

    Tests come from :func:`spacr.figures.stats.compare`, which chooses the
    test from the data and reports n, effect size and assumption checks.
    With more than two groups an omnibus test is followed by every pairwise
    test. P-values are corrected with :mod:`spacr.multiple_testing` across
    each family: all tests of one measurement (``family='measurement'``) or
    every test returned (``family='all'``).

    :param frame: one row per image with measurement and annotation columns.
    :param measurements: measurement columns to compare.
    :param dimensions: annotation columns defining the groups.
    :param groups: explicit combinations, see :func:`_image_groups`.
    :param levels: values kept per dimension.
    :param within: annotation columns to stratify by.
    :param group_names: the user's names for the explicit ``groups``, used as
        the group labels in the summary, tests and figures.
    :param unit: ``'image'`` or ``'well'``; ``'well'`` averages images per
        well first so wells, not fields, are the replicates.
    :param pairwise: add the pairwise tests after an omnibus test.
    :param correction: multiple-testing method, for example ``holm`` or ``fdr_bh``.
    :param family: ``'measurement'`` or ``'all'``.
    :returns: ``dict(summary=..., tests=...)`` frames.
    """
    from itertools import combinations
    from .figures.stats import compare, table
    if family not in ('measurement', 'all'):
        raise ValueError("family must be 'measurement' or 'all'")
    unknown = [name for name in measurements if name not in frame.columns]
    if unknown:
        raise ValueError(f'Unknown measurement columns: {unknown}')
    strata = _image_groups(frame, dimensions, groups=groups, levels=levels, within=within,
                           group_names=group_names)
    summary_rows, families = [], {}
    for entry in strata:
        stratum = entry['stratum']
        label = ', '.join(f'{key}={value}' for key, value in stratum.items())
        for measurement in measurements:
            values = {name: _image_unit_values(frame, index, measurement, unit)
                      for name, index in entry['groups'].items()}
            for name, data in values.items():
                summary_rows.append(dict(
                    stratum=label, measurement=measurement, group=name, unit=unit,
                    n=int(data.size), images=int(len(entry['groups'][name])),
                    mean=float(np.mean(data)) if data.size else np.nan,
                    std=float(np.std(data, ddof=1)) if data.size > 1 else np.nan,
                    sem=float(np.std(data, ddof=1) / np.sqrt(data.size)) if data.size > 1 else np.nan,
                    median=float(np.median(data)) if data.size else np.nan,
                    q1=float(np.percentile(data, 25)) if data.size else np.nan,
                    q3=float(np.percentile(data, 75)) if data.size else np.nan))
            testable = {name: data for name, data in values.items() if data.size >= 2}
            plans = []
            if len(testable) > 2:
                plans.append(('omnibus', testable))
                if pairwise:
                    plans += [('pairwise', {a: testable[a], b: testable[b]})
                              for a, b in combinations(testable, 2)]
            elif len(testable) == 2:
                plans.append(('pairwise', testable))
            key = 'all' if family == 'all' else measurement
            for stage, chosen in plans:
                families.setdefault(key, []).append(
                    (label, measurement, stage, compare(chosen, unit=unit)))
    tables = []
    for key, entries in families.items():
        tested = table([entry[3] for entry in entries], correction=correction)
        tested.insert(0, 'stage', [entry[2] for entry in entries])
        tested.insert(0, 'measurement', [entry[1] for entry in entries])
        tested.insert(0, 'stratum', [entry[0] for entry in entries])
        if len(entries) == 1:
            tested['p_adjusted'] = tested['p_value']
            tested['correction'] = 'none (single test)'
        tables.append(tested)
    tests = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(
        columns=['stratum', 'measurement', 'stage', 'test', 'groups', 'p_value', 'p_adjusted'])
    return dict(summary=pd.DataFrame(summary_rows), tests=tests)


def _image_comparison_figure(frame: pd.DataFrame, measurement: str,
                             dimensions: Sequence[str], *,
                             groups: Optional[Sequence[Dict[str, Any]]] = None,
                             levels: Optional[Dict[str, Sequence[Any]]] = None,
                             within: Optional[Sequence[str]] = None,
                             group_names: Optional[Sequence[Any]] = None,
                             kind: str = 'box', unit: str = 'image',
                             correction: str = 'holm', path=None, tests=None):
    """Draw one measurement per group as box, violin or strip panels.

    Each stratum of ``within`` gets its own panel; points are the tested
    units. Pairwise results with an adjusted p below 0.05 are marked with
    brackets and stars, and the panel subtitle names the omnibus test. The
    figure is styled by :func:`spacr.figures.style._apply_user_style` and,
    with ``path``, written by :func:`spacr.plot.save_figure`.

    :param kind: ``'box'``, ``'violin'`` or ``'strip'``.
    :param tests: an earlier ``_compare_image_groups(...)['tests']`` frame; computed when omitted.
    :returns: ``(figure, saved_path_or_None)``.
    """
    import matplotlib.pyplot as plt
    from .figures.stats import stars
    from .figures.style import _apply_user_style
    if kind not in ('box', 'violin', 'strip'):
        raise ValueError("kind must be 'box', 'violin' or 'strip'")
    strata = _image_groups(frame, dimensions, groups=groups, levels=levels, within=within,
                           group_names=group_names)
    if tests is None:
        tests = _compare_image_groups(frame, [measurement], dimensions, groups=groups,
                                      levels=levels, within=within, group_names=group_names, unit=unit,
                                      correction=correction)['tests']
    count = max(1, len(strata))
    from .figures.style import figure_style, theme_target
    from .figures.bundle import _register_figure_data
    with figure_style(theme_target()):
        figure, axes = plt.subplots(1, count, figsize=(max(3.2, 1.1 * max(
            (len(entry['groups']) for entry in strata), default=1) + 1.4) * count, 3.6),
            squeeze=False, sharey=True)
        _register_figure_data(figure, lambda: pd.DataFrame([
            dict(stratum=', '.join(f'{key}={value}' for key, value in entry['stratum'].items()),
                 group=name, value=value)
            for entry in strata for name in entry['groups']
            for value in _image_unit_values(frame, entry['groups'][name], measurement, unit)]),
            x='group', y='value', kind=kind, title=measurement)
        rng = np.random.default_rng(0)
        for axis, entry in zip(axes[0], strata):
            names = list(entry['groups'])
            data = [_image_unit_values(frame, entry['groups'][name], measurement, unit) for name in names]
            positions = np.arange(1, len(names) + 1)
            from .figures.style import (BAR_FRAC, DATA_ALPHA, condition_colours,
                                        condition_plot)
            if kind in ('box', 'violin'):
                condition_plot(axis, data, kind=kind, positions=positions)
            else:
                for position, values, colour in zip(positions, data,
                                                    condition_colours(len(data))):
                    spread = BAR_FRAC * 0.8
                    axis.scatter(position + rng.uniform(-spread / 2, spread / 2, values.size),
                                 values, s=4.0, color=colour, alpha=DATA_ALPHA,
                                 linewidths=0, zorder=3)
            axis.set_xticks(positions)
            axis.set_xticklabels(names, rotation=30 if len(names) > 3 else 0,
                                 ha='right' if len(names) > 3 else 'center')
            label = ', '.join(f'{key}={value}' for key, value in entry['stratum'].items())
            mine = tests[(tests['stratum'] == label) & (tests['measurement'] == measurement)] if len(tests) else tests
            omnibus = mine[mine['stage'] == 'omnibus'] if len(mine) else mine
            subtitle = label
            if len(omnibus):
                first = omnibus.iloc[0]
                subtitle = (label + '\n' if label else '') + f"{first['test']} p = {first['p_adjusted']:.3g}"
            axis.set_title(subtitle)
            finite = np.concatenate([values for values in data if values.size]) if any(v.size for v in data) else np.array([0.0])
            top, span = float(np.nanmax(finite)), float(np.nanmax(finite) - np.nanmin(finite)) or 1.0
            level = 0
            for _, test in (mine[mine['stage'] == 'pairwise'].iterrows() if len(mine) else ()):
                pair = str(test['groups']).split(' vs ')
                if len(pair) != 2 or pair[0] not in names or pair[1] not in names:
                    continue
                p_value = test['p_adjusted'] if np.isfinite(test['p_adjusted']) else test['p_value']
                if not p_value < 0.05:
                    continue
                a, b = names.index(pair[0]) + 1, names.index(pair[1]) + 1
                level += 1
                height = top + span * 0.08 * level
                axis.plot([a, a, b, b], [height, height + span * 0.02, height + span * 0.02, height],
                          color='0.25', linewidth=0.9)
                axis.text((a + b) / 2, height + span * 0.025, stars(p_value), ha='center', va='bottom')
        axes[0][0].set_ylabel(measurement)
        figure._spacr_graph_kind = kind
        figure.tight_layout()
        _apply_user_style(figure, kind)
        saved = None
        if path is not None:
            from .plot import save_figure
            saved = save_figure(figure, str(path))
    return figure, saved


def _write_image_comparison(result: Dict[str, pd.DataFrame], folder, stem: str = 'image_comparison'):
    """Write a comparison's summary and tests next to its figures.

    :param result: output of :func:`_compare_image_groups`.
    :param folder: destination folder, normally ``<source>/results``.
    :returns: ``dict(summary=path, tests=path)``.
    """
    from pathlib import Path
    from . import tabular
    folder = Path(folder)
    return dict(summary=tabular.write_table(result['summary'], folder / f'{stem}_summary.csv'),
                tests=tabular.write_table(result['tests'], folder / f'{stem}_tests.csv'))


def _image_well_groups(wells) -> List[Dict[str, Any]]:
    """Group definitions that compare chosen wells directly, one group per well.

    :param wells: ``(plate, well)`` pairs or bare well names such as ``'A01'``.
    :returns: definitions for the ``groups`` argument of
        :func:`_compare_image_groups`: ``{'plate': ..., 'well': ...}`` or
        ``{'well': ...}``; pass ``unit='image'``, since one well is one unit.
    :raises ValueError: for an empty or repeated selection.
    """
    definitions, seen = [], set()
    for item in wells or ():
        definition = ({'plate': str(item[0]), 'well': str(item[1])} if isinstance(item, (tuple, list))
                      else {'well': str(item)})
        key = tuple(definition.values())
        if key in seen:
            raise ValueError(f'Well chosen twice: {key}')
        seen.add(key)
        definitions.append(definition)
    if len(definitions) < 2:
        raise ValueError('Choose at least two wells to compare')
    return definitions


def _image_comparison_table(result: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One compact row per tested pair, to show beside the stacked image views.

    :param result: output of :func:`_compare_image_groups`.
    :returns: columns ``stratum``, ``measurement``, ``group_a``, ``group_b``,
        ``n_a``, ``n_b``, ``mean_a``, ``mean_b``, ``log2_ratio`` (of the
        means, when both are positive), ``effect_size`` (Hedges' g or Cohen's
        d, A minus B), ``effect``, ``test``, ``p_value``, ``p_adjusted`` and
        ``significance`` (stars on the adjusted p), sorted by adjusted p and
        then by absolute effect size. Pairs too small to test are left out.
    """
    from .figures.stats import stars
    columns = ['stratum', 'measurement', 'group_a', 'group_b', 'n_a', 'n_b', 'mean_a', 'mean_b',
               'log2_ratio', 'effect_size', 'effect', 'test', 'p_value', 'p_adjusted', 'significance']
    tests, summary = result.get('tests'), result.get('summary')
    if tests is None or not len(tests) or summary is None or not len(summary):
        return pd.DataFrame(columns=columns)
    pairs = tests[tests['stage'] == 'pairwise'] if 'stage' in tests.columns else tests
    from itertools import combinations
    lookup = summary.set_index(['stratum', 'measurement', 'group'])
    members = summary.groupby(['stratum', 'measurement'], sort=False)['group'].apply(list)
    rows = []
    for _, test in pairs.iterrows():
        names = next(pair for pair in combinations(members[(test['stratum'], test['measurement'])], 2)
                     if f'{pair[0]} vs {pair[1]}' == str(test['groups']))
        a, b = (lookup.loc[(test['stratum'], test['measurement'], name)] for name in names)
        ratio = (float(np.log2(a['mean'] / b['mean'])) if a['mean'] > 0 and b['mean'] > 0
                 else float('nan'))
        p_adjusted = test['p_adjusted'] if np.isfinite(test['p_adjusted']) else test['p_value']
        rows.append(dict(stratum=test['stratum'], measurement=test['measurement'],
                         group_a=names[0], group_b=names[1], n_a=int(a['n']), n_b=int(b['n']),
                         mean_a=float(a['mean']), mean_b=float(b['mean']), log2_ratio=ratio,
                         effect_size=float(test['effect_size']), effect=test['effect'],
                         test=test['test'], p_value=float(test['p_value']),
                         p_adjusted=float(p_adjusted), significance=stars(p_adjusted)))
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        return frame
    order = frame.assign(_size=-frame['effect_size'].abs()).sort_values(
        ['p_adjusted', '_size'], na_position='last', kind='mergesort').index
    return frame.loc[order].reset_index(drop=True)


def _rank_image_differences(frame: pd.DataFrame, dimensions: Sequence[str] = (), *,
                            groups: Optional[Sequence[Dict[str, Any]]] = None,
                            levels: Optional[Dict[str, Sequence[Any]]] = None,
                            within: Optional[Sequence[str]] = None,
                            measurements: Optional[Sequence[str]] = None,
                            group_names: Optional[Sequence[Any]] = None,
                            unit: str = 'image', correction: str = 'fdr_bh',
                            top: Optional[int] = None) -> pd.DataFrame:
    """Rank every image-level measurement by how strongly it separates the groups.

    Runs :func:`_compare_image_groups` over all measurement columns (or the
    chosen ones) with one correction across every test (``family='all'``),
    then returns :func:`_image_comparison_table`, so the strongest
    differences between the chosen wells or conditions come first.

    :param top: keep only this many rows.
    :returns: the compact comparison table.
    """
    names = list(measurements) if measurements is not None else _image_measurement_columns(frame)
    names = [name for name in names
             if pd.to_numeric(frame[name], errors='coerce').nunique(dropna=True) > 1]
    if not names:
        return _image_comparison_table({})
    result = _compare_image_groups(frame, names, dimensions, groups=groups, levels=levels,
                                   within=within, group_names=group_names, unit=unit,
                                   correction=correction, family='all')
    ranked = _image_comparison_table(result)
    return ranked.head(int(top)).reset_index(drop=True) if top else ranked


def _image_effect_figure(table: pd.DataFrame, *, top: int = 20, path=None):
    """Dot plot of the largest effect sizes from :func:`_image_comparison_table`.

    One row per measurement and pair, the effect size on the x axis with its
    stars; styled by :func:`spacr.figures.style._apply_user_style` and, with
    ``path``, saved by :func:`spacr.plot.save_figure`.

    :returns: ``(figure, saved_path_or_None)``.
    :raises ValueError: when the table has no finite effect sizes.
    """
    import matplotlib.pyplot as plt
    from .figures.style import _apply_user_style
    usable = table[np.isfinite(pd.to_numeric(table.get('effect_size'), errors='coerce'))] if len(table) else table
    if not len(usable):
        raise ValueError('No effect sizes to plot')
    chosen = usable.reindex(usable['effect_size'].abs().sort_values(ascending=False).index).head(int(top))
    chosen = chosen.iloc[::-1]
    labels = [f"{row.measurement}  ({row.group_a} vs {row.group_b}"
              + (f", {row.stratum}" if row.stratum else '') + ')' for row in chosen.itertuples()]
    from .figures.style import figure_style, theme_target
    from .figures.bundle import _register_figure_data
    with figure_style(theme_target()):
        figure, axis = plt.subplots(figsize=(6.4, max(2.4, 0.32 * len(chosen) + 1.0)))
        _register_figure_data(figure, lambda: chosen.assign(label=labels)[
            ['label', 'measurement', 'group_a', 'group_b', 'effect_size', 'p_adjusted', 'significance']],
            x='effect_size', y='label', kind='scatter', title='Effect sizes')
        positions = np.arange(len(chosen))
        axis.axvline(0.0, color='0.6', linewidth=0.8)
        axis.scatter(chosen['effect_size'], positions, s=28, zorder=3)
        for position, row in zip(positions, chosen.itertuples()):
            if row.significance and row.significance not in ('ns', 'n.s.'):
                axis.annotate(row.significance, (row.effect_size, position), xytext=(6, 0),
                              textcoords='offset points', va='center')
        axis.set_yticks(positions)
        axis.set_yticklabels(labels)
        axis.set_xlabel(str(chosen['effect'].iloc[0]) if 'effect' in chosen.columns else 'effect size')
        figure._spacr_graph_kind = 'dot'
        figure.tight_layout()
        _apply_user_style(figure, 'dot')
        saved = None
        if path is not None:
            from .plot import save_figure
            saved = save_figure(figure, str(path))
    return figure, saved


def _standardised_measurements(frame: pd.DataFrame, measurements: Sequence[str]) -> pd.DataFrame:
    """Robustly standardise measurements across all images.

    Each column is centred on its median and divided by 1.4826 times its
    median absolute deviation, falling back to the standard deviation for a
    zero MAD. Columns that are constant or more than half missing are
    dropped; remaining gaps take the column median (zero after scaling).
    """
    values = frame[list(measurements)].apply(pd.to_numeric, errors='coerce').astype(float)
    values = values.replace([np.inf, -np.inf], np.nan)
    keep = [name for name in values.columns if values[name].notna().mean() > 0.5]
    values = values[keep]
    centre = _frame_center(values, True)
    spread = _frame_scale(values, True, centre=centre, constant=MAD_SCALE_ROUNDED,
                          zero_scale="sd")
    usable = [name for name in values.columns if np.isfinite(spread[name]) and spread[name] > 0]
    scaled = (values[usable] - centre[usable]) / spread[usable]
    return scaled.fillna(0.0)


def _typical_in_focus(frame: pd.DataFrame, index, *, focus_column: Optional[str],
                      saturation_columns: Sequence[str], outlier_z: float,
                      max_saturation: float, scaled: pd.DataFrame) -> Tuple[List[Any], Dict[Any, str]]:
    """Members of one class that pass QC, with the reason for each exclusion."""
    excluded: Dict[Any, str] = {}
    members = list(index)
    if 'status' in frame.columns:
        for item in members:
            if str(frame.at[item, 'status']) not in ('ok', 'nan'):
                excluded[item] = 'measurement failed'
    for item in members:
        if item in excluded:
            continue
        for name in saturation_columns:
            value = frame.at[item, name]
            if np.isfinite(value) and value > max_saturation:
                excluded[item] = f'saturated ({name})'
                break
    if focus_column is not None:
        focus = pd.to_numeric(frame.loc[members, focus_column], errors='coerce')
        logged = np.log10(focus.where(focus > 0))
        finite = logged.dropna()
        if len(finite) >= 3:
            median = float(finite.median())
            mad = float((finite - median).abs().median()) * 1.4826
            floor = median - (2.0 * mad if mad > 0 else 0.0)
            for item, value in logged.items():
                if item not in excluded and (not np.isfinite(value) or value < floor - 1e-12):
                    excluded[item] = f'blurred ({focus_column})'
    if scaled.shape[1] and len(members) >= 3:
        block = scaled.loc[members]
        centre = _frame_center(block, True)
        spread = _frame_scale(block, True, centre=centre, constant=MAD_SCALE_ROUNDED,
                              zero_scale="unit")
        deviation = ((block - centre) / spread).abs().max(axis=1)
        for item, value in deviation.items():
            if item not in excluded and value > outlier_z:
                excluded[item] = 'measurement outlier'
    kept = [item for item in members if item not in excluded]
    return kept, excluded


def _representative_images(frame: pd.DataFrame, by: Sequence[str], *,
                           method: str = 'median',
                           measurements: Optional[Sequence[str]] = None,
                           measurement: Optional[str] = None, top: int = 5,
                           focus_column: Optional[str] = None,
                           outlier_z: float = 3.5, max_saturation: float = 0.01,
                           pca_variance: float = 0.9) -> pd.DataFrame:
    """Rank the images that best represent each annotated class.

    Methods, all on measurements robustly standardised across every image:

    * ``median``: Euclidean distance to the class median vector.
    * ``medoid``: mean distance to the other class members; the top image is
      the class medoid.
    * ``pca_centroid``: distance to the class centroid in the principal
      components explaining ``pca_variance`` of the variance.
    * ``measurement``: absolute difference from the class median of one
      chosen ``measurement``, in its raw units.
    * ``typical_in_focus``: ``median`` after excluding failed rows, saturated
      images, images whose focus score is more than two robust deviations
      below the class (log scale) and multivariate outliers (any robust
      |z| above ``outlier_z`` within the class).

    :param frame: one row per image with annotation and measurement columns.
    :param by: annotation columns defining the classes.
    :param measurements: columns to use; defaults to every measurement column.
    :param top: candidates returned per class.
    :param focus_column: focus score for ``typical_in_focus``; defaults to the
        first ``*_focus_laplacian_variance`` column.
    :returns: one row per candidate with the class values, ``rank``,
        ``distance`` (smaller is more representative), ``method`` and the
        image identity columns. ``frame.attrs['excluded']`` lists QC
        exclusions as ``(row index, reason)`` pairs.
    :raises ValueError: for an unknown method or column.
    """
    if method not in _REPRESENTATIVE_METHODS:
        raise ValueError(f'method must be one of {_REPRESENTATIVE_METHODS}')
    by = list(by)
    missing = [name for name in by if name not in frame.columns]
    if missing:
        raise ValueError(f'Unknown annotation columns: {missing}')
    measurements = list(measurements or _image_measurement_columns(frame))
    if method == 'measurement':
        if measurement is None or measurement not in frame.columns:
            raise ValueError('Choose the measurement that defines the class median')
    elif not measurements:
        raise ValueError('No measurement columns to compare images by')
    usable = frame.dropna(subset=by)
    usable = usable[(usable[by].astype(str) != '').all(axis=1)]
    scaled = _standardised_measurements(usable, measurements) if method != 'measurement' else None
    if method in ('median', 'medoid', 'pca_centroid', 'typical_in_focus') and scaled.shape[1] == 0:
        raise ValueError('The measurements do not vary across these images')
    projected = None
    if method == 'pca_centroid':
        matrix = scaled.to_numpy(dtype=float)
        centred = matrix - matrix.mean(axis=0)
        _, singular, vt = np.linalg.svd(centred, full_matrices=False)
        explained = singular ** 2 / max(float(np.sum(singular ** 2)), 1e-300)
        components = int(np.searchsorted(np.cumsum(explained), pca_variance) + 1)
        components = max(1, min(components, vt.shape[0]))
        projected = pd.DataFrame(centred @ vt[:components].T, index=scaled.index)
    if method == 'typical_in_focus' and focus_column is None:
        focus_column = next((name for name in frame.columns
                             if name.endswith('_focus_laplacian_variance')), None)
    saturation = [name for name in frame.columns if name.endswith('_saturation_fraction')]
    identity = [name for name in ('plate', 'well', 'field', 'field_id', 'time_id', 'z_id',
                                  'source_files', 'field_uid', 'prcf') if name in frame.columns]
    rows, excluded_all = [], []
    for key, block in usable.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        index = list(block.index)
        if method == 'typical_in_focus':
            index, excluded = _typical_in_focus(usable, index, focus_column=focus_column,
                                                saturation_columns=saturation,
                                                outlier_z=outlier_z, max_saturation=max_saturation,
                                                scaled=scaled)
            excluded_all += sorted(excluded.items(), key=lambda item: str(item[0]))
            if not index:
                continue
        if method == 'measurement':
            values = pd.to_numeric(usable.loc[index, measurement], errors='coerce')
            distance = (values - values.median()).abs()
        elif method == 'pca_centroid':
            points = projected.loc[index]
            distance = np.sqrt(((points - points.mean()) ** 2).sum(axis=1))
        else:
            points = scaled.loc[index]
            if method == 'medoid':
                matrix = points.to_numpy(dtype=float)
                norms = np.einsum('ij,ij->i', matrix, matrix)
                squared = norms[:, None] + norms[None, :] - 2.0 * (matrix @ matrix.T)
                pairwise = np.sqrt(np.clip(squared, 0.0, None))
                denominator = max(1, len(index) - 1)
                distance = pd.Series(pairwise.sum(axis=1) / denominator, index=points.index)
            else:
                distance = np.sqrt(((points - points.median()) ** 2).sum(axis=1))
        ordered = distance.dropna().sort_values(kind='mergesort')
        for rank, (item, value) in enumerate(ordered.head(int(top)).items(), start=1):
            row = dict(zip(by, key))
            row.update(rank=rank, distance=float(value), method=method, row_index=item,
                       class_size=len(block), candidates=len(index))
            row.update({name: usable.at[item, name] for name in identity})
            rows.append(row)
    result = pd.DataFrame(rows)
    result.attrs['excluded'] = excluded_all
    result.attrs['measurements'] = list(scaled.columns) if scaled is not None else [measurement]
    return result


#: Columns of a BBBC021-style feature table that are never profile features:
#: bookkeeping, positions and metadata, as ``run_and_score.py``'s
#: ``DEFAULT_EXCLUDE`` (the BBBC021 reanalysis).
MOA_EVALUATION_EXCLUDE = (
    r"(^|_)(ImageNumber|ObjectNumber|Number_Object_Number|Parent_|Children_|Location_|"
    r"Center_[XYZ]|BoundingBoxM(in|ax)imum|FirstClosestObjectNumber|SecondClosestObjectNumber|"
    r"Metadata|FileName|PathName|URL|Series|Frame|MD5|Height|Width|Scaling|TableNumber|Replicate)")

#: How :func:`moa_evaluation` normalises each plate's wells to its control wells.
MOA_EVALUATION_NORMALISATIONS = ("ljosa", "zscore", "robust", "none")

_MOA_KEYS = ("plate", "well", "compound", "concentration")

#: The MAD scale ``run_and_score.py``'s robust normalisation uses.
_MOA_MAD_SCALE = MAD_SCALE_ROUNDED


def _moa_given(value: Any) -> Any:
    """``value``, or ``None`` when it is ``None`` or a blank string."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return value


def _moa_table(table: Any) -> pd.DataFrame:
    """A frame for a frame, or a table path read with its column names as written."""
    from .tabular import read_table

    if isinstance(table, pd.DataFrame):
        return table.reset_index(drop=True)
    return read_table(table, canonicalise=False, report=None).reset_index(drop=True)


def _moa_attach_metadata(frame: pd.DataFrame, metadata: Any,
                         columns: Sequence[str]) -> pd.DataFrame:
    """Name the plate, well, compound and concentration of each well.

    A table that carries ``compound`` and ``concentration`` keeps them;
    otherwise they are joined from ``metadata`` on plate and well (an inner
    join). The concentration is rounded to 6 decimals, so it joins the MoA
    table, as ``run_and_score.attach_metadata``.
    """
    frame = frame.copy()
    frame["plate"] = frame["plate"].astype(str)
    frame["well"] = frame["well"].astype(str)
    if not {"compound", "concentration"} <= set(frame.columns):
        if metadata is None:
            raise _ProfilingError(
                "the profiles name no compound and concentration; give a "
                "metadata table that does")
        table = _moa_table(metadata)
        names = list(columns)
        missing = [name for name in names if name not in table.columns]
        if len(names) != 4 or missing:
            raise _ProfilingError(
                "the metadata columns must name plate, well, compound and "
                f"concentration in that table; missing {missing or names}")
        key = (table[names].drop_duplicates()
               .set_axis(list(_MOA_KEYS), axis=1))
        key["plate"] = key["plate"].astype(str)
        key["well"] = key["well"].astype(str)
        frame = frame.merge(key, on=["plate", "well"], how="inner")
    frame["concentration"] = frame["concentration"].astype(float).round(6)
    return frame


def _moa_features(frame: pd.DataFrame, exclude: str) -> List[str]:
    """The numeric profile columns, without keys, counts or excluded names."""
    pattern = re.compile(exclude) if exclude else None
    return [column for column in frame.columns
            if column not in (*_MOA_KEYS, "n_cells")
            and pd.api.types.is_numeric_dtype(frame[column])
            and not (pattern and pattern.search(str(column)))]


def _moa_normalise(frame: pd.DataFrame, features: List[str], method: str,
                   control: pd.Series, percentiles: Any
                   ) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Normalise each plate to its control wells, as ``run_and_score.normalise``.

    ``ljosa`` is ``(x - p1) / (p99 - p1)`` with the control cells'
    percentiles (:func:`_normalize_profiles`, ``ljosa_percentile``);
    ``zscore`` is ``(x - mean) / SD`` and ``robust`` ``(x - median) /
    (1.4826 MAD)`` over the plate's control wells. A feature whose scale is
    not finite and positive on any plate is dropped; the remaining missing
    values become 0, the control level. Rows come out grouped by plate.

    :returns: the normalised wells, the kept features and the dropped ones.
    """
    order = frame.assign(_control=np.asarray(control, dtype=bool))
    order = order.iloc[np.argsort(order["plate"].to_numpy(), kind="stable")]
    control_rows = order.pop("_control").to_numpy()
    order = order.reset_index(drop=True)
    if method == "none":
        out, bad = order.copy(), set()
    elif method == "ljosa":
        if percentiles is None:
            raise _ProfilingError(
                "ljosa needs the control cells' percentiles (moa_eval_percentiles)")
        table = _moa_table(percentiles)
        table["plate"] = table["plate"].astype(str)
        low = table[np.isclose(table["q"], 0.01)].set_index("plate")
        high = table[np.isclose(table["q"], 0.99)].set_index("plate")
        out = _normalize_profiles(order, features, method="ljosa_percentile",
                                  by="plate", percentiles=(low, high))
        bad = set(out.attrs.get("flat_features", ()))
    else:
        out = order.copy()
        bad = set()
        values = order[features].astype(float)
        for plate in sorted(order["plate"].unique()):
            rows = (order["plate"] == plate).to_numpy()
            reference = values[rows & control_rows]
            if not len(reference):
                raise _ProfilingError(f"plate {plate} has no control well")
            robust = method != "zscore"
            centre = _frame_center(reference, robust)
            scale = _frame_scale(reference, robust, centre=centre, ddof=1,
                                 constant=_MOA_MAD_SCALE, zero_scale="finite")
            bad |= set(scale.index[scale.isna()]) | set(centre.index[~np.isfinite(centre)])
            out.loc[rows, features] = ((values[rows] - centre) / scale).to_numpy()
    keep = [name for name in features if name not in bad]
    out = out.drop(columns=[name for name in features if name in bad])
    out[keep] = out[keep].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out, keep, sorted(bad)


def _moa_rows(table: pd.DataFrame, method: str, seed: int, **extra: Any) -> List[Dict[str, Any]]:
    """The accuracy rows of one method and seed, protocol named."""
    rows = []
    for _, row in table.iterrows():
        record = {"method": method, "protocol": row["evaluation"], "seed": int(seed)}
        record.update({column: row[column] for column in table.columns
                       if column not in ("arm", "evaluation")})
        record.update(extra)
        rows.append(record)
    return rows


def moa_evaluation(profiles: Any, metadata: Any = None,
                   settings: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Score well profiles by mechanism of action under NSC and NSCB, over several seeds.

    The BBBC021 benchmark (Ljosa et al. 2013) as the reanalysis's scorer of
    record runs it (``run_and_score.py`` and ``supervised_moa.py``):

    1. every well gets its plate, well, compound and concentration (from
       ``metadata`` when the profiles lack them) and every numeric column
       outside the keys, counts and ``moa_eval_exclude`` is a feature;
    2. each plate is normalised to its control wells (``moa_eval_normalise``)
       and a feature without a finite positive scale on some plate is
       dropped; ``moa_eval_feature_qc='standard'`` then drops a feature
       non-finite in more than 5% of wells or above 500 after
       normalisation (pycytominer's drop_na_columns and drop_outliers, item
       807);
    3. the labelled wells (``moa_eval_labels``, controls left out) are
       scored by each method of ``moa_eval_methods``, leaving one compound
       out (:mod:`spacr.moa_benchmark`): ``1nn_cosine`` on treatment
       profiles (replicate wells combined by ``moa_eval_replicates``),
       and the supervised ``logistic``, ``xgboost``, ``lda``,
       ``shrinkage_lda``, ``knn`` and the nine CellProfiler Analyst 3.0.5
       classifiers ``cpa_<name>`` (:mod:`spacr.cpa_classifiers`) on the
       wells, as ``float32``;
    4. per seed the supervised fits use that seed, and the shuffled-label
       control permutes the compound-to-MoA mapping with generator seed
       ``seed + 1`` and refits with seeds ``seed + 1 + i`` (the reference's
       convention at seed 0); the 1-NN control uses generator seed
       ``seed``. The majority-class control counts the treatments the
       first method scored.

    :param profiles: one row per well, a frame or a table path, with
        ``plate`` and ``well``.
    :param metadata: a frame or table path naming each well's compound and
        concentration, by ``moa_eval_metadata_columns``; ``None`` when the
        profiles carry them.
    :param settings: the keys of
        :func:`spacr.moa_benchmark.profiling_evaluation_defaults`.
    :returns: ``{"summary", "controls", "per_moa", "confusion",
        "predictions", "features", "dropped", "qc_dropped"}``: accuracy per
        method, protocol and seed; the control rows; the per-MoA accuracy;
        ``{method: long confusion table}``; every prediction; the scored
        features; the features normalisation dropped and the ones the QC
        dropped.
    :raises _ProfilingError: for an unknown normalisation, method or
        protocol, or missing metadata, percentiles or control wells.
    """
    from .moa_benchmark import (loco_nearest_neighbour, loco_supervised,
                                majority_class_control, profiling_evaluation_defaults,
                                shuffled_label_control, _names, _treatment_profiles,
                                SUPERVISED_MODELS)

    s = profiling_evaluation_defaults(settings)
    normalise = str(s["moa_eval_normalise"]).strip().lower()
    if normalise not in MOA_EVALUATION_NORMALISATIONS:
        raise _ProfilingError(
            f"moa_eval_normalise must be one of {MOA_EVALUATION_NORMALISATIONS}, "
            f"not {normalise!r}")
    protocols = [name.upper() for name in _names(s["moa_eval_protocols"])]
    if not protocols or set(protocols) - {"NSC", "NSCB"}:
        raise _ProfilingError(f"moa_eval_protocols must be NSC and/or NSCB, not {protocols}")
    methods = _names(s["moa_eval_methods"])
    unknown = [m for m in methods if m != "1nn_cosine" and m not in SUPERVISED_MODELS]
    if not methods or unknown:
        raise _ProfilingError(
            f"unknown MoA evaluation method(s) {unknown}; choose 1nn_cosine or "
            f"{', '.join(SUPERVISED_MODELS)}")
    label, compound, control = s["moa_eval_label"], "compound", str(s["moa_eval_control"])
    frame = _moa_table(profiles).rename(
        columns={s["moa_eval_compound"]: "compound",
                 s["moa_eval_concentration"]: "concentration"})
    frame = _moa_attach_metadata(frame, metadata, _names(s["moa_eval_metadata_columns"]))
    features = _moa_features(frame, s["moa_eval_exclude"])
    is_control = frame["compound"].astype(str) == control
    z, keep, dropped = _moa_normalise(frame, features, normalise, is_control,
                                      _moa_given(s["moa_eval_percentiles"]))
    qc_dropped: List[str] = []
    if str(s["moa_eval_feature_qc"]).strip().lower() == "standard":
        raw = frame.iloc[np.argsort(frame["plate"].to_numpy(), kind="stable")].reset_index(drop=True)
        qc = set(_too_many_missing(raw[keep], 0.05)) | set(_extreme(z[keep], 500.0))
        qc_dropped = [name for name in keep if name in qc]
        keep = [name for name in keep if name not in qc]
        z = z.drop(columns=qc_dropped)
    labels = _moa_given(s["moa_eval_labels"])
    if label not in z.columns:
        if labels is None:
            raise _ProfilingError("name the MoA of each treatment: moa_eval_labels")
        moa = _moa_table(labels).rename(
            columns={s["moa_eval_compound"]: "compound",
                     s["moa_eval_concentration"]: "concentration"})
        moa["concentration"] = moa["concentration"].astype(float).round(6)
        z = z.merge(moa[["compound", "concentration", label]], on=["compound", "concentration"],
                    how="inner")
    lab = z[(z[label].astype(str) != control) & z[label].notna()].reset_index(drop=True)
    batch = None
    if "NSCB" in protocols:
        batch = str(s["moa_eval_batch"])
        if batch not in lab.columns:
            pattern = re.compile(str(s["moa_eval_batch_pattern"]))
            lab[batch] = [(pattern.search(p).group(0) if pattern.search(p) else p)
                          for p in lab["plate"].astype(str)]
    lab64 = lab
    lab = lab.astype({name: np.float32 for name in keep})
    shared = dict(moa_column=label, compound_column="compound",
                  treatment_columns=["compound", "concentration"], batch_column=batch,
                  features=keep, controls=())
    seeds = [int(seed) for seed in _names(s["moa_eval_seeds"])] or [0]
    want = {name.strip().lower() for name in _names(s["moa_eval_controls"])}
    summary, controls_rows, predictions = [], [], []
    treatments = None
    for seed in seeds:
        first = None
        for method in methods:
            if method == "1nn_cosine":
                if treatments is None:
                    treatments = _treatment_profiles(
                        lab64, keep, moa_column=label,
                        treatment_columns=["compound", "concentration"],
                        batch_column=batch, replicates=s["moa_eval_replicates"])
                result = loco_nearest_neighbour(treatments, **shared)
                shuffles, source, rng_seed = int(s["moa_eval_knn_shuffles"]), treatments, seed
                arm = "1-NN"
            else:
                result = loco_supervised(lab, model=method, seed=seed,
                                         workers=int(s["moa_eval_workers"]), **shared)
                shuffles, source, rng_seed = int(s["moa_eval_shuffles"]), lab, seed + 1
                arm = method
            table = result["table"][result["table"]["evaluation"].isin(protocols)]
            summary += _moa_rows(table, method, seed, n_features=len(keep),
                                 normalisation=normalise)
            part = result["predictions"]
            part = part[part["evaluation"].isin(protocols)].assign(method=method, seed=seed)
            predictions.append(part)
            first = part if first is None else first
            if "shuffled" in want and shuffles > 0:
                shuffled = shuffled_label_control(
                    arm, source, n_permutations=shuffles, seed=seed, rng_seed=rng_seed,
                    workers=int(s["moa_eval_workers"]), **shared)
                shuffled = shuffled[shuffled["evaluation"].isin(protocols)]
                controls_rows += _moa_rows(shuffled, method, seed, control="shuffled")
        if "majority" in want and first is not None:
            majority = majority_class_control(first, moa_column=label)
            controls_rows += _moa_rows(majority, "majority class", seed, control="majority")
    predictions = pd.concat(predictions, ignore_index=True)
    scored = predictions[predictions["scored"].astype(bool)]
    per_moa = (scored.groupby(["method", "evaluation", "seed", label], sort=True)["correct"]
               .agg(n_treatments="size", correct="sum").reset_index())
    per_moa["accuracy"] = per_moa["correct"] / per_moa["n_treatments"]
    per_moa = per_moa.rename(columns={"evaluation": "protocol"})
    confusion = {}
    for method, part in scored.groupby("method", sort=False):
        confusion[method] = (part.groupby(["evaluation", "seed", label, "predicted_moa"], sort=True)
                             .size().rename("count").reset_index()
                             .rename(columns={"evaluation": "protocol"}))
    return {"summary": pd.DataFrame(summary), "controls": pd.DataFrame(controls_rows),
            "per_moa": per_moa, "confusion": confusion, "predictions": predictions,
            "features": keep, "dropped": dropped, "qc_dropped": qc_dropped}
