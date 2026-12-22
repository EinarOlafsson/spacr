"""Item 846: the per-figure effect table of plaque Figure mode.

Each row of compare_reported is one effect: the measured and reported log2
ratios to the reference condition, the wells behind each, and a 95% bootstrap
interval of the measured log2 ratio; score_figure_folder exports it as CSV.
"""
import math

import numpy as np
import pytest

from spacr import plaque_papers as pp


def _figure(wells, reported):
    """Wells per condition: ``wells`` = {strain: [mean areas]}, WT is the reference."""
    regions, labels, i = {}, {}, 0
    for strain, values in wells.items():
        for v in values:
            regions[str(i)] = {'seg': True, 'n': 1, 'mean_area': float(v), 'frac_area': 0.1}
            labels[str(i)] = (strain, '')
            i += 1
    quant = [{'panel': 'A', 'metric': 'plaque_area',
              'values': [{'strain': s, 'treatment': None, 'value': reported[s],
                          'is_reference': s == 'WT'} for s in wells]}]
    return {'quantification': quant, 'regions': regions, 'labelers': {'gold': labels.get}}


FIG = {'f1': _figure({'WT': [10, 12, 8, 10], 'dA': [5, 6, 4, 5], 'dB': [20, 20, 20]},
                     {'WT': 100, 'dA': 40, 'dB': 210})}


def test_rows_carry_log2_effects_wells_and_a_bootstrap_interval():
    rows = pp.compare_reported(FIG, {'compare_seed': 1})['rows'].set_index('strain')
    a, b = rows.loc['dA'], rows.loc['dB']
    assert a['measured_log2_ratio'] == pytest.approx(-1.0)
    assert a['reported_log2_ratio'] == pytest.approx(math.log2(0.4))
    assert (a['wells'], a['reference_wells']) == (4, 4) and b['wells'] == 3
    for row in (a, b):
        assert row['measured_log2_ci_low'] <= row['measured_log2_ratio'] <= row['measured_log2_ci_high']
    assert a['measured_log2_ci_high'] < 0 < b['measured_log2_ci_low']


def test_the_interval_is_seeded_and_leaves_the_permutations_alone():
    settings = {'compare_seed': 4, 'compare_permutations': 50}
    one, two = (pp.compare_reported(FIG, settings) for _ in range(2))
    assert one['rows'].equals(two['rows'])
    off = pp.compare_reported(FIG, settings, bootstrap=0)
    assert off['summary'] == one['summary']
    assert off['rows']['measured_log2_ci_low'].isna().all()


def test_the_interval_matches_a_plain_bootstrap():
    rng = np.random.default_rng(0)
    low, high = pp._bootstrap_log2_ratio([5, 6, 4, 5], [10, 12, 8, 10], 4000, rng)
    assert -1.4 < low < -1.0 < high < -0.6
    assert all(math.isnan(x) for x in pp._bootstrap_log2_ratio([1], [0, 0], 100, rng))
