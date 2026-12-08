"""Item 1197b: the OPS feature QC also flags a control spread that is noise.

* a column of 1/pi plus 1e-14 noise (``zernike_0``) is flagged;
* a column with real spread is not;
* an exactly constant column is still flagged;
* a median of 0 with a MAD of 0 is flagged, and a median of 0 with a tiny
  nonzero MAD is not flagged by the relative rule;
* files stamped before schema 1162 keep the exact-zero rule.
"""
import math

import numpy as np
import pandas as pd

from spacr import settings as S
from spacr.ops_engine import (_PH_RELATIVE_MAD, _ph_degenerate_feature,
                              _ph_relative_degenerate)

N = 40


def _flagged(column):
    """Whether the relative rule flags one control column."""
    values = pd.Series(np.asarray(column, dtype=float))
    control = pd.Series(True, index=values.index)
    wells = pd.Series("A1", index=values.index)
    return _ph_relative_degenerate(values, control, wells)


def test_one_over_pi_plus_noise_is_flagged():
    rng = np.random.default_rng(0)
    assert _flagged(1 / math.pi + rng.normal(0, 1e-14, N))


def test_real_spread_is_not_flagged():
    rng = np.random.default_rng(1)
    assert not _flagged(rng.normal(5.0, 1.0, N))


def test_an_exactly_constant_column_is_still_flagged():
    assert _flagged(np.full(N, 0.25))


def test_median_zero_needs_an_exactly_zero_mad():
    assert _flagged(np.zeros(N))
    tiny = np.zeros(N)
    tiny[:30] = np.linspace(-1e-12, 1e-12, 30)
    assert not _flagged(tiny)


def test_the_reason_uses_the_relative_wording():
    values = pd.Series(1 / math.pi + np.linspace(0, 1e-14, N))
    control = pd.Series(True, index=values.index)
    wells = pd.Series("A1", index=values.index)
    reason = _ph_degenerate_feature("cell_zernike_0", values, control, wells,
                                    relative=True)["reason"]
    assert f"below {_PH_RELATIVE_MAD:g} times their median" in reason
    old = _ph_degenerate_feature("cell_zernike_0", values, control, wells)
    assert "below" not in old["reason"]


def test_files_stamped_before_1162_keep_the_exact_zero_rule():
    assert S.DEFAULT_CHANGES[1162] == {"ops_feature_qc_relative_mad": False}
    old = {"plate": "P1"}
    S._fold_older_defaults(old, 1161)
    assert old["ops_feature_qc_relative_mad"] is False
    new = {"plate": "P1"}
    S._fold_older_defaults(new, S.SETTINGS_SCHEMA_VERSION)
    assert "ops_feature_qc_relative_mad" not in new
