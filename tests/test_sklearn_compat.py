"""spacr.sklearn_compat builds and reads a logistic regression under both scikit-learn APIs.

scikit-learn 1.10 renamed ``C`` to ``alpha`` (``alpha = 1 / C``); older
releases know only ``C``. Whichever one is installed, the other API is
checked here with a stand-in ``LogisticRegression`` so both branches run.
"""
from __future__ import annotations

import pytest

pytest.importorskip("sklearn")

import sklearn.linear_model

from spacr import sklearn_compat


class _WithC:
    """A ``LogisticRegression`` of scikit-learn before 1.10: only ``C``."""

    def __init__(self, C=1.0, max_iter=100):
        """Keep the arguments."""
        self.C, self.max_iter = C, max_iter


class _WithAlpha:
    """A ``LogisticRegression`` of scikit-learn 1.10 and later: ``alpha``."""

    def __init__(self, alpha=1.0, max_iter=100):
        """Keep the arguments."""
        self.alpha, self.max_iter = alpha, max_iter


def test_the_c_api_gets_c(monkeypatch):
    monkeypatch.setattr(sklearn.linear_model, "LogisticRegression", _WithC)
    model = sklearn_compat.logistic_regression(C=4.0, max_iter=7)
    assert isinstance(model, _WithC)
    assert (model.C, model.max_iter) == (4.0, 7)
    assert sklearn_compat.logistic_C(model) == 4.0


def test_the_alpha_api_gets_one_over_c(monkeypatch):
    monkeypatch.setattr(sklearn.linear_model, "LogisticRegression", _WithAlpha)
    model = sklearn_compat.logistic_regression(C=4.0, max_iter=7)
    assert isinstance(model, _WithAlpha)
    assert (model.alpha, model.max_iter) == (0.25, 7)
    assert sklearn_compat.logistic_C(model) == 4.0


def test_the_installed_scikit_learn_round_trips_c():
    model = sklearn_compat.logistic_regression(C=2.0)
    assert sklearn_compat.logistic_C(model) == pytest.approx(2.0)
