"""One place where spaCR meets scikit-learn changes between releases."""
from __future__ import annotations

import inspect
from typing import Any


def logistic_regression(C: float = 1.0, **kwargs: Any):
    """Build an L2 ``LogisticRegression`` with the inverse strength ``C``.

    scikit-learn 1.10 renamed ``C`` to ``alpha`` (``alpha = 1 / C``) and warns
    when ``C`` is passed; older releases only know ``C``.  The model fitted is
    the same on both.

    :param C: inverse regularisation strength, larger means a weaker penalty.
    :param kwargs: any other ``LogisticRegression`` argument, passed through.
    :returns: an unfitted ``LogisticRegression``.
    """
    from sklearn.linear_model import LogisticRegression
    if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
        return LogisticRegression(alpha=1.0 / float(C), **kwargs)
    return LogisticRegression(C=C, **kwargs)


def logistic_C(model: Any) -> float:
    """Return the inverse regularisation strength of a ``LogisticRegression``.

    :param model: a ``LogisticRegression``, built with ``C`` or with ``alpha``.
    :returns: ``C``, or ``1 / alpha`` where scikit-learn uses ``alpha``.
    """
    alpha = getattr(model, "alpha", None)
    if alpha is not None:
        return 1.0 / float(alpha)
    return float(model.C)
