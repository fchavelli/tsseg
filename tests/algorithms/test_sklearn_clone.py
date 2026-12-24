# SPDX-License-Identifier: AGPL-3.0-only
"""Every detector survives scikit-learn's ``clone``.

``sklearn.base.clone`` rebuilds an estimator from ``get_params()`` and checks
that the constructor stores each parameter as given (the same object), as
pipelines, meta-estimators and model selection tools rely on. A constructor
that rebuilds a parameter (``tuple(...)``, ``x or {}``) fails this check.
Deprecated detectors are not covered.
"""

from __future__ import annotations

import warnings

import pytest
from sklearn.base import clone

from .conftest import make_instance


def _is_deprecated(cls, ovr) -> bool:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        make_instance(cls, ovr)
    return any(
        issubclass(w.category, FutureWarning)
        and f"{cls.__name__} is deprecated" in str(w.message)
        for w in caught
    )


def test_sklearn_clone(algorithm):
    name, cls, ovr, instance = algorithm
    if _is_deprecated(cls, ovr):
        pytest.skip(f"{name} is deprecated")
    cloned = clone(instance)
    assert type(cloned) is cls
    assert cloned is not instance
    assert set(cloned.get_params(deep=False)) == set(instance.get_params(deep=False))
