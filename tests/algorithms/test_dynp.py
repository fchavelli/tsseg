# SPDX-License-Identifier: AGPL-3.0-only
"""DynpDetector: deprecation of the ``semi_supervised`` parameter."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from tsseg.algorithms import DynpDetector


def _series() -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.concatenate([rng.normal(0, 1, 60), rng.normal(5, 1, 60)])


@pytest.mark.parametrize("value", [True, False])
def test_semi_supervised_is_deprecated(value):
    with pytest.warns(FutureWarning, match="semi_supervised parameter is deprecated"):
        detector = DynpDetector(n_cps=1, semi_supervised=value)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        baseline = DynpDetector(n_cps=1)
    X = _series()
    np.testing.assert_array_equal(detector.fit_predict(X), baseline.fit_predict(X))


def test_default_does_not_warn_and_round_trips():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        detector = DynpDetector(n_cps=1)
        assert detector.semi_supervised is None
        DynpDetector(**detector.get_params())
        detector.clone()
