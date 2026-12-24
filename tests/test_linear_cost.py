# SPDX-License-Identifier: AGPL-3.0-only
"""Least-squares segment costs include residuals for rank-deficient designs."""

import pickle

import numpy as np
import pytest

from tsseg.algorithms import DynpDetector, PeltDetector
from tsseg.algorithms.ruptures.costs import CostLinear


@pytest.mark.parametrize("n_samples,n_covariates", [(8, 2), (2, 3)])
def test_rank_deficient_linear_cost(n_samples, n_covariates):
    target = np.arange(n_samples, dtype=float)
    signal = np.column_stack((target, np.ones((n_samples, n_covariates))))
    # With only constant covariates the fitted value is the target mean.
    expected = np.square(target - target.mean()).sum()
    assert CostLinear().fit(signal).error(0, n_samples) == pytest.approx(expected)


def test_full_row_rank_can_interpolate_every_observation():
    signal = np.array([[1.0, 1.0, 2.0, 1.0], [-2.0, 1.0, 1.0, -1.0]])
    assert CostLinear().fit(signal).error(0, len(signal)) == 0.0


def _intercept_change(boundary):
    target = np.resize([1.0, 2.0], 12)
    target[boundary:] += 9
    return np.column_stack((target, np.ones((12, 2))))


@pytest.mark.parametrize(
    "detector_type,criterion",
    [(PeltDetector, {"penalty": 5}), (DynpDetector, {"n_cps": 1})],
)
@pytest.mark.parametrize("axis,dtype", [(0, np.float16), (1, ">f8")])
def test_linear_search_with_redundant_covariates(detector_type, criterion, axis, dtype):
    backing = np.zeros((24, 3), dtype=dtype)
    signal = backing[::2]
    signal[:] = _intercept_change(4)
    x = signal.view() if axis == 0 else signal.T
    x.flags.writeable = False
    detector = detector_type(model="linear", jump=1, axis=axis, **criterion)

    np.testing.assert_array_equal(detector.fit_predict(x), [4])
    np.testing.assert_array_equal(signal, _intercept_change(4))
    restored = pickle.loads(pickle.dumps(detector))
    np.testing.assert_array_equal(restored.predict(x), [4])

    # Mutate the backing buffer and reuse the read-only input view.
    signal[:] = _intercept_change(6)
    for model in (detector, restored):
        np.testing.assert_array_equal(model.predict(x), [6])
    np.testing.assert_array_equal(signal, _intercept_change(6))
