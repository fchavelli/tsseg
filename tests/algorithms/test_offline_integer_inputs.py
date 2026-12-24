# SPDX-License-Identifier: AGPL-3.0-only
"""Offline detectors accept integer series without integer-only arithmetic."""

from __future__ import annotations

import numpy as np
import pytest

import tsseg.algorithms as algorithms
from tsseg.algorithms.ggs.detector import _GGS


def _integer_series(dtype, offset, n=80, channels=2):
    data = np.random.default_rng(0).integers(0, 10, (n, channels))
    data[n // 2 :] += 20
    return (data + offset).astype(dtype)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("GreedyGaussianDetector", {"k_max": 1, "random_state": 0}),
        ("EAggloDetector", {"member": np.repeat(np.arange(8), 10)}),
        (
            "ClaspDetector",
            {
                "n_change_points": 1,
                "window_size": 4,
                "n_estimators": 1,
                "n_jobs": 1,
            },
        ),
        (
            "ClapDetector",
            {
                "n_change_points": 1,
                "window_size": 4,
                "classifier": "quant",
                "n_splits": 2,
                "n_jobs": 1,
                "random_state": 0,
            },
        ),
    ],
)
@pytest.mark.parametrize("dtype", [np.uint8, np.int16])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("method", ["fit_predict", "fit_then_predict"])
def test_integer_predictions_match_the_same_values_as_floats(
    name, params, dtype, axis, method
):
    if name != "GreedyGaussianDetector":
        pytest.importorskip("numba")
    if name == "ClapDetector":
        pytest.importorskip("aeon")
    cls = getattr(algorithms, name)
    X = _integer_series(dtype, 100)
    if axis == 1:
        X = X.T
    original = X.copy()
    X.flags.writeable = False
    # The ClaSP engine reseeds NumPy; do not leak that state to other tests.
    state = np.random.get_state()
    try:
        reference = cls(axis=axis, **params).fit_predict(X.astype(float))
        detector = cls(axis=axis, **params)
        if method == "fit_predict":
            actual = detector.fit_predict(X)
        else:
            actual = detector.fit(X).predict(X)
    finally:
        np.random.set_state(state)

    np.testing.assert_array_equal(actual, reference)
    np.testing.assert_array_equal(X, original)


@pytest.mark.parametrize(
    ("dtype", "offset"), [(np.uint8, 100), (np.int16, 200), (np.int32, 100_000)]
)
@pytest.mark.parametrize("channels", [1, 2])
def test_integer_ggs_split_matches_the_direct_covariance_objective(
    dtype, offset, channels
):
    data = _integer_series(dtype, offset, n=24, channels=channels)
    original = data.copy()
    engine = _GGS(lamb=1.0)
    direct = {
        i: engine.log_likelihood(data[:i]) + engine.log_likelihood(data[i:])
        for i in range(2, len(data) - 1)
    }
    best = min(direct, key=direct.get)

    index, gain = engine.add_new_change_point(data)

    assert index == best == 12
    np.testing.assert_allclose(
        gain, direct[best] - engine.log_likelihood(data), rtol=1e-6
    )
    np.testing.assert_array_equal(data, original)
