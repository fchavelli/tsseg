# SPDX-License-Identifier: AGPL-3.0-only
"""Fitted ClaSP persistence must retain prediction and refit behavior."""

import pickle

import numpy as np
import pytest

pytest.importorskip("numba")

from tsseg.algorithms import ClaspDetector  # noqa: E402

pytestmark = pytest.mark.slow  # ClaSP compiles in each process


@pytest.fixture(autouse=True)
def _preserve_numpy_rng():
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)


@pytest.mark.parametrize("protocol", [4, 5])
@pytest.mark.parametrize("n_change_points", [0, 2])
@pytest.mark.parametrize("axis", [0, 1])
def test_fitted_clasp_pickle_preserves_predictions_and_refit(
    protocol, n_change_points, axis
):
    rng = np.random.default_rng(42)
    values = np.concatenate(
        [
            rng.normal(-0.8, 0.2, 180),
            rng.normal(0.5, 0.25, 240),
            rng.normal(-0.1, 0.1, 180),
        ]
    )
    X = values.reshape(-1, 1) if axis == 0 else values.reshape(1, -1)
    params = {
        "n_change_points": n_change_points,
        "window_size": 10,
        "n_estimators": 1,
        "n_jobs": 1,
        "axis": axis,
    }
    detector = ClaspDetector(**params).fit(X)
    fitted = detector.change_points_.copy()
    assert len(fitted) == n_change_points
    live_model = detector.model
    live_attributes = vars(live_model).copy()

    loaded = pickle.loads(pickle.dumps(detector, protocol=protocol))

    assert loaded.is_fitted
    assert loaded.get_params() == detector.get_params()
    np.testing.assert_array_equal(loaded.predict(X.copy()), fitted)
    np.testing.assert_array_equal(loaded.change_points_, fitted)
    np.testing.assert_array_equal(loaded.model.profile, live_model.profile)
    np.testing.assert_array_equal(detector.predict(X.copy()), fitted)
    assert detector.model is live_model
    assert vars(live_model).keys() == live_attributes.keys()
    for name, value in live_attributes.items():
        assert vars(live_model)[name] is value

    for other_values in (values[::-1].copy(), values[:400].copy()):
        other = (
            other_values.reshape(-1, 1) if axis == 0 else other_values.reshape(1, -1)
        )
        expected = ClaspDetector(**params).fit_predict(other)
        with pytest.warns(UserWarning, match="differs from that given to fit"):
            np.testing.assert_array_equal(loaded.predict(other), expected)
        np.testing.assert_array_equal(loaded.change_points_, fitted)
        np.testing.assert_array_equal(loaded.model.profile, live_model.profile)

    np.testing.assert_array_equal(loaded.fit_predict(other), expected)
    np.testing.assert_array_equal(loaded.change_points_, expected)
    np.testing.assert_array_equal(detector.change_points_, fitted)
