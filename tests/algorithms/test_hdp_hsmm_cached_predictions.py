# SPDX-License-Identifier: AGPL-3.0-only
"""Editing HDP-HSMM predictions must preserve the fitted sample."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from tsseg.algorithms import HdpHsmmDetector


@pytest.fixture(autouse=True)
def _preserve_random_state():
    state = np.random.get_state()
    np.random.seed(0)
    try:
        yield
    finally:
        np.random.set_state(state)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("entry_point", ["predict", "fit_predict"])
def test_hdp_hsmm_prediction_edits_leave_fitted_sample_unchanged(axis, entry_point):
    x = np.column_stack([np.arange(12.0), np.arange(12.0) ** 2])
    data = x if axis == 0 else x.T
    detector = HdpHsmmDetector(n_iter=2, n_max_states=2, max_len=6, axis=axis)
    if entry_point == "fit_predict":
        result = detector.fit_predict(data)
    else:
        detector.fit(data)
        result = detector.predict(data)
    expected = detector._states_seq.copy()
    assert result.shape == (len(x),)
    assert_array_equal(result, expected)

    result[:] = -1

    assert_array_equal(detector._states_seq, expected)
    repeated = detector.predict(data.copy())
    assert_array_equal(repeated, expected)
    assert not np.shares_memory(result, detector._states_seq)
    assert not np.shares_memory(repeated, detector._states_seq)


def test_hdp_hsmm_predict_on_equal_values_reuses_the_fitted_sample(monkeypatch):
    x = np.arange(12.0)
    detector = HdpHsmmDetector(n_iter=2, n_max_states=2).fit(x)
    fitted = detector._states_seq
    expected = fitted.copy()
    likelihood, factor = detector.log_likelihood_, detector._factor

    def unexpected_fit(*args, **kwargs):
        pytest.fail("Equal values must reuse the fitted sample")

    monkeypatch.setattr(HdpHsmmDetector, "_gibbs", unexpected_fit)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = detector.predict(x.copy())
    assert_array_equal(result, expected)
    assert not np.shares_memory(result, fitted)
    assert detector._states_seq is fitted
    assert detector.log_likelihood_ == likelihood
    assert detector._factor == factor
