# SPDX-License-Identifier: AGPL-3.0-only
"""HDP-HSMM predictions belong to the requested series."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from tsseg.algorithms import HdpHsmmDetector


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("change", ["longer", "same_length", "in_place"])
def test_predict_on_changed_series_refits_without_changing_fitted_state(axis, change):
    x = np.column_stack([np.arange(12.0), np.arange(12.0) ** 2])
    data = x if axis == 0 else x.T
    detector = HdpHsmmDetector(n_iter=2, n_max_states=2, max_len=6, axis=axis).fit(data)
    fitted_labels = detector.predict(data).copy()
    fitted_likelihood = detector.log_likelihood_
    factor = detector._factor

    if change == "longer":
        changed = np.vstack([x, x[-4:]])
    else:
        changed = x[::-1].copy()
    changed_data = changed if axis == 0 else changed.T
    if change == "in_place":
        data[:] = changed_data
        changed_data = data

    rng_state = np.random.get_state()
    try:
        np.random.seed(123)
        expected = detector.clone().fit_predict(changed, axis=0)
        np.random.seed(123)
        with pytest.warns(UserWarning, match="differs from that given to fit"):
            actual = detector.predict(changed_data)
    finally:
        np.random.set_state(rng_state)

    assert actual.shape == (len(changed),)
    assert_array_equal(actual, expected)
    assert_array_equal(detector._states_seq, fitted_labels)
    assert detector.log_likelihood_ == fitted_likelihood
    assert detector._factor == factor


def test_predict_on_equal_values_reuses_the_fitted_sample(monkeypatch):
    x = np.arange(12.0)
    detector = HdpHsmmDetector(n_iter=1, n_max_states=2).fit(x)
    expected = detector._states_seq.copy()

    def unexpected_fit(*args, **kwargs):
        pytest.fail("Equal values must reuse the fitted sample")

    monkeypatch.setattr(HdpHsmmDetector, "_gibbs", unexpected_fit)
    assert_array_equal(detector.predict(x.copy()), expected)
