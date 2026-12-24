# SPDX-License-Identifier: AGPL-3.0-only
"""Boundary cases for the random segmentation baseline."""

import numpy as np
import pytest

from tsseg.algorithms import RandomDetector


@pytest.mark.parametrize("prediction_after_fit", [False, True])
def test_guided_random_rejects_change_point_in_one_sample(prediction_after_fit):
    """A positive requested count cannot fit a one-sample series."""
    detector = RandomDetector(
        semi_supervised=True, n_change_points=1, n_states=2, random_state=0
    )
    series = np.zeros(1)
    if prediction_after_fit:
        detector.fit(np.zeros(4))

    with pytest.raises(ValueError, match="at most 0 fit the series length"):
        if prediction_after_fit:
            detector.predict(series)
        else:
            detector.fit_predict(series)


@pytest.mark.parametrize("n_samples", [1, 2, 5])
def test_guided_random_accepts_maximum_change_point_count(n_samples):
    """Every boundary can be selected, including no boundary for one sample."""
    detector = RandomDetector(
        semi_supervised=True,
        n_change_points=n_samples - 1,
        n_states=2,
        random_state=0,
    )

    labels = detector.fit_predict(np.zeros(n_samples))

    np.testing.assert_array_equal(detector.breakpoints_, np.arange(1, n_samples))
    assert labels.shape == (n_samples,)
    assert np.count_nonzero(np.diff(labels)) == n_samples - 1
    assert detector.n_change_points_drawn_ == n_samples - 1


def test_unsupervised_random_accepts_one_sample():
    detector = RandomDetector(random_state=0)

    labels = detector.fit_predict(np.zeros(1))

    assert labels.shape == (1,)
    assert detector.breakpoints_.size == detector.n_change_points_drawn_ == 0
