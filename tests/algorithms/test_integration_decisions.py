# SPDX-License-Identifier: AGPL-3.0-only
"""Observable API decisions from the integration audit."""

import numpy as np
import pytest

from tsseg.algorithms import BOCDDetector, SeededBinSegDetector, TiccDetector


def test_seeded_randomness_tag_tracks_parameter_changes_before_fit():
    detector = SeededBinSegDetector()
    detector.set_params(intervals="wild")
    assert detector.get_tag("non_deterministic") is True
    detector.set_params(random_state=1)
    assert detector.get_tag("non_deterministic") is False
    detector.set_params(intervals="seeded", random_state=None)
    assert detector.get_tag("non_deterministic") is False


def test_map_warns_for_inactive_marginal_parameters_without_changing_results():
    x = np.random.default_rng(0).normal(size=50)
    settings = {"min_distance": 5, "max_candidates": 20}
    expected = BOCDDetector(**settings).fit_predict(x)
    with pytest.warns(FutureWarning, match="truncate, cp_prob_threshold ignored"):
        actual = BOCDDetector(
            truncate=-20, cp_prob_threshold=0.9, **settings
        ).fit_predict(x)
    np.testing.assert_array_equal(actual, expected)


def test_ticc_warns_for_inactive_threshold_without_changing_results():
    x = np.random.default_rng(0).normal(size=(30, 2))
    settings = {"window_size": 2, "n_states": 1, "maxIters": 1}
    expected = TiccDetector(**settings).fit_predict(x)
    with pytest.warns(FutureWarning, match="threshold is inactive"):
        actual = TiccDetector(threshold=0.123, **settings).fit_predict(x)
    np.testing.assert_array_equal(actual, expected)
