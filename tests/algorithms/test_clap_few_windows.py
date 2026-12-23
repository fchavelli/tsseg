# SPDX-License-Identifier: AGPL-3.0-only
"""CLaP on series with fewer than two windows between its change points.

``CLaP._cross_val_classifier`` returned ``np.copy([y])`` when fewer than two
windows were available: a 2D ``(1, n)`` array, which ``confusion_matrix``
refuses when ``n`` is 0 (``Found array with 0 feature(s)``). With no window at
all (the window longer than the series, or the exclusion zones around the
change points covering it), the merge loop and the final F1 score also had no
sample. Such a fit now keeps one state per segment.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("aeon")

from tsseg.algorithms.clap.clap import CLaP  # noqa: E402
from tsseg.algorithms.clap.clap_detector import ClapDetector  # noqa: E402


def _series(n: int = 60) -> np.ndarray:
    return np.random.default_rng(0).normal(size=(n, 2))


def test_no_window_keeps_one_state_per_segment():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clap = CLaP(window_size=80).fit(_series(), np.array([30]))
    assert clap.labels.tolist() == [0, 1]
    assert np.isnan(clap.cross_val_score)


def test_one_window_predictions_are_one_dimensional():
    clap = CLaP(window_size=10)
    X = np.zeros((1, 10))
    y = np.array([0])
    y_true, y_pred = clap._cross_val_classifier(X, y)
    assert y_true.shape == y_pred.shape == (1,)


def test_detector_with_a_window_longer_than_the_series():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        states = ClapDetector(window_size=80, change_points=[30]).fit_predict(_series())
    assert states.shape == (60,)
    assert len(np.unique(states[:30])) == len(np.unique(states[30:])) == 1
