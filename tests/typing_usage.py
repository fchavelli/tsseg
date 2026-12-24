# SPDX-License-Identifier: AGPL-3.0-only
"""Typical calls of the public API, read by mypy and never run.

``assert_type`` fails when a call loses its type, ``Any`` included. The file is
in the ``files`` of ``[tool.mypy]``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

import tsseg
from tsseg.algorithms import BOCDOnlineDetector, PeltDetector
from tsseg.algorithms.base import BaseSegmenter
from tsseg.algorithms.utils import extract_cps, set_supervision
from tsseg.metrics import BaseMetric, Covering, F1Score, StateMatchingScore
from tsseg.metrics.change_point_detection import labels_to_change_points
from tsseg.testing import check_segmenter

if TYPE_CHECKING:
    # mypy knows this module even when the package is not installed.
    from typing_extensions import assert_type


def data() -> None:
    X, y = tsseg.load_mocap(trial=0)
    assert_type(X, np.ndarray)
    assert_type(y, np.ndarray)
    assert_type(tsseg.load_mocap("01"), tuple[np.ndarray, np.ndarray])


def catalog() -> None:
    offline = tsseg.list_detectors(detector_type="state_detection", online=False)
    assert_type(offline[0]["name"], str)
    assert_type(offline[0]["guided_by"], list[str])


def detectors(X: np.ndarray, y: np.ndarray) -> None:
    """The methods that return the detector keep its class."""
    detector = PeltDetector(penalty=10.0)
    assert_type(detector.fit(X), PeltDetector)
    assert_type(detector.fit(X).predict(X), np.ndarray)
    assert_type(detector.fit_predict(X, axis=0), np.ndarray)
    assert_type(detector.clone(random_state=0), PeltDetector)
    assert_type(detector.reset(), PeltDetector)
    assert_type(set_supervision(detector, n_cps=3), PeltDetector)
    assert_type(set_supervision(detector, y), PeltDetector)
    check_segmenter(detector, X)


def online_detectors(X: np.ndarray) -> None:
    detector = BOCDOnlineDetector()
    assert_type(detector.fit(X), BOCDOnlineDetector)
    assert_type(detector.update(X[0]), np.ndarray)
    assert_type(detector.events_, np.ndarray)
    assert_type(detector.n_seen_, int)
    assert_type(detector.reset_stream(), BOCDOnlineDetector)


def metrics(y: np.ndarray) -> None:
    """The metrics take lists as well as arrays."""
    assert_type(labels_to_change_points([0, 0, 1]), list[int])
    assert_type(F1Score().compute([10], [11], n_timepoints=20), dict[str, float])
    assert_type(
        Covering().compute(extract_cps(y), [5], n_timepoints=9), dict[str, float]
    )
    details = StateMatchingScore()([0, 1], y, return_errors=True)
    assert_type(details["errors"], Any)


def every_metric(metric: BaseMetric, y: np.ndarray) -> None:
    assert_type(metric(y, y), dict[str, Any])


class CustomDetector(BaseSegmenter):
    """A detector defined outside tsseg."""

    def __init__(self, *, window: int = 10, axis: int = 0) -> None:
        self.window = window
        super().__init__(axis=axis)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return np.arange(self.window, len(X), self.window)


def custom_detector(X: np.ndarray) -> None:
    assert_type(CustomDetector(window=5).fit(X).window, int)
