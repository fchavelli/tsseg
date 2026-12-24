# SPDX-License-Identifier: AGPL-3.0-only
"""Evaluate online change point detections by their emission times."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import Any

import numpy as np

from tsseg.algorithms.base_online import EVENT_DTYPE

from .base import BaseMetric

__all__ = ["OnlineF1Score"]


def _positive_integer(value: Any, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _check_inputs(y_true: Any, y_pred: Any, n_timepoints: int) -> np.ndarray:
    truth = np.asarray(y_true)
    if truth.ndim != 1 or (truth.size and truth.dtype.kind not in "iu"):
        raise ValueError("y_true must be a one-dimensional sequence of integer indices")
    if (
        np.any(truth <= 0)
        or np.any(truth >= n_timepoints)
        or np.any(truth[1:] <= truth[:-1])
    ):
        raise ValueError(
            "y_true must be strictly increasing with 0 < change point < n_timepoints; "
            "omit the boundaries 0 and n_timepoints"
        )
    if not isinstance(y_pred, np.ndarray) or y_pred.dtype != EVENT_DTYPE:
        raise TypeError("y_pred must be an EVENT_DTYPE array")
    if y_pred.ndim != 1:
        raise ValueError("y_pred must be a one-dimensional EVENT_DTYPE array")
    positions, times = y_pred["position"], y_pred["detection_time"]
    if (
        np.any(positions <= 0)
        or np.any(positions > times)
        or np.any(times >= n_timepoints)
        or np.any(positions[1:] <= positions[:-1])
        or np.any(times[1:] < times[:-1])
    ):
        raise ValueError(
            "y_pred must have strictly increasing positions, non-decreasing "
            "detection times, and 0 < position <= detection_time < n_timepoints"
        )
    return truth


class OnlineF1Score(BaseMetric):
    """F1 under a detection deadline, with delay and false-alarm diagnostics.

    For a true change ``c_i``, the first event with detection time ``tau`` in
    ``[c_i, min(c_i + max_delay, c_{i+1}))`` is a true positive. The last
    change has no next-change bound. Every other event is a false positive,
    including alarms before the first change, after a deadline, or following
    an already matched event in the same interval. Unmatched changes are
    false negatives. Events sharing a detection time retain their log order.

    Parameters
    ----------
    max_delay : int
        Positive detection deadline in points. The upper bound is excluded:
        ``max_delay=1`` only accepts an alarm emitted at the true change.
        Choose this deadline for the application; there is no default.

    Notes
    -----
    Matching uses detection time alone. The estimated position determines
    localization error, and the event's score is ignored (including NaN).
    All timestamps are zero-based indices, as in ``BaseOnlineSegmenter``.
    Delay is measured from the true change, not the estimated position.

    If both truth and events are empty, F1, precision and recall are 1.
    If just one is empty, all three are 0, as for ``F1Score``. Delay and
    localization summaries are NaN whenever there is no true positive.

    Examples
    --------
    >>> from tsseg.algorithms.base_online import make_events
    >>> events = make_events([9, 19, 29], [12, 23, 36])
    >>> result = OnlineF1Score(max_delay=5)(
    ...     [10, 20, 30], events, n_timepoints=100
    ... )
    >>> result["score"]
    0.6666666666666666
    >>> result["mean_delay"], result["false_alarms_per_10000"]
    (2.5, 100.0)
    """

    def __init__(self, *, max_delay: int) -> None:
        super().__init__()
        self.max_delay = _positive_integer(max_delay, "max_delay")

    def compute(  # type: ignore[override]
        self,
        y_true: Sequence[int] | np.ndarray,
        y_pred: np.ndarray,  # type: ignore[override]
        *,
        n_timepoints: int,
    ) -> dict[str, float]:
        """Score true change points against a complete online event log.

        Parameters
        ----------
        y_true : array-like of int, shape (n_changes,)
            Strictly increasing true change points, excluding 0 and
            ``n_timepoints``. Pass indices rather than dense state labels.
        y_pred : np.ndarray, shape (n_events,)
            Structured array of dtype
            :data:`~tsseg.algorithms.base_online.EVENT_DTYPE`, for example
            ``detector.events_`` after ``detector.update(X)``. Positions
            must increase strictly, detection times must not decrease, and
            ``0 < position <= detection_time < n_timepoints``. The input is
            neither reordered nor modified.
        n_timepoints : int
            Positive number of observed points, required explicitly. It
            supplies the denominator of the false-alarm rate; it is never
            inferred from the last change point or the event log.

        Returns
        -------
        dict[str, float]
            ``score`` is F1@D (higher is better), with ``precision`` and
            ``recall``. ``mean_delay`` and ``median_delay`` summarize
            ``detection_time - true_change`` over true positives, in points.
            ``false_alarms_per_10000`` is the number of unmatched events
            multiplied by ``10000 / n_timepoints``.
            ``mean_localization_error`` averages
            ``abs(position - true_change)`` over true positives, in points.
            Smaller delay, false-alarm rate and localization error are better.
            No matches means NaN for both delays and localization error.

        Raises
        ------
        TypeError
            If ``y_pred`` is not an ``EVENT_DTYPE`` array.
        ValueError
            If the length, change points or event log violate the contract.
        """
        n = _positive_integer(n_timepoints, "n_timepoints")
        truth = _check_inputs(y_true, y_pred, n)
        delays, errors = [], []
        change_index, last_matched = -1, -1
        for event in y_pred:
            time = int(event["detection_time"])
            while change_index + 1 < truth.size and truth[change_index + 1] <= time:
                change_index += 1
            if change_index < 0 or change_index == last_matched:
                continue
            change = int(truth[change_index])
            # Subtraction avoids overflowing c_i + max_delay near int64 limits.
            if time - change < self.max_delay:
                delays.append(time - change)
                errors.append(abs(int(event["position"]) - change))
                last_matched = change_index

        n_matches, n_events, n_changes = len(delays), y_pred.size, truth.size
        if n_events == n_changes == 0:
            precision = recall = f1 = 1.0
        else:
            precision = n_matches / n_events if n_events else 0.0
            recall = n_matches / n_changes if n_changes else 0.0
            f1 = 2 * n_matches / (n_events + n_changes)
        return {
            "score": f1,
            "precision": precision,
            "recall": recall,
            "mean_delay": float(np.mean(delays)) if n_matches else float("nan"),
            "median_delay": float(np.median(delays)) if n_matches else float("nan"),
            "false_alarms_per_10000": (n_events - n_matches) * 10000.0 / n,
            "mean_localization_error": float(np.mean(errors))
            if n_matches
            else float("nan"),
        }
