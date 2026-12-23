# SPDX-License-Identifier: AGPL-3.0-only
"""Experimental fuzzy F1 metric for change point detection.

This module introduces a differentiable alternative to the classic F1-score.
Instead of relying on a hard margin around each change point, it evaluates
predictions with a Gaussian reward that decays smoothly as the predicted
change point drifts away from the ground truth. The default configuration uses
the same Gaussian width for every change point, derived from a single fraction
of the series length so that no event is implicitly favoured.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.optimize import linear_sum_assignment

from .base import BaseMetric
from .change_point_detection import _prepare_change_points


def _ensure_list(values: Iterable[int] | None) -> list[int]:
    """Helper to coerce an iterable to a sorted list of integers."""

    if values is None:
        return []
    return sorted(int(v) for v in values)


def _strip_boundaries(cps: Sequence[int], series_length: int | None) -> list[int]:
    """Remove boundary markers (0 and series length) from a list of change points."""

    if not cps:
        return []
    stripped = []
    for point in cps:
        if point == 0:
            continue
        if series_length is not None and point == series_length:
            continue
        stripped.append(point)
    return stripped


def _infer_series_length(cps: Sequence[int]) -> int | None:
    """Best-effort inference of the total number of time steps.

    We assume that the last element corresponds to the series length when
    boundaries are included (as in the existing F1 metric). If this assumption
    fails, ``None`` is returned and downstream helpers fall back to defaults.
    """

    if not cps:
        return None
    return int(max(cps))


def _adaptive_sigma(
    cps: Sequence[int], index: int, series_length: int | None, *, min_sigma: float = 1.0
) -> float:
    """Legacy adaptive sigma based on neighbour spacing."""

    current = cps[index]
    neighbours: list[float] = []

    if index > 0:
        neighbours.append(current - cps[index - 1])
    if index < len(cps) - 1:
        neighbours.append(cps[index + 1] - current)

    if neighbours:
        sigma = max(min_sigma, 0.5 * (sum(neighbours) / len(neighbours)))
    else:
        if series_length is None:
            sigma = max(min_sigma, 10.0)
        else:
            sigma = max(min_sigma, 0.1 * series_length)

    return float(sigma)


def _fixed_sigma(
    series_length: int | None, *, sigma_fraction: float, min_sigma: float = 1.0
) -> float:
    """Sigma shared by all change points, proportional to the series length."""

    if series_length is None:
        raise ValueError(
            "Cannot compute fixed Gaussian width without a defined series length."
        )

    return float(max(min_sigma, sigma_fraction * series_length))


def _local_sigma(
    cps: Sequence[int],
    index: int,
    series_length: int | None,
    *,
    adaptive: bool,
    sigma_fraction: float,
    min_sigma: float,
) -> float:
    """Unified entry point used by internal helpers."""

    if adaptive:
        return _adaptive_sigma(cps, index, series_length, min_sigma=min_sigma)
    return _fixed_sigma(
        series_length, sigma_fraction=sigma_fraction, min_sigma=min_sigma
    )


@dataclass
class GaussianMatchResult:
    """Container storing intermediate results of the fuzzy matching."""

    matched_weight: float
    used_true: list[int]
    used_pred: list[int]


def _max_weight_matching(
    true_cps: Sequence[int],
    pred_cps: Sequence[int],
    sigma_getter: Callable[[int, int], float],
) -> GaussianMatchResult:
    """Maximum-weight bipartite matching on the Gaussian weights.

    The reward of the pair (true ``c``, predicted ``p``) is
    ``exp(-0.5 * ((p - c) / sigma) ** 2)``, with the width ``sigma`` of ``c``.
    Each true change point is paired with at most one prediction and each
    prediction with at most one true change point, so that the summed reward
    is maximal (a rectangular assignment problem, solved exactly by
    :func:`scipy.optimize.linear_sum_assignment`). Taking the largest rewards
    first is not enough: with ``sigma = 4``, true ``[100, 104]`` and predicted
    ``[103, 107]``, it pairs ``(104, 103)`` and leaves ``(100, 107)``, for a
    total of ``1.19`` instead of ``1.51``.
    """

    if not true_cps or not pred_cps:
        return GaussianMatchResult(0.0, [], [])

    true_arr = np.asarray(true_cps, dtype=float)
    pred_arr = np.asarray(pred_cps, dtype=float)
    sigmas = np.array(
        [sigma_getter(i, true_cp) for i, true_cp in enumerate(true_cps)], dtype=float
    )
    distances = np.abs(pred_arr[np.newaxis, :] - true_arr[:, np.newaxis])
    weights = np.exp(-0.5 * (distances / sigmas[:, np.newaxis]) ** 2)

    rows, cols = linear_sum_assignment(weights, maximize=True)
    # Pairs of zero reward (beyond the float range) are not matches.
    keep = weights[rows, cols] > 0
    rows, cols = rows[keep], cols[keep]

    return GaussianMatchResult(
        float(weights[rows, cols].sum()), rows.tolist(), cols.tolist()
    )


class GaussianF1Score(BaseMetric):
    """Gaussian-weighted alternative to the classic F1 score.

    The metric operates in three conceptual steps:

    1. **Preparation** – obtain the series length, convert optional label
        sequences into change point lists, and remove boundary markers.
    2. **Gaussian matching** – every true change point is associated with a
        Gaussian of width ``sigma_fraction * n`` (clamped below by ``min_sigma``).
        Predictions are rewarded according to that shared kernel, and each
        prediction is paired with at most one true change point (and vice
        versa) so that the summed reward is maximal (an optimal assignment,
        not a greedy one).
    3. **Soft precision & recall** – derive precision and recall from the sum of
        Gaussian rewards, yielding a fuzzy F1 in :math:`[0, 1]`.

    Special cases are handled explicitly:

    * **No ground-truth change point** – if the data really is stationary and no
        change points are predicted either, we return the perfect score 1.0.
        Conversely, predicting spurious changes yields a zero score.
    * **Single change point** – the Gaussian spread still follows the global
        fraction, ensuring a consistent reward scale across all events.

    Parameters
    ----------
    sigma_fraction : float, default=0.01
        Width of the Gaussians, as a fraction of the series length. Finite and
        non-negative.
    min_sigma : float, default=1.0
        Smallest width, in time points. Finite and strictly positive, so that
        the width never reaches zero.
    adaptive_sigma : bool, default=False
        Whether to use half the mean distance to the neighbouring true change
        points as width, instead of ``sigma_fraction``. With a single change
        point, a tenth of the series length.
    convert_labels_to_segments : bool, default=False
        Whether ``compute`` receives one label per time point instead of change
        points.
    """

    def __init__(
        self,
        *,
        sigma_fraction: float = 0.01,
        min_sigma: float = 1.0,
        adaptive_sigma: bool = False,
        convert_labels_to_segments: bool = False,
    ) -> None:
        super().__init__()
        self.sigma_fraction = float(sigma_fraction)
        self.min_sigma = float(min_sigma)
        if not isfinite(self.sigma_fraction) or self.sigma_fraction < 0:
            raise ValueError("sigma_fraction must be finite and non-negative")
        if not isfinite(self.min_sigma) or self.min_sigma <= 0:
            raise ValueError("min_sigma must be finite and strictly positive")
        self.adaptive_sigma = bool(adaptive_sigma)
        self.convert_labels_to_segments = bool(convert_labels_to_segments)

    def compute(  # type: ignore[override]
        self,
        y_true: Iterable[int] | np.ndarray,
        y_pred: Iterable[int] | np.ndarray,
        *,
        n_timepoints: int | None = None,
    ) -> dict[str, float]:
        """Return the Gaussian-weighted precision, recall, and F1 score.

        Parameters
        ----------
        y_true, y_pred:
            True and predicted change points (or label sequences with
            ``convert_labels_to_segments=True``). Without ``n_timepoints``,
            the legacy series length is the largest element of ``y_true``.
        n_timepoints:
            Length of the series. When given, the change points may include
            or omit the boundaries ``0`` and ``n_timepoints``. When omitted, a
            ``UserWarning`` is emitted (unless ``convert_labels_to_segments``
            is set).
        """

        if not self.convert_labels_to_segments:
            y_true = [] if y_true is None else y_true
            y_pred = [] if y_pred is None else y_pred
        y_true, y_pred = _prepare_change_points(
            y_true,
            y_pred,
            n_timepoints=n_timepoints,
            convert_labels_to_segments=self.convert_labels_to_segments,
            metric_name=type(self).__name__,
        )

        y_true_list = _ensure_list(y_true)
        y_pred_list = _ensure_list(y_pred)

        series_length = _infer_series_length(y_true_list)
        true_cps = _strip_boundaries(y_true_list, series_length)
        pred_cps = _strip_boundaries(y_pred_list, series_length)

        # Handle degenerate scenarios explicitly for clarity.
        if not true_cps and not pred_cps:
            return {
                "score": 1.0,
                "precision": 1.0,
                "recall": 1.0,
                "matched_weight": 0.0,
            }

        if not true_cps and pred_cps:
            return {
                "score": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "matched_weight": 0.0,
            }

        if true_cps and not pred_cps:
            return {
                "score": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "matched_weight": 0.0,
            }

        sigma_cache: dict[int, float] = {}

        def _sigma_for(index: int, cp: int) -> float:
            if self.adaptive_sigma:
                key = index
            else:
                key = -1
            if key not in sigma_cache:
                sigma_cache[key] = _local_sigma(
                    true_cps,
                    index,
                    series_length,
                    adaptive=self.adaptive_sigma,
                    sigma_fraction=self.sigma_fraction,
                    min_sigma=self.min_sigma,
                )
            return sigma_cache[key]

        match = _max_weight_matching(true_cps, pred_cps, _sigma_for)

        matched_weight = match.matched_weight
        n_pred = len(pred_cps)
        n_true = len(true_cps)

        precision = matched_weight / n_pred if n_pred else 0.0
        recall = matched_weight / n_true if n_true else 0.0

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        return {
            "score": float(f1),
            "precision": float(precision),
            "recall": float(recall),
            "matched_weight": float(matched_weight),
        }
