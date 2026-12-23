# SPDX-License-Identifier: AGPL-3.0-only AND BSD-3-Clause AND MIT
import warnings
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from ._support import (
    _aligned_labels,
    _check_change_point_intervals,
    _covers_all,
    _masked_covering,
    _sample_index,
    _supported_points,
)
from .base import BaseMetric

"""
F1 & Covering scores
Code adapted from TSSB (time-series-segmentation-benchmark)
https://github.com/ermshaua/time-series-segmentation-benchmark/blob/95a62b8e1e4e380313f187544c38f3400c1773e5/tssb/evaluation.py
Authors: Van den Burg, G.J.J. and Williams, C.K.I. from The Alan Turing Institute
"""


def labels_to_change_points(labels: Sequence[int] | np.ndarray) -> list[int]:
    """
    Convert label sequence into change points (CPs).

    Parameters:
        labels (list or np.array): Label sequence.

    Returns:
        list: Change points (CPs) including start (0) and end (n).
    """
    n = len(labels)
    # np.where finds indices where the condition is true.
    # np.diff(labels) is non-zero at each change point.
    cp_indices = np.where(np.diff(labels) != 0)[0] + 1
    # Return a list that always includes the start (0) and end (n) points.
    return [0, *cp_indices.tolist(), n]


def _warn_series_length_inferred(metric_name: str) -> None:
    """Warn that the series length is guessed from the change points."""
    warnings.warn(
        f"{metric_name}: the series length is inferred from the supplied change "
        "points. An interior change point can be treated as an endpoint. Pass "
        "n_timepoints=<observed series length> to compute(), or use equal-length "
        "label sequences with convert_labels_to_segments=True.",
        UserWarning,
        stacklevel=4,
    )


def _with_series_bounds(
    change_points: Iterable[int] | np.ndarray, n_timepoints: int
) -> list[int]:
    """Return ``change_points`` sorted, starting with ``0`` and ending with ``n``.

    The points may already include either boundary; the other points are kept
    as they are (duplicates included).
    """
    points = sorted(_sample_index(cp, "change points") for cp in change_points)
    if points and (points[0] < 0 or points[-1] > n_timepoints):
        raise ValueError(
            f"Change points must lie in [0, n_timepoints={n_timepoints}], "
            f"got {points[0]}..{points[-1]}"
        )
    if not points or points[0] != 0:
        points.insert(0, 0)
    if points[-1] != n_timepoints:
        points.append(n_timepoints)
    return points


def _prepare_change_points(
    y_true: Iterable[int] | np.ndarray,
    y_pred: Iterable[int] | np.ndarray,
    *,
    n_timepoints: int | None,
    convert_labels_to_segments: bool,
    metric_name: str,
) -> tuple[list[int], list[int]]:
    """Shared input handling of the change-point metrics.

    Labels are converted to change points (with ``0`` and ``n``) when
    ``convert_labels_to_segments`` is set; otherwise, when ``n_timepoints`` is
    given, both lists get the boundaries ``0`` and ``n_timepoints``, and when
    it is not, the points are returned as they are, with a warning.
    """
    if n_timepoints is not None:
        n_timepoints = _sample_index(n_timepoints, "n_timepoints")
    if convert_labels_to_segments:
        y_true, y_pred = _aligned_labels(y_true, y_pred)
        if n_timepoints is not None and len(y_true) != n_timepoints:
            raise ValueError(
                f"n_timepoints={n_timepoints} differs from the length of the "
                f"label sequences ({len(y_true)}, {len(y_pred)})"
            )
        return labels_to_change_points(y_true), labels_to_change_points(y_pred)
    if n_timepoints is None:
        _warn_series_length_inferred(metric_name)
        return list(y_true), list(y_pred)
    if n_timepoints < 1:
        raise ValueError(f"n_timepoints must be >= 1, got {n_timepoints}")
    return (
        _with_series_bounds(y_true, n_timepoints),
        _with_series_bounds(y_pred, n_timepoints),
    )


def _require_length_for_support(
    n_timepoints: int | None, convert_labels_to_segments: bool, metric_name: str
) -> None:
    """``scored_intervals`` lie in original coordinates: the length is needed."""
    if n_timepoints is None and not convert_labels_to_segments:
        raise ValueError(
            f"{metric_name}: scored_intervals needs n_timepoints (or label "
            "sequences with convert_labels_to_segments=True)"
        )


def _ensure_boundaries(
    y_true: list[int], y_pred: list[int]
) -> tuple[list[int], list[int]]:
    """Ensure both change-point lists include ``0`` and the series length ``T``.

    The series length is inferred as ``max(max(y_true), max(y_pred))``.
    If either list is empty the other is used to determine ``T``.

    This is critical for the Covering metrics:  without boundaries the
    first and last segments are silently dropped, producing wrong scores.
    """
    if not y_true and not y_pred:
        return [0], [0]

    all_points = (y_true or []) + (y_pred or [])
    T = max(all_points)

    def _add_bounds(cps: list[int], T: int) -> list[int]:
        s = set(cps)
        s.add(0)
        s.add(T)
        return sorted(s)

    return _add_bounds(y_true, T), _add_bounds(y_pred, T)


def _strip_boundaries(change_points: list[int], series_length: int | None) -> list[int]:
    """Remove leading/trailing boundaries from a change-point sequence."""

    if not change_points:
        return []

    filtered = []
    for point in change_points:
        if point == 0:
            continue
        if series_length is not None and point == series_length:
            continue
        filtered.append(point)
    return filtered


def _true_positives(y_true: list[int], y_pred: list[int], margin: int) -> int:
    """
    Compute true positives without double counting.

    Args:
        y_true: List of true change point locations.
        y_pred: List of predicted change point locations.
        margin: Maximum allowed distance between a true and a predicted change-point.

    Returns:
        The number of true positives.
    """
    # Make a copy so we don't modify the original
    temp_y_pred = set(y_pred)
    tp = 0
    # Sort true change points to handle cases where multiple true CPs
    # are close to the same predicted CP.
    for true_cp in sorted(y_true):
        # Find all predictions that are within the margin
        close_preds = [p for p in temp_y_pred if abs(true_cp - p) <= margin]

        if not close_preds:
            continue

        # Find the closest prediction
        closest_pred = min(close_preds, key=lambda p: abs(true_cp - p))

        # We have a match
        tp += 1
        # Remove the matched prediction to avoid double counting
        temp_y_pred.remove(closest_pred)

    return tp


class F1Score(BaseMetric):
    """Computes the F1-score for change point detection.

    A predicted change point is correct if it lies within ``margin`` of a true
    one, each being matched at most once.

    Parameters
    ----------
    margin : int or float, default=0.01
        Largest distance between a true and a predicted change point: a number
        of time points (int), or a fraction of the series length in [0, 1]
        (float).
    convert_labels_to_segments : bool, default=False
        Whether ``compute`` receives one label per time point instead of change
        points.
    **kwargs
        Set as attributes, without effect on the score.
    """

    def __init__(
        self,
        margin: int | float = 0.01,
        convert_labels_to_segments: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.margin = margin
        self.convert_labels_to_segments = convert_labels_to_segments

    def compute(  # type: ignore[override]
        self,
        y_true: Sequence[int] | np.ndarray,
        y_pred: Sequence[int] | np.ndarray,
        *,
        n_timepoints: int | None = None,
        scored_intervals: Sequence[tuple[int, int]] | None = None,
    ) -> dict[str, float]:
        """
        Computes the F1-score, precision, and recall.

        Args:
            y_true: List of true change points. Without ``n_timepoints``, the
                    last element must be the total number of time steps.
            y_pred: List of predicted change points.
            n_timepoints: Length of the series. When given, the change points
                    may include or omit the boundaries ``0`` and
                    ``n_timepoints``. When omitted, the length is read from
                    the last element of ``y_true`` and a ``UserWarning`` is
                    emitted (unless ``convert_labels_to_segments`` is set).
            scored_intervals: Half-open intervals ``[a, b)`` of the time
                    points where the reference can be judged (masked F1),
                    for a reference with gaps of unknown truth; see
                    :func:`tsseg.metrics.scored_islands`. An interval
                    ``[a, b)`` judges the change points ``a + 1`` to
                    ``b - 1``; true and predicted change points elsewhere
                    count for nothing, and a true and a predicted change point
                    match only inside the same interval. Requires
                    ``n_timepoints`` or ``convert_labels_to_segments``.
                    Default: the whole series.
        Returns:
            A dictionary with F1-score, precision, and recall. When neither
            list has a change point once the boundaries ``0`` and the series
            length are set aside (e.g. ``compute([n], [])``), all three are
            1.0; when only one of them is empty, all three are 0.0. With
            ``scored_intervals``, also ``n_supported`` (change-point
            positions that can be judged), ``n_scored`` and ``n_total``.

        Raises:
            ValueError: If ``scored_intervals`` supports no change-point
                    position.
        """
        if scored_intervals is not None:
            _require_length_for_support(
                n_timepoints, self.convert_labels_to_segments, type(self).__name__
            )
        if isinstance(y_true, np.ndarray):
            y_true = y_true.tolist()
        if isinstance(y_pred, np.ndarray):
            y_pred = y_pred.tolist()

        y_true, y_pred = _prepare_change_points(
            y_true,
            y_pred,
            n_timepoints=n_timepoints,
            convert_labels_to_segments=self.convert_labels_to_segments,
            metric_name=type(self).__name__,
        )

        if not y_true:
            # No series length to read: perfect only if nothing is predicted.
            value = 0.0 if y_pred else 1.0
            return {"score": value, "precision": value, "recall": value}

        # An empty y_pred goes on: once the boundaries are stripped, it is
        # scored like a prediction without change points ([n] or [0, n]).
        series_length = y_true[-1]

        margin = self.margin
        margin_rounded_to_zero = False
        if isinstance(margin, float):
            if not (0.0 <= margin <= 1.0):
                raise ValueError("Float margin must be between 0.0 and 1.0")
            computed_margin = int(margin * series_length)
            margin_rounded_to_zero = margin > 0 and computed_margin == 0
            margin = computed_margin

        margin = int(margin)
        if margin < 0:
            raise ValueError("Margin must be non-negative")

        filtered_true = _strip_boundaries(y_true, series_length)
        filtered_pred = _strip_boundaries(y_pred, series_length)

        support = {}
        groups = None
        if scored_intervals is not None:
            islands, n_supported = _check_change_point_intervals(
                scored_intervals, series_length
            )
            support = {
                "n_supported": n_supported,
                "n_scored": sum(b - a for a, b in islands),
                "n_total": series_length,
            }
            groups = list(
                zip(
                    _supported_points(filtered_true, islands),
                    _supported_points(filtered_pred, islands),
                    strict=True,
                )
            )
            filtered_true = [cp for t, _ in groups for cp in t]
            filtered_pred = [cp for _, p in groups for cp in p]

        if not filtered_true and not filtered_pred:
            return {
                "score": 1.0,
                "precision": 1.0,
                "recall": 1.0,
                **support,
            }

        if not filtered_true or not filtered_pred:
            return {
                "score": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                **support,
            }

        if margin_rounded_to_zero:
            warnings.warn(
                "Computed margin equals 0 samples for the given series length; "
                "the tolerance will have no effect.",
                UserWarning,
            )

        if groups is None:
            tp = _true_positives(filtered_true, filtered_pred, margin)
        else:
            tp = sum(_true_positives(t, p, margin) for t, p in groups if t and p)

        precision = tp / len(filtered_pred)
        recall = tp / len(filtered_true)

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * (precision * recall) / (precision + recall)

        return {
            "score": f1,
            "precision": precision,
            "recall": recall,
            **support,
        }


class Covering(BaseMetric):
    """
    Computes the Covering score for a segmentation.

    The Covering metric evaluates how well the predicted segments cover the
    ground truth segments. It is calculated as a weighted sum of the maximum
    Intersection over Union (IoU) for each ground truth segment, where the
    weight is the length of the ground truth segment. This implementation is
    based on the logic proposed in various segmentation evaluation studies.

    Parameters
    ----------
    convert_labels_to_segments : bool, default=False
        Whether ``compute`` receives one label per time point instead of change
        points.
    **kwargs
        Set as attributes, without effect on the score.
    """

    def __init__(self, convert_labels_to_segments: bool = False, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.convert_labels_to_segments = convert_labels_to_segments

    def _compute_segments(self, cp_indices: list[int]) -> list[tuple[int, int]]:
        """
        Convert change points to segment intervals.

        Args:
            cp_indices: List of change point indices.

        """
        return [(cp_indices[i], cp_indices[i + 1]) for i in range(len(cp_indices) - 1)]

    def compute(  # type: ignore[override]
        self,
        y_true: Sequence[int] | np.ndarray,
        y_pred: Sequence[int] | np.ndarray,
        *,
        n_timepoints: int | None = None,
        scored_intervals: Sequence[tuple[int, int]] | None = None,
    ) -> dict[str, float]:
        """
        Computes the Covering score.

        Args:
            y_true: Array of true change points. Without ``n_timepoints``, the
                    legacy series length is the largest coordinate in
                    ``y_true`` or ``y_pred``.
            y_pred: Array of predicted change points.
            n_timepoints: Length of the series. When given, the change points
                    may include or omit the boundaries ``0`` and
                    ``n_timepoints``. When omitted, a ``UserWarning`` is
                    emitted (unless ``convert_labels_to_segments`` is set).
            scored_intervals: Half-open intervals ``[a, b)`` of the time
                    points where the reference can be judged (masked
                    Covering); see :func:`tsseg.metrics.scored_islands`. True
                    and predicted segments are clipped to each interval of at
                    least two points and matched inside it only; the score is
                    weighted by the scored duration. Requires
                    ``n_timepoints`` or ``convert_labels_to_segments``.
                    Default: the whole series.

        Returns:
            A dictionary with the Covering score; with ``scored_intervals``,
            also ``n_scored`` (scored duration) and ``n_total``.

        Raises:
            ValueError: If ``scored_intervals`` has no interval of at least
                    two points.
        """
        if scored_intervals is not None:
            _require_length_for_support(
                n_timepoints, self.convert_labels_to_segments, type(self).__name__
            )
        if isinstance(y_true, np.ndarray):
            y_true = y_true.tolist()
        if isinstance(y_pred, np.ndarray):
            y_pred = y_pred.tolist()

        y_true, y_pred = _prepare_change_points(
            y_true,
            y_pred,
            n_timepoints=n_timepoints,
            convert_labels_to_segments=self.convert_labels_to_segments,
            metric_name=type(self).__name__,
        )

        support = {}
        if scored_intervals is not None:
            n = y_true[-1]
            islands, _ = _check_change_point_intervals(scored_intervals, n)
            if not _covers_all(islands, n):
                covering, _, duration = _masked_covering(y_true, y_pred, islands)
                return {"score": covering, "n_scored": duration, "n_total": n}
            support = {"n_scored": n, "n_total": n}

        y_true, y_pred = _ensure_boundaries(y_true, y_pred)

        gt_segments = self._compute_segments(y_true)
        pred_segments = self._compute_segments(y_pred)

        covering_score = 0.0
        p_idx = 0
        p_len = len(pred_segments)

        for gt_start, gt_end in gt_segments:
            segment_size = gt_end - gt_start
            if segment_size == 0:
                continue

            max_iou = 0.0

            # Advance pointer in predicted segments to find potential overlaps
            while p_idx < p_len and pred_segments[p_idx][1] <= gt_start:
                p_idx += 1

            # Check all predicted segments that could overlap with the current ground truth segment
            temp_idx = p_idx
            while temp_idx < p_len and pred_segments[temp_idx][0] < gt_end:
                pred_start, pred_end = pred_segments[temp_idx]

                # Calculate intersection and union
                intersection = max(0, min(gt_end, pred_end) - max(gt_start, pred_start))
                if intersection > 0:
                    union = (gt_end - gt_start) + (pred_end - pred_start) - intersection
                    iou = intersection / union if union > 0 else 0.0
                    max_iou = max(max_iou, iou)

                temp_idx += 1
            # Weight the maximum IoU by the segment size
            covering_score += segment_size * max_iou
        # Normalize by the total length of the ground truth segments
        total_length = sum(
            gt_end - gt_start for gt_start, gt_end in gt_segments if gt_end > gt_start
        )

        covering = covering_score / total_length if total_length > 0 else 0.0

        return {"score": covering, **support}


class HausdorffDistance(BaseMetric):
    """Computes the Hausdorff distance between two sets of change points.

    The distance is the largest distance from a change point of one set to
    the nearest change point of the other set. With ``n_timepoints`` or
    ``convert_labels_to_segments``, only the change points inside the series
    are compared: the boundaries ``0`` and ``n_timepoints`` are set aside, as
    in ``ruptures.metrics.hausdorff``.

    Parameters
    ----------
    convert_labels_to_segments : bool, default=False
        Whether ``compute`` receives one label per time point instead of change
        points.
    **kwargs
        Set as attributes, without effect on the score.
    """

    def __init__(self, convert_labels_to_segments: bool = False, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.convert_labels_to_segments = convert_labels_to_segments

    def compute(  # type: ignore[override]
        self,
        y_true: Sequence[int] | np.ndarray,
        y_pred: Sequence[int] | np.ndarray,
        *,
        n_timepoints: int | None = None,
    ) -> dict[str, float]:
        """
        Computes the Hausdorff distance.

        Args:
            y_true: Array of true change points (label sequence if
                    ``convert_labels_to_segments`` is set).
            y_pred: Array of predicted change points (label sequence if
                    ``convert_labels_to_segments`` is set).
            n_timepoints: Length of the series. When given, the change points
                    may include or omit the boundaries ``0`` and
                    ``n_timepoints``, which are not compared. When omitted
                    (and ``convert_labels_to_segments`` is not set), the two
                    arrays are compared as they are given, boundaries
                    included.

        Returns:
            A dictionary with the Hausdorff distance (``score`` and
            ``hausdorff_distance``), ``inf`` when either set has no change
            point to compare.
        """
        if n_timepoints is not None or self.convert_labels_to_segments:
            y_true, y_pred = _prepare_change_points(
                y_true,
                y_pred,
                n_timepoints=n_timepoints,
                convert_labels_to_segments=self.convert_labels_to_segments,
                metric_name=type(self).__name__,
            )
            # Both lists now start with 0 and end with the series length.
            y_true = _strip_boundaries(y_true, y_true[-1])
            y_pred = _strip_boundaries(y_pred, y_pred[-1])
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if y_true.size == 0 or y_pred.size == 0:
            return {"score": np.inf, "hausdorff_distance": np.inf}

        if {y_true.dtype.kind, y_pred.dtype.kind} == {"i", "u"}:
            # Keep mixed integer coordinates out of floating-point arithmetic.
            dtype = np.uint64 if y_true.min() >= 0 and y_pred.min() >= 0 else object
            y_true = y_true.astype(dtype, copy=False)
            y_pred = y_pred.astype(dtype, copy=False)
        true_points = y_true[:, np.newaxis]
        if y_true.dtype.kind == y_pred.dtype.kind == "u":
            # Subtract in descending order to avoid unsigned wraparound.
            dist_matrix = np.maximum(true_points, y_pred)
            dist_matrix -= np.minimum(true_points, y_pred)
        else:
            dist_matrix = np.abs(true_points - y_pred)

        h1 = np.max(np.min(dist_matrix, axis=1))
        h2 = np.max(np.min(dist_matrix, axis=0))

        distance = max(h1, h2)
        return {"score": distance, "hausdorff_distance": distance}
