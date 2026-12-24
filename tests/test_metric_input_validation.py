# SPDX-License-Identifier: AGPL-3.0-only
"""Check that metric inputs describe the same observed series."""

import numpy as np
import pytest

from tsseg.metrics import (
    AdjustedMutualInformation,
    AdjustedRandIndex,
    BidirectionalCovering,
    Covering,
    F1Score,
    GaussianF1Score,
    HausdorffDistance,
    NormalizedMutualInformation,
    StateMatchingScore,
    WeightedAdjustedRandIndex,
    WeightedNormalizedMutualInformation,
)

MASKED_POSITION_METRICS = (F1Score, Covering, BidirectionalCovering)
POSITION_METRICS = (*MASKED_POSITION_METRICS, GaussianF1Score, HausdorffDistance)
STATE_METRICS = (
    AdjustedMutualInformation,
    AdjustedRandIndex,
    NormalizedMutualInformation,
    StateMatchingScore,
    WeightedAdjustedRandIndex,
    WeightedNormalizedMutualInformation,
)


@pytest.mark.parametrize("metric_class", POSITION_METRICS)
@pytest.mark.parametrize("length", [10.5, True, np.inf])
def test_sparse_metrics_reject_invalid_explicit_lengths(metric_class, length):
    with pytest.raises(ValueError, match="n_timepoints.*integer"):
        metric_class()([], [], n_timepoints=length)


@pytest.mark.parametrize("metric_class", POSITION_METRICS)
@pytest.mark.parametrize("coordinate", [-0.5, 2.25, 10.5, True])
def test_explicit_length_rejects_inexact_positions(metric_class, coordinate):
    with pytest.raises(ValueError, match="change points.*integer"):
        metric_class().compute([2], [coordinate], n_timepoints=10)


@pytest.mark.parametrize("metric_class", POSITION_METRICS)
def test_integer_valued_positions_and_length_remain_accepted(metric_class):
    metric = metric_class()
    assert metric([2.0, 100.0], [2.0], n_timepoints=100.0) == metric(
        [2, 100], [2], n_timepoints=100
    )


@pytest.mark.parametrize("metric_class", POSITION_METRICS)
@pytest.mark.parametrize(
    ("y_true", "y_pred"), [([0, 1, 1], [7, 7]), ([], [7]), ([[0, 1]], [[7, 8]])]
)
def test_label_to_point_metrics_require_aligned_dense_labels(
    metric_class, y_true, y_pred
):
    with pytest.raises(ValueError, match="one-dimensional and of the same length"):
        metric_class(convert_labels_to_segments=True).compute(y_true, y_pred)


@pytest.mark.parametrize("metric_class", STATE_METRICS)
@pytest.mark.parametrize(
    ("y_true", "y_pred"), [([0, 1, 1], [7, 7]), ([], [7]), ([[0, 1]], [[7, 8]])]
)
def test_state_metrics_require_aligned_dense_labels(metric_class, y_true, y_pred):
    with pytest.raises(ValueError, match="one-dimensional and of the same length"):
        metric_class().compute(y_true, y_pred)


def test_empty_state_matching_score_keeps_requested_details():
    result = StateMatchingScore().compute(
        [], [], return_mapped=True, return_errors=True
    )
    assert result["score"] == 1.0
    assert result["errors"] == []
    assert result["mapped_pred"].shape == (0,)


@pytest.mark.parametrize("metric_class", (*MASKED_POSITION_METRICS, *STATE_METRICS))
def test_masked_metrics_reject_fractional_interval_endpoints(metric_class):
    is_position_metric = metric_class in MASKED_POSITION_METRICS
    values = [2] if is_position_metric else [0, 0, 1, 1]
    kwargs = {"n_timepoints": 4} if is_position_metric else {}
    with pytest.raises(ValueError, match="scored_intervals.*integer"):
        metric_class().compute(values, values, scored_intervals=[(-0.5, 4)], **kwargs)


@pytest.mark.parametrize("metric_class", MASKED_POSITION_METRICS)
def test_single_sample_mask_cannot_score_any_change_point(metric_class):
    with pytest.raises(ValueError, match="supports no change-point position"):
        metric_class().compute([], [], n_timepoints=1, scored_intervals=[(0, 1)])


def test_masked_fractional_margin_uses_the_observed_length():
    metric = F1Score(margin=0.05)
    short = metric([10], [12], n_timepoints=30, scored_intervals=[(0, 20), (27, 30)])
    long = metric([10], [12], n_timepoints=70, scored_intervals=[(0, 20), (67, 70)])
    assert short["n_scored"] == long["n_scored"] == 23
    assert short["score"] == 0.0
    assert long["score"] == 1.0


@pytest.mark.parametrize("metric_class", (F1Score, GaussianF1Score))
def test_duplicate_truth_keeps_existing_event_counts(metric_class):
    result = metric_class().compute(
        [0, 10, 10, 60, 100, 100], [10, 60], n_timepoints=100
    )
    assert result["precision"] == 1.0
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["score"] == pytest.approx(0.8)


@pytest.mark.parametrize(
    "metric_class", (Covering, BidirectionalCovering, HausdorffDistance)
)
def test_duplicate_coordinates_leave_segment_and_set_scores_unchanged(metric_class):
    metric = metric_class()
    assert metric([0, 10, 10, 60, 100, 100], [11, 11, 60], n_timepoints=100) == metric(
        [10, 60], [11, 60], n_timepoints=100
    )
