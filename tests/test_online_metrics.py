# SPDX-License-Identifier: AGPL-3.0-only
"""Hand-computed detection-time matching and online event integration."""

from __future__ import annotations

import numpy as np
import pytest

from tsseg.algorithms.base_online import (
    EVENT_DTYPE,
    BaseOnlineSegmenter,
    make_events,
)
from tsseg.metrics import BaseMetric, OnlineF1Score


def test_hand_computed_metrics():
    # Matches: (c, position, time) = (10, 9, 11), (20, 18, 20), (60, 59, 64).
    # Alarms at 8 (early), 14 (duplicate), 35 (deadline) are false positives.
    events = make_events([7, 9, 13, 18, 30, 59], [8, 11, 14, 20, 35, 64])
    result = OnlineF1Score(max_delay=5).compute(
        [10, 20, 30, 60], events, n_timepoints=100
    )
    assert result == pytest.approx(
        {
            "score": 0.6,
            "precision": 0.5,
            "recall": 0.75,
            "mean_delay": 5 / 3,
            "median_delay": 1.0,
            "false_alarms_per_10000": 300.0,
            "mean_localization_error": 4 / 3,
        }
    )


@pytest.mark.parametrize("time,expected", [(9, 0.0), (10, 1.0), (14, 1.0), (15, 0.0)])
def test_deadline_is_half_open(time, expected):
    result = OnlineF1Score(max_delay=5).compute(
        [10], make_events([9], [time]), n_timepoints=30
    )
    assert result["score"] == expected


def test_next_change_truncates_the_matching_window():
    # The event belongs to c=12, even though its position estimates c=10.
    result = OnlineF1Score(max_delay=20).compute(
        [10, 12], make_events([10], [12]), n_timepoints=30
    )
    assert result["precision"] == 1.0
    assert result["recall"] == 0.5
    assert result["mean_delay"] == 0.0
    assert result["mean_localization_error"] == 2.0


def test_first_emission_wins_ties_even_with_worse_position_or_score():
    events = make_events([1, 10], [12, 12], [np.nan, 100.0])
    result = OnlineF1Score(max_delay=5).compute([10], events, n_timepoints=20)
    assert result["precision"] == 0.5
    assert result["recall"] == 1.0
    assert result["mean_delay"] == 2.0
    assert result["mean_localization_error"] == 9.0
    events["score"] = [np.inf, -np.inf]
    assert OnlineF1Score(max_delay=5)([10], events, n_timepoints=20) == result


def test_position_is_separate_from_detection_delay():
    # A perfect position emitted too late earns no credit.
    result = OnlineF1Score(max_delay=5).compute(
        [10], make_events([10], [15]), n_timepoints=20
    )
    assert result["score"] == 0.0
    assert result["false_alarms_per_10000"] == 500.0
    assert np.isnan(result["mean_delay"])
    assert np.isnan(result["median_delay"])
    assert np.isnan(result["mean_localization_error"])


@pytest.mark.parametrize(
    "truth,positions,times,expected,rate",
    [([], [], [], 1.0, 0.0), ([], [5], [6], 0.0, 100.0), ([10], [], [], 0.0, 0.0)],
)
def test_empty_cases(truth, positions, times, expected, rate):
    result = OnlineF1Score(max_delay=5).compute(
        truth, make_events(positions, times), n_timepoints=100
    )
    assert result["score"] == result["precision"] == result["recall"] == expected
    assert result["false_alarms_per_10000"] == rate
    for key in ("mean_delay", "median_delay", "mean_localization_error"):
        assert np.isnan(result[key])


def test_final_observed_point_can_match_without_a_future_tail():
    result = OnlineF1Score(max_delay=100).compute(
        [19], make_events([19], [19]), n_timepoints=20
    )
    assert result["score"] == 1.0
    assert result["mean_delay"] == 0.0


def test_unit_delay_allows_only_detection_at_the_change():
    result = OnlineF1Score(max_delay=1).compute(
        [10, 20], make_events([10, 20], [10, 21]), n_timepoints=30
    )
    assert result["score"] == 0.5


def test_large_integer_coordinates_do_not_overflow_the_deadline():
    last = np.iinfo(np.int64).max
    result = OnlineF1Score(max_delay=last).compute(
        [last - 3], make_events([last - 2], [last - 1]), n_timepoints=last
    )
    assert result["score"] == 1.0
    assert result["mean_delay"] == 2.0
    assert result["mean_localization_error"] == 1.0


class _ThresholdDetector(BaseOnlineSegmenter):
    """Emit a test event at each positive sample, with zero delay."""

    _tags = {"capability:univariate": True}

    def _init_stream(self):
        pass

    def _update(self, X):
        times = np.flatnonzero(X[:, 0] > 0) + self.n_seen_
        return make_events(times, times)


def test_scores_actual_append_only_event_log_without_mutation():
    detector = _ThresholdDetector(axis=0)
    detector.update(np.array([0.0, 0.0, 1.0]))
    detector.update(np.array([0.0, 1.0, 1.0]))
    assert detector.events_.dtype == EVENT_DTYPE
    original = detector.events_.copy()
    truth = np.array([2, 4])
    metric = OnlineF1Score(max_delay=np.int64(1))
    assert isinstance(metric, BaseMetric)
    result = metric(truth, detector.events_, n_timepoints=detector.n_seen_)
    assert result["score"] == 0.8
    assert result["mean_delay"] == result["mean_localization_error"] == 0.0
    for field in EVENT_DTYPE.names:
        np.testing.assert_array_equal(detector.events_[field], original[field])
    np.testing.assert_array_equal(truth, [2, 4])


@pytest.mark.parametrize(
    "value", [True, False, 0, -1, 1.0, 0.5, np.nan, np.inf, "5", None]
)
def test_invalid_max_delay(value):
    with pytest.raises(ValueError, match="max_delay.*positive integer"):
        OnlineF1Score(max_delay=value)


@pytest.mark.parametrize(
    "value", [True, False, 0, -1, 20.0, np.nan, np.inf, "20", None]
)
def test_invalid_series_length(value):
    with pytest.raises(ValueError, match="n_timepoints.*positive integer"):
        OnlineF1Score(max_delay=5).compute([], make_events([], []), n_timepoints=value)


@pytest.mark.parametrize(
    "truth", [[[10]], [0], [20], [-1], [10, 10], [11, 10], [10.0], [True], [np.nan]]
)
def test_invalid_ground_truth(truth):
    with pytest.raises(ValueError, match="y_true"):
        OnlineF1Score(max_delay=5).compute(truth, make_events([], []), n_timepoints=20)


@pytest.mark.parametrize(
    "events",
    [
        [],
        np.array([1, 2]),
        np.zeros(1, dtype=[("position", int), ("detection_time", int)]),
    ],
)
def test_wrong_event_dtype(events):
    with pytest.raises(TypeError, match="EVENT_DTYPE"):
        OnlineF1Score(max_delay=5).compute([10], events, n_timepoints=20)


@pytest.mark.parametrize(
    "events",
    [
        np.empty((0, 1), dtype=EVENT_DTYPE),
        np.zeros((), dtype=EVENT_DTYPE),
        make_events([0], [1]),
        make_events([-1], [1]),
        make_events([11], [10]),
        make_events([10], [20]),
        make_events([10, 10], [10, 11]),
        make_events([11, 10], [11, 12]),
        make_events([8, 9], [12, 11]),
    ],
)
def test_invalid_event_log(events):
    with pytest.raises(ValueError, match="y_pred"):
        OnlineF1Score(max_delay=5).compute([10], events, n_timepoints=20)


def test_series_length_must_be_explicit():
    with pytest.raises(TypeError, match="n_timepoints"):
        OnlineF1Score(max_delay=5).compute([], make_events([], []))
