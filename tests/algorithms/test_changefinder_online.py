# SPDX-License-Identifier: AGPL-3.0-only
"""ChangeFinderOnlineDetector: same score as the batch class, causal alarms."""

from __future__ import annotations

import numpy as np
import pytest

from tsseg.algorithms import ChangeFinderDetector, ChangeFinderOnlineDetector
from tsseg.algorithms.changefinder.online import _ScoreStream


def _shifts(seed=0):
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [rng.normal(0, 1, 400), rng.normal(3, 1, 400), rng.normal(0, 2, 400)]
    )


def _ar2_jumps(seed=0, n=4000, every=1000, delta=5.0):
    """AR(2) noise (0.6, -0.5) with a mean jump every ``every`` points.

    The first simulated data set of the paper (Section 5.1), shortened.
    """
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    z = np.zeros(n)
    for t in range(2, n):
        z[t] = 0.6 * z[t - 1] - 0.5 * z[t - 2] + e[t]
    return z + delta * (np.arange(n) // every)


def _online_scores(x, **params):
    det = ChangeFinderOnlineDetector(**params)
    stream = _ScoreStream(
        det.order, det.discount, det.smooth_window, det.score, det.score_model
    )
    return np.array([stream.step(v)[1] for v in x])


@pytest.mark.slow
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"order": 3, "discount": 0.05, "smooth_window": 5},
        {"score": "quadratic"},
        {"smooth_window": 1},
        {"order": 20},
        {"score_model": "legacy"},
    ],
    ids=["default", "test-params", "quadratic", "no-smoothing", "order-20", "legacy"],
)
def test_scores_equal_the_batch_scores(params):
    x = _shifts()
    batch = ChangeFinderDetector(**params)._changefinder_scores(x)
    np.testing.assert_array_equal(_online_scores(x, **params), batch)


def test_scores_are_causal():
    x = _shifts()
    full = _online_scores(x)
    for m in (100, 333, 700):
        np.testing.assert_array_equal(_online_scores(x[:m]), full[:m])


def test_data_driven_threshold_is_the_batch_rule_on_the_past():
    x = _shifts()
    det = ChangeFinderOnlineDetector()
    det.update(x[:900])
    scores = ChangeFinderDetector()._changefinder_scores(x)[:900]
    valid = scores[scores > 0]
    expected = valid.mean() + 2.0 * valid.std()
    assert det.threshold_ == pytest.approx(expected, rel=1e-12)


def test_detects_mean_jumps_quickly():
    x = _ar2_jumps()
    events = ChangeFinderOnlineDetector().update(x)
    for cp in (1000, 2000, 3000):
        hit = events[
            (events["detection_time"] >= cp) & (events["detection_time"] < cp + 20)
        ]
        assert hit.shape[0] == 1, events
        assert abs(int(hit["position"][0]) - cp) <= 2
        assert hit["score"][0] > 0
    assert events.shape[0] <= 6


@pytest.mark.slow
def test_alarms_respect_the_refractory_period():
    x = _ar2_jumps(delta=2.0)
    for min_distance in (1, 20, 300):
        events = ChangeFinderOnlineDetector(min_distance=min_distance).update(x)
        assert np.all(np.diff(events["detection_time"]) >= min_distance)
    sparse = ChangeFinderOnlineDetector(min_distance=300).update(x)
    dense = ChangeFinderOnlineDetector(min_distance=1).update(x)
    assert sparse.shape[0] <= dense.shape[0]


def test_one_alarm_per_upward_crossing():
    x = _shifts()
    scores = ChangeFinderDetector()._changefinder_scores(x)
    threshold = float(np.quantile(scores[scores > 0], 0.9))
    events = ChangeFinderOnlineDetector(threshold=threshold, min_distance=1).update(x)
    above = scores > threshold
    first_alarm = 2 * 30 + 7 + 7 - 1  # 73 with the default parameters
    crossings = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    expected = crossings[crossings >= first_alarm]
    assert expected.size >= 2
    np.testing.assert_array_equal(events["detection_time"], expected)
    np.testing.assert_array_equal(events["score"], scores[expected])


def test_fixed_threshold_above_every_score():
    x = _shifts()
    threshold = float(ChangeFinderDetector()._changefinder_scores(x).max()) + 1.0
    det = ChangeFinderOnlineDetector(threshold=threshold)
    assert det.update(x).shape[0] == 0
    assert det.threshold_ == threshold


def test_no_alarm_before_the_second_stage():
    x = _shifts()
    det = ChangeFinderOnlineDetector()
    # 2 * max(2 * 5, 30) + 7 + 7 - 1 = 73: first point whose score averages
    # seven second-stage losses
    assert det.update(x[:73]).shape[0] == 0
    assert ChangeFinderOnlineDetector().predict(x[:66]).shape[0] == 0


@pytest.mark.slow
def test_multivariate_is_the_l2_norm():
    rng = np.random.default_rng(1)
    X = np.column_stack([_ar2_jumps(seed=1), rng.standard_normal(4000)])
    det = ChangeFinderOnlineDetector()
    np.testing.assert_array_equal(
        det.predict(X), det.predict(np.linalg.norm(X, axis=1))
    )


def test_constant_series_gives_no_alarm():
    assert ChangeFinderOnlineDetector().predict(np.zeros(500)).shape[0] == 0
