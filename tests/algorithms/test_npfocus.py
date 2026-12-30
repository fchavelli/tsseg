# SPDX-License-Identifier: AGPL-3.0-only
"""Tests of the NP-FOCuS online detector against brute force."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tsseg.algorithms import NPFOCuSDetector
from tsseg.algorithms.focus import nonparametric
from tsseg.algorithms.focus.detector import _FOCuSRun
from tsseg.algorithms.focus.nonparametric import (
    _bernoulli_statistic,
    _BernoulliRunArray,
    _BernoulliRunList,
    geometric_quantile_levels,
)


def _loglik(k, t):
    if t <= 0 or k == 0 or k == t:
        return 0.0
    r = k / t
    return k * math.log(r) + (t - k) * math.log(1 - r)


def _bernoulli_lr(z):
    """Equations (10)-(11) of the paper by brute force: (max, first maximiser).

    Maximum over every change time ``k`` in ``0..n-1`` of the log likelihood
    ratio of a change in rate after the ``k``-th indicator (0 for ``k = 0``).
    """
    n = len(z)
    S = np.concatenate([[0.0], np.cumsum(z)])
    whole = _loglik(S[-1], n)
    values = np.array(
        [_loglik(S[k], k) + _loglik(S[-1] - S[k], n - k) - whole for k in range(n)]
    )
    best = values.max()
    # earliest change time among the (tied) maximisers
    first = int(np.flatnonzero(values >= best - 1e-9 * max(1.0, abs(best)))[0])
    return float(best), first


def _maximisers(z, tol=1e-9):
    """Statistic and every change time within ``tol`` of the maximum."""
    n = len(z)
    S = np.concatenate([[0.0], np.cumsum(z)])
    whole = _loglik(S[-1], n)
    values = np.array(
        [_loglik(S[k], k) + _loglik(S[-1] - S[k], n - k) - whole for k in range(n)]
    )
    best = values.max()
    return float(best), set(np.flatnonzero(values >= best - tol * max(1.0, abs(best))))


def _check_stream(y, quantiles, xi_sum, xi_max, probation, events):
    """Replay the restart rule with the statistics recomputed from scratch.

    Quantiles fixed (``quantiles``) or estimated on the first ``probation``
    points of each segment; no check before the end of the probation. The
    detection times and scores must be those of brute force; indicators tie
    often, so a position must be one of the maximisers of the quantile with
    the largest statistic, and the replay then follows the detector's choice.
    """
    k = 0
    start, end = 0, 0
    for t in range(y.shape[0]):
        while end <= t:
            seg = y[start : end + 1]
            if seg.shape[0] < probation:
                end += 1
                continue
            if quantiles is None:
                levels = geometric_quantile_levels(15, probation)
                q = np.sort(np.quantile(seg[:probation], levels))
            else:
                q = quantiles
            stats = [_maximisers((seg <= v).astype(float)) for v in q]
            values = [v for v, _ in stats]
            total, top = math.fsum(values), max(values)
            if total > xi_sum or top > xi_max:
                assert k < len(events), "missing event"
                position, time, score = events[k]
                assert time == t
                assert score == pytest.approx(total, rel=1e-9)
                tied = set()
                for v, taus in stats:
                    if v >= top - 1e-9 * max(1.0, top):
                        tied |= taus
                assert position - start in tied
                k += 1
                start = int(position)
                end = start
                continue
            end += 1
    assert k == len(events), "extra event"
    return k


@pytest.mark.parametrize("seed", range(4))
def test_bernoulli_statistic_is_the_exact_likelihood_ratio(seed):
    rng = np.random.default_rng(seed)
    n = 300
    rate = np.where(np.arange(n) < n // 2, 0.3, 0.3 + 0.3 * (seed % 2))
    z = (rng.random(n) < rate).astype(float)
    run = _FOCuSRun(centred=False)
    for t in range(1, n + 1):
        run.update(z[t - 1])
        stat, tau = _bernoulli_statistic(run)
        expected, expected_tau = _bernoulli_lr(z[:t])
        assert stat == pytest.approx(expected, rel=1e-10, abs=1e-10)
        if expected > 1e-9:
            assert tau == expected_tau
    assert run.n_candidates() <= 4 * (np.log(n) + 1)


def test_geometric_quantile_levels_are_symmetric_and_in_the_tails():
    levels = geometric_quantile_levels(15, 100)
    assert levels.shape == (15,)
    assert np.all(np.diff(levels) > 0)
    np.testing.assert_allclose(levels + levels[::-1], 1.0, rtol=1e-12)
    assert levels[7] == pytest.approx(0.5)
    # Haynes et al. (2017): the first level is 1 / (1 + (2n - 1)**(1 - 1/M))
    assert levels[0] == pytest.approx(1 / (1 + 199 ** (1 - 1 / 15)))


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(3))
def test_restart_and_replay_match_brute_force_with_probation(seed):
    rng = np.random.default_rng(seed)
    y = np.concatenate(
        [
            rng.normal(0, 1, 300),
            rng.standard_t(1, 300) + 2.0,
            rng.normal(-1, 0.3, 300),
        ]
    )
    det = NPFOCuSDetector(
        n_calibration=0, threshold_sum=40.0, threshold_max=10.0, probation=60
    )
    events = det.update(y)
    assert _check_stream(y, None, 40.0, 10.0, 60, events.tolist()) >= 2


def test_restart_and_replay_match_brute_force_with_known_quantiles():
    rng = np.random.default_rng(4)
    y = np.concatenate(
        [rng.normal(0, 1, 250), rng.normal(0, 3, 250), rng.normal(1, 1, 250)]
    )
    q = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    det = NPFOCuSDetector(
        n_calibration=0, threshold_sum=30.0, threshold_max=12.0, quantiles=q[::-1]
    )
    events = det.update(y)
    assert _check_stream(y, q, 30.0, 12.0, 1, events.tolist()) >= 2
    np.testing.assert_array_equal(det.quantiles_, q)


def test_no_detection_during_probation_and_quantile_attributes():
    rng = np.random.default_rng(0)
    y = np.concatenate([np.zeros(30), rng.normal(5, 1, 40)])
    det = NPFOCuSDetector(
        n_calibration=0, threshold_sum=1.0, threshold_max=1.0, probation=80
    )
    assert det.update(y).shape[0] == 0
    with pytest.raises(AttributeError):
        _ = det.quantiles_
    # the first check, at the end of the probation, detects the change
    events = det.update(rng.normal(5, 1, 10))
    assert events["detection_time"].tolist()[:1] == [79]
    quiet = NPFOCuSDetector(
        n_calibration=0, threshold_sum=np.inf, threshold_max=np.inf, probation=80
    )
    quiet.update(np.concatenate([y, rng.normal(5, 1, 10)]))
    np.testing.assert_allclose(
        quiet.quantiles_,
        np.quantile(quiet._stream.buffer[:80], geometric_quantile_levels(15, 80)),
    )
    assert quiet.n_candidates_ > 0


def test_detects_a_change_in_scale_with_the_defaults():
    rng = np.random.default_rng(1)
    y = np.concatenate([rng.normal(0, 1, 1500), rng.normal(0, 3, 1500)])
    events = NPFOCuSDetector(n_calibration=0).update(y)
    assert events.shape[0] >= 1
    assert abs(int(events["position"][0]) - 1500) < 100
    assert events["detection_time"][0] - 1500 < 300


def test_rank_invariance():
    # Only the ranks of the points with respect to the quantiles matter:
    # a strictly increasing transform of the stream gives the same events.
    rng = np.random.default_rng(2)
    y = np.concatenate([rng.normal(0, 1, 500), rng.normal(1, 1, 500)])
    a = NPFOCuSDetector(n_calibration=0).update(y)
    b = NPFOCuSDetector(n_calibration=0).update(np.exp(y))
    np.testing.assert_array_equal(a["position"], b["position"])
    np.testing.assert_array_equal(a["detection_time"], b["detection_time"])


def test_thresholds_can_be_disabled():
    rng = np.random.default_rng(3)
    y = np.concatenate([rng.normal(0, 1, 500), rng.normal(2, 1, 500)])
    assert (
        NPFOCuSDetector(n_calibration=0, threshold_sum=np.inf, threshold_max=np.inf)
        .update(y)
        .size
        == 0
    )
    assert NPFOCuSDetector(n_calibration=0, threshold_max=np.inf).update(y).size >= 1


def test_multivariate_statistics_pool_the_channels():
    # With the same known quantiles, the sum and the maximum over two
    # channels are the sum and the maximum of the univariate ones.
    rng = np.random.default_rng(3)
    x = rng.standard_normal((300, 2))
    q = np.quantile(rng.standard_normal(500), [0.1, 0.3, 0.5, 0.7, 0.9])
    quiet = {"threshold_sum": np.inf, "threshold_max": np.inf, "n_calibration": 0}
    both = NPFOCuSDetector(quantiles=q, **quiet)
    one = [NPFOCuSDetector(quantiles=q, **quiet) for _ in range(2)]
    for t in range(x.shape[0]):
        both.update(x[t : t + 1])
        for c in range(2):
            one[c].update(x[t : t + 1, c])
        assert both.statistic_ == pytest.approx(
            one[0].statistic_ + one[1].statistic_, rel=1e-12, abs=1e-12
        )
        assert both.max_statistic_ == max(one[0].max_statistic_, one[1].max_statistic_)
    assert both.n_candidates_ == one[0].n_candidates_ + one[1].n_candidates_


def test_multivariate_change_in_one_channel():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((1200, 3))
    x[600:, 1] += 2.0
    events = NPFOCuSDetector().update(x)
    assert events.shape[0] >= 1
    assert abs(int(events["position"][0]) - 600) <= 20
    det = NPFOCuSDetector(threshold_sum=np.inf, threshold_max=np.inf)
    det.update(x[:150])
    assert det.quantiles_.shape == (3, 15)
    assert np.all(np.diff(det.quantiles_, axis=1) >= 0)


def test_known_quantiles_per_channel():
    q = np.array([[-1.0, 0.0, 1.0], [9.0, 10.0, 11.0]])
    det = NPFOCuSDetector(quantiles=q[:, ::-1], n_calibration=0)
    det.update(np.zeros((5, 2)))
    np.testing.assert_array_equal(det.quantiles_, q)
    with pytest.raises(ValueError, match="n_channels"):
        NPFOCuSDetector(quantiles=q, n_calibration=0).update(np.zeros((5, 3)))


@pytest.mark.parametrize(
    "params",
    [
        {"threshold_sum": 0.0},
        {"threshold_max": -1.0},
        {"n_quantiles": 0},
        {"probation": 1},
        {"quantiles": []},
        {"quantiles": [0.0, np.nan]},
    ],
)
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        NPFOCuSDetector(**params).update(np.zeros(5))


def test_run_array_equals_one_run_per_indicator():
    rng = np.random.default_rng(9)
    n, n_runs = 600, 12
    rate = np.where(np.arange(n)[:, None] < n // 2, 0.3, 0.6) * rng.random(n_runs)
    rate[:, 0], rate[:, 1] = 0.0, 1.0  # constant indicators: every cost ties
    below = rng.random((n, n_runs)) < rate
    one, many = _BernoulliRunList(n_runs), _BernoulliRunArray(n_runs)
    for row in below:
        stats, taus = one.update(row)
        array_stats, array_taus = many.update(row)
        np.testing.assert_allclose(array_stats, stats, rtol=1e-12, atol=1e-12)
        assert array_taus == taus
        assert many.n_candidates() == one.n_candidates()


def test_events_do_not_depend_on_the_kind_of_runs(monkeypatch):
    rng = np.random.default_rng(10)
    X = rng.standard_normal((900, 5))  # 75 runs: arrays
    X[500:] += 1.5
    events = NPFOCuSDetector().update(X)
    assert events.shape[0] >= 1
    monkeypatch.setattr(nonparametric, "_MIN_ARRAY_RUNS", 10**9)
    np.testing.assert_array_equal(NPFOCuSDetector().update(X), events)


def test_each_threshold_is_calibrated_on_its_own_statistic():
    # The sum over ten channels raised both thresholds: on white noise, the
    # threshold of the maximum went from 12 to 86.
    x = np.random.default_rng(0).standard_normal((300, 10))
    quiet = NPFOCuSDetector(threshold_sum=np.inf, threshold_max=np.inf, n_calibration=0)
    total = top = 0.0
    for point in x:
        quiet.update(point[None, :])
        total = max(total, quiet.statistic_)
        top = max(top, quiet.max_statistic_)
    det = NPFOCuSDetector()
    det.update(x)
    assert det.threshold_sum_ == pytest.approx(max(79.6, 1.5 * total), rel=1e-12)
    assert det.threshold_max_ == pytest.approx(max(12.0, 1.5 * top), rel=1e-12)
    assert det.threshold_max_ < 20.0


def test_change_in_one_channel_of_ten_is_found_with_the_calibration():
    found = 0
    for seed in range(5):
        x = np.random.default_rng(seed).standard_normal((1000, 10))
        x[700:, 3] *= 2.5
        events = NPFOCuSDetector().update(x)
        found += np.any(np.abs(events["position"] - 700) <= 20)
    assert found >= 4


def test_a_disabled_threshold_stays_disabled_by_the_calibration():
    x = np.sin(np.arange(400) / 20) + 0.1 * np.random.default_rng(0).normal(size=400)
    det = NPFOCuSDetector(threshold_max=np.inf)
    det.update(x)
    assert det.threshold_max_ == math.inf
    assert 79.6 < det.threshold_sum_ < math.inf


@pytest.mark.parametrize("n_calibration", [100, 50])
def test_calibration_within_the_probation_warns(n_calibration):
    with pytest.warns(UserWarning, match="n_calibration.*probation"):
        NPFOCuSDetector(n_calibration=n_calibration).update(np.zeros(5))
