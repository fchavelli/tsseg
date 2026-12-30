# SPDX-License-Identifier: AGPL-3.0-only
"""Tests of the NEWMA online detector against independent implementations."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from tsseg.algorithms import NEWMADetector
from tsseg.algorithms.newma.detector import (
    _criterion,
    _default_factors,
    _slow_factor,
)


def _reference(det: NEWMADetector, X: np.ndarray):
    """Algorithm 3 and Figure 7 point by point, from the detector's draw.

    Returns the statistic, the flags and the threshold level of every point.
    """
    state = det._state
    W, m = state.frequencies, det._m
    big, small, alpha = det._big, det._small, det._alpha
    a = det.threshold_coef

    def psi(x):
        proj = x @ W
        return np.concatenate([np.cos(proj), np.sin(proj)]) / math.sqrt(m)

    warm = X[: det._warmup]
    z = np.mean([psi(x) for x in warm], axis=0)
    zp = z.copy()
    mu = mu2 = 0.0
    stats, flags = [], []
    for x in X:
        p = psi(x)
        z = (1 - big) * z + big * p
        zp = (1 - small) * zp + small * p
        s = float(np.linalg.norm(z - zp))
        stats.append(s)
        if det.threshold is None:
            mu = (1 - alpha) * mu + alpha * s**2
            mu2 = (1 - alpha) * mu2 + alpha * s**4
            sigma = math.sqrt(max(mu2 - mu**2, 0.0))
            flags.append(s**2 >= mu + a * sigma)
        else:
            flags.append(s >= det.threshold)
    return np.array(stats), np.array(flags)


def _rises(flags: np.ndarray, start: int) -> np.ndarray:
    previous = np.concatenate([[False], flags[:-1]])
    rises = np.flatnonzero(flags & ~previous)
    return rises[rises >= start]


def _shifts(seed=0, n=600, d=2):
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [
            rng.normal(0.0, 1.0, (n, d)),
            rng.normal(2.5, 1.0, (n, d)),
            rng.normal(0.0, 3.0, (n, d)),
        ]
    )


@pytest.mark.parametrize("B", [1, 5, 50, 250, 1000])
def test_slow_factor_keeps_the_window_size(B):
    lo = 1 / (B + 1)
    for big in (lo * 1.01, 0.5 * (lo + 1), 0.9):
        if math.log(big) + B * math.log1p(-big) < -700:  # lambda underflows
            with pytest.raises(ValueError, match="underflows"):
                _slow_factor(big, B)
            continue
        small = _slow_factor(big, B)
        assert 0 < small < lo
        # Proposition 1: B = log(Lambda / lambda) / log((1 - lambda) / (1 - Lambda))
        ratio = math.log(big / small) / math.log((1 - small) / (1 - big))
        assert ratio == pytest.approx(B, rel=1e-9)


@pytest.mark.parametrize("B", [10, 100, 250])
def test_default_factors_minimise_the_heuristic(B):
    big, small = _default_factors(B)
    assert small == pytest.approx(_slow_factor(big, B))
    lo = 1 / (B + 1)
    grid = lo + (1 - lo) * np.linspace(0, 1, 20001)[1:-1]
    best = min(_criterion(float(g), B) for g in grid)
    assert _criterion(big, B) <= best + 1e-12


def test_default_values_for_the_paper_window():
    # Section 3.3 as written, for B = 250 (Section 6.2).
    big, small = _default_factors(250)
    assert big == pytest.approx(0.008110, abs=5e-6)
    assert small == pytest.approx(0.001568, abs=5e-6)
    det = NEWMADetector(random_state=0)
    det.update(np.zeros((1, 1)))
    assert det._m == math.ceil(0.25 / (big + small) ** 2) == 2670
    # Figure 10 reports Lambda* = 0.00606 and m = 3457: m(0.00606) agrees.
    small_fig = _slow_factor(0.00606, 250)
    assert 0.25 / (0.00606 + small_fig) ** 2 == pytest.approx(3457, abs=2)


@pytest.mark.parametrize("threshold", [None, 0.25])
@pytest.mark.parametrize("d", [1, 3])
def test_statistic_threshold_and_events_match_the_algorithms(threshold, d):
    X = _shifts(seed=d, d=d)
    det = NEWMADetector(
        window_size=40,
        n_warmup=100,
        threshold=threshold,
        min_distance=0,
        random_state=3,
    )
    stats, events = [], []
    for x in X:
        events.append(det.update(x[None, :]))
        stats.append(det.statistic_)
    events = np.concatenate(events)
    ref_stats, ref_flags = _reference(det, X)
    stats = np.array(stats)
    assert np.all(np.isnan(stats[:99]))
    np.testing.assert_allclose(stats[99:], ref_stats[99:], rtol=1e-9, atol=1e-12)
    expected = _rises(ref_flags, start=100)
    np.testing.assert_array_equal(events["position"], expected)
    np.testing.assert_array_equal(events["detection_time"], expected)
    np.testing.assert_allclose(events["score"], ref_stats[expected], rtol=1e-9)
    assert expected.size > 0


def test_warmup_sets_bandwidth_and_initial_averages():
    X = _shifts(seed=4, d=2)
    det = NEWMADetector(window_size=30, random_state=0)
    det.update(X[:59])
    with pytest.raises(AttributeError):
        _ = det.bandwidth_
    assert math.isnan(det.statistic_)
    det.update(X[59:60])
    assert det.bandwidth_ == pytest.approx(np.median(pdist(X[:60])))
    assert det.forgetting_factors_ == _default_factors(30)
    np.testing.assert_allclose(
        det._state.frequencies.std(), 1 / det.bandwidth_, rtol=0.2
    )
    fixed = NEWMADetector(window_size=30, bandwidth=2.5, random_state=0)
    fixed.update(X[:60])
    assert fixed.bandwidth_ == 2.5


def test_no_change_point_during_the_warmup():
    X = _shifts(seed=5, d=1)
    det = NEWMADetector(window_size=50, n_warmup=700, random_state=0)
    events = det.update(X)
    assert np.all(events["detection_time"] >= 700)
    short = NEWMADetector(window_size=50, random_state=0)
    assert short.predict(X[:99]).size == 0


def test_detects_mean_and_variance_changes():
    X = _shifts(seed=6, n=1500, d=2)
    det = NEWMADetector(window_size=100, random_state=0)
    times = det.update(X)["detection_time"]
    for cp in (1500, 3000):
        assert np.any((times >= cp) & (times < cp + 200)), times


@pytest.mark.parametrize("min_distance", [None, 25])
def test_repeated_alarms_are_dropped(min_distance):
    X = _shifts(seed=8, n=1500, d=1)
    params = {"window_size": 100, "random_state": 0}
    every = NEWMADetector(min_distance=0, **params).update(X)
    det = NEWMADetector(min_distance=min_distance, **params)
    blocks = [det.update(X[i : i + 37]) for i in range(0, len(X), 37)]
    events = np.concatenate(blocks)
    gap = 50 if min_distance is None else min_distance
    kept = []
    for event in every:
        if not kept or event["position"] - kept[-1]["position"] >= gap:
            kept.append(event)
    np.testing.assert_array_equal(events, np.array(kept))
    assert 0 < len(events) < len(every)


def test_random_state_and_non_deterministic_tag():
    X = _shifts(seed=7, d=2)
    a = NEWMADetector(window_size=40, random_state=1).predict(X)
    b = NEWMADetector(window_size=40, random_state=1).predict(X)
    np.testing.assert_array_equal(a, b)
    assert NEWMADetector().get_tag("non_deterministic") is True
    assert NEWMADetector(random_state=0).get_tag("non_deterministic") is False


def test_explicit_parameters_are_used():
    det = NEWMADetector(
        window_size=20, forgetting_factor=0.2, n_features=7, adaptive_rate=0.05
    )
    det.update(np.zeros((40, 2)))
    big, small = det.forgetting_factors_
    assert big == 0.2 and small == pytest.approx(_slow_factor(0.2, 20))
    assert det._state.frequencies.shape == (2, 7)
    assert det._alpha == 0.05


def test_invalid_forgetting_factor_for_the_window():
    det = NEWMADetector(window_size=10, forgetting_factor=0.05)
    with pytest.raises(ValueError, match="forgetting_factor"):
        det.update(np.zeros((5, 1)))


@pytest.mark.parametrize(
    "params",
    [
        {"window_size": 0},
        {"n_warmup": 1},
        {"forgetting_factor": 1.0},
        {"threshold": 0.0},
        {"adaptive_rate": 0.0},
        {"threshold_coef": -1.0},
        {"bandwidth": 0.0},
        {"min_distance": -1},
    ],
)
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        NEWMADetector(**params).update(np.zeros((5, 1)))


@pytest.mark.parametrize("window_size", [50, 100, 250])
def test_stream_that_starts_at_zero_keeps_its_first_change(window_size):
    # The statistic is exactly 0 there, as the threshold: no flag may be raised,
    # or the rise of the first change goes unseen.
    x = np.random.default_rng(0).normal(5.0, 1.0, 2000)
    x[:1000] = 0.0
    events = NEWMADetector(window_size=window_size, random_state=0).update(x)
    assert 1000 <= int(events["position"][0]) <= 1010
