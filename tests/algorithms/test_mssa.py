# SPDX-License-Identifier: AGPL-3.0-only
"""Tests of the mSSA-CPD online detector against the paper's algorithms."""

from __future__ import annotations

import numpy as np
import pytest

from tsseg.algorithms import MSSADetector
from tsseg.algorithms.mssa.detector import calibrate, energy_rank, stacked_page_matrix


def _page(X: np.ndarray, L: int) -> np.ndarray:
    """Equation (4) element by element: Z[i, n M + j] = x_n(i + j L)."""
    T, N = X.shape
    M = T // L
    Z = np.empty((L, N * M))
    for n in range(N):
        for i in range(L):
            for j in range(M):
                Z[i, n * M + j] = X[i + j * L, n]
    return Z


def _complement(Z: np.ndarray, k: int) -> np.ndarray:
    U, _, _ = np.linalg.svd(Z, full_matrices=True)
    return U[:, k:]


def _reference(X, T0, L, k, c, h, moving):
    """Algorithms 1 and 2 (Appendix C), restarted at each detection (Sec. 3.2).

    Returns the CUSUM statistic after each point (0 while a base matrix is
    collected and right after a detection) and the detection times.
    """
    T, _ = X.shape
    trace = np.zeros(T)
    detections = []
    s = 0  # first point of the run
    while True:
        y = 0.0
        first = s + T0 + (L - 1 if moving else 0)  # first scored point
        if first >= T:
            return trace, detections
        if not moving:
            U_perp = _complement(_page(X[s : s + T0], L), k)
        detected = None
        for t in range(first, T):
            if moving:
                U_perp = _complement(_page(X[t - T0 - L + 1 : t - L + 1], L), k)
            W = X[t - L + 1 : t + 1]  # L-lagged matrix, equation (5)
            D = sum(np.sum((U_perp.T @ W[:, n]) ** 2) for n in range(W.shape[1])) - c
            y = max(y + D, 0.0)
            trace[t] = y
            if y >= h:
                detected = t
                break
        if detected is None:
            return trace, detections
        trace[detected] = 0.0
        detections.append(detected)
        s = detected


def _reference_calibration(base, L, energy, kappa_h):
    """Appendix D.1: rule (57), noise variance, 10-fold cross-validation."""
    T0, N = base.shape
    M = T0 // L
    Z = _page(base, L)
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    total = np.sum(s**2)
    k = 1
    while np.sum(s[:k] ** 2) < energy * total:
        k += 1
    k = min(k, L - 1)
    noise = Z - U[:, :k] @ np.diag(s[:k]) @ Vt[:k]
    sigma2 = np.mean(noise**2)
    n_folds = min(10, M)
    sizes = [M // n_folds + (1 if f < M % n_folds else 0) for f in range(n_folds)]
    a_max, start = 0.0, 0
    for size in sizes:
        held = list(range(start, start + size))
        cols = [n * M + j for n in range(N) for j in range(M) if j not in held]
        U_perp = _complement(Z[:, cols], k)
        for j in held:
            dist = sum(np.sum((U_perp.T @ Z[:, n * M + j]) ** 2) for n in range(N))
            a_max = max(a_max, dist)
        start += size
    return k, N * (L - k) * sigma2 + a_max, kappa_h * a_max


def _shapes(n_per=300, seed=0, channels=1):
    """Sine, faster sine, square wave, sawtooth: dynamics change every n_per."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_per)
    parts = [
        np.sin(t / 8),
        np.sin(t / 2.5),
        np.sign(np.sin(t / 6)),
        (t % 17) / 8.5 - 1,
    ]
    x = np.concatenate(parts)
    cols = [np.roll(x, 3 * c) for c in range(channels)]
    X = np.column_stack(cols) + 0.05 * rng.standard_normal((x.size, channels))
    return X


def _stream_trace(det, X):
    trace, times = [], []
    for i in range(X.shape[0]):
        events = det.update(X[i : i + 1])
        times.extend(events["detection_time"].tolist())
        trace.append(det.statistic_)
    return np.array(trace), times


def test_stacked_page_matrix_is_equation_4():
    X = np.random.default_rng(0).standard_normal((24, 3))
    np.testing.assert_array_equal(stacked_page_matrix(X, 4), _page(X, 4))


@pytest.mark.parametrize("energy", [0.3, 0.9, 0.95, 0.999])
def test_energy_rank_is_rule_57(energy):
    s = np.array([5.0, 3.0, 2.0, 1.0, 0.5, 0.1])
    expected = next(
        i for i in range(1, 7) if np.sum(s[:i] ** 2) >= energy * np.sum(s**2)
    )
    assert energy_rank(s, energy, lag=10) == expected
    assert energy_rank(s, energy, lag=3) == min(expected, 2)
    assert energy_rank(np.zeros(4), energy, lag=5) == 1


@pytest.mark.parametrize("moving", [False, True])
@pytest.mark.parametrize("channels", [1, 3])
def test_matches_algorithms_1_and_2(moving, channels):
    X = _shapes(channels=channels)
    T0, L, k, c = 60, 6, 2, 0.4 * channels
    h = 8.0 * channels
    expected_trace, expected_times = _reference(X, T0, L, k, c, h, moving)
    det = MSSADetector(
        normalize=False,
        base_size=T0,
        lag=L,
        rank=k,
        shift=c,
        threshold=h,
        moving_window=moving,
    )
    trace, times = _stream_trace(det, X)
    assert len(expected_times) >= 3
    assert times == expected_times
    np.testing.assert_allclose(trace, expected_trace, rtol=1e-9, atol=1e-9)
    assert det.predict(X).tolist() == expected_times


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("T0, L", [(200, 14), (60, 10), (30, 10)])
def test_data_driven_parameters_follow_appendix_d1(channels, T0, L):
    X = _shapes(channels=channels, seed=3)[:T0]
    k, c, h = _reference_calibration(X, L, 0.95, 5.0)
    rank, shift, threshold, U_perp = calibrate(X, L, None, 0.95, None, None, 5.0)
    assert rank == k
    np.testing.assert_allclose([shift, threshold], [c, h], rtol=1e-9)
    assert U_perp.shape == (L, L - k)
    # Given values are kept, and the given rank is used.
    assert calibrate(X, L, 3, 0.95, 1.5, 2.5, 5.0)[:3] == (3, 1.5, 2.5)


def test_parameters_are_estimated_on_each_base_matrix():
    X = _shapes()
    det = MSSADetector(base_size=100, moving_window=False, normalize=False)
    L = 10
    seen = []
    for i in range(X.shape[0]):
        events = det.update(X[i : i + 1])
        if events.shape[0]:
            tau = int(events["position"][0])
            seen.append(tau)
            assert det.rank_ is None and det.statistic_ == 0.0
        if seen and i == seen[-1] + 99:  # base X(tau : tau + T0 - 1) complete
            k, c, h, _ = calibrate(X[seen[-1] : i + 1], L, None, 0.95, None, None, 10.0)
            assert (det.rank_, det.shift_, det.threshold_) == (k, c, h)
    assert len(seen) >= 2


def test_default_lag_and_truncated_base():
    det = MSSADetector(base_size=50)  # lag 7, base of 49 points
    X = _shapes()
    det.update(X[:48])
    assert det.rank_ is None
    det.update(X[48:49])
    assert det.rank_ == calibrate(X[:49], 7, None, 0.95, None, None, 5.0)[0]


@pytest.mark.parametrize("moving", [False, True])
def test_detects_a_change_of_dynamics(moving):
    rng = np.random.default_rng(1)
    t = np.arange(1500)
    x = np.where(t < 800, np.sin(t / 10), np.sin(t / 3))
    x = x + 0.05 * rng.standard_normal(t.size)
    cps = MSSADetector(moving_window=moving).predict(x)
    assert cps.size >= 1
    assert np.all(cps >= 800) and cps[0] <= 815


def test_detects_a_change_in_one_channel():
    rng = np.random.default_rng(2)
    t = np.arange(1200)
    X = np.column_stack([np.sin(t / 7), np.cos(t / 11), np.sin(t / 5)])
    X[700:, 2] = np.sin(t[700:] / 2)
    X += 0.05 * rng.standard_normal(X.shape)
    cps = MSSADetector().predict(X)
    assert cps.size >= 1 and 700 <= cps[0] <= 715


def test_exactly_fitted_series():
    constant = np.full(800, 3.0)
    assert MSSADetector().predict(constant).size == 0
    det = MSSADetector()
    det.update(constant[:300])
    assert det.threshold_ > 0 and det.shift_ > 0
    step = np.concatenate([np.zeros(400), np.ones(400)])
    assert MSSADetector().predict(step).tolist() == [400]


@pytest.mark.parametrize(
    "params, message",
    [
        ({"base_size": 20, "lag": 21}, "must not exceed"),
        ({"lag": 10, "rank": 10}, "must be below"),
        ({"base_size": 30, "lag": 16}, "base_size >= 2 \\* lag"),
    ],
)
def test_invalid_parameter_combinations(params, message):
    with pytest.raises(ValueError, match=message):
        MSSADetector(**params).update(np.zeros(5))


def test_single_column_base_with_given_shift_and_threshold():
    det = MSSADetector(base_size=30, lag=16, shift=0.1, threshold=1.0)
    det.update(_shapes()[:200])
    assert det.n_seen_ == 200


@pytest.mark.parametrize(
    "params",
    [
        {"base_size": 3},
        {"lag": 1},
        {"rank": 0},
        {"energy": 1.0},
        {"shift": -1.0},
        {"threshold": 0.0},
        {"threshold_factor": 0.0},
        {"moving_window": 1},
    ],
)
def test_schema_rejects(params):
    with pytest.raises(ValueError):
        MSSADetector(**params).update(np.zeros(5))


def _standardise(X, start, T0):
    base = X[start : start + T0]
    return (X - base.mean(axis=0)) / base.std(axis=0)


@pytest.mark.parametrize("moving", [False, True])
def test_normalize_standardises_each_run_on_its_base(moving):
    X = _shapes(channels=3) * [1.0, 50.0, 0.02] + [0.0, 1e3, -5.0]
    T0, params = 120, {"base_size": 120, "lag": 10, "moving_window": moving}
    trace, times = _stream_trace(MSSADetector(normalize=True, **params), X)
    assert len(times) >= 2
    # Each run is the unnormalised detector on the series standardised on the
    # base of that run.
    for start, stop in zip([0, *times], [*times, len(X)], strict=True):
        if stop - start <= T0:
            continue
        if moving:  # up to the next estimation, on another base
            stop = min(stop, start + 2 * T0 + 10 - 1)
        Y = _standardise(X, start, T0)[start:stop]
        expected, _ = _stream_trace(MSSADetector(normalize=False, **params), Y)
        np.testing.assert_allclose(trace[start:stop], expected, atol=1e-9, rtol=1e-6)


def test_normalize_ignores_the_units_of_the_channels():
    X = _shapes(channels=2)
    Y = X * [1e4, 1e-3] + [7.0, -300.0]
    detect = MSSADetector(base_size=120, normalize=True).fit_predict
    found = detect(X)
    assert found.size
    np.testing.assert_array_equal(detect(Y), found)


def test_normalize_finds_a_change_in_a_small_channel():
    """The noise of a channel on a large scale hides it without normalize."""
    rng = np.random.default_rng(0)
    t = np.arange(1200)
    small = np.where(t < 600, np.sin(t / 8), np.sin(t / 2.5))
    X = np.column_stack([small, np.sin(t / 8)])
    X = (X + 0.05 * rng.standard_normal(X.shape)) * [1.0, 1e3]
    plain = MSSADetector(rank=2, normalize=False).fit_predict(X)
    normalised = MSSADetector(rank=2, normalize=True).fit_predict(X)
    assert not np.any((plain >= 600) & (plain < 700))
    assert np.any((normalised >= 600) & (normalised < 700))


@pytest.mark.parametrize("value", [0.0, 0.1, 1e6])
def test_normalize_with_a_constant_channel(value):
    X = np.column_stack([_shapes()[:, 0], np.full(1200, value)])
    alone = MSSADetector(base_size=120, normalize=True).fit_predict(X[:, :1])
    # The constant channel adds no distance; the energy rule sees zeros.
    both = MSSADetector(base_size=120, normalize=True).fit_predict(X)
    np.testing.assert_array_equal(both, alone)


def _alternating(n=8000, seed=0):
    """Two sines in turn, 1,000 points each, with little noise."""
    t = np.arange(n)
    x = np.where(t // 1000 % 2 == 0, np.sin(t / 10), np.sin(t / 3))
    return x + 0.05 * np.random.default_rng(seed).standard_normal(n)


def test_outlier_in_the_first_base_does_not_silence_the_run():
    # The calibration of the first base was kept for the whole run.
    x = _alternating()
    x[150] += 8.0
    cps = MSSADetector().predict(x)
    for change in range(1000, 8000, 1000):
        assert np.min(np.abs(cps - change)) <= 10


@pytest.mark.parametrize("normalize", [False, True])
def test_moving_calibration_follows_the_base(normalize):
    X = _shapes(channels=2)[:400]
    T0, L = 100, 10
    det = MSSADetector(base_size=T0, lag=L, normalize=normalize, threshold=1e9)
    for i in range(X.shape[0]):
        det.update(X[i : i + 1])
        n = i + 1
        if n >= T0 and (n == T0 or (n > T0 + L and (n - L) % T0 == 0)):
            base = X[:T0] if n == T0 else X[n - T0 - L : n - L]
            if normalize:
                base = (base - base.mean(axis=0)) / base.std(axis=0)
            k, c, _, _ = calibrate(base, L, None, 0.95, None, 1e9, 10.0)
        if n >= T0:
            assert det.rank_ == k
            assert det.shift_ == pytest.approx(c, rel=1e-9)


def test_given_parameters_are_kept_with_the_published_algorithm():
    # Nothing to estimate: Algorithm 2 as published, compared with the
    # reference above, on runs longer than two bases.
    X = _alternating(3000)[:, None]
    params = {"base_size": 60, "lag": 6, "rank": 2, "shift": 0.4, "threshold": 8.0}
    trace, times = _stream_trace(MSSADetector(normalize=False, **params), X)
    expected, expected_times = _reference(X, 60, 6, 2, 0.4, 8.0, True)
    assert times == expected_times
    np.testing.assert_allclose(trace, expected, rtol=1e-9, atol=1e-9)
