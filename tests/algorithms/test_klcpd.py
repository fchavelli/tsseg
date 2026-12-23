# SPDX-License-Identifier: AGPL-3.0-only
"""Tests of KLCPDDetector and of its port of the official KL-CPD code."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tsseg.algorithms import KLCPDDetector  # noqa: E402
from tsseg.algorithms.klcpd import _core  # noqa: E402


def _mean_shift(n: int = 300, cp: int = 150, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 0.3, n)
    X[cp:] += 2.0
    return X


@pytest.mark.slow
def test_exact_mmd_is_the_expectation_of_the_random_features():
    """The exact kernel MMD is the mean of the official code's estimate."""
    torch.manual_seed(0)
    A = torch.rand(4, 25, 10) * 0.5
    B = torch.rand(4, 25, 10) * 0.5 + torch.linspace(0.0, 0.3, 4)[:, None, None]
    sigma = torch.tensor([0.3, 0.6, 1.2, 2.4, 4.8])
    exact = _core.batch_mmd2(A, B, sigma)
    rff = torch.stack([_core.batch_mmd2_rff(A, B, sigma) for _ in range(300)])
    np.testing.assert_allclose(exact.numpy(), rff.mean(0).numpy(), rtol=0.02)
    # Equal sets have no discrepancy.
    np.testing.assert_allclose(_core.batch_mmd2(A, A, sigma).numpy(), 0, atol=1e-5)


def test_exact_mmd_matches_a_direct_formula():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(1, 6, 3))
    B = rng.normal(size=(1, 5, 3))
    sigma = np.array([0.5, 2.0])

    def k(x, y):
        d2 = np.sum((x - y) ** 2)
        return sum(np.exp(-d2 / (2 * s**2)) for s in sigma)

    def mean_k(P, Q):
        return np.mean([[k(p, q) for q in Q] for p in P])

    expected = mean_k(A[0], A[0]) + mean_k(B[0], B[0]) - 2 * mean_k(A[0], B[0])
    got = _core.batch_mmd2(
        torch.tensor(A), torch.tensor(B), torch.tensor(sigma, dtype=torch.float64)
    )
    np.testing.assert_allclose(float(got[0]), expected, rtol=1e-10)


def test_median_heuristic_matches_brute_force():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 2))
    d2 = [np.sum((X[i] - X[j]) ** 2) for i in range(40) for j in range(i + 1, 40)]
    med = np.median(d2)
    np.testing.assert_allclose(
        _core.median_heuristic(X, beta=0.5),
        [med * b for b in (0.25, 0.5, 1.0, 2.0, 4.0)],
    )
    # Equal points: a zero median falls back to 1.
    assert _core.median_heuristic(np.zeros((5, 1)))[2] == 1.0


def test_window_pairs_and_right_shift():
    Z = np.arange(20, dtype=float).reshape(10, 2)
    X_p, X_f = _core.window_pairs(Z, np.array([3, 5]), 3, 2)
    np.testing.assert_array_equal(X_p[0].numpy(), Z[0:3])
    np.testing.assert_array_equal(X_f[1].numpy(), Z[5:7])
    shifted = _core._shift_right_one(X_f)
    np.testing.assert_array_equal(shifted[0, 0].numpy(), [0.0, 0.0])
    np.testing.assert_array_equal(shifted[0, 1].numpy(), Z[3])


def test_training_stops_when_the_real_mmd_is_small():
    """With a huge ``stop_mmd`` one generator update is made, then stop."""
    torch.manual_seed(0)
    Z = np.random.default_rng(3).random((200, 1))
    X_p, X_f = _core.window_pairs(Z, np.arange(10, 191), 10, 10)
    sigma = torch.tensor(_core.median_heuristic(Z), dtype=torch.float32)
    calls = []
    original = _core.NetG.forward

    def counting(self, *args):
        calls.append(1)
        return original(self, *args)

    _core.NetG.forward = counting
    try:
        _core.train_klcpd(X_p, X_f, sigma, max_epochs=50, stop_mmd=1e9)
    finally:
        _core.NetG.forward = original
    # critic_iters=5 kernel updates (one generator call each) + 1 generator update
    assert len(calls) == 6


@pytest.mark.parametrize(
    ("n_pairs", "max_epochs", "expected"),
    [
        # 8 minibatches per pass: 5 kernel, 1 generator, 2 kernel updates, then
        # the official code starts a new pass (across passes: 4 updates).
        (64, 3, 3),
        # 3 minibatches per pass: a pass never reaches its generator update,
        # so the alternation runs across the 12 minibatches (5, 1, 5, 1).
        (24, 4, 2),
    ],
)
def test_generator_updates_follow_the_official_schedule(n_pairs, max_epochs, expected):
    """The alternation restarts each pass, unless a pass has <= critic_iters."""
    torch.manual_seed(0)
    Z = np.random.default_rng(5).random((n_pairs + 9, 1))
    X_p, X_f = _core.window_pairs(Z, np.arange(5, 5 + n_pairs), 5, 4)
    sigma = torch.tensor(_core.median_heuristic(Z), dtype=torch.float32)
    updates = []
    original = _core.NetG.forward

    def counting(self, *args):
        updates.append(torch.is_grad_enabled())  # False inside kernel updates
        return original(self, *args)

    _core.NetG.forward = counting
    try:
        _core.train_klcpd(
            X_p, X_f, sigma, max_epochs=max_epochs, batch_size=8, stop_mmd=-np.inf
        )
    finally:
        _core.NetG.forward = original
    assert len(updates) == max_epochs * n_pairs // 8
    assert sum(updates) == expected


@pytest.mark.slow
def test_finds_a_mean_shift():
    X = _mean_shift()
    detector = KLCPDDetector(n_cps=1, max_epochs=20, random_state=0)
    cps = detector.fit_predict(X)
    assert cps.shape == (1,)
    assert abs(int(cps[0]) - 150) <= 10
    assert np.nanargmax(detector.scores_) == cps[0]


@pytest.mark.slow
def test_scores_layout_and_unsupervised_mode():
    X = _mean_shift()
    detector = KLCPDDetector(max_epochs=20, random_state=0)
    cps = detector.fit_predict(X)
    scores = detector.scores_
    w = detector.window_size
    assert scores.shape == (300,)
    assert np.all(np.isnan(scores[:w]))
    assert np.all(np.isnan(scores[300 - w + 1 :]))
    assert not np.any(np.isnan(scores[w : 300 - w + 1]))
    assert any(abs(int(c) - 150) <= 10 for c in cps)


def test_deterministic_given_random_state():
    X = _mean_shift(seed=4)
    a = KLCPDDetector(max_epochs=3, random_state=7)
    b = KLCPDDetector(max_epochs=3, random_state=7)
    a.fit_predict(X)
    b.fit_predict(X)
    np.testing.assert_array_equal(a.scores_, b.scores_)


def test_constant_series_and_zero_change_points():
    assert KLCPDDetector(max_epochs=1).fit_predict(np.ones(100)).size == 0
    assert KLCPDDetector(n_cps=0, max_epochs=1).fit_predict(_mean_shift()).size == 0


def test_series_shorter_than_two_windows_is_rejected():
    with pytest.raises(ValueError):
        KLCPDDetector(window_size=30, max_epochs=1).fit_predict(np.arange(50.0))
