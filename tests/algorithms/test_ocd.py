# SPDX-License-Identifier: AGPL-3.0-only
"""Tests of OCDDetector against a literal implementation of Algorithm 1."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tsseg.algorithms import OCDDetector
from tsseg.algorithms.ocd.detector import (
    _baseline_length,
    _OCDRuns,
    _simulate_thresholds,
)

ALL = np.array([True, True, True])


def _algorithm1(Z: np.ndarray, beta: float) -> np.ndarray:
    """Statistics of Algorithm 1 of the paper, with full ``p x p`` matrices.

    One matrix ``A_b`` and one tail vector ``t_b`` per scale ``b``, updated
    coordinate by coordinate as in the pseudo-code; the off-diagonal
    statistics take their maximum over all scales (``B`` and ``B0``), as the
    R package does, and the sparse one thresholds at ``a = sqrt(2 log p)``
    (Section 4).
    """
    n, p = Z.shape
    levels = int(math.floor(math.log2(p))) + 2
    half = [beta / math.sqrt(2**lev * math.log2(2 * p)) for lev in range(levels)]
    scales = half + [-b for b in half]
    a = math.sqrt(2 * math.log(p))
    A = {b: np.zeros((p, p)) for b in scales}
    t = {b: np.zeros(p) for b in scales}
    out = np.zeros((n, 3))
    for i in range(n):
        for b in scales:
            for j in range(p):
                t[b][j] += 1
                A[b][:, j] += Z[i]
                if b * A[b][j, j] - b * b * t[b][j] / 2 <= 0:
                    t[b][j] = 0
                    A[b][:, j] = 0
        s_diag = max(
            b * A[b][j, j] - b * b * t[b][j] / 2 for b in scales for j in range(p)
        )
        dense = sparse = 0.0
        for b in scales:
            for j in range(p):
                others = np.delete(A[b][:, j], j)
                g = others**2 / max(t[b][j], 1)
                dense = max(dense, g.sum())
                keep = np.abs(others) >= a * math.sqrt(t[b][j])
                sparse = max(sparse, g[keep].sum())
        out[i] = s_diag, dense, sparse
    return out


def _change_stream(n=400, p=5, z=150, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, p))
    Z[z:, :2] += 0.7
    return Z


@pytest.mark.parametrize("p", [1, 2, 5, 8])
def test_statistics_equal_algorithm1(p):
    """The compressed update equals Algorithm 1 at every point."""
    Z = _change_stream(p=p, seed=p)
    runs = _OCDRuns(1, p, 0.8)
    got = np.array([runs.update(z[None, :], ALL)[0][0] for z in Z])
    np.testing.assert_allclose(got, _algorithm1(Z, 0.8), rtol=1e-10, atol=1e-10)


def test_batched_runs_equal_single_runs():
    """Streams batched together evolve as if they were run one by one."""
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(200, 3, 4)) + np.array([0.0, 0.5, -1.0])[None, :, None]
    batched = _OCDRuns(3, 4, 1.0)
    singles = [_OCDRuns(1, 4, 1.0) for _ in range(3)]
    for z in Z:
        stats, where = batched.update(z, ALL, locate=True)
        for r, single in enumerate(singles):
            s, w = single.update(z[r : r + 1], ALL, locate=True)
            np.testing.assert_allclose(stats[r], s[0], rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(where[r], w[0])


def test_monte_carlo_thresholds_follow_mc_ocd():
    """Thresholds = MC_ocd: 1/e quantiles of the peaks, then a multiplier."""
    p, patience, n_mc, beta = 3, 40, 9, 1.0
    rng = np.random.default_rng(11)
    draws = [rng.standard_normal((n_mc, p)) for _ in range(patience)]
    peaks = np.zeros((n_mc, 3))
    for r in range(n_mc):
        stats = _algorithm1(np.array([d[r] for d in draws]), beta)
        peaks[r] = np.maximum(stats, 0.0).max(axis=0)
    individual = np.quantile(peaks, math.exp(-1), axis=0)
    multiplier = np.quantile((peaks / individual).max(axis=1), math.exp(-1))
    expected = individual * multiplier
    got = _simulate_thresholds(p, patience, beta, "auto", n_mc, 11)
    np.testing.assert_allclose(got, expected, rtol=1e-10)


def test_univariate_uses_the_diagonal_statistic_only():
    det = OCDDetector(patience=500, n_mc=20, random_state=0)
    det.update(np.zeros(1))
    assert np.isfinite(det.thresholds_[0])
    assert np.all(np.isinf(det.thresholds_[1:]))


@pytest.mark.parametrize(("sparsity", "unused"), [("dense", 2), ("sparse", 1)])
def test_sparsity_leaves_a_statistic_out(sparsity, unused):
    det = OCDDetector(sparsity=sparsity, patience=500, n_mc=20, random_state=0)
    det.update(np.zeros((1, 4)))
    assert np.isinf(det.thresholds_[unused])
    assert np.isfinite(np.delete(det.thresholds_, unused)).all()


def test_seeded_thresholds_are_reproducible():
    a = OCDDetector(patience=300, n_mc=15, random_state=4)
    b = OCDDetector(patience=300, n_mc=15, random_state=4)
    a.update(np.zeros((1, 3)))
    b.update(np.ones((1, 3)))
    np.testing.assert_array_equal(a.thresholds_, b.thresholds_)
    assert a.get_tag("non_deterministic") is False
    assert OCDDetector().get_tag("non_deterministic") is True
    assert OCDDetector(thresholds=(9, 20, 20)).get_tag("non_deterministic") is False


def test_position_is_the_start_of_the_tail_that_fired():
    """A large shift on a standardised stream is located at its start."""
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(600, 4))
    Z[400:] += 2.0
    det = OCDDetector(thresholds=(15.0, 40.0, 40.0), n_baseline=0)
    events = det.update(Z)
    assert events.shape[0] == 1
    first = events[0]
    assert 0 <= first["detection_time"] - 400 <= 10
    assert abs(int(first["position"]) - 400) <= 3
    assert first["score"] >= 1.0


def test_restart_estimates_a_new_baseline():
    """Two mean shifts far apart give two events, one near each shift."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(1500, 2)) * 3.0 + 10.0
    X[500:] += 9.0
    X[1100:, 1] -= 15.0
    det = OCDDetector(thresholds=(10.0, 25.0, 25.0), n_baseline=200)
    positions = det.predict(X)
    assert any(abs(p - 500) <= 5 for p in positions)
    assert any(abs(p - 1100) <= 5 for p in positions)
    assert all(p >= 200 for p in positions)


def test_baseline_standardisation_makes_events_scale_free():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(900, 3))
    X[450:, 0] += 1.5
    det = dict(thresholds=(10.0, 25.0, 25.0), n_baseline=150)
    a = OCDDetector(**det).update(X)
    b = OCDDetector(**det).update(1e3 * X - 7.0)
    np.testing.assert_array_equal(a["position"], b["position"])
    np.testing.assert_array_equal(a["detection_time"], b["detection_time"])
    np.testing.assert_allclose(a["score"], b["score"], rtol=1e-8)


def test_no_detection_during_the_baseline():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 2))
    X[100:] += 50.0
    events = OCDDetector(thresholds=(5.0, 5.0, 5.0), n_baseline=300).update(X)
    assert events.shape[0] == 0


def test_constant_channel_keeps_a_unit_scale():
    rng = np.random.default_rng(7)
    X = np.column_stack([rng.normal(size=400), np.zeros(400)])
    det = OCDDetector(thresholds=(10.0, 25.0, 25.0), n_baseline=100)
    det.update(X)
    assert np.isfinite(det.statistic_)


def test_stream_attributes_before_start():
    det = OCDDetector(thresholds=(10.0, 25.0, 25.0))
    with pytest.raises(AttributeError):
        _ = det.thresholds_
    det.update(np.zeros((5, 2)))
    assert det.statistic_ == 0.0  # still estimating the baseline


@pytest.mark.parametrize(
    "thresholds", [(1.0, 2.0), (1.0, -2.0, 3.0), (1.0, float("nan"), 2.0)]
)
def test_invalid_thresholds(thresholds):
    with pytest.raises(ValueError, match="thresholds"):
        OCDDetector(thresholds=thresholds).update(np.zeros((3, 2)))


def test_too_short_patience_raises():
    with pytest.raises(ValueError, match="patience"):
        _simulate_thresholds(1, 1, 50.0, "auto", 5, 0)


def test_known_baseline_stops_at_the_first_declaration():
    """With n_baseline=0, one change gives one event (Algorithm 1 stops)."""
    rng = np.random.default_rng(4)
    Z = rng.normal(size=(2000, 4))
    Z[1000:] += 2.0
    det = OCDDetector(thresholds=(15.0, 40.0, 40.0), n_baseline=0)
    events = det.update(Z)
    assert events.shape[0] == 1
    assert abs(int(events["position"][0]) - 1000) <= 3
    assert det.update(Z[1000:]).shape[0] == 0
    det.reset_stream()
    assert det.update(Z).shape[0] == 1


def test_default_baseline_grows_with_the_channels():
    assert _baseline_length(None, 1) == 200
    assert _baseline_length(None, 5) == 500
    assert _baseline_length(7, 5) == 7
    rng = np.random.default_rng(8)
    X = rng.normal(size=(299, 3))
    X[150:] += 20.0
    det = OCDDetector(thresholds=(5.0, 5.0, 5.0))
    assert det.update(X).shape[0] == 0
    assert det.statistic_ == 0.0
