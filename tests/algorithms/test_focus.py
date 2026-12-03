"""Tests of FOCuSDetector: exact statistic, restart and replay, parameters."""

from __future__ import annotations

import numpy as np
import pytest

from tsseg.algorithms import FOCuSDetector
from tsseg.algorithms.focus.detector import _FOCuSRun


def _likelihood_ratio(x):
    """Equation (11) of the paper by brute force: (max, first maximiser).

    Maximum over every change time ``k`` in ``1..n-1`` of the likelihood
    ratio of a change in mean after the ``k``-th point (unit variance), and
    0 (``k = 0``) when no change time is positive.
    """
    n = x.shape[0]
    if n < 2:
        return 0.0, 0
    S = np.cumsum(x)
    k = np.arange(1, n)
    Sk = S[:-1]
    values = Sk**2 / k + (S[-1] - Sk) ** 2 / (n - k) - S[-1] ** 2 / n
    best = int(np.argmax(values))
    if values[best] <= 0:
        return 0.0, 0
    return float(values[best]), best + 1


def _brute_force_stream(x, threshold):
    """Events of the restart rule, with the statistic recomputed from scratch.

    After a detection at time ``t`` with change position ``p``, the run
    restarts at ``p`` and the points ``p..t`` are checked again, one end at a
    time, before the next point arrives.
    """
    events = []
    start, end = 0, 0  # current run x[start:end + 1]
    for t in range(x.shape[0]):
        while end <= t:
            stat, tau = _likelihood_ratio(x[start : end + 1])
            if stat > threshold:
                events.append((start + tau, t, stat))
                start += tau
                end = start
                continue
            end += 1
    return events


@pytest.mark.parametrize("seed", range(6))
def test_statistic_is_the_exact_likelihood_ratio(seed):
    rng = np.random.default_rng(seed)
    n = 400
    x = rng.normal(0, 1, n)
    if seed % 2:
        x[n // 3 :] += rng.normal(0, 1.5)
    run = _FOCuSRun()
    for t in range(1, n + 1):
        stat, tau = run.update(float(x[t - 1]))
        expected, _ = _likelihood_ratio(x[:t])
        assert stat == pytest.approx(expected, rel=1e-12, abs=1e-12)
        if tau > 0:
            # the reported change time attains the maximum
            S = np.cumsum(x[:t])
            at_tau = S[tau - 1] ** 2 / tau + (S[-1] - S[tau - 1]) ** 2 / (t - tau)
            assert at_tau - S[-1] ** 2 / t == pytest.approx(stat, rel=1e-12)
    # functional pruning keeps few candidates (the bound of Theorem 4 is
    # 2 * (log(n / 2) + 1) per side in expectation)
    assert run.n_candidates() <= 4 * (np.log(n) + 1)


@pytest.mark.parametrize("seed", range(4))
def test_restart_and_replay_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    means = rng.normal(0, 2.5, 6)
    x = np.concatenate([rng.normal(m, 1, 120) for m in means])
    expected = _brute_force_stream(x, 20.0)
    events = FOCuSDetector().update(x)
    assert len(expected) >= 3
    np.testing.assert_array_equal(events["position"], [e[0] for e in expected])
    np.testing.assert_array_equal(events["detection_time"], [e[1] for e in expected])
    np.testing.assert_allclose(events["score"], [e[2] for e in expected], rtol=1e-12)


def test_strict_threshold_and_position_convention():
    # Two points 0 and 2: the statistic of the change after the first point
    # is 2**2 - 2**2 / 2 = 2.
    x = np.array([0.0, 2.0])
    assert FOCuSDetector(threshold=2.0).update(x).shape[0] == 0
    events = FOCuSDetector(threshold=1.99).update(x)
    assert events["position"].tolist() == [1]
    assert events["detection_time"].tolist() == [1]
    assert events["score"].tolist() == [2.0]


def test_sigma_divides_the_stream():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 3, 400), rng.normal(6, 3, 400)])
    scaled = FOCuSDetector(sigma=3.0).update(x)
    unit = FOCuSDetector().update(x / 3.0)
    np.testing.assert_array_equal(scaled["position"], unit["position"])
    np.testing.assert_allclose(scaled["score"], unit["score"], rtol=1e-12)
    # without sigma, the noise alone raises many alarms
    assert FOCuSDetector().update(x).shape[0] > scaled.shape[0]


@pytest.mark.parametrize("offset", [1e5, 1e7, -1e9])
def test_level_of_the_stream_does_not_matter(offset):
    # LR_n does not change under a shift of the points; summing raw points
    # far from zero would lose it to rounding (false alarms at 1e6 sigma).
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 20_000), rng.normal(0.5, 1, 2_000)])
    reference = FOCuSDetector().update(x)
    shifted = FOCuSDetector().update(x + offset)
    np.testing.assert_array_equal(shifted["position"], reference["position"])
    np.testing.assert_array_equal(
        shifted["detection_time"], reference["detection_time"]
    )
    np.testing.assert_allclose(shifted["score"], reference["score"], rtol=1e-6)


def test_detects_mean_shifts_in_both_directions():
    rng = np.random.default_rng(1)
    x = np.concatenate(
        [rng.normal(0, 1, 500), rng.normal(1.5, 1, 500), rng.normal(-0.5, 1, 500)]
    )
    cps = FOCuSDetector().fit_predict(x)
    assert len(cps) == 2
    assert abs(cps[0] - 500) <= 10 and abs(cps[1] - 1000) <= 10


def test_statistic_and_candidates_attributes():
    det = FOCuSDetector()
    with pytest.raises(AttributeError):
        _ = det.statistic_
    with pytest.raises(AttributeError):
        _ = det.n_candidates_
    x = np.random.default_rng(0).normal(0, 1, 50)
    det.update(x)
    run = _FOCuSRun()
    for v in x:
        stat, _ = run.update(float(v))
    assert det.statistic_ == stat
    assert det.n_candidates_ == run.n_candidates() >= 2


def test_rejects_multivariate_streams():
    with pytest.raises(ValueError):
        FOCuSDetector().update(np.zeros((10, 2)))


@pytest.mark.parametrize("params", [{"threshold": 0.0}, {"sigma": -1.0}])
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        FOCuSDetector(**params).update(np.zeros(5))
