# SPDX-License-Identifier: AGPL-3.0-only
"""Tests of FOCuSDetector: exact statistic, restart and replay, parameters."""

from __future__ import annotations

import numpy as np
import pytest

from tsseg.algorithms import FOCuSDetector
from tsseg.algorithms.focus.detector import (
    _circular_projections,
    _FOCuSRun,
    _hull_vertices,
    _MDFOCuSRun,
    _MDFOCuSScan,
)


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
    events = FOCuSDetector(n_calibration=0, raise_after_change=False).update(x)
    assert len(expected) >= 3
    np.testing.assert_array_equal(events["position"], [e[0] for e in expected])
    np.testing.assert_array_equal(events["detection_time"], [e[1] for e in expected])
    np.testing.assert_allclose(events["score"], [e[2] for e in expected], rtol=1e-12)


def test_strict_threshold_and_position_convention():
    # Two points 0 and 2: the statistic of the change after the first point
    # is 2**2 - 2**2 / 2 = 2.
    x = np.array([0.0, 2.0])
    assert FOCuSDetector(n_calibration=0, threshold=2.0).update(x).shape[0] == 0
    events = FOCuSDetector(n_calibration=0, threshold=1.99).update(x)
    assert events["position"].tolist() == [1]
    assert events["detection_time"].tolist() == [1]
    assert events["score"].tolist() == [2.0]


def test_sigma_divides_the_stream():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 3, 400), rng.normal(6, 3, 400)])
    scaled = FOCuSDetector(n_calibration=0, sigma=3.0).update(x)
    unit = FOCuSDetector(n_calibration=0).update(x / 3.0)
    np.testing.assert_array_equal(scaled["position"], unit["position"])
    np.testing.assert_allclose(scaled["score"], unit["score"], rtol=1e-12)
    # without sigma, the noise alone raises many alarms
    assert FOCuSDetector(n_calibration=0).update(x).shape[0] > scaled.shape[0]


@pytest.mark.parametrize("offset", [1e5, 1e7, -1e9])
def test_level_of_the_stream_does_not_matter(offset):
    # LR_n does not change under a shift of the points; summing raw points
    # far from zero would lose it to rounding (false alarms at 1e6 sigma).
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 20_000), rng.normal(0.5, 1, 2_000)])
    reference = FOCuSDetector(n_calibration=0).update(x)
    shifted = FOCuSDetector(n_calibration=0).update(x + offset)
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
    cps = FOCuSDetector(n_calibration=0).fit_predict(x)
    assert len(cps) == 2
    assert abs(cps[0] - 500) <= 10 and abs(cps[1] - 1000) <= 10


def test_statistic_and_candidates_attributes():
    det = FOCuSDetector(n_calibration=0)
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


def _md_likelihood_ratio(x):
    """Equation (1) of MD-FOCuS (unknown pre-change mean) by brute force.

    Maximum over every change time ``k`` in ``1..n-1`` of the sum over the
    channels of the univariate likelihood ratio (unit variance), and 0 when
    no change time is positive; ties go to the first maximiser.
    """
    n = x.shape[0]
    if n < 2:
        return 0.0, 0
    S = np.cumsum(x, axis=0)
    k = np.arange(1, n)[:, None]
    Sk = S[:-1]
    values = (Sk**2 / k + (S[-1] - Sk) ** 2 / (n - k) - S[-1] ** 2 / n).sum(axis=1)
    best = int(np.argmax(values))
    if values[best] <= 0:
        return 0.0, 0
    return float(values[best]), best + 1


@pytest.mark.parametrize(("seed", "p"), [(0, 2), (1, 2), (2, 3), (3, 3), (4, 4)])
def test_multivariate_statistic_is_the_exact_likelihood_ratio(seed, p):
    rng = np.random.default_rng(seed)
    n = 300
    x = rng.normal(0, 1, (n, p)) + 5.0
    if seed % 2:
        x[n // 3 :] += rng.normal(0, 1.0, p)
    run = _MDFOCuSRun(p, None)
    sizes = []
    for t in range(1, n + 1):
        stat, tau = run.update(x[t - 1])
        expected, expected_tau = _md_likelihood_ratio(x[:t])
        assert stat == pytest.approx(expected, rel=1e-9, abs=1e-9)
        if expected > 1e-6:
            assert tau == expected_tau
        sizes.append(run.n_candidates())
    # the hull pruning ran and dropped candidates (about log(n)**p remain)
    assert any(b < a for a, b in zip(sizes, sizes[1:], strict=False))
    assert sizes[-1] < n


def test_hull_pruning_is_exact_on_degenerate_channels():
    # A constant channel and a duplicated channel make the points (tau,
    # S_tau) flat in R^4: the hull is taken in their affine span.
    rng = np.random.default_rng(7)
    a = np.concatenate([rng.normal(0, 1, 150), rng.normal(1.5, 1, 150)])
    x = np.column_stack([a, a, np.full(300, 3.0)])
    run = _MDFOCuSRun(3, None)
    for t in range(1, 301):
        stat, _ = run.update(x[t - 1])
        assert stat == pytest.approx(_md_likelihood_ratio(x[:t])[0], rel=1e-9, abs=1e-9)
    assert run.n_candidates() < 60


def test_hull_vertices_of_a_square_and_a_segment():
    square = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]], dtype=float)
    assert _hull_vertices(square).tolist() == [0, 1, 2, 3]
    segment = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=float)
    assert _hull_vertices(segment).tolist() == [0, 3]


def test_circular_projections():
    subsets = _circular_projections(4, 2)
    assert [J.tolist() for J in subsets] == [[0, 1], [1, 2], [2, 3], [3, 0]]


@pytest.mark.parametrize("k", [1, 2])
def test_projection_statistic_is_a_lower_bound(k):
    rng = np.random.default_rng(11)
    p, n = 5, 400
    x = np.concatenate([rng.normal(0, 1, (200, p)), rng.normal(0.4, 1, (200, p))])
    exact = _MDFOCuSRun(p, None)
    approx = _MDFOCuSRun(p, _circular_projections(p, k))
    for t in range(n):
        s_exact, _ = exact.update(x[t])
        s_approx, _ = approx.update(x[t])
        assert s_approx <= s_exact + 1e-9
    assert approx.n_candidates() < exact.n_candidates()
    # at the end, the change is still found (the paper's approximation keeps
    # the candidates that matter for dense changes)
    assert s_approx == pytest.approx(s_exact, rel=0.05)


def test_projection_dim_at_least_the_dimension_is_exact():
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.normal(0, 1, (300, 3)), rng.normal(1, 1, (300, 3))])
    exact = FOCuSDetector(n_calibration=0, threshold=30.0).update(x)
    same = FOCuSDetector(n_calibration=0, threshold=30.0, projection_dim=3).update(x)
    np.testing.assert_array_equal(exact, same)


def _md_brute_force_stream(x, threshold):
    events = []
    start, end = 0, 0
    for t in range(x.shape[0]):
        while end <= t:
            stat, tau = _md_likelihood_ratio(x[start : end + 1])
            if stat > threshold:
                events.append((start + tau, t, stat))
                start += tau
                end = start
                continue
            end += 1
    return events


@pytest.mark.parametrize("seed", range(3))
def test_multivariate_restart_and_replay_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    means = rng.normal(0, 1.5, (5, 2))
    x = np.concatenate([rng.normal(m, 1, (100, 2)) for m in means])
    expected = _md_brute_force_stream(x, 30.0)
    events = FOCuSDetector(
        n_calibration=0, raise_after_change=False, threshold=30.0
    ).update(x)
    assert len(expected) >= 2
    np.testing.assert_array_equal(events["position"], [e[0] for e in expected])
    np.testing.assert_array_equal(events["detection_time"], [e[1] for e in expected])
    np.testing.assert_allclose(events["score"], [e[2] for e in expected], rtol=1e-9)


def test_univariate_outputs_do_not_depend_on_the_channel_path():
    # A univariate stream keeps the univariate pruning (outputs of FOCuS);
    # the multivariate path on one channel would give the same statistic.
    rng = np.random.default_rng(5)
    x = np.concatenate([rng.normal(0, 1, 300), rng.normal(1.2, 1, 300)])
    run = _MDFOCuSRun(1, None)
    uni = _FOCuSRun()
    for v in x:
        s_md, _ = run.update(np.array([v]))
        s_uni, _ = uni.update(float(v))
        assert s_md == pytest.approx(s_uni, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize(
    "params", [{"threshold": 0.0}, {"sigma": -1.0}, {"projection_dim": 0}]
)
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        FOCuSDetector(**params).update(np.zeros(5))


@pytest.mark.parametrize(("p", "n"), [(2, 600), (4, 500), (5, 300)])
def test_scan_is_the_pruned_statistic(p, n):
    """Without pruning, the statistic and its change time are the same."""
    rng = np.random.default_rng(p)
    x = rng.normal(size=(n, p)) + 1e3
    x[n // 2 :] += 0.7
    x[:, 1] = x[:, 0]  # a duplicated channel
    hull, scan = _MDFOCuSRun(p, None), _MDFOCuSScan(p)
    for value in x:
        expected, got = hull.update(value), scan.update(value)
        assert got[1] == expected[1]
        assert got[0] == pytest.approx(expected[0], rel=1e-9, abs=1e-9)


def test_scan_of_a_constant_stream_is_zero():
    scan = _MDFOCuSScan(5)
    assert all(scan.update(np.full(5, 2.0)) == (0.0, 0) for _ in range(600))


def test_many_channels_are_tractable():
    """20 channels: a hull in dimension 21 does not end."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1500, 20))
    x[900:] += 1.0
    det = FOCuSDetector()
    events = np.concatenate([det.update(x[i : i + 50]) for i in range(0, 1500, 50)])
    assert len(events) == 1
    assert abs(int(events["position"][0]) - 900) <= 3


@pytest.mark.parametrize("factor", [1e-3, 1.0, 1e4])
def test_estimated_sigma_ignores_the_units_of_each_channel(factor):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((1500, 2))
    x[700:, 0] += 2.0
    events = FOCuSDetector().update(x)
    assert np.min(np.abs(events["position"] - 700)) <= 5
    scaled = FOCuSDetector().update(x * [factor, 1.0])
    np.testing.assert_array_equal(scaled["position"], events["position"])
    np.testing.assert_allclose(scaled["score"], events["score"], rtol=1e-6)


def test_estimated_sigma_is_the_standard_deviation_of_the_calibration():
    rng = np.random.default_rng(4)
    x = 5.0 * rng.standard_normal(1200)
    x[800:] += 20.0
    det = FOCuSDetector()
    # Held back until the end of the calibration, whatever the blocks.
    det.update(x[:299])
    assert det.statistic_ == 0.0 and det.threshold_ == np.inf
    det.update(x[299:])
    known = FOCuSDetector(sigma=x[:300].std(ddof=1)).update(x)
    np.testing.assert_array_equal(det.events_["position"], known["position"])
    np.testing.assert_array_equal(
        det.events_["detection_time"], known["detection_time"]
    )


def test_estimated_sigma_of_a_constant_channel():
    x = np.full((900, 2), 0.1)
    x[:, 1] = np.random.default_rng(5).standard_normal(900)
    x[500:, 1] += 4.0
    positions = FOCuSDetector().update(x)["position"]
    assert np.min(np.abs(positions - 500)) <= 5


def test_threshold_after_a_change_fades():
    x = np.random.default_rng(6).standard_normal(2000)
    x[1000:] += 5.0
    det = FOCuSDetector(sigma=1.0)
    det.update(x[:1000])
    level = det.threshold_
    det.update(x[1000:1010])
    start = int(det.events_["position"][-1])
    assert abs(start - 1000) <= 2
    for n in (1010, 1100, 2000):
        det.update(x[det.n_seen_ : n])
        assert det.events_.shape[0] == 1
        expected = level * np.log(n) / np.log(n - start)
        assert det.threshold_ == pytest.approx(expected, rel=1e-12)
    fixed = FOCuSDetector(sigma=1.0, raise_after_change=False)
    fixed.update(x)
    assert fixed.threshold_ == level


def test_a_change_of_variance_gives_fewer_alarms_with_the_raised_threshold():
    x = np.random.default_rng(8).standard_normal(3000)
    x[1000:] *= 3.0
    raised = FOCuSDetector(sigma=1.0).update(x).shape[0]
    fixed = FOCuSDetector(sigma=1.0, raise_after_change=False).update(x).shape[0]
    assert raised < 0.7 * fixed
