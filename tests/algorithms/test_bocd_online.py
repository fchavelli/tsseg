# SPDX-License-Identifier: AGPL-3.0-only
"""BOCDOnlineDetector: run length posterior of Adams & MacKay, causal events."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import t as student_t

from tsseg.algorithms import BOCDDetector, BOCDOnlineDetector


def _reference_posterior(x, lam, mu0, kappa0, alpha0, beta0):
    """Algorithm 1 of the paper, written independently in probability space.

    Returns the matrix ``R`` with ``R[r, t + 1] = P(r_t = r | x_{1:t})`` (as
    the MATLAB code of the authors), from ``P(r_0 = 0) = 1``; the predictive is
    a product of Student-t densities (Murphy, 2007, equation 100).
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n, d = x.shape
    R = np.zeros((n + 1, n + 1))
    R[0, 0] = 1.0
    mu = np.full((1, d), mu0)
    beta = np.full((1, d), beta0)
    kappa = np.array([kappa0])
    alpha = np.array([alpha0])
    hazard = 1.0 / lam
    for t in range(n):
        scale = np.sqrt(beta * ((kappa + 1) / (alpha * kappa))[:, None])
        pred = student_t.pdf(x[t], 2 * alpha[:, None], loc=mu, scale=scale)
        pred = pred.prod(axis=1)
        m = kappa.shape[0]
        R[1 : m + 1, t + 1] = R[:m, t] * pred * (1 - hazard)
        R[0, t + 1] = np.sum(R[:m, t] * pred * hazard)
        R[:, t + 1] /= R[:, t + 1].sum()
        dev = x[t] - mu
        new_mu = (kappa[:, None] * mu + x[t]) / (kappa + 1)[:, None]
        new_beta = beta + (kappa / (kappa + 1))[:, None] * dev**2 / 2
        mu = np.vstack([np.full((1, d), mu0), new_mu])
        beta = np.vstack([np.full((1, d), beta0), new_beta])
        kappa = np.concatenate([[kappa0], kappa + 1])
        alpha = np.concatenate([[alpha0], alpha + 0.5])
    return R


def _series(seed=0):
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [rng.normal(0, 1, 60), rng.normal(3, 0.5, 50), rng.normal(-1, 2, 40)]
    )


def _three_segments(seed=0, n_channels=1):
    rng = np.random.default_rng(seed)
    means = [0.0, 4.0, -2.0]
    return np.concatenate(
        [rng.normal(m, 1.0, (200, n_channels)) for m in means]
    ).squeeze()


PRIOR = {"hazard_lambda": 30.0, "mu": 0.2, "kappa": 0.7, "alpha": 1.3, "beta": 0.8}


@pytest.mark.parametrize("n_channels", [1, 2])
def test_posterior_matches_reference_recursion(n_channels):
    x = _series()
    if n_channels == 2:
        x = np.column_stack([x, np.random.default_rng(1).normal(0, 1, x.shape[0])])
    R = _reference_posterior(x, *PRIOR.values())
    det = BOCDOnlineDetector(**PRIOR, prune_threshold=0.0)
    for t in range(x.shape[0]):
        det.update(x[t : t + 1])
        np.testing.assert_allclose(
            det.run_length_posterior_, R[: t + 2, t + 1], rtol=0, atol=1e-12
        )


def test_change_point_probability_is_the_hazard():
    # With a constant hazard, P(r_t = 0 | x_{1:t}) = 1 / lambda at every t.
    det = BOCDOnlineDetector(hazard_lambda=40.0, prune_threshold=0.0)
    for value in _series(3):
        det.update(value)
        posterior = det.run_length_posterior_
        assert posterior[0] == pytest.approx(1 / 40.0, rel=1e-9)
        assert posterior.sum() == pytest.approx(1.0, rel=1e-12)


def test_pruning_keeps_the_posterior_and_events():
    x = _three_segments()
    exact = BOCDOnlineDetector(prune_threshold=0.0)
    pruned = BOCDOnlineDetector(prune_threshold=1e-4)
    for value in x:
        exact.update(value)
        pruned.update(value)
        p, q = exact.run_length_posterior_, pruned.run_length_posterior_
        assert q.shape[0] <= p.shape[0]
        assert np.abs(p[: q.shape[0]] - q).max() < 1e-3
        assert p[q.shape[0] :].sum() < 1e-3
    # After the last change, the runs that started before it are discarded.
    assert pruned.run_length_posterior_.shape[0] < 250
    for field in ("position", "detection_time"):
        np.testing.assert_array_equal(exact.events_[field], pruned.events_[field])
    np.testing.assert_allclose(
        exact.events_["score"], pruned.events_["score"], atol=1e-3
    )


@pytest.mark.parametrize("n_channels", [1, 3])
def test_events_on_mean_shifts(n_channels):
    events = BOCDOnlineDetector().update(_three_segments(n_channels=n_channels))
    np.testing.assert_allclose(events["position"], [200, 400], atol=3)
    delay = events["detection_time"] - events["position"]
    assert np.all((delay >= 0) & (delay <= 10))
    assert np.all((events["score"] > 0.5) & (events["score"] <= 1.0))


def test_min_distance_spaces_the_events():
    x = _series(5)
    dense = BOCDOnlineDetector(
        hazard_lambda=10.0, min_probability=0.0, min_distance=1
    ).update(x)
    for min_distance in (5, 25):
        events = BOCDOnlineDetector(
            hazard_lambda=10.0, min_probability=0.0, min_distance=min_distance
        )
        positions = events.update(x)["position"]
        assert positions.shape[0] <= dense.shape[0]
        assert np.all(np.diff(np.concatenate([[0], positions])) >= min_distance)
    assert np.any(np.diff(np.concatenate([[0], dense["position"]])) < 5)


def test_score_is_the_mass_of_the_accepted_runs():
    x = _series(5)
    det = BOCDOnlineDetector(hazard_lambda=10.0, min_probability=0.0, min_distance=5)
    last = 0
    for t, value in enumerate(x):
        events = det.update(value)
        if events.shape[0] == 0:
            continue
        posterior = det.run_length_posterior_
        # among the runs that hold the current point
        posterior = np.append(0.0, posterior[1:]) / posterior[1:].sum()
        accepted = posterior[1 : t - last - 5 + 2]
        (position, detection_time, score) = events[0].tolist()
        assert detection_time == t
        assert score == pytest.approx(accepted.sum(), rel=1e-9)
        assert posterior.max() <= score <= 1.0
        assert posterior[t - position + 1] == posterior.max()
        last = position
    assert det.events_.shape[0] >= 2


def test_predict_replays_the_stream():
    x = _three_segments(seed=2)
    det = BOCDOnlineDetector()
    det.update(x[:350])
    cps = det.predict(x)
    np.testing.assert_array_equal(cps, BOCDOnlineDetector().update(x)["position"])
    assert det.n_seen_ == 350


def test_run_length_posterior_before_the_stream():
    with pytest.raises(AttributeError, match="once the stream has started"):
        _ = BOCDOnlineDetector().run_length_posterior_


def test_offline_detector_is_unchanged():
    # The online class reuses no code of BOCDDetector; its defaults stay.
    params = BOCDDetector().get_params()
    assert params["hazard_lambda"] == 1000
    assert params["decoding"] == "map"
    assert params["standardize"] is True


def test_min_probability_delays_and_filters_the_events():
    x = _three_segments()
    early = BOCDOnlineDetector(min_probability=0.0).update(x)
    sure = BOCDOnlineDetector().update(x)
    assert np.all(sure["score"] >= 0.99)
    assert early["score"].min() < 0.99
    np.testing.assert_allclose(sure["position"], early["position"], atol=3)
    assert np.all(sure["detection_time"] >= early["detection_time"])
    noise = np.random.default_rng(0).standard_normal(20_000)
    assert BOCDOnlineDetector(min_probability=0.0).update(noise).shape[0] >= 2
    assert BOCDOnlineDetector().update(noise).shape[0] == 0


@pytest.mark.parametrize(
    "params",
    [{"hazard_lambda": 50.0}, {"hazard_lambda": 10.0}, {"min_probability": 0.9999}],
    ids=["short-segments", "very-short-segments", "high-probability"],
)
def test_run_of_length_zero_does_not_block_the_alarms(params):
    # P(r = 0) is always 1 / hazard_lambda: it took that share from the score,
    # which stayed below min_probability on any data.
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(m, 1, 300) for m in (0, 50, 0)])
    events = BOCDOnlineDetector(**params).update(x)
    for change in (300, 600):
        assert np.min(np.abs(events["position"] - change)) <= 2


def test_every_run_but_the_empty_one_can_be_pruned():
    x = np.random.default_rng(0).standard_normal(50)
    det = BOCDOnlineDetector(hazard_lambda=1.5, prune_threshold=0.9)
    assert det.update(x).shape[0] == 0
