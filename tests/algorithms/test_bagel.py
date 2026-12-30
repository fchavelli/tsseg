# SPDX-License-Identifier: AGPL-3.0-only
"""Tests of the Bagel online detector and of its sequential engine."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tsseg.algorithms import BagelDetector
from tsseg.algorithms.bagel._core import (
    BagelEngine,
    LinearModel,
    MeanModel,
    SlopeModel,
    exact_posterior,
)

T = np.arange(1, 81)
Y_MEAN = 0.5 * np.sin(0.7 * T) + 0.3 * np.cos(1.3 * T) + 1.2 * (T > 40)
Y_SLOPE = (
    0.5 * np.sin(0.7 * T)
    + 0.3 * np.cos(1.3 * T)
    + 0.02 * T
    + 0.08 * np.maximum(T - 40, 0)
)


class _PaperMeanModel(LinearModel):
    """Change in mean with the paper's dependent prior (Appendix E.1)."""

    d1 = d2 = 1

    def base_features(self, t):
        return np.ones(1)

    def change_features(self, t, taus):
        return np.ones((taus.shape[0], 2))

    def transforms(self, taus):
        return np.ones((taus.shape[0], 1, 2))

    def joint_prior(self, mu_base, S_base, t):
        return np.zeros(2), 0.0625 * np.array([[1.0, -1.0], [-1.0, 2.0]])


#: Outputs of the authors' C++ core (bagel-changepoint 1.8.2, commit 352ed03,
#: ``bagel.Detector`` with the same features, priors and transforms,
#: ``p0=0.9``, ``max_particles=6``, ``nu=3``, ``iota=2``, ``distance="exact"``
#: for the change in mean with known variance, ``"approximate"`` otherwise):
#: the representative change times kept after the 80 points, ``log w0`` after
#: points 20, 40, 60 and 80, and the MAP location with its weight.
OFFICIAL = {
    "mean_known": (
        (MeanModel(1.0), [0.0], [[2.0]], Y_MEAN, 1.0),
        [31, 36, 40, 46, 79],
        [-0.05226653505682674, -0.03683671754812087, -2.3187341501754917,
         -5.838502614434059],
        (40, 0.14615543434140063),
    ),
    "mean_unknown": (
        (MeanModel(0.5), [0.1], [[3.0]], Y_MEAN, None),
        [31, 37, 40, 43, 79],
        [-0.07518881170966628, -0.06571213244292906, -15.762487293781357,
         -27.124871769103564],
        (40, 0.18470872040511835),
    ),
    "slope_known": (
        (SlopeModel(1.0, 20.0), [0.0, 0.0], [[3.0, 0.5], [0.5, 2.0]], Y_SLOPE, 1.0),
        [12, 24, 37, 56, 79],
        [-0.06221854819581213, -0.04197318030627637, -0.1101062292955091,
         -2.082256354038452],
        (37, 0.04838145780798094),
    ),
    "slope_unknown": (
        (SlopeModel(2.0, 20.0), [0.0, 0.0], [[3.0, 0.0], [0.0, 2.0]], Y_SLOPE, None),
        [26, 36, 46, 56, 79],
        [-0.07764675270098134, -0.07322583033414329, -4.8006938929822836,
         -20.66162961385965],
        (37, 0.13540092401867676),
    ),
    "paper_prior": (
        (_PaperMeanModel(1.0), [0.0], [[0.0625]], Y_MEAN, None),
        [15, 25, 34, 37, 79],
        [-0.10360930971644, -0.09671536855538883, -3.61169203624184,
         -10.613316896064683],
        (36, 0.29609150977868265),
    ),
}  # fmt: skip


def _run(model, mu, S, y, sigma, max_particles=6):
    engine = BagelEngine(
        model, np.array(mu, float), np.array(S, float), 0.9, max_particles,
        sigma, 3.0, 2.0,
    )  # fmt: skip
    log_w0 = np.array([engine.update(v) for v in y])
    return engine, log_w0


@pytest.mark.parametrize("case", sorted(OFFICIAL))
def test_engine_matches_official_core(case):
    args, taus, checkpoints, (loc, weight) = OFFICIAL[case]
    engine, log_w0 = _run(*args)
    assert engine.taus.tolist() == taus  # same merges
    np.testing.assert_allclose(log_w0[[19, 39, 59, 79]], checkpoints, rtol=1e-9)
    weights = engine.location_weights()
    assert weights.shape == (79,)
    assert engine.map_location() == loc
    assert weights.max() == pytest.approx(weight, rel=1e-9)
    total = math.exp(engine.logw0) + weights.sum()
    assert total == pytest.approx(1.0, abs=1e-12)


def _brute_force(model, mu, S, y, sigma, p0, nu=3.0, iota=2.0):
    """Exact posterior of the change location by marginal likelihoods."""
    n = len(y)

    def log_marginal(tau):
        mu_t, S_t = np.array(mu, float), np.array(S, float)
        total = 0.0
        nu_t, iota_t = nu, iota
        for t in range(1, n + 1):
            if tau > 0 and t == tau + 1:
                mu_t, S_t = _extend(model, mu, S, mu_t, S_t, t)
            if tau == 0 or t <= tau:
                h = model.base_features(t)
            else:
                h = model.change_features(t, np.array([tau]))[0]
            q = float(h @ S_t @ h) + 1.0
            e = y[t - 1] - float(h @ mu_t)
            if t > 1:  # p(y_1) is common to every model
                if sigma is not None:
                    v = sigma**2 * q
                    total += -0.5 * e * e / v - 0.5 * math.log(2 * math.pi * v)
                else:
                    df, sc = 2 * nu_t, math.sqrt(iota_t / nu_t * q)
                    total += (
                        math.lgamma((df + 1) / 2)
                        - math.lgamma(df / 2)
                        - 0.5 * math.log(df * math.pi)
                        - (df + 1) / 2 * math.log1p((e / sc) ** 2 / df)
                        - math.log(sc)
                    )
            Sh = S_t @ h
            mu_t = mu_t + Sh * e / q
            S_t = S_t - np.outer(Sh, Sh) / q
            nu_t += 0.5
            iota_t += 0.5 * e * e / q
        return total

    logs = [math.log(p0) + log_marginal(0)]
    logs += [math.log1p(-p0) - math.log(n - 1) + log_marginal(i) for i in range(1, n)]
    logs = np.array(logs)
    w = np.exp(logs - logs.max())
    return w / w.sum()


def _extend(model, mu_base, S_base, mu, S, t):
    d1 = model.d1
    mu_p, S_p = model.joint_prior(np.array(mu_base, float), np.array(S_base, float), t)
    B = S_p[d1:, :d1] @ np.linalg.inv(S_p[:d1, :d1])
    S_new = np.block(
        [[S, S @ B.T], [B @ S, S_p[d1:, d1:] + B @ (S - S_p[:d1, :d1]) @ B.T]]
    )
    return np.concatenate([mu, mu_p[d1:] + B @ (mu - mu_p[:d1])]), S_new


@pytest.mark.parametrize("case", ["mean_known", "slope_unknown", "paper_prior"])
def test_engine_without_merging_is_exact(case):
    """With a budget above the length, the posterior is the exact one."""
    model, mu, S, y, sigma = OFFICIAL[case][0]
    y = y[:50]
    engine, _ = _run(model, mu, S, y, sigma, max_particles=100)
    exact = _brute_force(model, mu, S, y, sigma, 0.9)
    got = np.concatenate([[math.exp(engine.logw0)], engine.location_weights()])
    np.testing.assert_allclose(got, exact, rtol=1e-8, atol=1e-14)


def test_exact_posterior_matches_engine_particle():
    model, mu, S, y, sigma = OFFICIAL["slope_unknown"][0]
    engine, _ = _run(model, mu, S, y[:30], sigma, max_particles=100)
    k = 11  # particle of the change at tau = 12
    assert engine.taus[k] == 12
    m, C, nu, iota = exact_posterior(model, mu, S, 3.0, 2.0, y[:30], tau=12)
    np.testing.assert_allclose(m, engine.mu[k], rtol=1e-10)
    np.testing.assert_allclose(C, engine.S[k], rtol=1e-9, atol=1e-14)
    assert (nu, iota) == pytest.approx((engine.nu[k], engine.iota[k]), rel=1e-12)


def _steps(seed=0, n=900, cps=(300, 600), means=(0.0, 3.0, 0.5)):
    rng = np.random.default_rng(seed)
    bounds = [0, *cps, n]
    x = np.concatenate(
        [rng.normal(m, 1.0, bounds[i + 1] - bounds[i]) for i, m in enumerate(means)]
    )
    return x


def test_detects_changes_in_mean():
    x = _steps()
    det = BagelDetector()
    events = det.update(x)
    assert events.shape[0] == 2
    np.testing.assert_allclose(events["position"], [300, 600], atol=5)
    assert np.all(events["detection_time"] - events["position"] < 30)
    assert np.all(events["score"] > det.threshold)
    np.testing.assert_array_equal(det.predict(x), events["position"])


def test_detects_change_in_slope():
    rng = np.random.default_rng(0)
    t = np.arange(1200)
    trend = np.where(t < 600, 0.004 * t, 0.9 - 0.01 * (t - 600))
    x = trend + rng.normal(0, 0.5, t.shape[0])
    events = BagelDetector(model="slope").update(x)
    assert events.shape[0] == 1 and abs(int(events["position"][0]) - 600) <= 5
    assert events["detection_time"][0] - 600 < 20
    # The mean model sees the trend as a run of changes in mean.
    assert BagelDetector().predict(x).shape[0] > 3


def test_location_and_scale_invariance():
    x = _steps(seed=3)
    expected = BagelDetector().predict(x)
    np.testing.assert_array_equal(BagelDetector().predict(-40.0 + 25.0 * x), expected)
    known = BagelDetector(variance="known", sigma=1.0).predict(x)
    np.testing.assert_array_equal(
        BagelDetector(variance="known", sigma=25.0).predict(-40.0 + 25.0 * x), known
    )


def test_no_detection_during_warm_up():
    x = _steps(cps=(50, 400))
    det = BagelDetector(n_warmup=100)
    events = det.update(x[:100])
    assert events.shape[0] == 0 and math.isnan(det.statistic_)
    det.update(x[100:])
    assert np.all(det.events_["position"] > 100)
    assert np.isfinite(det.statistic_)
    # A series shorter than the warm-up gives no change point.
    assert BagelDetector(n_warmup=200).predict(x[:150]).shape[0] == 0


def test_without_warm_up():
    x = _steps()
    cps = BagelDetector(n_warmup=0).predict(x)
    assert cps.shape[0] >= 2
    assert np.min(np.abs(cps[:, None] - np.array([300, 600])), axis=0).max() <= 5


def test_restart_prior_is_post_change_posterior():
    x = _steps(n=700, cps=(300,), means=(0.0, 3.0))
    det = BagelDetector()
    det.update(x[:400])
    stream = det._stream
    (event,) = det.events_
    mu, S, nu, iota = stream.prior
    # The prior mean of the next segment is the post-change mean of the points
    # between the change and the detection, almost free of the vague prior.
    # Conjugate regression on the warm-up and the analysis, from the training
    # prior (beta ~ N(0, 100), gamma ~ N(0, 1), scaled by sigma**2).
    end = event["detection_time"] + 1
    z = (x[:end] - stream.centre) / stream.scale
    X = np.ones((end, 2))
    X[: event["position"], 1] = 0.0
    precision = np.diag([1 / 100.0, 1.0]) + X.T @ X
    post_cov = np.linalg.inv(precision)
    post_mean = post_cov @ (X.T @ z)
    a = np.array([1.0, 1.0])  # post-change mean beta + gamma
    assert mu[0] == pytest.approx(a @ post_mean, rel=1e-9)
    assert S[0, 0] == pytest.approx(a @ post_cov @ a, rel=1e-9)
    # The prior of the variance keeps the mean of the precision, with the
    # weight of the warm-up at most.
    assert 2.0 + end / 2 > 52.0
    assert nu == 52.0
    residuals = z @ z - post_mean @ precision @ post_mean
    assert nu / iota == pytest.approx((2.0 + end / 2) / (1.0 + residuals / 2), rel=1e-9)
    assert stream.start == end


def test_known_variance_requires_sigma():
    with pytest.raises(ValueError, match="sigma"):
        BagelDetector(variance="known").update(np.zeros(5))


@pytest.mark.parametrize(
    "params",
    [
        {"model": "trend"},
        {"threshold": 0.0},
        {"p0": 1.0},
        {"max_particles": 2},
        {"change_scale": -1.0},
        {"n_warmup": -1},
        {"variance": "fixed"},
    ],
)
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        BagelDetector(**params).update(np.zeros(5))


def test_budget_bounds_particles_and_keeps_location_support():
    x = _steps(n=400, cps=(), means=(0.0,))
    det = BagelDetector(max_particles=10, n_warmup=10, threshold=50.0)
    det.update(x)
    engine = det._stream.engine
    assert engine.taus.shape[0] == 9  # plus the no-change particle
    assert engine.location_weights().shape == (389,)


@pytest.mark.parametrize(
    "params", [{"p0": 0.01}, {"threshold": 0.1}, {"p0": 0.5, "threshold": 0.5}]
)
def test_no_alarm_without_change_candidate(params):
    """At the first point of an analysis the statistic is -log p0 (core value).

    A threshold below it must not raise an alarm without a candidate.
    """
    x = np.random.default_rng(0).standard_normal(300)
    det = BagelDetector(**params)
    det.update(x)
    pos, times = det.events_["position"], det.events_["detection_time"]
    assert np.all(pos >= 101) and np.all(pos <= times)


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1.0, 1e3])
@pytest.mark.parametrize("offset", [0.0, 0.1])
def test_constant_start_keeps_the_scale_invariance(scale, offset):
    # A constant warm-up has no scale: it lasts until the stream moves.
    x = np.concatenate([np.zeros(500), np.full(500, 5.0)]) + offset
    cps = BagelDetector().predict(scale * x)
    assert cps.shape[0] >= 1
    assert abs(int(cps[0]) - 500) <= 5


def test_constant_start_then_noise_gives_the_same_events_in_any_unit():
    x = np.random.default_rng(0).standard_normal(1000)
    x[:100] = 0.0
    x[500:] += 4.0
    expected = BagelDetector().predict(x)
    assert np.min(np.abs(expected - 500)) <= 3
    for other in (1e-3 * x, 1e3 * x, x + 0.1):
        np.testing.assert_array_equal(BagelDetector().predict(other), expected)


def test_constant_stream_keeps_a_bounded_warm_up():
    det = BagelDetector(n_warmup=50)
    det.update(np.full(500, 2.0))
    assert det.events_.shape[0] == 0
    assert len(det._stream.warmup) <= 50


def test_change_of_spread_does_not_start_a_burst_of_alarms():
    # The variance remembered the whole stream: after a quiet stretch, a
    # noisier one raised one alarm after another.
    rng = np.random.default_rng(3)
    x = rng.standard_normal(4000) * np.where(np.arange(4000) // 1000 % 2, 2.5, 1.0)
    assert BagelDetector().predict(x).shape[0] <= 5
