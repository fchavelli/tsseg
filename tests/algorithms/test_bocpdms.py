# SPDX-License-Identifier: AGPL-3.0-only
"""BOCPDMSDetector: joint run length and model recursion, MAP events."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import gammaln, logsumexp

from tsseg.algorithms import BOCPDMSDetector

# Independent reference --------------------------------------------------
#
# Batch Normal-inverse-Gamma evidence of a segment, with the full stacked
# design matrix (one row per channel and point), and the recursion of
# eqs. (3)-(9) written with one dictionary entry per (model, segment start).


def _design(X, t, lag, kind):
    """Rows (one per channel) of the stacked design for the point ``t``."""
    d = X.shape[1]
    past = X[t - lag : t][::-1]  # most recent first
    if kind == "ar":
        k = lag + 1
        rows = np.zeros((d, d * k))
        for s in range(d):
            rows[s, s * k] = 1.0
            rows[s, s * k + 1 : (s + 1) * k] = past[:, s]
        return rows
    z = np.concatenate([[1.0], past.reshape(-1)])
    return np.kron(np.eye(d), z)


def _log_evidence(X, start, stop, lag, kind, a, b, m0, v0):
    """``log p(y_start..y_stop-1)`` of one segment, by batch formulas."""
    if stop <= start:
        return 0.0
    rows = np.vstack([_design(X, t, lag, kind) for t in range(start, stop)])
    y = X[start:stop].reshape(-1)
    p = rows.shape[1]
    prec0 = np.eye(p) / v0
    mu0 = np.full(p, m0)
    prec_n = prec0 + rows.T @ rows
    mu_n = np.linalg.solve(prec_n, prec0 @ mu0 + rows.T @ y)
    a_n = a + 0.5 * y.shape[0]
    b_n = b + 0.5 * (y @ y + mu0 @ prec0 @ mu0 - mu_n @ prec_n @ mu_n)
    return (
        gammaln(a_n)
        - gammaln(a)
        + a * math.log(b)
        - a_n * math.log(b_n)
        + 0.5 * (np.linalg.slogdet(prec0)[1] - np.linalg.slogdet(prec_n)[1])
        - 0.5 * y.shape[0] * math.log(2 * math.pi)
    )


def _reference(X, lags, kinds, hazard_lambda, a, b, m0, v0):
    """Run length posteriors, model posteriors and MAP starts at each point."""
    models = [(lag, kind) for kind in kinds for lag in lags]
    h = 1.0 / hazard_lambda
    joint = {}  # (model, start) -> log p(y_1:t, run, model)
    log_map = {-1: 0.0}
    out = []
    for t in range(X.shape[0]):
        ready = [i for i, (lag, _) in enumerate(models) if t >= lag]
        if not ready:
            log_map[t] = 0.0
            out.append(None)
            continue
        log_q = -math.log(len(ready))
        new = {}
        if joint:
            keys = list(joint)
            vals = np.array([joint[k] for k in keys])
            log_ev = logsumexp(vals)
            run_mass = {}
            for (_i, s), v in joint.items():
                run_mass[s] = np.logaddexp(run_mass.get(s, -np.inf), v)
        for i, (lag, kind) in enumerate(models):
            if t < lag:
                continue

            def pred(s, lag=lag, kind=kind, t=t):
                return _log_evidence(X, s, t + 1, lag, kind, a, b, m0, v0) - (
                    _log_evidence(X, s, t, lag, kind, a, b, m0, v0)
                )

            if t == lag:
                new[(i, t)] = pred(t) + log_q
                continue
            new[(i, t)] = pred(t) + log_q + math.log(h) + log_ev
            for (j, s), v in joint.items():
                if j == i:
                    cond = v - run_mass[s]
                    new[(i, s)] = pred(s) + v + cond + math.log1p(-h)
        joint = new
        vals = np.array(list(joint.values()))
        log_ev = logsumexp(vals)
        runs = {}
        model_mass = np.full(len(models), -np.inf)
        for (i, s), v in joint.items():
            runs[t - s] = np.logaddexp(runs.get(t - s, -np.inf), v - log_ev)
            model_mass[i] = np.logaddexp(model_mass[i], v - log_ev)
        if t < min(lags):
            log_map[t] = 0.0
            out.append(None)
            continue
        cands = {(i, s): v - log_ev + log_map[s - 1] for (i, s), v in joint.items()}
        (i_best, s_best), best = max(cands.items(), key=lambda kv: kv[1])
        log_map[t] = best
        r = np.array(sorted(runs))
        out.append(
            (
                r,
                np.exp([runs[k] for k in r]),
                np.exp(model_mass),
                s_best,
                s_best == models[i_best][0],
            )
        )
    return out


PRIORS = {
    "prior_a": 1.5,
    "prior_b": 0.7,
    "prior_mean_scale": 0.2,
    "prior_var_scale": 0.5,
}


@pytest.mark.slow
@pytest.mark.parametrize("d, models", [(1, "ar"), (2, "ar"), (2, "var"), (2, "ar+var")])
def test_recursion_matches_batch_reference(d, models):
    rng = np.random.default_rng(3)
    X = np.concatenate([rng.normal(0, 1, (14, d)), rng.normal(2.5, 1, (14, d))])
    det = BOCPDMSDetector(
        min_lag=1,
        max_lag=2,
        models=models,
        hazard_lambda=10.0,
        max_run_lengths=1000,
        min_distance=1,
        **PRIORS,
    )
    kinds = ["ar"] if d == 1 else models.split("+")
    ref = _reference(
        X,
        [1, 2],
        kinds,
        10.0,
        PRIORS["prior_a"],
        PRIORS["prior_b"],
        PRIORS["prior_mean_scale"],
        PRIORS["prior_var_scale"],
    )
    expected = []
    last = 0
    for t in range(X.shape[0]):
        det.update(X[t : t + 1])
        if ref[t] is None:
            continue
        runs, post, model_post, start, first = ref[t]
        got_runs, got_post = det.run_length_posterior_
        np.testing.assert_array_equal(got_runs, runs)
        np.testing.assert_allclose(got_post, post, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(
            det.model_posterior_, model_post, rtol=1e-9, atol=1e-12
        )
        if not first and start - last >= 1:
            expected.append(start)
            last = start
    np.testing.assert_array_equal(det.events_["position"], expected)


@pytest.mark.slow
def test_detects_mean_and_ar_changes():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 300), rng.normal(4, 1, 300)])
    ar = np.zeros(300)
    for t in range(1, 300):
        ar[t] = 0.9 * ar[t - 1] + rng.normal()
    x = np.concatenate([x, ar])
    cps = BOCPDMSDetector().predict(x)
    for true_cp in (300, 600):
        assert np.min(np.abs(cps - true_cp)) <= 5


@pytest.mark.slow
def test_events_are_causal_and_block_invariant():
    rng = np.random.default_rng(1)
    X = np.concatenate([rng.normal(0, 1, (200, 2)), rng.normal(3, 1, (200, 2))])
    whole = BOCPDMSDetector(models="ar+var").update(X)
    det = BOCPDMSDetector(models="ar+var")
    parts = np.concatenate([det.update(X[i : i + 37]) for i in range(0, 400, 37)])
    np.testing.assert_array_equal(whole, parts)
    assert np.all(whole["position"] <= whole["detection_time"])
    assert np.all((whole["score"] > 0) & (whole["score"] <= 1))


def test_pruning_keeps_at_most_max_run_lengths():
    rng = np.random.default_rng(2)
    det = BOCPDMSDetector(max_run_lengths=7)
    det.update(rng.normal(size=300))
    runs, post = det.run_length_posterior_
    assert runs.shape[0] <= 7 * 3
    assert post.sum() == pytest.approx(1.0)
    assert det.model_posterior_.sum() == pytest.approx(1.0)
    assert det.model_names_ == ["AR(1)", "AR(2)", "AR(3)"]


def test_model_universe_names():
    det = BOCPDMSDetector(min_lag=2, max_lag=3, models="ar+var")
    det.update(np.zeros((10, 2)))
    assert det.model_names_ == ["AR(2)", "AR(3)", "VAR(2)", "VAR(3)"]


def test_constant_stream_emits_nothing():
    assert BOCPDMSDetector().predict(np.full(300, 3.0)).shape[0] == 0


def test_short_stream_and_attributes_before_start():
    det = BOCPDMSDetector()
    with pytest.raises(AttributeError):
        _ = det.model_posterior_
    assert det.predict(np.zeros(2)).shape[0] == 0


def test_max_lag_below_min_lag_is_rejected():
    with pytest.raises(ValueError, match="max_lag"):
        BOCPDMSDetector(min_lag=3, max_lag=2).update(np.zeros(10))


@pytest.mark.parametrize("offset", [3e7, 1e9])
@pytest.mark.parametrize("models", ["ar", "var", "ar+var"])
def test_large_values_do_not_break_the_recursion(models, offset):
    # Regressors of this size made the normal equations singular.
    x = np.random.default_rng(0).standard_normal((400, 2)) + offset
    det = BOCPDMSDetector(models=models)
    det.update(x)
    _, posterior = det.run_length_posterior_
    assert np.all(np.isfinite(posterior))
    assert posterior.sum() == pytest.approx(1.0)


def test_n_scaling_finds_changes_far_from_zero():
    x = np.random.default_rng(0).standard_normal(1500) + 3e7
    x[500:1000] += 3.0
    events = BOCPDMSDetector(n_scaling=100).update(x)
    assert len(events) == 2
    assert np.max(np.abs(events["position"] - [500, 1000])) <= 3
