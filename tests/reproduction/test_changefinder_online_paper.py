# SPDX-License-Identifier: AGPL-3.0-only
"""Reproduction of the ChangeFinder alarm evaluation on simulated data.

Publication: J. Takeuchi and K. Yamanishi, *A unifying framework for
detecting outliers and change points from time series*, IEEE TKDE 18(4):
482-492, 2006. Section 5.2, Fig. 8: false alarm rate versus averaged benefit
of ChangeFinder (CF) on the first simulated data set, the curve being drawn by
varying the alarm threshold.

Data (Section 5.1, equation (6); regenerated, since the paper's realisation
is not published): 10,000 points of an AR(2) process
``x_t = 0.6 x_{t-1} - 0.5 x_{t-2} + e_t``, ``e_t ~ N(0, 1)``, whose mean
jumps by 5 at ``1000 x`` for ``x = 1, ..., 9``. Ten realisations (seeds 0 to
9); the paper does not say how many it used for Fig. 8.

Protocol (Section 5.2): an effective alarm is the first alarm at or after a
change point (here, before the next one); it earns the benefit
``1 - (t - t*) / 20`` when it comes less than 20 points after the change
point ``t*`` (equation (8)), and 0 otherwise.
The averaged benefit is the mean over the nine change points; the false
alarm rate is the number of alarms that are not effective over the number of
alarms. Alarms less than 20 points after the previous one are ignored
(``min_distance=20``). Each threshold is a quantile of the positive scores
of the ten series; benefit and false alarm rate are averaged over them.

Parameters: ``order=2``, ``discount=0.02``, ``smooth_window=5``, logarithmic
loss. The paper uses an AR order of 2 at the first stage and 3 at the second,
and the quadratic loss at the second stage, which this detector cannot
express (one order and one loss for both stages, as ``ChangeFinderDetector``).

Reference (read off Fig. 8, CF curve): averaged benefit about 0.75 at a false
alarm rate of 0 and up to about 0.87 at 0.1.

Historical legacy-mode result (2026-11-30; predictive mode needs a new run): averaged benefit 0.783 at a false alarm rate of 0
(threshold at the 0.99 quantile) and 0.901 at 0.077 (0.98 quantile), 3
points above the paper at both. Departures: second-stage order and loss, an alarm per
upward crossing of the threshold (the paper alarms at every point above it
outside the refractory period; measured by the independent review: same
benefit and false alarm rate from the 0.97 quantile up, nearly so at 0.95),
the variance of the logarithmic loss (already updated with the point it
scores, where equation (1) uses the previous model), other realisations of
the data. The second data set (Figs. 4, 5 and 9) and Fig. 10 are not
reproduced.
Tolerance: benefit at most 0.05 below the paper's at each false alarm rate
(figure read to about 0.02, plus the departures above), and within 0.005 of
the observed values (deterministic code and seeds). Runtime about 2 minutes.
"""

from __future__ import annotations

import numpy as np
import pytest

from tsseg.algorithms import ChangeFinderOnlineDetector
from tsseg.algorithms.changefinder.online import _ScoreStream

pytestmark = pytest.mark.reproduction

N_POINTS = 10_000
CHANGE_POINTS = np.arange(1000, N_POINTS, 1000)
SEEDS = range(10)
PARAMS = {
    "order": 2,
    "discount": 0.02,
    "smooth_window": 5,
    "min_distance": 20,
    "score_model": "legacy",
}
QUANTILES = (0.95, 0.97, 0.98, 0.985, 0.99, 0.995)

#: Fig. 8, CF curve: (false alarm rate, averaged benefit), read off the plot.
PAPER = ((0.0, 0.75), (0.1, 0.87))
#: Best averaged benefit observed here at those false alarm rates (2026-11-30).
OBSERVED = {0.0: 0.783, 0.1: 0.901}
SHORTFALL = 0.05
TOLERANCE = 0.005


def _data_set(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(N_POINTS)
    z = np.zeros(N_POINTS)
    for t in range(2, N_POINTS):
        z[t] = 0.6 * z[t - 1] - 0.5 * z[t - 2] + e[t]
    return z + 5.0 * (np.arange(N_POINTS) // 1000)


def _benefit_and_false_alarm_rate(alarms: np.ndarray) -> tuple[float, float]:
    effective, benefit = set(), []
    for cp, end in zip(CHANGE_POINTS, np.r_[CHANGE_POINTS[1:], N_POINTS], strict=True):
        after = np.flatnonzero((alarms >= cp) & (alarms < end))
        if not after.size:
            benefit.append(0.0)
            continue
        effective.add(int(after[0]))
        delay = alarms[after[0]] - cp
        benefit.append(1.0 - delay / 20.0 if delay < 20 else 0.0)
    n_alarms = max(alarms.shape[0], 1)
    return float(np.mean(benefit)), (alarms.shape[0] - len(effective)) / n_alarms


def test_changefinder_online_benefit_curve():
    series = [_data_set(seed) for seed in SEEDS]
    # thresholds: quantiles of the positive change point scores of all series
    scores = []
    for x in series:
        det = ChangeFinderOnlineDetector(**PARAMS)
        stream = _ScoreStream(
            det.order, det.discount, det.smooth_window, det.score, det.score_model
        )
        s = np.array([stream.step(v)[1] for v in x])
        scores.append(s[s > 0])
    pooled = np.concatenate(scores)

    curve = []
    for q in QUANTILES:
        threshold = float(np.quantile(pooled, q))
        rows = []
        for x in series:
            alarms = ChangeFinderOnlineDetector(threshold=threshold, **PARAMS).update(x)
            rows.append(_benefit_and_false_alarm_rate(alarms["detection_time"]))
        benefit, far = np.mean(rows, axis=0)
        curve.append((float(far), float(benefit)))
        print(f"quantile {q}: false alarm rate {far:.3f}, benefit {benefit:.3f}")

    for far_max, paper_benefit in PAPER:
        best = max(b for f, b in curve if f <= far_max)
        print(f"best benefit at false alarm rate <= {far_max}: {best:.3f}")
        assert best >= paper_benefit - SHORTFALL
        assert abs(best - OBSERVED[far_max]) <= TOLERANCE


def _hit_rates(make_series) -> np.ndarray:
    """Fraction of the ten series with an alarm less than 20 points after
    each change point, with the default parameters and threshold."""
    hits = []
    for seed in SEEDS:
        alarms = ChangeFinderOnlineDetector().update(make_series(seed))
        alarms = alarms["detection_time"]
        row = []
        for cp in CHANGE_POINTS:
            after = alarms[alarms >= cp]
            row.append(bool(after.size) and after[0] < cp + 20)
        hits.append(row)
    return np.mean(hits, axis=0)


def _shrinking_jumps(seed: int) -> np.ndarray:
    """First data set of Section 5.1: the mean jumps by 10 - x at 1000 x."""
    x = _data_set(seed) - 5.0 * (np.arange(N_POINTS) // 1000)
    sizes = np.r_[0.0, 10.0 - np.arange(1, 10)]
    return x + np.cumsum(sizes)[np.arange(N_POINTS) // 1000]


def _variance_jumps(seed: int) -> np.ndarray:
    """Third data set of Section 5.1: i.i.d. Gaussian, variance 1 then 9 at
    odd x, back to 1 at even x."""
    rng = np.random.default_rng(seed)
    segment = np.arange(N_POINTS) // 1000
    return rng.standard_normal(N_POINTS) * np.where(segment % 2 == 1, 3.0, 1.0)


def test_changefinder_online_section_5_1_claims():
    """Section 5.1 (Figs. 3 and 7), with the default parameters and the
    data-driven threshold: CF alarms at the jumps of size 10 - x for x <= 6
    and misses the smaller ones; it alarms at every increase of the variance
    and at no decrease (Kullback-Leibler divergence 2.9 against 0.65).

    Observed (2026-12-30): hit rates 1, 1, 1, 1, 1, 1, 0.7, 0.5, 0 for
    x = 1..9 (the paper: x <= 6), so some of the smaller jumps are found too;
    variance 1, 0, 1, 0, 1, 0, 1, 0, 1.
    """
    jumps = _hit_rates(_shrinking_jumps)
    print("jumps of size 10 - x, hit rate per x:", jumps.tolist())
    assert jumps[:6].min() >= 0.9
    assert jumps[8] == 0.0
    np.testing.assert_allclose(jumps, [1, 1, 1, 1, 1, 1, 0.7, 0.5, 0])

    variance = _hit_rates(_variance_jumps)
    print("variance jumps, hit rate per x:", variance.tolist())
    assert variance[0::2].min() >= 0.9  # increases (x odd)
    assert variance[1::2].max() == 0.0  # decreases (x even)
    np.testing.assert_allclose(variance, [1, 0, 1, 0, 1, 0, 1, 0, 1])
