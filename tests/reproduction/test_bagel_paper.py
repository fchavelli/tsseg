# SPDX-License-Identifier: AGPL-3.0-only
"""Reproduction of Bagel on the paper's online simulation (Section 3.2).

Yang, Fearnhead and Grose (2026), Table 3, "Mean change, unknown variance",
main prior, ``M = 100``: invalid proportion 0.04 and average detection delay
283 for Bagel (282 for the exact posterior). Protocol of Section 3.2 and
Appendix E.1, re-created (the paper's code, Supplement B, is not available):

- data ``N(0, 1)``, then ``N(0.25, 1)`` from point 1001 (change at
  ``tau = 1000``), 2,000 points;
- prior ``(beta, gamma) | sigma**2 ~ N(0, 0.25**2 sigma**2 [[1, -1], [-1, 2]])``,
  ``sigma**2 ~ IG(6, 5)``, prior probability of no change 0.9;
- threshold on ``-log w0`` calibrated on change-free streams of 2,000 points
  for a 5 % false alarm rate;
- each replicate stops at its first alarm; it is valid when the alarm falls
  after the change and by point 2,000; the delay is averaged over the valid
  replicates.

The sequential analysis is run with the engine of ``BagelDetector`` (the
paper's prior, without the detector's warm-up), ``max_particles=100`` (the
package's budget, which counts the no-change particle), 200
replicates for the calibration and 200 for the detection (the paper uses 500
of each).

Measured (seed 0, 4 minutes): threshold 1.20, invalid proportion 0.070,
delay 274.6 (paper 0.04 and 283). Tolerances: delay within 15 % of the
paper's, invalid proportion at most 0.10 (the 5 % false alarm rate over 2,000 points bounds
the alarms before the change; misses are rare with this delay).
"""

from __future__ import annotations

import numpy as np
import pytest

from tsseg.algorithms.bagel._core import BagelEngine, LinearModel

pytestmark = pytest.mark.reproduction

N = 2000
TAU = 1000
REPLICATES = 200
PAPER_DELAY = 283
PAPER_INVALID = 0.04


class _PaperMeanModel(LinearModel):
    """Change in mean with the main prior of Appendix E.1."""

    d1 = d2 = 1
    V = 0.25**2

    def base_features(self, t):
        return np.ones(1)

    def change_features(self, t, taus):
        return np.ones((taus.shape[0], 2))

    def transforms(self, taus):
        return np.ones((taus.shape[0], 1, 2))

    def joint_prior(self, mu_base, S_base, t):
        return np.zeros(2), self.V * np.array([[1.0, -1.0], [-1.0, 2.0]])


def _engine():
    model = _PaperMeanModel(1.0)
    return BagelEngine(model, [0.0], [[model.V]], 0.9, 100, None, 6.0, 5.0)


def _statistics(y, stop=np.inf):
    engine = _engine()
    stats = np.empty(y.shape[0])
    for i, v in enumerate(y):
        stats[i] = -engine.update(v)
        if stats[i] > stop:
            return stats[: i + 1]
    return stats


def test_table3_mean_change_unknown_variance():
    rng = np.random.default_rng(0)
    maxima = [_statistics(rng.standard_normal(N)).max() for _ in range(REPLICATES)]
    threshold = float(np.quantile(maxima, 0.95))
    delays, invalid = [], 0
    for _ in range(REPLICATES):
        y = rng.standard_normal(N)
        y[TAU:] += 0.25
        stats = _statistics(y, stop=threshold)
        alarm = stats.shape[0]  # 1-based time of the alarm, or N without one
        if stats[-1] > threshold and alarm > TAU:
            delays.append(alarm - TAU)
        else:
            invalid += 1
    delay = float(np.mean(delays))
    invalid_rate = invalid / REPLICATES
    print(f"threshold {threshold:.3f} invalid {invalid_rate:.3f} delay {delay:.1f}")
    assert invalid_rate <= 0.10
    assert delay == pytest.approx(PAPER_DELAY, rel=0.15)
