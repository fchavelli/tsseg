# SPDX-License-Identifier: AGPL-3.0-only
"""Reproduction of ocd on the simulations of the paper (Table 2).

Publication: Y. Chen, T. Wang and R. J. Samworth, *High-dimensional,
multiscale online changepoint detection*, JRSS-B 84(1):234-266, 2022
(arXiv:2003.03668v2). Section 4.2 simulates p = 100 channels with a change at
z = 0 (every point is post-change), X_t ~ N(theta, I_p) with
theta = vartheta U, U uniform on the s-sparse unit spheres (a uniformly
random support of size s, then Z / ||Z|| with Gaussian Z on it), patience
gamma = 5000 and Monte Carlo thresholds (Section 4.1). Table 2 reports the
mean response delay N - z of the adaptive ocd over 200 repetitions; with
beta = vartheta = 1: 39.1 (s = 1), 50.4 (s = 10) and 73.1 (s = 100).

Protocol: the paper's simulation, no download. Thresholds by the detector's
own Monte Carlo calibration (``beta=1``, ``patience=5000``, ``n_mc=100``,
``random_state=0``), then 200 repetitions per sparsity level with these
thresholds and a known baseline (``n_baseline=0``, the paper's N(0, I)
null); the delay of a repetition is the index of its first detection plus
one. The paper does not state the number of Monte Carlo streams; the R
package's default is 100.

Result (2026-12-06): thresholds (11.84, 182.87, 55.32) (the R package's
documented example prints (11.6, 179.5, 54.9) for this setting); mean
delays 39.2 (s = 1, standard error 0.6), 55.2 (s = 10, 1.2) and 79.9
(s = 100, 1.7), that is +0.3%, +9.5% and +9.3% from Table 2. The paper's
own two estimates of the cell s = 10 differ by 7% (50.4 in Table 2, 53.8 in
Table 4, same setting), so the gaps are of the order of the Monte Carlo
error of the thresholds (100 streams) and of the delays. Tolerance: 15% of
the paper's value. Runtime about three minutes (mostly the calibration).
"""

from __future__ import annotations

import numpy as np
import pytest

from tsseg.algorithms import OCDDetector

pytestmark = pytest.mark.reproduction

P = 100
PATIENCE = 5000
N_REP = 200
BLOCK = 64
HORIZON = 5000

#: Table 2 of the paper, beta = vartheta = 1: mean response delay of N.
TABLE_2 = {1: 39.1, 10: 50.4, 100: 73.1}

#: Relative tolerance on the mean delay (see the module docstring).
TOLERANCE = 0.15


def _thresholds(beta: float) -> tuple[float, float, float]:
    det = OCDDetector(beta=beta, patience=PATIENCE, random_state=0, n_baseline=0)
    det.update(np.zeros((1, P)))
    return tuple(det.thresholds_)


def _mean_delay(s: int, vartheta: float, beta: float, thresholds, seed: int):
    rng = np.random.default_rng(seed)
    delays = np.empty(N_REP)
    for r in range(N_REP):
        support = rng.choice(P, size=s, replace=False)
        z = np.zeros(P)
        z[support] = rng.standard_normal(s)
        theta = vartheta * z / np.linalg.norm(z)
        det = OCDDetector(beta=beta, thresholds=thresholds, n_baseline=0)
        delay = np.nan
        for _ in range(0, HORIZON, BLOCK):
            events = det.update(rng.standard_normal((BLOCK, P)) + theta)
            if events.shape[0]:
                delay = events["detection_time"][0] + 1
                break
        delays[r] = delay
    return delays


@pytest.fixture(scope="module")
def thresholds():
    return _thresholds(1.0)


@pytest.mark.parametrize("s", sorted(TABLE_2))
def test_table_2_response_delay(s, thresholds):
    delays = _mean_delay(s, 1.0, 1.0, thresholds, seed=s)
    assert np.isfinite(delays).all(), "a repetition did not detect the change"
    mean = delays.mean()
    paper = TABLE_2[s]
    assert abs(mean - paper) <= TOLERANCE * paper, (
        f"s={s}: mean delay {mean:.1f} vs {paper} in Table 2 "
        f"(standard error {delays.std(ddof=1) / np.sqrt(N_REP):.1f})"
    )
