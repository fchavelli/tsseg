# SPDX-License-Identifier: AGPL-3.0-only
"""Reproduction of NEWMA on the synthetic stream of the paper.

Publication: N. Keriven, D. Garreau and I. Poli, *NEWMA: a new method for
scalable model-free online change-point detection*, IEEE TSP 68:3168-3179,
2020 (arXiv:1805.08061v4). Section 6.2 draws points from Gaussian mixtures in
dimension d = 100 with k = 10 components, changed every n = 2,000 points (new
means from a centred Gaussian, covariances from an inverse-Wishart
distribution, weights from a Dirichlet distribution), with a window B = 250.
An event in the n/2 points before a change is a false alarm; the delay is the
time to the first event in the n/2 points after it, and a change without one
is missed (all averaged over the changes). Figure 11(a) reports, for
NEWMA-RFF with the adaptive threshold (large dot): about 1.9 false alarms
per change, a delay of about 90 points and 0.4% of missed changes (read on
the figure). Figure 10 reports the defaults Lambda* = 0.00606 and m = 3457.

Protocol: the paper's generator, whose parameters it does not give: means
from N(0, 10^2 I), covariances from an inverse-Wishart with d + 2 degrees of
freedom and scale I (mean I), Dirichlet(1, ..., 1) weights; 50 changes
(102,000 points, the paper uses 500), seed 0, paper's scoring. Two settings:
the defaults of ``NEWMADetector`` (Section 3.3 as written: Lambda* = 0.00811,
m = 2,670) and the values of Figure 10 (``forgetting_factor=0.00606``,
``n_features=3457``). The data is the paper's synthetic generator: no
download.

Result (2026-12-23, ``min_distance`` at its default): defaults 0.04 false
alarm per change, delay 81.1 points, no missed change; Figure 10 values 0.04,
53.7, none (0.10 and 0.12 false alarm with ``min_distance=0``). Delays are of the
order of the paper's (90); false alarms and missed changes are fewer, which
the unstated mixture parameters can explain (changes of means of scale 10
are large; the median trick gives a bandwidth of about 132 here, 200.15 in
Figure 10(b)). The false alarm bound is one-sided: the paper's mixture
parameters are unknown, so fewer false alarms than its 1.9 is not taken as
a failure. Tolerance: delay within 50% of 90, at most 2 false alarms per
change (the paper's 1.9) and 2% of missed changes. Runtime about one minute.
"""

from __future__ import annotations

import numpy as np
import pytest

from tsseg.algorithms import NEWMADetector

pytestmark = pytest.mark.reproduction

N_SEGMENT = 2000
N_CHANGES = 50


def _gmm_stream(n_changes: int, seed: int = 0, d: int = 100, k: int = 10):
    from scipy.stats import invwishart

    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(n_changes + 1):
        means = rng.normal(0.0, 10.0, (k, d))
        covs = invwishart.rvs(df=d + 2, scale=np.eye(d), size=k, random_state=rng)
        chol = np.linalg.cholesky(covs)
        weights = rng.dirichlet(np.ones(k))
        comp = rng.choice(k, size=N_SEGMENT, p=weights)
        noise = rng.standard_normal((N_SEGMENT, d))
        parts.append(means[comp] + np.einsum("nij,nj->ni", chol[comp], noise))
    return np.concatenate(parts)


def _score(times: np.ndarray, n_changes: int) -> tuple[float, float, float]:
    false_alarms, delays, missed = 0, [], 0
    half = N_SEGMENT // 2
    for c in range(1, n_changes + 1):
        cp = c * N_SEGMENT
        false_alarms += int(np.sum((times >= cp - half) & (times < cp)))
        after = times[(times >= cp) & (times < cp + half)]
        if after.size:
            delays.append(int(after[0] - cp))
        else:
            missed += 1
    return false_alarms / n_changes, float(np.mean(delays)), 100 * missed / n_changes


@pytest.fixture(scope="module")
def stream():
    return _gmm_stream(N_CHANGES, seed=0)


@pytest.mark.parametrize(
    "params",
    [{}, {"forgetting_factor": 0.00606, "n_features": 3457}],
    ids=["defaults", "figure10"],
)
def test_synthetic_gmm_figure_11a(stream, params):
    det = NEWMADetector(window_size=250, random_state=0, **params)
    times = det.update(stream)["detection_time"]
    false_alarms, delay, missed = _score(times, N_CHANGES)
    print(f"false alarms {false_alarms:.2f}, delay {delay:.1f}, missed {missed:.1f}%")
    assert false_alarms <= 2.0
    assert 45.0 <= delay <= 135.0
    assert missed <= 2.0
