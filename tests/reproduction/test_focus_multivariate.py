# SPDX-License-Identifier: AGPL-3.0-only
"""Reproduction of MD-FOCuS (multivariate FOCuS) against the authors' package.

Source: the "Multivariate Gaussian Detection" example of the README of the
authors' package focus-cpt 0.1.11 (gtromano/unified_focus, ``focus_cpt/
README.md``, commit ``f65f781``), whose multivariate detector implements
MD-FOCuS (Pishchagina et al., JRSS-B 2026)::

    np.random.seed(42)
    n, p = 1500, 3
    Y1 = np.random.normal(0, 1, (1000, p))
    Y2 = np.random.normal(1.2, 1, (500, p))
    res_multi = focus_offline(np.vstack([Y1, Y2]), threshold=30,
                              type="multivariate", family="gaussian")
    # Detection time: 1013.0
    # Estimated changepoint: 1001.0

The data are regenerated exactly (NumPy's legacy ``RandomState`` stream is
stable across versions); no download is needed. The package's detection
time is one-based (the 1,013th point, index 1012) and its changepoint is the
number of points before the change, the ``position`` convention of tsseg.
Expected gap: none (exact pruning and statistic; tolerance 1e-9 on the
statistic, which the README does not print, against brute force).

The paper's own evaluations are not reproduced: its simulations (Tables 1
to 3) need thresholds calibrated by Monte Carlo for an average run length of
5,000 points, and its NBA application (Cleveland Cavaliers plus-minus, via
nbastatR) is distributed only as an R data file.
"""

from __future__ import annotations

import numpy as np
import pytest

from tsseg.algorithms import FOCuSDetector

pytestmark = pytest.mark.reproduction


def _readme_series() -> np.ndarray:
    np.random.seed(42)
    y1 = np.random.normal(0, 1, (1000, 3))
    y2 = np.random.normal(1.2, 1, (500, 3))
    return np.vstack([y1, y2])


@pytest.mark.parametrize("projection_dim", [None, 2])
def test_package_multivariate_example(projection_dim):
    y = _readme_series()
    det = FOCuSDetector(threshold=30.0, projection_dim=projection_dim, n_calibration=0)
    events = det.update(y)
    assert events.shape[0] >= 1
    first = events[0]
    assert int(first["detection_time"]) == 1013 - 1
    assert int(first["position"]) == 1001
    # brute-force statistic of the run at the detection time
    run = y[: int(first["detection_time"]) + 1]
    n = run.shape[0]
    S = np.cumsum(run, axis=0)
    k = np.arange(1, n)[:, None]
    values = (S[:-1] ** 2 / k + (S[-1] - S[:-1]) ** 2 / (n - k) - S[-1] ** 2 / n).sum(1)
    assert float(first["score"]) == pytest.approx(values.max(), rel=1e-9)
    assert int(np.argmax(values)) + 1 == 1001
