# SPDX-License-Identifier: AGPL-3.0-only
"""Reproduction of the well-log example of gridcp (Section 3.2 of the paper).

Publication: P. A. J. Moen, S. G. Nielsen, E. B. Urheim, M. Tveten and
I. K. Glad, *gridcp: Fast Online Changepoint Detection in Python*,
arXiv:2608.18695, 2026. Section 3.2 runs the ``GaussianMean`` score
(change in mean, unknown variance) with threshold 2.8 (calibrated by the
authors to a false alarm probability of 5%) on the well-log series of the
Turing Change Point Dataset (TCPD, 675 points: the 4,050 nuclear magnetic
resonance measurements of O Ruanaidh and Fitzgerald, 1996, taken every 6),
point by point, resetting the detector at each alarm, and plots the alarm
times (Figure 2). The paper gives no table of alarm times: the reference
is the output of the authors' replication script (``section_3_2_well_log``
of the gridcp-paper repository) with the official package, gridcp 0.1.0
(commit ``3c9fd00``), recorded below.

Protocol: ``GridCPDetector`` with its defaults (``score="gaussian_mean"``,
``threshold=2.8``, ``aggregation="max"``, penalty on), streamed on the TCPD
series. The alarm times, the change point positions (start of the run plus
``max_split_point``) and the scores at the alarms must equal those of the
official package (scores to a relative 1e-9: the detector centres each run
on its first point, gridcp sums raw values).

Result (2026-12-04): passes; the 14 alarm times of the official package
(``177, 203, ..., 658``, the red lines of Figure 2) are reproduced exactly,
scores within 1e-12. For the record, 12 of the 14 positions lie within 5
points of a change point marked by one of the five TCPD annotators (0 to 5
points away); 201 and 236 are 19 to 22 points from any annotation. Runtime
about one second (download: 15 kB).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from tsseg.algorithms import GridCPDetector

from ._data import DataFile, fetch

pytestmark = pytest.mark.reproduction

_TCPD_COMMIT = "e8f19a3635e3b7f1a8aff59ce7f4d9bea17525c0"

WELL_LOG = DataFile(
    url=(
        "https://raw.githubusercontent.com/alan-turing-institute/TCPD/"
        f"{_TCPD_COMMIT}/datasets/well_log/well_log.json"
    ),
    sha256="522f44890ebb7a07b0654eb3b50afdfd783cc8883f37d93b127763415005d96e",
    reference=(
        "Moen, Nielsen, Urheim, Tveten and Glad, gridcp: Fast Online "
        "Changepoint Detection in Python, arXiv:2608.18695, 2026 (Section "
        "3.2); van den Burg and Williams, An Evaluation of Change Point "
        "Detection Algorithms, arXiv:2003.06222, 2020 (TCPD); O Ruanaidh and "
        "Fitzgerald, Numerical Bayesian Methods Applied to Signal "
        "Processing, Springer, 1996"
    ),
    license="MIT (TCPD repository, well_log README)",
    fname=f"tcpd-{_TCPD_COMMIT[:7]}-well_log.json",
)

#: Output of the official package on the same series (see the module
#: docstring): alarm indices, positions and ``max_score`` at the alarms.
OFFICIAL_ALARMS = [177, 203, 238, 257, 282, 313, 344, 403, 414, 424, 434, 463, 478, 658]
OFFICIAL_POSITIONS = [
    173, 201, 236, 255, 280, 311, 342, 401, 412, 422, 432, 461, 469, 656
]  # fmt: skip
OFFICIAL_SCORES = [
    3.013685202465,
    3.70823484775,
    2.99593970852,
    4.525462169935,
    3.096763365442,
    6.643063331997,
    4.36864979604,
    3.326659966756,
    6.216295113626,
    6.877086828139,
    7.588303425863,
    5.29394159883,
    2.960413938012,
    5.926044826299,
]


def test_gridcp_well_log_figure_2():
    with open(fetch(WELL_LOG)) as f:
        data = json.load(f)
    x = np.asarray(data["series"][0]["raw"], dtype=float)
    assert x.shape == (675,)

    events = GridCPDetector(n_calibration=0).update(x)

    assert events["detection_time"].tolist() == OFFICIAL_ALARMS
    assert events["position"].tolist() == OFFICIAL_POSITIONS
    np.testing.assert_allclose(events["score"], OFFICIAL_SCORES, rtol=1e-9)
