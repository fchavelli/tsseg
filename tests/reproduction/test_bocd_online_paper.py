# SPDX-License-Identifier: AGPL-3.0-only
"""Reproduction of the well-log example of Bayesian online change point detection.

Publication: R. P. Adams and D. J. C. MacKay, *Bayesian Online Changepoint
Detection*, arXiv:0710.3742, 2007. Section 3.1 and Figure 2: the run length
posterior on the well-log data (4,050 measurements of nuclear magnetic
response), shown on a 1,100-point subset (time axis 1,600 to 2,700). The
paper notes that "the drops to zero run-length correspond well with the
abrupt changes in the mean of the data"; it reports no change point list and
no score.

Data: the 4,050-point series ``well.txt`` of the bocpdms repository (MIT, the
source of the well-log series of the TCPD benchmark), which matches the
paper's count. It holds outliers (42 values below 95,000, none in the
subset of Figure 2).

Parameters (Section 3.1): univariate Gaussian, prior ``mu = 1.15e5`` and
``sigma = 1e4``, geometric prior on the intervals with ``lambda = 250``. The
paper does not say how ``sigma`` enters the prior; here the Normal-Gamma
prior has ``kappa = 1`` and a Gamma prior on the precision with shape
``alpha = 1`` and rate ``beta = sigma ** 2``, whose mean is ``1 / sigma ** 2``.
Exact posterior (no pruning).

Reference (read off Figure 2, from the pixels of the embedded image, 1.32
points per pixel): the most probable run length drops to a few points at
times 1684, 1868, 2047, 2408, 2470, 2532 and 2592 of the axis, and nowhere
else in the subset. The axis is taken as 1-based (index = time - 1).

Result (2026-12-01): in the subset, seven events, detected at indices 1685,
1867, 2049, 2409, 2470, 2533 and 2592 (positions 1684, 1866, 2047, 2408,
2469, 2531, 2591), 0 to 3 points from the figure; none elsewhere in the
subset (27 events on the whole series, outliers included). The same events
with the default pruning (``prune_threshold=1e-4``). Tolerance: 4 points
(three pixels). With ``min_distance=1``, four of the seven changes also emit
a second event, one point after the first, 30 to 270 points later, when the
most probable start moves by one point (the figure cannot show these).
The independent review rendered the posterior of this run next to Figure 2:
same main lines (run length about 75 at time 1600, 160 at 1684, 360 at
2408) and a predictive standard deviation of 3.0e3 to 3.3e3 inside the
segments, as the error bars of the figure; the faint cloud of the figure
over times 2340 to 2408 (about 1e-4 to 1e-3) is fainter here (at most
2.5e-5), so the prior of the paper may differ.
"""

from __future__ import annotations

import numpy as np
import pytest

from tsseg.algorithms import BOCDOnlineDetector

from ._data import DataFile, fetch

pytestmark = pytest.mark.reproduction

_COMMIT = "a4042b45004592f5b9fa912b346dd22a212b7ea0"

WELL_LOG = DataFile(
    url=(
        "https://raw.githubusercontent.com/alan-turing-institute/bocpdms/"
        f"{_COMMIT}/Data/well.txt"
    ),
    sha256="cd2a1be7dd895e92e28f00cc522d8c2721b67208ecb6ef942547b797d6dccb7a",
    reference=(
        "Well-log data (O Ruanaidh and Fitzgerald, 1996) used in Section 3.1 of "
        "Adams and MacKay, arXiv:0710.3742, 2007; file of the bocpdms "
        "repository, github.com/alan-turing-institute/bocpdms"
    ),
    license="MIT (bocpdms repository)",
    fname="bocpd_well.txt",
)

#: Times of the drops of the most probable run length in Figure 2,
#: as 0-based indices.
_FIGURE_DROPS = np.array([1684, 1868, 2047, 2408, 2470, 2532, 2592]) - 1
#: Indices covered by Figure 2.
_SUBSET = (1598, 2700)


def test_bocd_online_well_log_figure_2():
    x = np.loadtxt(fetch(WELL_LOG))
    assert x.shape == (4050,)
    sigma = 1e4
    detector = BOCDOnlineDetector(
        hazard_lambda=250,
        mu=1.15e5,
        kappa=1.0,
        alpha=1.0,
        beta=sigma**2,
        prune_threshold=0.0,
        min_probability=0.0,
    )
    detector.update(x)
    events = detector.events_
    times = events["detection_time"]
    in_subset = events[(times >= _SUBSET[0]) & (times < _SUBSET[1])]
    assert in_subset.shape[0] == _FIGURE_DROPS.shape[0], in_subset.tolist()
    np.testing.assert_allclose(in_subset["detection_time"], _FIGURE_DROPS, atol=4)
    # The new segment starts at most a few points before its detection.
    delays = in_subset["detection_time"] - in_subset["position"]
    assert np.all((delays >= 0) & (delays <= 3)), in_subset.tolist()
