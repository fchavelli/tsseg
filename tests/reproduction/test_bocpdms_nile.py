# SPDX-License-Identifier: AGPL-3.0-only
"""Reproduction of the Nile example of BOCPDMS (Knoblauch & Damoulas, 2018).

Publication: J. Knoblauch and T. Damoulas, *Spatio-temporal Bayesian On-line
Changepoint Detection with Model Selection*, ICML 2018 (arXiv:1805.05383v2),
Section 6.1: on the Nile river heights (622 to 1284 CE, 663 annual values),
"the MAP segmentation finds a single CP, corresponding to the installation
of the nilometer around 715 CE" (Figure 5); the MSE/NLL table (captioned
Table 1, cited as Table 2 in the text) reports one-step-ahead
MSE 0.550 and NLL 1.13. The universe holds Bayesian autoregressions of lags
1 to 3, with online optimisation of the prior hyperparameters (Section 4).

Data: ``nile.txt`` of the official repository (MIT), standardised by its
mean and standard deviation, as in the official example ``nile_ICML18.py``.

Parameters: those of the official end-to-end test ``test_nile_example.py``
(lags 1 to 3, ``a = b = 1``, prior mean 0, prior variance 0.075, hazard
1/100, 50 run lengths kept per model), which reports change points at
1-based times 3 and 101 of the final MAP segmentation, with hyperparameter
optimisation. ``BOCPDMSDetector`` keeps the hyperparameters fixed (Section 4
is not implemented) and emits events online.

Result (2026-12-09): events at positions 99 (721 CE, detected at 145, score
0.74), 187 (809 CE, detected at once) and 256 (878 CE, detected one point
later). The first one is the change of the paper (715 CE, 0-based index 93)
and of the official test (1-based time 101, 0-based index 100): tolerance
93 to 101. The two later events are on isolated outlying years; the final
MAP segmentation of the stream (backtracked by the independent review) holds
a single change, at index 95 (717 CE), besides the start of the AR(2) model
at index 2, as the official test's [3, 101]: the extra events come from the
emission rule, which makes each passing MAP change point final, not from the
missing hyperparameter optimisation. MSE and NLL are
not compared (the detector does not output predictions).
"""

from __future__ import annotations

import numpy as np
import pytest

from tsseg.algorithms import BOCPDMSDetector

from ._data import DataFile, fetch

pytestmark = pytest.mark.reproduction

_COMMIT = "f2dbdb51bf55c0a3698988b53b77e9edf7449794"

NILE = DataFile(
    url=(
        "https://raw.githubusercontent.com/alan-turing-institute/bocpdms/"
        f"{_COMMIT}/Data/nile.txt"
    ),
    sha256="98a6e24b275ecd6da8085164b62f79a548c77daa897bf2b19190499c502bca76",
    reference=(
        "Nile river heights, 622-1284 CE, used in Section 6.1 of Knoblauch and "
        "Damoulas, ICML 2018; file of the bocpdms repository, "
        "github.com/alan-turing-institute/bocpdms"
    ),
    license="MIT (bocpdms repository)",
    fname="bocpdms_nile.txt",
)


def test_bocpdms_nile_change_around_715():
    data = np.loadtxt(fetch(NILE), delimiter=",")
    assert data.shape == (663, 2)
    years, height = data[:, 0], data[:, 1]
    x = (height - height.mean()) / height.std()
    detector = BOCPDMSDetector(
        min_lag=1,
        max_lag=3,
        hazard_lambda=100,
        prior_a=1.0,
        prior_b=1.0,
        prior_mean_scale=0.0,
        prior_var_scale=0.075,
        max_run_lengths=50,
    )
    events = detector.update(x)
    first = int(events["position"][0])
    assert 93 <= first <= 101, years[events["position"]]
    # Documented gap: two later events on isolated years (809 and 878 CE).
    np.testing.assert_array_equal(years[events["position"]], [721.0, 809.0, 878.0])
