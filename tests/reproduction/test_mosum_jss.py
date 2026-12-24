# SPDX-License-Identifier: AGPL-3.0-only
"""Reproduction of the Nile example of the mosum JSS paper (MOSUMDetector).

Meier, Kirch and Cho, *mosum: A package for moving sums in change-point
analysis*, Journal of Statistical Software 97(8), 2021, Section 3.2: on the
annual flow of the Nile at Aswan (1871-1970, n = 100, R dataset ``Nile``),
``mosum(Nile, G = 20, alpha = 0.05)`` estimates one change point at
``k = 28`` (1898), with p-value 0.00308 and jump 1.721 (``summary(m)``).

Data: ``Nile.csv`` of the Rdatasets collection (copy of R's ``datasets::Nile``,
public data), pinned to a commit.

Tolerance: the change point must be equal; the p-value and the jump size are
compared at the precision printed by the paper (three significant digits).
The obtained values are 28, 0.0030773 and 1.72120: exact agreement.

The three other examples of the paper (bottom-up merging, one asymmetric
bandwidth, localised pruning on ``blocks``) need no download: their series
are regenerated with R's random number generator in
``tests/algorithms/test_mosum.py``, which checks the printed change points and
candidate sets in CI.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tsseg.algorithms import MOSUMDetector
from tsseg.algorithms.mosum import core

from ._data import DataFile, fetch

pytestmark = pytest.mark.reproduction

_COMMIT = "cc03c29690889dbe83089f5206e2422db8c3f71f"

NILE = DataFile(
    url=(
        "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
        f"{_COMMIT}/csv/datasets/Nile.csv"
    ),
    sha256="d0452bea38c61e796a4eeb950bf91d20fb5c7f13d5822eadf5990fe54f9c8d07",
    reference=(
        "Annual flow of the Nile at Aswan, 1871-1970 (R dataset Nile), used in "
        "Section 3.2 of Meier, Kirch and Cho, JSS 97(8), 2021; copy of the "
        "Rdatasets collection, github.com/vincentarelbundock/Rdatasets"
    ),
    license="public data (R datasets package)",
    fname="rdatasets_nile.csv",
)


def test_mosum_nile_single_bandwidth():
    data = np.loadtxt(fetch(NILE), delimiter=",", skiprows=1, usecols=(1, 2))
    assert data.shape == (100, 2) and data[0, 0] == 1871
    flow = data[:, 1]
    det = MOSUMDetector(procedure="single", bandwidths=20, alpha=0.05)
    cps = det.fit_predict(flow)
    np.testing.assert_array_equal(cps, [28])
    assert data[cps[0] - 1, 0] == 1898  # last year before the change

    res = core.mosum_single(flow, 20, 20, alpha=0.05)
    assert float(f"{res.p_values[0]:.3g}") == 0.00308
    jump = res.stat[27] * math.sqrt(40 / 400)
    assert round(jump, 3) == 1.721
