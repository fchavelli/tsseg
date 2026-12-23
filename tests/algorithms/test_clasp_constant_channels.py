# SPDX-License-Identifier: AGPL-3.0-only
"""ClaSP and CLaP: a constant channel carries no information.

The k-nearest-neighbour search standardises the distance profile of each
channel before summing them. A constant channel has the same distance to every
subsequence, so its standardisation divided zero by zero: the summed profile
was NaN, the search returned the index ``-2**63`` for every neighbour, and the
change points no longer depended on the informative channels. One constant
channel in a multivariate series was enough.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("numba")

from tsseg.algorithms.clap.clap import CLaP  # noqa: E402
from tsseg.algorithms.clap.clap_detector import ClapDetector  # noqa: E402
from tsseg.algorithms.clap.clasp_detector import ClaspDetector  # noqa: E402
from tsseg.algorithms.clap.nearest_neighbour import (  # noqa: E402
    KSubsequenceNeighbours,
)
from tsseg.algorithms.clap.window_size import informative_channels  # noqa: E402

pytestmark = pytest.mark.slow  # ClaSP compiles in each process

N = 1000


@pytest.fixture(scope="module")
def series():
    """A sine, then a square wave: one change at 500."""
    rng = np.random.default_rng(0)
    t = np.arange(N // 2)
    x = np.concatenate([np.sin(t / 5), np.sign(np.sin(t / 9))])
    return x + rng.normal(0, 0.1, N)


def _with_constant(x, value, first):
    constant = np.full(N, value)
    return np.column_stack([constant, x] if first else [x, constant])


CONSTANTS = [
    pytest.param(0.0, False, id="zeros-last"),
    pytest.param(3.0, False, id="three-last"),
    pytest.param(0.1, True, id="tenth-first"),
]


@pytest.mark.parametrize(("value", "first"), CONSTANTS)
def test_a_constant_channel_leaves_the_neighbours_unchanged(series, value, first):
    def offsets(X):
        knn = KSubsequenceNeighbours(window_size=10, k_neighbours=3, n_jobs=1)
        return knn.fit(X).offsets

    expected = offsets(series[:, None])
    actual = offsets(_with_constant(series, value, first))

    assert actual.min() >= 0
    np.testing.assert_array_equal(actual, expected)


def test_a_constant_series_has_valid_neighbours():
    knn = KSubsequenceNeighbours(window_size=10, k_neighbours=3, n_jobs=1)
    offsets = knn.fit(np.zeros((N, 1))).offsets

    assert offsets.min() >= 0
    assert offsets.max() < N - 10 + 1


@pytest.mark.parametrize(("value", "first"), CONSTANTS)
def test_clasp_ignores_a_constant_channel(series, value, first):
    detector = ClaspDetector(window_size=10, n_change_points=1)
    expected = detector.fit_predict(series)

    actual = ClaspDetector(window_size=10, n_change_points=1).fit_predict(
        _with_constant(series, value, first)
    )

    np.testing.assert_array_equal(expected, [500])
    np.testing.assert_array_equal(actual, expected)


def test_informative_channels():
    X = np.column_stack([np.zeros(N), np.arange(N), np.full(N, 3.0)])

    assert informative_channels(X) == [1]
    assert informative_channels(X[:, [0, 2]]) == [0, 1]


def test_a_constant_channel_does_not_set_the_learned_window(series):
    # The window size methods return their lower bound (10) for a constant
    # channel; ClaSP took the minimum over channels, hence 5 instead of 17.
    X = _with_constant(series, 0.0, first=False)
    expected = ClaspDetector().fit(series)

    actual = ClaspDetector().fit(X)

    assert expected.model.window_size == 17
    assert actual.model.window_size == expected.model.window_size
    np.testing.assert_array_equal(actual.predict(X), expected.predict(series))


def test_a_constant_channel_does_not_set_the_clap_window(series):
    pytest.importorskip("aeon")

    # CLaP took the mean over channels: 22 = (10 + 34) // 2 instead of 34.
    def window(X):
        clap = CLaP(window_size="suss", n_jobs=1)
        return clap.fit(X, np.array([500])).window_size

    expected = window(series[:, None])

    assert expected == 34
    assert window(_with_constant(series, 0.0, first=True)) == expected


def test_clap_ignores_a_constant_channel(series):
    pytest.importorskip("aeon")
    expected = ClapDetector(window_size=10, n_change_points=1).fit_predict(series)

    actual = ClapDetector(window_size=10, n_change_points=1).fit_predict(
        _with_constant(series, 0.0, first=False)
    )

    np.testing.assert_array_equal(actual, expected)
