# SPDX-License-Identifier: AGPL-3.0-only
"""The compiled ClaSP distances against their definitions."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("numba")

from tsseg.algorithms.clap.distance import (  # noqa: E402
    cinvariant_euclidean_distance,
    sliding_csum_dcsum,
)


@pytest.mark.parametrize("squared", [True, False])
@pytest.mark.parametrize("window_size", [5, 20])
def test_complexity_invariant_distance_follows_its_definition(window_size, squared):
    """Batista et al. (2014): squared distance times the ratio of complexities."""
    rng = np.random.default_rng(0)
    x = np.concatenate([np.sin(np.arange(80) / 5), rng.standard_normal(80)])
    subsequences = np.lib.stride_tricks.sliding_window_view(x, window_size)
    # As in claspy, the complexity of a subsequence sums the squared differences
    # that end in it, the one from the point before it included, plus 1e-5.
    steps = np.concatenate([[0.0], np.diff(x) ** 2])
    complexity = (
        np.lib.stride_tricks.sliding_window_view(steps, window_size).sum(axis=1) + 1e-5
    )
    preprocessing = sliding_csum_dcsum(x, window_size)
    for idx in (0, 40, 79, len(subsequences) - 1):
        dot = subsequences @ subsequences[idx]
        found = cinvariant_euclidean_distance(
            idx, dot, window_size, preprocessing, squared
        )
        ratio = np.maximum(complexity, complexity[idx]) / np.minimum(
            complexity, complexity[idx]
        )
        expected = ((subsequences - subsequences[idx]) ** 2).sum(axis=1) * ratio
        keep = np.arange(len(expected)) != idx  # rounding of a zero distance
        if not squared:
            expected = np.sqrt(expected)
        np.testing.assert_allclose(found[keep], expected[keep], rtol=1e-6, atol=1e-9)
