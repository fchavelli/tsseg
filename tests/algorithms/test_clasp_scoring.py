# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for the ROC AUC that scores ClaSP's split points."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn import metrics

pytest.importorskip("numba")

from tsseg.algorithms.clap.scoring import roc_auc_score  # noqa: E402


@pytest.mark.parametrize("n_values", [2, 5, 1000])
def test_roc_auc_score_matches_scikit_learn(n_values):
    """Scores in increasing order, as the function expects, with and without ties.

    The area is computed inside a compiled function, which fails to compile
    when it calls a NumPy function that the installed version does not have
    (``np.trapz`` from NumPy 2.5 on).
    """
    rng = np.random.default_rng(n_values)
    for _ in range(20):
        y_score = np.sort(rng.integers(0, n_values, 200) / 7.0)
        y_true = rng.integers(0, 2, 200)
        expected = metrics.roc_auc_score(y_true, y_score)
        assert roc_auc_score(y_score, y_true) == pytest.approx(expected, abs=1e-12)


def test_roc_auc_score_of_separated_and_constant_scores():
    y_true = np.repeat([0, 1], 10)
    assert roc_auc_score(np.arange(20.0), y_true) == pytest.approx(1.0)
    assert roc_auc_score(np.arange(20.0), 1 - y_true) == pytest.approx(0.0)
    assert roc_auc_score(np.ones(20), y_true) == pytest.approx(0.5)


def test_roc_auc_score_needs_both_classes():
    assert roc_auc_score(np.arange(5.0), np.ones(5, dtype=np.int64)) == -np.inf
    assert roc_auc_score(np.arange(5.0), np.zeros(5, dtype=np.int64)) == -np.inf
