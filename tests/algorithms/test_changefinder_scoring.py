# SPDX-License-Identifier: AGPL-3.0-only
"""Predictive-loss oracle and a frozen pre-correction compatibility fixture."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tsseg.algorithms import ChangeFinderDetector, ChangeFinderOnlineDetector
from tsseg.algorithms.changefinder.sdar import SDAR


@pytest.mark.parametrize("score_model", ["predictive", "legacy"])
@pytest.mark.parametrize("score", ["logarithmic", "quadratic"])
def test_one_step_loss_uses_the_declared_model(score_model, score):
    model = SDAR(order=1, discount=0.1)
    model._init_from_batch(np.array([1.0, 3.0, 2.0, 4.0, 2.0]))
    value = 20.0
    mean = model._mu + model._A[0] * (model._buf[-1] - model._mu)
    old_variance = model._sigma
    residual2 = (value - mean) ** 2
    updated_variance = 0.9 * old_variance + 0.1 * residual2
    variance = old_variance if score_model == "predictive" else updated_variance
    expected = (
        0.5 * math.log(2 * math.pi * variance) + residual2 / (2 * variance)
        if score == "logarithmic"
        else residual2
    )
    loss, prediction = model.score_observation(
        value, score=score, score_model=score_model
    )
    assert prediction == pytest.approx(mean)
    assert loss == pytest.approx(expected)
    assert model._sigma == pytest.approx(updated_variance)


def test_legacy_scores_match_main_before_the_correction():
    # Captured at main 96cd2ce, independently of the new scoring helper.
    x = np.random.default_rng(123).normal(size=300)
    x[150:] += 3
    indices = [73, 100, 149, 150, 157, 180, 250, 299]
    expected = [
        -0.6291624929809977,
        -1.0506789754649777,
        -0.7603246985417724,
        0.5707861238220329,
        9.551775538638115,
        -0.43978696596735434,
        -0.5937852318346801,
        -0.6281715962837697,
    ]
    scores = ChangeFinderDetector(score_model="legacy")._changefinder_scores(x)
    np.testing.assert_allclose(scores[indices], expected, rtol=1e-10, atol=1e-12)
    corrected = ChangeFinderDetector()._changefinder_scores(x)
    assert not np.allclose(corrected[indices], expected)


@pytest.mark.parametrize("cls", [ChangeFinderDetector, ChangeFinderOnlineDetector])
def test_scoring_mode_is_validated_and_cloned(cls):
    detector = cls(score_model="legacy")
    assert detector.clone().get_params()["score_model"] == "legacy"
    with pytest.raises(ValueError, match="score_model"):
        cls(score_model="unknown").fit_predict(np.arange(100.0))
