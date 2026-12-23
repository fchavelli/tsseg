# SPDX-License-Identifier: AGPL-3.0-only
"""HDP-HSMM prior mean duration: default, ``dur_mean`` and ``n_change_points``."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from tsseg.algorithms import HdpHsmmDetector


@pytest.fixture(autouse=True)
def _preserve_random_state():
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)


def _alternating(n_segments=8, length=50, gap=4.0, seed=0):
    rng = np.random.default_rng(seed)
    levels = np.tile([0.0, gap], n_segments)[:n_segments]
    return np.concatenate([lv + rng.normal(size=length) for lv in levels])


def _n_change_points(labels):
    return int(np.count_nonzero(np.diff(labels)))


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({}, 300 / 3),
        ({"dur_mean": 0.1}, 30.0),
        ({"dur_mean": 1.0}, 300.0),
        ({"n_change_points": 0}, 300.0),
        ({"n_change_points": 9}, 30.0),
        ({"n_change_points": 1000}, 2.0),
        ({"dur_beta": 0.5}, 300 / 3),
    ],
)
def test_prior_mean_duration(params, expected):
    detector = HdpHsmmDetector(**params)
    assert detector._prior_mean_duration(300) == pytest.approx(expected)


def test_n_change_points_overrides_dur_mean_and_dur_beta():
    for other in ({"dur_mean": 0.5}, {"dur_beta": 0.5}):
        detector = HdpHsmmDetector(n_change_points=9, **other)
        assert detector._prior_mean_duration(300) == pytest.approx(30.0)
        with pytest.warns(UserWarning, match="are not used"):
            detector._check_params()


@pytest.mark.parametrize("dur_family", ["poisson", "negbin"])
def test_dur_mean_and_n_change_points_set_the_same_prior(dur_family):
    x = _alternating()
    outputs = []
    for params in ({"dur_mean": 0.5}, {"n_change_points": 1}):
        np.random.seed(0)
        detector = HdpHsmmDetector(
            n_iter=3, n_max_states=3, dur_family=dur_family, **params
        )
        outputs.append(detector.fit_predict(x))
    assert_array_equal(outputs[0], outputs[1])


def test_guided_prior_recovers_short_segments():
    # Poisson durations (the default) concentrate around the prior mean: with T/3,
    # the sample merges the 16 short segments; the guided prior recovers them.
    x = _alternating(n_segments=16, length=30, gap=2.0)
    found = {}
    for name, params in (("default", {}), ("guided", {"n_change_points": 15})):
        np.random.seed(0)
        detector = HdpHsmmDetector(n_iter=10, n_max_states=4, **params)
        found[name] = _n_change_points(detector.fit_predict(x))
    assert found["default"] < 8
    assert abs(found["guided"] - 15) <= 2


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"dur_mean": 0.0}, "dur_mean"),
        ({"dur_mean": 1.5}, "dur_mean"),
        ({"n_change_points": -1}, "n_change_points"),
        ({"dur_mean": 0.2, "dur_beta": 0.5}, "both set"),
    ],
)
def test_invalid_duration_prior(params, match):
    with pytest.raises(ValueError, match=match):
        HdpHsmmDetector(n_iter=1, **params).fit(np.arange(20.0))
