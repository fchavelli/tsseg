# SPDX-License-Identifier: AGPL-3.0-only
"""Ground truth and signal properties of the teaching generators."""

import numpy as np
import pytest

from tsseg.algorithms.utils import extract_cps
from tsseg.data.synthetic import make_synthetic_series

SCENARIOS = [
    ("level", (13, 18), (0, 1)),
    ("variance", (1, 17), (0, 1)),
    ("slope", (17, 19), (0, 1)),
    ("shape", (35, 21), (0, 1)),
    ("dependence", (11, 19), (0, 1)),
    ("recurrence", (60, 80, 55), (0, 1, 0)),
    ("no_change", (1,), (0,)),
]


@pytest.mark.parametrize("regime,lengths,states", SCENARIOS)
@pytest.mark.parametrize("n_channels", [2, 4])
def test_ground_truth_and_time_first_shape(regime, lengths, states, n_channels):
    X, y = make_synthetic_series(regime, segment_lengths=lengths, n_channels=n_channels)

    assert X.shape == (sum(lengths), n_channels)
    assert X.dtype == np.float64
    assert np.isfinite(X).all()
    assert np.issubdtype(y.dtype, np.integer)
    np.testing.assert_array_equal(y, np.repeat(states, lengths))
    np.testing.assert_array_equal(extract_cps(y), np.cumsum(lengths)[:-1])


def test_one_column_and_numpy_integer_lengths():
    X, y = make_synthetic_series(
        "recurrence", segment_lengths=np.array([1, 3, 1]), n_channels=np.int64(1)
    )

    assert X.shape == (5, 1)
    np.testing.assert_array_equal(y, [0, 1, 1, 1, 0])


@pytest.mark.parametrize("regime,lengths,states", SCENARIOS)
def test_default_sizes_and_seed_replay(regime, lengths, states):
    X, y = make_synthetic_series(regime)
    replay, replay_labels = make_synthetic_series(regime, random_state=np.int64(0))
    fresh, fresh_labels = make_synthetic_series(regime, random_state=1)

    assert X.shape == (128 * len(lengths), 2)
    np.testing.assert_array_equal(y, np.repeat(states, 128))
    np.testing.assert_array_equal(X, replay)
    np.testing.assert_array_equal(y, replay_labels)
    assert not np.shares_memory(X, replay)
    assert not np.shares_memory(y, replay_labels)
    assert not np.array_equal(X, fresh)
    np.testing.assert_array_equal(y, fresh_labels)


@pytest.mark.parametrize("random_state", [0, None, np.random.default_rng(0)])
def test_sampling_preserves_the_global_rng(random_state):
    before = np.random.get_state()
    make_synthetic_series("shape", random_state=random_state)
    np.testing.assert_equal(np.random.get_state(), before)


def test_sampling_advances_only_the_supplied_generator():
    first = np.random.default_rng(7)
    second = np.random.default_rng(7)

    X, _ = make_synthetic_series("dependence", random_state=first)
    changed, _ = make_synthetic_series("dependence", random_state=first)
    replay, _ = make_synthetic_series("dependence", random_state=second)
    next_replay, _ = make_synthetic_series("dependence", random_state=second)

    np.testing.assert_array_equal(X, replay)
    np.testing.assert_array_equal(changed, next_replay)
    assert not np.array_equal(X, changed)


@pytest.mark.parametrize(
    "regime,states", [("level", (0, 1)), ("recurrence", (0, 1, 0))]
)
def test_level_and_returning_state_means(regime, states):
    X, _ = make_synthetic_series(regime, segment_lengths=(1024,) * len(states))
    segments = np.split(X, len(states))
    for segment, state in zip(segments, states, strict=True):
        np.testing.assert_allclose(
            segment.mean(axis=0), [4 * state, -4 * state], atol=0.04
        )
        np.testing.assert_allclose(segment.std(axis=0), 0.2, atol=0.02)
    if regime == "recurrence":
        assert not np.array_equal(segments[0], segments[-1])


def test_variance_shift_has_zero_mean():
    X, _ = make_synthetic_series("variance", segment_lengths=(8192, 8192))
    for segment, scale in zip(np.split(X, 2), (0.5, 2.0), strict=True):
        np.testing.assert_allclose(segment.mean(axis=0), 0, atol=0.08)
        np.testing.assert_allclose(segment.std(axis=0), scale, atol=0.08)


def test_slope_means_meet_at_the_change_point():
    boundary = 120
    X, _ = make_synthetic_series("slope", segment_lengths=(boundary, 96))
    offsets = np.arange(len(X)) - boundary
    left_slope, left_mean = np.polyfit(offsets[:boundary], X[:boundary], deg=1)
    right_slope, right_mean = np.polyfit(offsets[boundary:], X[boundary:], deg=1)

    np.testing.assert_allclose(left_slope, 0.05, atol=0.002)
    np.testing.assert_allclose(right_slope, -0.05, atol=0.002)
    np.testing.assert_allclose([left_mean, right_mean], 0.05 * boundary, atol=0.12)


def test_shape_switches_dominant_frequency():
    length = 512
    X, _ = make_synthetic_series("shape", segment_lengths=(length, length))
    for segment, period in zip(np.split(X, 2), (32, 16), strict=True):
        spectrum = np.abs(np.fft.rfft(segment, axis=0))
        np.testing.assert_array_equal(spectrum.argmax(axis=0), [length // period] * 2)
        np.testing.assert_allclose(segment.mean(axis=0), 0, atol=0.04)
        np.testing.assert_allclose(segment.var(axis=0), 0.5 + 0.2**2, atol=0.05)


def test_dependence_switch_preserves_marginals_and_other_channels():
    X, _ = make_synthetic_series(
        "dependence", segment_lengths=(8192, 8192), n_channels=4
    )
    for segment, correlation in zip(np.split(X, 2), (0.8, -0.8), strict=True):
        expected_covariance = np.eye(4)
        expected_covariance[0, 1] = expected_covariance[1, 0] = correlation
        np.testing.assert_allclose(segment.mean(axis=0), 0, atol=0.05)
        np.testing.assert_allclose(
            np.cov(segment, rowvar=False), expected_covariance, atol=0.05
        )


def test_no_change_is_standard_normal_noise_with_one_state():
    X, y = make_synthetic_series("no_change", segment_lengths=(8192,), n_channels=3)
    np.testing.assert_allclose(X.mean(axis=0), 0, atol=0.05)
    np.testing.assert_allclose(np.cov(X, rowvar=False), np.eye(3), atol=0.05)
    np.testing.assert_array_equal(y, np.zeros(8192, dtype=int))


@pytest.mark.parametrize(
    "kwargs, error, message",
    [
        ({"regime": "unknown"}, ValueError, "Unknown regime"),
        (
            {"regime": "dependence", "n_channels": 1},
            ValueError,
            "at least two channels",
        ),
        ({"n_channels": 0}, ValueError, "n_channels must be positive"),
        ({"n_channels": True}, TypeError, "n_channels must be an integer"),
        ({"n_channels": 1.5}, TypeError, "n_channels must be an integer"),
        ({"segment_lengths": 32}, TypeError, "segment_lengths must be a sequence"),
        ({"segment_lengths": np.array(32)}, ValueError, "one-dimensional"),
        ({"segment_lengths": (32,)}, ValueError, "requires 2 segment lengths"),
        (
            {"segment_lengths": (0, 32)},
            ValueError,
            "Each segment length must be positive",
        ),
        (
            {"segment_lengths": (32, -1)},
            ValueError,
            "Each segment length must be positive",
        ),
        (
            {"segment_lengths": (32.0, 32)},
            TypeError,
            "Each segment length must be an integer",
        ),
        (
            {"segment_lengths": (32, np.bool_(True))},
            TypeError,
            "Each segment length must be an integer",
        ),
    ],
)
def test_invalid_generation_parameters(kwargs, error, message):
    with pytest.raises(error, match=message):
        make_synthetic_series(**kwargs)
