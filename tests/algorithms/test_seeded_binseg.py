# SPDX-License-Identifier: AGPL-3.0-only
"""Tests of SeededBinSegDetector and of its interval systems and selections."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tsseg.algorithms import SeededBinSegDetector
from tsseg.algorithms.ruptures.detection.binseg import Binseg
from tsseg.algorithms.seeded_binseg._core import (
    augmented_greedy_path,
    greedy_path,
    narrowest_over_threshold,
    narrowest_path,
    seeded_intervals,
    ssic,
    wild_intervals,
)


def _as_set(bounds):
    return {(int(s), int(e)) for s, e in bounds}


def _steps(levels, length, sigma, seed=0):
    rng = np.random.default_rng(seed)
    x = np.repeat(np.asarray(levels, dtype=float), length)
    return x + sigma * rng.standard_normal(x.size)


# --- seeded intervals (Kovács et al., 2023, Definition 1) -------------------


def test_seeded_intervals_dyadic_layers():
    # a = 1/2: each interval of a layer split into left, middle and right halves
    expected = {(0, 8), (0, 4), (2, 6), (4, 8)} | {(i, i + 2) for i in range(7)}
    assert _as_set(seeded_intervals(8, 0.5, 2)) == expected


def test_seeded_intervals_layer_counts_ignore_rounding_noise():
    # (1/a)^(k-1) = sqrt(2)^2 is 2.0000000000000004 in floating point: the
    # third layer still has 2 * 2 - 1 = 3 intervals of length n / 2
    bounds = seeded_intervals(1024, 2**-0.5, 2)
    lengths = bounds[:, 1] - bounds[:, 0]
    assert np.sum(lengths == 512) == 3
    assert np.sum(lengths == 1024) == 1


def test_seeded_intervals_contain_the_dyadic_system():
    # Fig. 1 of the paper: the odd layers of a = 1/sqrt(2) are those of a = 1/2
    dyadic = _as_set(seeded_intervals(1024, 0.5, 2))
    assert dyadic <= _as_set(seeded_intervals(1024, 2**-0.5, 2))


def _definition_1(n, inv_decay, min_length):
    """Definition 1 in 50-digit arithmetic: the reference of the float code."""
    from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 50
        tie = Decimal("1e-30")  # values this close to an integer are integers

        def ceil(x):
            return int((x - tie).to_integral_value(rounding=ROUND_CEILING))

        def floor(x):
            return int((x + tie).to_integral_value(rounding=ROUND_FLOOR))

        inv_a, big_n = Decimal(inv_decay), Decimal(n)
        found = set()
        for k in range(1, ceil(big_n.ln() / inv_a.ln()) + 1):
            n_k = 2 * ceil(inv_a ** (k - 1)) - 1
            l_k = big_n / inv_a ** (k - 1)
            s_k = (big_n - l_k) / (n_k - 1) if n_k > 1 else Decimal(0)
            for i in range(n_k):
                start, end = floor(i * s_k), ceil(i * s_k + l_k)
                if end - start >= min_length:
                    found.add((start, end))
    return found


@pytest.mark.parametrize(
    "n, inv_decay",
    [
        # exact ties (sqrt(2)^(k-1) rational, i * s_k integer) must round as
        # integers despite floating-point noise
        *[
            (n, "1.4142135623730950488016887242096980785696718753769")
            for n in (17, 140, 150, 497, 560, 1024, 2048, 3001)
        ],
        *[
            (n, "1.0905077326652576592070106557607079789927027185400")
            for n in (140, 2048)
        ],
        # n = 40001: values a few 1e-6 away from an integer must not be rounded
        # to it (a relative tolerance of 1e-9 missed 11 of the 166 198
        # intervals and gave 3 others, shifted by one point)
        (40001, "1.4142135623730950488016887242096980785696718753769"),
    ],
)
def test_seeded_intervals_match_definition_1(n, inv_decay):
    from decimal import Decimal

    decay = float(1 / Decimal(inv_decay))
    assert _as_set(seeded_intervals(n, decay, 2)) == _definition_1(n, inv_decay, 2)


@pytest.mark.parametrize("n", [140, 497, 2048])
@pytest.mark.parametrize("decay", [0.5, 2**-0.5, 2**-0.125])
def test_seeded_intervals_near_linear_total_length(n, decay):
    bounds = seeded_intervals(n, decay, 2)
    assert bounds[:, 0].min() == 0 and bounds[:, 1].max() == n
    assert np.all(bounds[:, 1] - bounds[:, 0] >= 2)
    n_layers = math.ceil(math.log(n) / math.log(1 / decay))
    # bound stated after Definition 1
    assert (bounds[:, 1] - bounds[:, 0]).sum() <= 6 * n * n_layers


def test_seeded_intervals_min_length_and_short_series():
    bounds = seeded_intervals(100, 2**-0.5, 10)
    assert np.all(bounds[:, 1] - bounds[:, 0] >= 10)
    assert seeded_intervals(1, 0.5, 2).shape == (0, 2)
    with pytest.raises(ValueError):
        seeded_intervals(100, 0.4, 2)


def test_wild_intervals():
    bounds = wild_intervals(200, 500, 4, np.random.default_rng(0))
    assert (0, 200) in _as_set(bounds)
    assert len(bounds) <= 501
    assert np.all(bounds[:, 1] - bounds[:, 0] >= 4)
    again = wild_intervals(200, 500, 4, np.random.default_rng(0))
    np.testing.assert_array_equal(bounds, again)


# --- gains and selections --------------------------------------------------


def test_l2_gain_is_the_squared_cusum():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(60) + np.repeat([0.0, 2.0], 30)
    solver = Binseg(model="l2", min_size=1, jump=1, backend="python").fit(x)
    start, end = 7, 52
    n = end - start
    cusum = []
    for s in range(start + 1, end):
        left, right = s - start, end - s
        t = (
            math.sqrt(right / (n * left)) * x[start:s].sum()
            - math.sqrt(left / (n * right)) * x[s:end].sum()
        )
        cusum.append(t)
    best = int(np.argmax(np.abs(cusum)))
    bkp, gain, _ = solver.single_bkp(start, end)
    assert bkp == start + 1 + best
    assert gain == pytest.approx(cusum[best] ** 2, rel=1e-10)


# intervals (start, end), best split, gain
_CANDIDATES = (
    np.array([0, 0, 3, 6]),
    np.array([10, 4, 8, 10]),
    np.array([5, 2, 6, 8]),
    np.array([9.0, 5.0, 7.0, 1.0]),
)


def test_greedy_path_drops_intervals_containing_a_change_point():
    # (3, 8) contains 5, selected first: dropped
    assert greedy_path(*_CANDIDATES) == [(5, 9.0), (2, 5.0), (8, 1.0)]


def test_augmented_path_without_augmentation_is_the_greedy_path():
    no_split = lambda start, end: (None, 0.0)  # noqa: E731
    assert augmented_greedy_path(*_CANDIDATES, 10, no_split) == greedy_path(
        *_CANDIDATES
    )
    for seed in range(5):
        x = _steps([0, 2, -1, 1, 0], 40, 1.0, seed=seed)[:, np.newaxis]
        for intervals in ("seeded", "wild"):
            detector = SeededBinSegDetector(
                intervals=intervals, n_intervals=300, random_state=seed
            )
            candidates = detector._candidates(x)
            expected = greedy_path(*candidates)
            path = augmented_greedy_path(*candidates, x.shape[0], no_split)
            assert path == expected
            capped = augmented_greedy_path(*candidates, x.shape[0], no_split, limit=3)
            assert capped == expected[:3]


def test_augmented_path_examines_the_current_interval():
    # one candidate interval (0, 10), split at 5; the segments (0, 5) and
    # (5, 10) are examined in their entirety (Fryzlewicz, 2014, Sec. 3.3)
    candidates = (np.array([0]), np.array([10]), np.array([5]), np.array([9.0]))
    splits = {(0, 5): (2, 4.0), (5, 10): (8, 3.0), (0, 2): (1, 0.5)}

    def split(start, end):
        return splits.get((start, end), (None, 0.0))

    assert greedy_path(*candidates) == [(5, 9.0)]
    path = augmented_greedy_path(*candidates, 10, split)
    assert path == [(5, 9.0), (2, 4.0), (8, 3.0), (1, 0.5)]
    assert augmented_greedy_path(*candidates, 10, split, limit=2) == path[:2]
    # a gain above the one of an ancestor is capped by it: WBS stops at the
    # ancestor first when the threshold lies in between
    splits[(5, 10)] = (8, 20.0)
    assert augmented_greedy_path(*candidates, 10, split)[1] == (8, 9.0)


def test_narrowest_over_threshold():
    # narrowest first: (0, 4) -> 2, (6, 10) -> 8, (3, 8) -> 6; (0, 10) holds 2
    assert narrowest_over_threshold(*_CANDIDATES, 0.0) == [
        (2, 5.0),
        (6, 7.0),
        (8, 1.0),
    ]
    assert narrowest_over_threshold(*_CANDIDATES, 2.0) == [(2, 5.0), (6, 7.0)]


@pytest.mark.parametrize("seed", range(5))
def test_narrowest_path_matches_each_threshold(seed):
    rng = np.random.default_rng(seed)
    n = 60
    ends = rng.integers(0, n + 1, size=(80, 2))
    ends.sort(axis=1)
    ends = ends[ends[:, 1] - ends[:, 0] >= 2]
    starts, stops = ends[:, 0], ends[:, 1]
    bkps = np.array([rng.integers(s + 1, e) for s, e in ends])
    gains = rng.choice(np.arange(1.0, 30.0), size=len(ends))  # with ties
    expected = []
    for g in np.unique(gains)[::-1]:
        solution = narrowest_over_threshold(starts, stops, bkps, gains, g - 0.5)
        if not expected or solution != expected[-1]:
            expected.append(solution)
    assert list(narrowest_path(starts, stops, bkps, gains)) == expected


def test_ssic_univariate_formula():
    x = np.array([0.0, 1.0, 0.0, 5.0, 6.0, 5.0, 7.0])
    zeros = np.zeros((1, 1))
    csum = np.vstack([zeros, np.cumsum(x)[:, None]])
    csum2 = np.vstack([zeros, np.cumsum(x**2)[:, None]])
    n = len(x)
    rss = ((x[:3] - x[:3].mean()) ** 2).sum() + ((x[3:] - x[3:].mean()) ** 2).sum()
    expected = n / 2 * math.log(rss / n) + 1 * math.log(n) ** 1.01
    assert ssic(csum, csum2, [3], 1.01) == pytest.approx(expected)


# --- detector ----------------------------------------------------------------


@pytest.mark.parametrize("intervals", ["seeded", "wild"])
@pytest.mark.parametrize("selection", ["greedy", "narrowest"])
@pytest.mark.parametrize(
    "stop", [{}, {"n_cps": 3}, {"penalty": 200.0}], ids=["ssic", "n_cps", "penalty"]
)
def test_detects_steps(intervals, selection, stop):
    x = _steps([0, 3, -1, 2], 100, 1.0)
    detector = SeededBinSegDetector(
        intervals=intervals, selection=selection, random_state=0, **stop
    )
    cps = detector.fit_predict(x)
    assert len(cps) == 3
    np.testing.assert_allclose(cps, [100, 200, 300], atol=3)


def test_frequent_alternating_changes():
    # "teeth": binary segmentation's first split on the whole series sees no
    # change; the narrow seeded intervals do
    x = _steps([0, 1] * 7, 10, 0.1)
    cps = SeededBinSegDetector().fit_predict(x)
    np.testing.assert_array_equal(cps, np.arange(10, 140, 10))


@pytest.mark.parametrize("selection", ["greedy", "narrowest"])
def test_guided_returns_exactly_n_cps(selection):
    x = _steps([0, 3, -1, 2, 0], 60, 1.0)
    for k in (0, 1, 2, 4, 7):
        cps = SeededBinSegDetector(n_cps=k, selection=selection).fit_predict(x)
        assert len(cps) == k
        assert np.all(np.diff(cps) > 0)


def test_ssic_rarely_splits_noise():
    rng = np.random.default_rng(3)
    false = [
        len(SeededBinSegDetector().fit_predict(rng.standard_normal(300)))
        for _ in range(20)
    ]
    assert sum(false) <= 2


def test_multivariate_change_in_one_channel():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((300, 3))
    X[150:, 1] += 2.0
    cps = SeededBinSegDetector().fit_predict(X)
    assert len(cps) == 1 and abs(cps[0] - 150) <= 3


def _two_noise_levels(seed, quiet=0.01):
    # steps of 0.5 under noise of sd `quiet` in channel 0, pure noise in
    # channel 1 (the case of the independent review)
    rng = np.random.default_rng(seed)
    step = np.repeat([0.0, 0.5, 0.0, 0.5], 150)
    noise = rng.standard_normal((600, 2))
    return np.column_stack([step + quiet * noise[:, 0], noise[:, 1]])


@pytest.mark.parametrize("seed", [1, 3, 4, 6])
def test_multivariate_channels_are_put_on_the_same_noise_level(seed):
    # without it the quiet channel's steps rank among the noise of the other
    # channel, while the sSIC weighs each channel by its own variance:
    # 43, 13, 7 and 24 change points instead of 3
    X = _two_noise_levels(seed)
    np.testing.assert_array_equal(
        SeededBinSegDetector().fit_predict(X), [150, 300, 450]
    )


@pytest.mark.parametrize("stop", [{}, {"n_cps": 3}], ids=["ssic", "n_cps"])
def test_invariant_to_the_scale_of_each_channel(stop):
    X = _two_noise_levels(0, quiet=0.2)
    expected = SeededBinSegDetector(**stop).fit_predict(X)
    for scales in ([1e-3, 1.0], [1.0, 1e3], [50.0, 0.02]):
        np.testing.assert_array_equal(
            SeededBinSegDetector(**stop).fit_predict(X * np.asarray(scales)),
            expected,
        )


@pytest.mark.parametrize("stop", [{}, {"n_cps": 2}], ids=["ssic", "n_cps"])
def test_univariate_invariant_to_scale(stop):
    x = _steps([0, 1, -1, 0.5], 80, 0.4, seed=2)
    expected = SeededBinSegDetector(**stop).fit_predict(x)
    for scale in (1e-4, 3.0, 1e5):
        np.testing.assert_array_equal(
            SeededBinSegDetector(**stop).fit_predict(scale * x), expected
        )


@pytest.mark.parametrize("seed", [0, 2])
def test_noiseless_and_constant_channels(seed):
    # median |diff| is 0 for a noiseless step channel: its noise level falls
    # back to the standard deviation of the differences; a constant channel
    # is left as it is
    rng = np.random.default_rng(seed)
    step = np.repeat([0.0, 0.5, 0.0, 0.5], 150)
    X = np.column_stack([step, rng.standard_normal(600), np.zeros(600)])
    np.testing.assert_array_equal(
        SeededBinSegDetector().fit_predict(X), [150, 300, 450]
    )


def test_penalty_thresholds_the_gain_of_the_series_as_given():
    X = _two_noise_levels(0, quiet=0.2)
    penalty = 30.0
    candidates = SeededBinSegDetector()._candidates(X)
    expected = sorted(cp for cp, gain in greedy_path(*candidates) if gain > penalty)
    np.testing.assert_array_equal(
        SeededBinSegDetector(penalty=penalty).fit_predict(X), expected
    )


def test_non_deterministic_only_for_unseeded_random_intervals():
    def tag(**params):
        detector = SeededBinSegDetector(**params)
        return detector.get_tag("non_deterministic")

    assert tag(intervals="wild") is True
    assert tag(intervals="wild", random_state=0) is False
    assert tag() is False and tag(random_state=None) is False
    detector = SeededBinSegDetector(intervals="wild", n_intervals=50)
    detector.fit(_steps([0, 2], 50, 1.0))  # fit resets the estimator
    assert detector.get_tag("non_deterministic") is True


_TEETH10 = np.repeat([0.0, 1.0] * 7, [11] + [10] * 12 + [9])


@pytest.mark.parametrize("seed", [84, 88])
def test_augment_examines_the_segments_between_change_points(seed):
    # teeth10 of Kovács et al. (2023, Table 1); over seeds 0-99 the
    # augmentation brings g-SeedBS from 61 to 69 exact counts
    x = _TEETH10 + 0.4 * np.random.default_rng(seed).standard_normal(140)
    assert len(SeededBinSegDetector().fit_predict(x)) != 13
    np.testing.assert_array_equal(
        SeededBinSegDetector(augment=True).fit_predict(x), np.arange(11, 132, 10)
    )


@pytest.mark.parametrize(
    "stop", [{}, {"n_cps": 4}, {"penalty": 50.0}], ids=["ssic", "n_cps", "penalty"]
)
def test_augment_with_each_stopping_rule(stop):
    x = _steps([0, 3, -1, 2, 0], 60, 1.0)
    cps = SeededBinSegDetector(augment=True, **stop).fit_predict(x)
    np.testing.assert_allclose(cps, [60, 120, 180, 240], atol=6)


def test_augment_needs_the_greedy_selection():
    with pytest.raises(ValueError, match="augment"):
        SeededBinSegDetector(augment=True, selection="narrowest")


def test_other_cost_with_penalty():
    x = _steps([0, 3, 0], 100, 0.5)
    cps = SeededBinSegDetector(model="l1", penalty=50.0).fit_predict(x)
    np.testing.assert_allclose(cps, [100, 200], atol=3)


def test_ssic_needs_l2():
    with pytest.raises(ValueError, match="sSIC"):
        SeededBinSegDetector(model="rbf")


def test_both_backends_agree():
    x = _steps([0, 2, -1, 1], 80, 1.0, seed=5)
    python = SeededBinSegDetector(backend="python").fit_predict(x)
    auto = SeededBinSegDetector(backend="auto").fit_predict(x)
    np.testing.assert_array_equal(python, auto)


def test_wild_intervals_are_reproducible():
    x = _steps([0, 2, 0], 100, 1.0)
    first = SeededBinSegDetector(intervals="wild", n_intervals=200, random_state=1)
    second = SeededBinSegDetector(intervals="wild", n_intervals=200, random_state=1)
    np.testing.assert_array_equal(first.fit_predict(x), second.fit_predict(x))
    assert first.n_intervals_ <= 201


@pytest.mark.parametrize("selection", ["greedy", "narrowest"])
def test_ssic_considers_at_most_max_cps(selection):
    x = _steps([0, 3] * 10, 30, 0.5)  # 19 change points
    assert len(SeededBinSegDetector(selection=selection).fit_predict(x)) == 19
    capped = SeededBinSegDetector(selection=selection, max_cps=5).fit_predict(x)
    assert 0 < len(capped) <= 5


@pytest.mark.parametrize("selection", ["greedy", "narrowest"])
@pytest.mark.parametrize("n", [30, 50])
def test_short_noise_is_not_split_at_every_point(n, selection):
    # the sSIC used to consider n - 1 change points, hence a zero residual
    rng = np.random.default_rng(0)
    counts = [
        len(SeededBinSegDetector(selection=selection).fit_predict(rng.normal(size=n)))
        for _ in range(20)
    ]
    assert np.median(counts) == 0
    assert max(counts) <= n // 4


def test_short_series_keeps_its_change_points():
    rng = np.random.default_rng(1)
    exact = 0
    for _ in range(20):
        x = np.repeat([0.0, 8.0, 0.0], 15) + rng.normal(size=45)
        exact += SeededBinSegDetector().fit_predict(x).tolist() == [15, 30]
    assert exact >= 15  # none before the bound on short series
