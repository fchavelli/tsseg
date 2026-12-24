# SPDX-License-Identifier: AGPL-3.0-only
"""Tests of GridCPDetector: dynamic grid, scores, reset rule, parameters."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tsseg.algorithms import GridCPDetector
from tsseg.algorithms.gridcp.detector import _GridRun, _penalised_scores

SCORES = ["cusum", "gaussian_mean", "gaussian_variance", "gaussian_mean_or_variance"]


def _lags(t):
    """Lags ``t - n1`` of the grid after ``t`` points."""
    run = _GridRun(1)
    for _ in range(t):
        run.update(np.zeros(1))
    return sorted(t - n1 for n1 in run.grid)


def test_grid_matches_figure_1():
    # Figure 1 of the paper: split points b (1-indexed first post-change
    # point) for t = 5..12; the detector stores n1 = b - 1.
    figure_1 = {
        5: [3, 4, 5],
        6: [4, 5, 6],
        7: [4, 5, 6, 7],
        8: [4, 6, 7, 8],
        9: [4, 6, 7, 8, 9],
        10: [4, 6, 8, 9, 10],
        11: [6, 8, 9, 10, 11],
        12: [6, 8, 10, 11, 12],
    }
    run = _GridRun(1)
    for t in range(1, 13):
        run.update(np.zeros(1))
        if t in figure_1:
            assert [n1 + 1 for n1 in run.grid] == figure_1[t]


def _closed_form_lags(t):
    """Non-recursive lag set G(t) (``get_G_grid`` of gridcp)."""
    if t == 1:
        return [1]
    upper1 = math.floor(math.log((t - 1) / 3.0, 2)) + 1
    upper2 = math.floor(math.log(t - 1, 2)) - 1
    lags = [1]
    for j in range(1, upper1 + 1):
        lag = 2**j + (t - 1) % 2 ** (j - 1)
        lags.append(lag)
        if j <= upper2:
            lags.append(lag + 2 ** (j - 1))
    return sorted(lags)


@pytest.mark.slow
def test_grid_properties_of_section_2_3():
    run = _GridRun(1)
    previous = set()
    for t in range(1, 2049):
        run.update(np.zeros(1))
        grid = set(run.grid)
        if t >= 2:
            # valid splits, recycled from the previous grid or new (property 3)
            assert all(1 <= n1 <= t - 1 for n1 in grid)
            assert grid <= previous | {t - 1}
            lags = sorted(t - n1 for n1 in grid)
            # geometric spacing (property 1): a lag in [d / 2, d] for d <= t / 2
            for d in range(1, t // 2 + 1):
                assert any(d / 2 <= g <= d for g in lags)
            # logarithmic size (property 2)
            assert len(lags) <= 2 * math.log2(t) + 1
            if t % 97 == 0 or t < 40:
                assert lags == _closed_form_lags(t)
        previous = grid


def _raw_statistic(score, before, after):
    """Per-channel statistic at one split, from the raw segments (App. A.2)."""
    n1, n2 = before.shape[0], after.shape[0]
    t = n1 + n2
    both = np.concatenate([before, after])
    if score == "cusum":
        return n1 * n2 / t * (before.mean(0) - after.mean(0)) ** 2
    if score == "gaussian_mean":
        pooled = (
            ((before - before.mean(0)) ** 2).sum(0)
            + ((after - after.mean(0)) ** 2).sum(0)
        ) / t
        return t * np.log(both.var(0)) - t * np.log(pooled)
    if score == "gaussian_variance":
        var = [(seg**2).mean(0) for seg in (both, before, after)]
    else:
        var = [seg.var(0) for seg in (both, before, after)]
    return t * np.log(var[0]) - n1 * np.log(var[1]) - n2 * np.log(var[2])


@pytest.mark.parametrize("score", SCORES)
@pytest.mark.parametrize("aggregation", ["max", "sum"])
def test_scores_match_the_formulas_of_appendix_a(score, aggregation):
    rng = np.random.default_rng(3)
    x = rng.normal(0.5, 1.3, (300, 3))
    x[150:, 1] += 1.0
    df = {"gaussian_mean_or_variance": 2}.get(score, 1)
    min_side = 3 if score in ("gaussian_mean", "gaussian_mean_or_variance") else 1
    run = _GridRun(3)
    for t in range(1, 301):
        run.update(x[t - 1])
        if t < 2:
            continue
        got = _penalised_scores(score, aggregation, True, run)
        for value, n1 in zip(got, run.grid):
            if min(n1, t - n1) < min_side:
                assert value == 0.0
                continue
            stat = _raw_statistic(score, x[:n1], x[n1:t])
            if aggregation == "max":
                m, d, column = 3, df, stat.max()
            else:
                m, d, column = 1, 3 * df, stat.sum()
            penalty = math.log(t * m) + math.sqrt(d * math.log(t * m))
            assert value == pytest.approx((column - d) / penalty, rel=1e-9, abs=1e-9)


#: Events of the official package (gridcp 0.1.0, commit 3c9fd00) on the stream
#: of ``_reference_stream``, run point by point with ``GridDetector`` and
#: ``init_state()`` after each alarm: (position = run start +
#: ``max_split_point``, alarm index) and the ``max_score`` of the first alarm.
#: Thresholds: 2.8 with the penalty, 25.0 without.
OFFICIAL = {
    ("cusum", "max", True): (
        [
            (301, 309),
            (638, 638),
            (642, 643),
            (646, 647),
            (650, 651),
            (666, 666),
            (672, 672),
            (684, 684),
            (699, 699),
            (703, 705),
            (710, 710),
            (722, 724),
            (727, 727),
            (729, 729),
            (742, 744),
            (753, 753),
            (758, 758),
            (762, 762),
            (765, 765),
            (767, 767),
            (769, 769),
            (775, 775),
            (789, 792),
            (800, 800),
            (807, 807),
            (819, 819),
            (822, 822),
            (825, 825),
            (832, 832),
            (840, 841),
            (849, 849),
            (853, 854),
            (863, 863),
            (867, 868),
            (871, 871),
            (882, 883),
            (894, 895),
            (897, 897),
        ],
        2.999827950020088,
    ),
    ("cusum", "max", False): (
        [
            (301, 309),
            (638, 638),
            (656, 659),
            (663, 666),
            (672, 676),
            (684, 684),
            (699, 700),
            (710, 710),
            (729, 729),
            (753, 753),
            (758, 758),
            (767, 767),
            (775, 775),
            (789, 795),
            (807, 807),
            (819, 819),
            (840, 841),
            (851, 859),
            (871, 871),
            (894, 896),
        ],
        28.347183737261915,
    ),
    ("cusum", "sum", True): (
        [
            (301, 309),
            (315, 316),
            (638, 638),
            (642, 643),
            (646, 647),
            (650, 650),
            (666, 666),
            (672, 672),
            (684, 684),
            (699, 699),
            (703, 704),
            (710, 710),
            (722, 722),
            (729, 729),
            (737, 737),
            (742, 744),
            (751, 751),
            (753, 753),
            (758, 758),
            (762, 762),
            (765, 765),
            (767, 767),
            (769, 769),
            (775, 775),
            (789, 792),
            (800, 800),
            (803, 804),
            (807, 807),
            (819, 819),
            (822, 822),
            (825, 825),
            (832, 832),
            (840, 841),
            (849, 849),
            (853, 854),
            (863, 863),
            (867, 868),
            (871, 871),
            (873, 873),
            (882, 883),
            (894, 895),
            (897, 897),
        ],
        2.825125963513386,
    ),
    ("cusum", "sum", False): (
        [
            (301, 306),
            (603, 603),
            (638, 638),
            (656, 659),
            (663, 666),
            (672, 674),
            (684, 684),
            (699, 700),
            (710, 710),
            (729, 729),
            (753, 753),
            (758, 758),
            (767, 767),
            (775, 775),
            (789, 795),
            (807, 807),
            (819, 819),
            (840, 841),
            (851, 859),
            (871, 871),
            (882, 884),
            (894, 896),
        ],
        27.22751979876284,
    ),
    ("gaussian_mean", "max", True): (
        [(301, 310), (664, 670)],
        2.8892085697595213,
    ),
    ("gaussian_mean", "max", False): (
        [(301, 309), (663, 670)],
        25.417824599487577,
    ),
    ("gaussian_mean", "sum", True): (
        [(3, 5), (299, 311), (665, 670)],
        2.8489873564685952,
    ),
    ("gaussian_mean", "sum", False): (
        [(301, 306), (666, 670)],
        25.072457988106684,
    ),
    ("gaussian_variance", "max", True): (
        [(297, 320), (602, 620)],
        2.8695066788013324,
    ),
    ("gaussian_variance", "max", False): (
        [(297, 320), (602, 614)],
        27.234866907667765,
    ),
    ("gaussian_variance", "sum", True): (
        [(2, 2), (300, 320), (602, 624)],
        2.8654968607254725,
    ),
    ("gaussian_variance", "sum", False): (
        [(297, 320), (602, 620)],
        26.836333666819677,
    ),
    ("gaussian_mean_or_variance", "max", True): (
        [(301, 311), (601, 626)],
        3.16448736925065,
    ),
    ("gaussian_mean_or_variance", "max", False): (
        [(301, 310), (600, 624)],
        26.892000503481658,
    ),
    ("gaussian_mean_or_variance", "sum", True): (
        [(301, 311), (315, 317), (599, 624), (666, 671)],
        2.9098124089917383,
    ),
    ("gaussian_mean_or_variance", "sum", False): (
        [(269, 272), (306, 347), (586, 588), (666, 670)],
        27.565720550803185,
    ),
}


def _reference_stream():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(900, 3))
    x[300:, 0] += 1.5
    x[600:, 1] *= 2.5
    return x


@pytest.mark.parametrize("key", sorted(OFFICIAL))
def test_events_match_the_official_package(key):
    score, aggregation, penalty = key
    expected, first_score = OFFICIAL[key]
    det = GridCPDetector(
        score=score,
        aggregation=aggregation,
        enable_penalty=penalty,
        threshold=2.8 if penalty else 25.0,
        n_calibration=0,
    )
    events = det.update(_reference_stream())
    assert (
        list(zip(events["position"].tolist(), events["detection_time"].tolist()))
        == expected
    )
    assert events["score"][0] == pytest.approx(first_score, rel=1e-9)


def test_reset_restarts_from_scratch_after_each_alarm():
    rng = np.random.default_rng(7)
    x = np.concatenate([rng.normal(m, 1, 200) for m in (0, 3, -1, 2)])
    events = GridCPDetector(n_calibration=0).update(x)
    assert events.shape[0] >= 3
    # the stream after an alarm is detected as a fresh stream
    for k in range(events.shape[0] - 1):
        start = int(events["detection_time"][k]) + 1
        rest = GridCPDetector(n_calibration=0).update(x[start:])
        assert (rest["position"] + start).tolist() == events["position"][
            k + 1 :
        ].tolist()
        assert (rest["detection_time"] + start).tolist() == (
            events["detection_time"][k + 1 :].tolist()
        )


def test_detects_mean_shifts_with_the_defaults():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(m, 1, 300) for m in (0, 2, 0)])
    events = GridCPDetector(n_calibration=0).update(x)
    assert events["position"].tolist() == pytest.approx([300, 600], abs=10)
    assert np.all(events["detection_time"] - events["position"] < 30)


@pytest.mark.parametrize(
    "score", ["cusum", "gaussian_mean", "gaussian_mean_or_variance"]
)
def test_shift_invariant_scores_keep_precision_far_from_zero(score):
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(0, 1, 300), rng.normal(1.5, 1, 300)])
    reference = GridCPDetector(n_calibration=0, score=score).update(x)
    shifted = GridCPDetector(n_calibration=0, score=score).update(x + 1e8)
    assert reference.shape[0] > 0
    assert shifted["position"].tolist() == reference["position"].tolist()
    np.testing.assert_allclose(shifted["score"], reference["score"], rtol=1e-6)


@pytest.mark.parametrize(
    "score", ["cusum", "gaussian_mean", "gaussian_mean_or_variance"]
)
def test_run_origin_is_not_a_view_of_the_caller_buffer(score):
    # The origin of a shift-invariant run used to be a view of the first
    # point: refilling the buffer moved it, and no alarm was ever raised.
    x = _reference_stream()
    reference = GridCPDetector(n_calibration=0, score=score).update(x)
    det = GridCPDetector(n_calibration=0, score=score)
    buffer = np.empty((1, x.shape[1]))
    events = []
    for row in x:
        buffer[0] = row
        events.append(det.update(buffer))
    events = np.concatenate(events)
    assert reference.shape[0] > 0
    assert events["position"].tolist() == reference["position"].tolist()
    assert events["detection_time"].tolist() == reference["detection_time"].tolist()
    np.testing.assert_array_equal(events["score"], reference["score"])


def test_gaussian_mean_is_scale_free():
    rng = np.random.default_rng(2)
    x = np.concatenate([rng.normal(0, 1, 300), rng.normal(1.0, 1, 300)])
    a = GridCPDetector(n_calibration=0).update(x)
    b = GridCPDetector(n_calibration=0).update(1e4 * x)
    assert a.shape[0] > 0
    assert a["position"].tolist() == b["position"].tolist()


def test_attributes_follow_the_stream():
    det = GridCPDetector(n_calibration=0)
    with pytest.raises(AttributeError):
        _ = det.statistic_
    x = np.random.default_rng(4).normal(size=2000)
    det.update(x)
    assert det.n_candidates_ <= 2 * math.log2(2000) + 1
    assert det.statistic_ <= det.threshold
    det.reset_stream()
    with pytest.raises(AttributeError):
        _ = det.n_candidates_


@pytest.mark.parametrize(
    "params",
    [
        {"score": "poisson"},
        {"aggregation": "max-sum"},
        {"threshold": 0.0},
        {"enable_penalty": 1},
    ],
)
def test_invalid_parameters_are_rejected(params):
    with pytest.raises((ValueError, TypeError)):
        GridCPDetector(**params).update(np.zeros(5))
