# SPDX-License-Identifier: AGPL-3.0-only
"""FLOSSDetector: curve and change points against stumpy.floss, edge cases."""

import numpy as np
import pytest

pytest.importorskip("stumpy")

import stumpy  # noqa: E402
from stumpy.floss import _cac, _iac  # noqa: E402

from tsseg.algorithms import FLOSSDetector, FLUSSDetector  # noqa: E402
from tsseg.algorithms.base_online import make_events  # noqa: E402

pytestmark = pytest.mark.slow  # stumpy compiles in each process


def _regimes(seed=0, n=600):
    """Three shapes of ``n`` points each, with noise: changes at n and 2n."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = np.concatenate([np.sin(t / 5), np.sign(np.sin(t / 7)), np.sin(t / 3)])
    return x + 0.1 * rng.normal(size=x.size)


def _reference_curves(x, m, w, factor=5):
    """Curves of the sliding windows of ``x``, from stumpy driven directly.

    One ``(start, t, cac)`` per point ``t >= w - 1``: the curve of the first
    window comes from its right matrix profile; each later point is ingested
    by ``stumpy.floss``.
    """
    iac = _iac(w - m + 1, bidirectional=False)
    mp = stumpy.stump(x[:w], m)
    curves = [(0, w - 1, _cac(mp[:, 3].astype(np.int64), m, False, factor, iac))]
    stream = stumpy.floss(mp, x[:w], m=m, L=m, excl_factor=factor, custom_iac=iac)
    for t in range(w, x.shape[0]):
        stream.update(x[t])
        curves.append((t - w + 1, t, stream.cac_1d_.copy()))
    return curves


def _reference_events(x, m, w, threshold, factor=5):
    """FLOSS driven directly with stumpy, with the extraction rule of the class.

    On each curve of :func:`_reference_curves`, the lowest point below
    ``threshold`` among the candidates (more than ``factor * m`` points after
    the last change point) is taken, ``factor * m`` points on each side are
    masked, and so on.
    """
    zone = factor * m
    positions, times, scores, last = [], [], [], None
    for start, t, cac in _reference_curves(x, m, w, factor):
        profile = cac.copy()
        if last is not None:
            profile[: max(last + zone + 1 - start, 0)] = np.inf
        found = []
        while profile.min() < threshold:
            loc = int(np.argmin(profile))
            found.append(loc)
            profile[max(loc - zone, 0) : loc + zone] = np.inf
        for loc in sorted(found):
            positions.append(start + loc)
            times.append(t)
            scores.append(cac[loc])
        if found:
            last = positions[-1]
    return make_events(positions, times, scores)


@pytest.mark.parametrize("threshold", [0.3, 0.45])
def test_events_match_stumpy_floss(threshold):
    x = _regimes()
    expected = _reference_events(x, m=20, w=500, threshold=threshold)
    det = FLOSSDetector(window_size=20, sliding_window_size=500, threshold=threshold)
    events = det.update(x)
    assert expected.shape[0] > 0
    for field in ("position", "detection_time", "score"):
        np.testing.assert_array_equal(events[field], expected[field])


def test_changes_are_found_near_the_truth():
    x = _regimes()
    events = FLOSSDetector(window_size=20, sliding_window_size=500).update(x)
    for cp in (600, 1200):
        assert np.min(np.abs(events["position"] - cp)) <= 40
    assert np.all(events["detection_time"] - events["position"] >= 5 * 20)
    assert np.all(np.diff(events["position"]) >= 5 * 20)


def test_first_window_curve_is_aligned_with_the_stream():
    """The first-window curve sits at the same positions as stumpy's curves.

    Streaming ``x`` gives, after one update, stumpy's curve of
    ``x[1 : w + 1]``; starting the stream at ``x[1]`` gives the first-window
    curve of the same points (no shift between the two).
    """
    x = np.random.default_rng(3).standard_normal(401)
    det = FLOSSDetector(sliding_window_size=400)
    det.update(x)
    after_one_update = det._streams[0].cac_1d_
    _, first_window = det._start_streams(x[1:, None])
    np.testing.assert_allclose(first_window, after_one_update, rtol=0, atol=1e-12)


def test_short_series_is_one_extraction_on_the_whole_curve():
    """predict on a series shorter than the window: the batch extraction."""
    x = _regimes(seed=1)
    m, factor, threshold = 20, 5, 0.45
    pred = FLOSSDetector(window_size=m, threshold=threshold).predict(x)
    cac = _cac(stumpy.stump(x, m)[:, 3].astype(np.int64), m, False, factor)
    batch = FLUSSDetector(
        window_size=m, n_segments=None, threshold=threshold, exclusion_factor=factor
    )
    np.testing.assert_array_equal(pred, batch._threshold_regimes(cac))
    assert pred.shape[0] > 0


def test_stream_emits_nothing_before_the_window_is_full():
    x = _regimes()
    det = FLOSSDetector(window_size=20, sliding_window_size=x.shape[0] + 1)
    assert det.update(x).shape[0] == 0
    assert det.predict(x).shape[0] > 0


def test_identical_channels_give_the_univariate_events():
    x = _regimes()
    det = FLOSSDetector(window_size=20, sliding_window_size=500)
    uni = det.update(x)
    multi = FLOSSDetector(window_size=20, sliding_window_size=500).update(
        np.column_stack([x, x])
    )
    for field in ("position", "detection_time", "score"):
        np.testing.assert_array_equal(multi[field], uni[field])


def test_global_random_state_is_left_untouched():
    x = _regimes()
    np.random.seed(7)
    expected = np.random.rand()
    np.random.seed(7)
    FLOSSDetector(window_size=20, sliding_window_size=503).update(x)
    assert np.random.rand() == expected


def test_window_without_candidates_is_refused():
    # 109 points: 100 subsequences, all within 50 of an edge
    det = FLOSSDetector(window_size=10, sliding_window_size=109)
    with pytest.raises(ValueError, match="exclusion zones"):
        det.update(np.zeros(5))
    FLOSSDetector(window_size=10, sliding_window_size=110).update(np.zeros(5))


def test_threshold_zero_reports_nothing():
    x = _regimes()
    det = FLOSSDetector(window_size=20, sliding_window_size=500, threshold=0.0)
    assert det.update(x).shape[0] == 0
    assert det.predict(x[:700]).shape[0] == 0


# Small windows: stumpy.floss ingests one point at a time.
_M, _W = 10, 150


def _short_regimes(n_points):
    """The first ``n_points`` of three regimes of 200 points (changes at 200 and 400)."""
    return _regimes(n=200)[:n_points]


def test_profile_is_the_curve_of_the_current_window():
    """profile_ follows stumpy's curve of the sliding window, point by point."""
    x = _short_regimes(300)
    curves = _reference_curves(x, _M, _W)
    det = FLOSSDetector(window_size=_M, sliding_window_size=_W)
    for t in range(x.shape[0]):
        det.update(x[t : t + 1])
        if t < _W - 1:
            assert not hasattr(det, "profile_")
            continue
        start, _, cac = curves[t - _W + 1]
        assert det.n_seen_ - _W == start
        assert det.profile_.shape == (_W - _M + 1,)
        np.testing.assert_array_equal(det.profile_, cac)


def test_event_scores_are_read_on_the_profile():
    """An event's score is profile_ at its position, when it is emitted."""
    det = FLOSSDetector(window_size=_M, sliding_window_size=_W)
    n_events = 0
    for value in _short_regimes(350):
        events = det.update(value)
        for position, score in zip(events["position"], events["score"], strict=True):
            assert det.profile_[position - (det.n_seen_ - _W)] == score
            assert score < det.threshold
            n_events += 1
    assert n_events > 0


def test_profile_is_the_mean_of_the_channel_curves():
    n = 220
    x = np.column_stack(
        [_short_regimes(n), np.random.default_rng(2).standard_normal(n)]
    )
    params = {"window_size": _M, "sliding_window_size": _W}
    det = FLOSSDetector(**params)
    det.update(x)
    channels = []
    for c in range(x.shape[1]):
        single = FLOSSDetector(**params)
        single.update(x[:, c])
        channels.append(single.profile_)
    np.testing.assert_array_equal(det.profile_, np.mean(channels, axis=0))
    assert not np.array_equal(channels[0], channels[1])


def test_profile_is_a_read_only_snapshot():
    x = _short_regimes(220)
    det = FLOSSDetector(window_size=_M, sliding_window_size=_W)
    det.update(x[:200])
    profile = det.profile_
    kept = profile.copy()
    with pytest.raises(ValueError, match="read-only"):
        profile[0] = 0.0
    with pytest.raises(AttributeError):
        det.profile_ = kept
    det.update(x[200:])
    np.testing.assert_array_equal(profile, kept)
    assert not np.array_equal(det.profile_, kept)


def test_profile_follows_the_stream_lifecycle():
    x = _short_regimes(240)
    params = {"window_size": _M, "sliding_window_size": _W}
    det = FLOSSDetector(**params)
    det.update(x[: _W - 1])
    assert not hasattr(det, "profile_")  # the window is not full yet
    with pytest.raises(AttributeError, match="sliding window is full"):
        det.profile_  # noqa: B018
    for start in range(_W - 1, x.shape[0], 37):  # any split into blocks
        det.update(x[start : start + 37])
    whole = FLOSSDetector(**params)
    whole.update(x)
    np.testing.assert_array_equal(det.profile_, whole.profile_)
    # predict replays the series on a copy: the stream of det is untouched.
    kept = det.profile_.copy()
    det.predict(x[:200])
    np.testing.assert_array_equal(det.profile_, kept)
    fresh = FLOSSDetector(**params)
    fresh.predict(x)
    assert not hasattr(fresh, "profile_")
    # A new stream starts without a curve.
    det.reset_stream()
    assert not hasattr(det, "profile_")
    whole.fit(x)
    assert not hasattr(whole, "profile_")
