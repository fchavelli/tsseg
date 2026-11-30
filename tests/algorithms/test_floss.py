"""FLOSSDetector: curve and change points against stumpy.floss, edge cases."""

import numpy as np
import pytest

pytest.importorskip("stumpy")

import stumpy  # noqa: E402
from stumpy.floss import _cac, _iac  # noqa: E402

from tsseg.algorithms import FLOSSDetector, FLUSSDetector  # noqa: E402
from tsseg.algorithms.base_online import make_events  # noqa: E402


def _regimes(seed=0, n=600):
    """Three shapes of ``n`` points each, with noise: changes at n and 2n."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = np.concatenate([np.sin(t / 5), np.sign(np.sin(t / 7)), np.sin(t / 3)])
    return x + 0.1 * rng.normal(size=x.size)


def _reference_events(x, m, w, threshold, factor=5):
    """FLOSS driven directly with stumpy, with the extraction rule of the class.

    The curve of the first window comes from its right matrix profile; each
    later point is ingested by ``stumpy.floss``. On each curve, the lowest
    point below ``threshold`` among the candidates (more than ``factor * m``
    points after the last change point) is taken, ``factor * m`` points on
    each side are masked, and so on.
    """
    zone = factor * m
    iac = _iac(w - m + 1, bidirectional=False)
    mp = stumpy.stump(x[:w], m)
    curves = [(0, w - 1, _cac(mp[:, 3].astype(np.int64), m, False, factor, iac))]
    stream = stumpy.floss(mp, x[:w], m=m, L=m, excl_factor=factor, custom_iac=iac)
    for t in range(w, x.shape[0]):
        stream.update(x[t])
        curves.append((t - w + 1, t, stream.cac_1d_))
    positions, times, scores, last = [], [], [], None
    for start, t, cac in curves:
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
