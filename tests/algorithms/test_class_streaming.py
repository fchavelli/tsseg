# SPDX-License-Identifier: AGPL-3.0-only
"""ClaSSDetector: split rule of the authors' code, warm-up and replay rules."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("numba")

from tsseg.algorithms import ClaSSDetector  # noqa: E402

pytestmark = pytest.mark.slow  # ClaSP compiles in each process


def _two_shapes(n_each=1500, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_each)
    x = np.concatenate([np.sin(t / 5), np.sign(np.sin(t / 12))])
    return x + 0.1 * rng.standard_normal(x.shape[0])


def _sine_to_noise(period, n_each=3000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_each)
    x = np.concatenate([np.sin(2 * np.pi * t / period), rng.standard_normal(n_each)])
    return x + 0.1 * rng.standard_normal(x.shape[0])


def _engine_events(x, **kwargs):
    from tsseg.algorithms.class_streaming.streaming_segmentation import (
        StreamingClaSPSegmentation,
    )

    seg = StreamingClaSPSegmentation(log_cps=True, **kwargs)
    positions, times = [], []
    for t, value in enumerate(x):
        before = len(seg.change_points)
        seg.update(value)
        positions += seg.change_points[before:]
        times += [t] * (len(seg.change_points) - before)
    return np.asarray(positions, dtype=np.int64), np.asarray(times, dtype=np.int64)


def test_detects_the_shape_change():
    x = _two_shapes()
    det = ClaSSDetector(sliding_window_size=2000)
    events = det.update(x)
    assert events.shape[0] == 1
    position, delay = events["position"][0], events["detection_time"][0]
    assert abs(position - 1500) <= 30
    assert 0 <= delay - position < 1500
    assert np.isnan(events["score"][0])
    assert det.window_size_ > 1


def test_nothing_is_emitted_before_the_warm_up():
    x = _two_shapes()
    det = ClaSSDetector(n_warmup=None)  # warm-up = 10,000 points, longer than x
    assert det.update(x).shape[0] == 0
    assert det.n_seen_ == x.shape[0]
    with pytest.raises(AttributeError):
        det.window_size_  # noqa: B018
    # predict ends the warm-up with the series (authors' protocol)
    assert det.predict(x).shape[0] == 1


def test_default_warm_up_lets_a_short_stream_emit():
    # 1,000 warm-up points: the change at 1500 of a 3,000-point stream is
    # emitted by update, at the same position as the paper's warm-up gives.
    x = _two_shapes()
    events = ClaSSDetector().update(x)
    assert events.shape[0] == 1
    assert abs(int(events["position"][0]) - 1500) < 30
    assert int(events["detection_time"][0]) < x.shape[0] - 1


def test_n_warmup_is_capped_at_the_sliding_window():
    x = _two_shapes()
    capped = ClaSSDetector(sliding_window_size=1000, n_warmup=5000).update(x)
    reference = ClaSSDetector(sliding_window_size=1000, n_warmup=1000).update(x)
    np.testing.assert_array_equal(capped["position"], reference["position"])
    np.testing.assert_array_equal(capped["detection_time"], reference["detection_time"])


# Change points and detection times on the series of
# test_same_events_as_the_engine_and_frozen_reference, frozen on 2026-11-30
# (split rule of the authors' code). claspy (0.2.7, same streaming code as
# 0.2.8) gives, in order, positions [1488, 4475], [1489, 4492], [1488, 4470],
# [240, 1460, 4415, 4579] and times [1999, 4654], [1700, 4649], [1999, 4649],
# [1999, 1999, 4594, 4759].
FROZEN = [
    ({"n_timepoints": 2000, "n_warmup": 2000}, [1488, 4481], [1999, 4694]),
    ({"n_timepoints": 1000, "n_warmup": 300, "jump": 3}, [1489, 4512], [1700, 4697]),
    (
        {"n_timepoints": 2000, "n_warmup": 2000, "distance": "euclidean_distance"},
        [1488, 4481],
        [1999, 4694],
    ),
    (
        {"n_timepoints": 2000, "n_warmup": 2000, "validation": "score_threshold"},
        [240, 445, 747, 1095, 1507, 4481],
        [1999, 1999, 1999, 1999, 1999, 4694],
    ),
]


@pytest.mark.parametrize("kwargs, positions, times", FROZEN)
def test_same_events_as_the_engine_and_frozen_reference(kwargs, positions, times):
    x = np.concatenate([_two_shapes(seed=1), _two_shapes(seed=2)[::-1]])
    np.testing.assert_array_equal(_engine_events(x, **kwargs), [positions, times])
    params = dict(kwargs)
    params["sliding_window_size"] = params.pop("n_timepoints")
    events = ClaSSDetector(**params).update(x)
    np.testing.assert_array_equal(events["position"], positions)
    np.testing.assert_array_equal(events["detection_time"], times)


def test_predict_on_a_short_series_follows_the_authors_protocol():
    x = _two_shapes(n_each=700)
    positions, _ = _engine_events(x, n_warmup=x.shape[0])
    np.testing.assert_array_equal(positions, [702])  # claspy: [674]
    np.testing.assert_array_equal(ClaSSDetector(n_warmup=None).predict(x), positions)


@pytest.mark.parametrize("period", [60, 100, 200])
def test_a_change_entering_the_window_is_not_placed_early(period):
    # The change is first scored when it has just entered the window, where
    # the profile maximum sits at the right edge of the searched splits. The
    # authors' code rejects a maximum whose change point (argmax +
    # window_size) is within 5 * window_size of the edge; claspy did not, and
    # placed this change 29 to 111 points early.
    x = _sine_to_noise(period)
    det = ClaSSDetector(n_warmup=2000)
    events = det.update(x)
    assert events.shape[0] == 1
    assert abs(events["position"][0] - 3000) < det.window_size_ / 2


def test_the_next_segment_starts_at_the_reported_change_point(monkeypatch):
    # The authors' code moves the segment start to the reported change point
    # (argmax + window_size); claspy moved it window_size points earlier.
    from tsseg.algorithms.class_streaming.streaming_clasp import ClaSS
    from tsseg.algorithms.class_streaming.streaming_segmentation import (
        StreamingClaSPSegmentation,
    )

    splits = []
    split = ClaSS.split

    def spy(self, *args, **kwargs):
        splits.append(split(self, *args, **kwargs))
        return splits[-1]

    monkeypatch.setattr(ClaSS, "split", spy)
    engine = StreamingClaSPSegmentation(n_warmup=2000, log_cps=True)
    advances = []
    for value in _sine_to_noise(100):
        start, logged = engine.last_cp, len(engine.change_points)
        engine.update(value)
        if len(engine.change_points) > logged:
            advances.append(engine.last_cp - start - splits[-1])
    assert advances == [engine.window_size]


def test_invalid_parameters_fail_at_the_first_update():
    det = ClaSSDetector(jump=0)
    with pytest.raises(ValueError, match="jump"):
        det.update(np.zeros(10))


def _merged(per_channel, windows):
    """The merge rule by brute force: (positions, detection times)."""
    found = sorted(
        (int(e["detection_time"]), int(e["position"]), c)
        for c, events in enumerate(per_channel)
        for e in events
    )
    positions, times, last = [], [], None
    for time, position, c in found:
        if last is None or position > last + 5 * windows[c]:
            positions.append(position)
            times.append(time)
            last = position
    return positions, times


def test_multivariate_merges_the_channels():
    a = _two_shapes(seed=0)
    b = _sine_to_noise(80, n_each=1500, seed=1)[: a.shape[0]]
    x = np.column_stack([a, b, a])
    det = ClaSSDetector()
    events = np.concatenate([det.update(x[i : i + 250]) for i in range(0, 3000, 250)])
    singles = [ClaSSDetector() for _ in range(3)]
    per_channel = [d.update(x[:, c]) for c, d in enumerate(singles)]
    windows = [d.window_size_ for d in singles]
    np.testing.assert_array_equal(det.window_size_, windows)
    positions, times = _merged(per_channel, windows)
    assert len(positions) >= 1
    np.testing.assert_array_equal(events["position"], positions)
    np.testing.assert_array_equal(events["detection_time"], times)
    # A duplicated channel adds nothing.
    np.testing.assert_array_equal(
        ClaSSDetector().update(np.column_stack([a, a]))["position"],
        ClaSSDetector().update(a)["position"],
    )


def test_multivariate_change_in_one_channel_and_short_series():
    rng = np.random.default_rng(2)
    noise = 0.1 * rng.standard_normal(3000)
    x = np.column_stack([np.sin(np.arange(3000) / 8) + noise, _two_shapes()])
    events = ClaSSDetector().update(x)
    assert events.shape[0] == 1
    assert abs(int(events["position"][0]) - 1500) < 30
    # predict on a series shorter than the warm-up merges the channels too:
    # the sine channel has no change point, the other one has one.
    short = x[700:2300]
    cps = ClaSSDetector(n_warmup=None).predict(short)
    assert cps.shape[0] == 1
    assert cps.tolist() == ClaSSDetector(n_warmup=None).predict(short[:, 1]).tolist()


def test_excl_radius_must_exceed_k_neighbours():
    # claspy fails at the first scoring, after the warm-up; tsseg at the start
    with pytest.raises(ValueError, match="excl_radius"):
        ClaSSDetector(k_neighbours=5).update(np.zeros(10))


@pytest.mark.parametrize("excl_radius", [11, 20])
def test_large_exclusion_radius_waits_for_enough_points(excl_radius):
    # The profile needs 2 * excl_radius windows; scoring started at 10 windows.
    x = _two_shapes()
    events = ClaSSDetector(window_size=20, excl_radius=excl_radius).update(x)
    assert events.shape[0] == 1
    assert events["detection_time"][0] >= 1500
    # The change can only be placed outside the exclusion zones.
    assert abs(int(events["position"][0]) - 1500) <= excl_radius * 20
