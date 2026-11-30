"""ClaSSDetector: equivalence with claspy, warm-up and replay rules."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("numba")

from tsseg.algorithms import ClaSSDetector  # noqa: E402


def _two_shapes(n_each=1500, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_each)
    x = np.concatenate([np.sin(t / 5), np.sign(np.sin(t / 12))])
    return x + 0.1 * rng.standard_normal(x.shape[0])


def _claspy_events(x, **kwargs):
    from claspy.streaming.segmentation import StreamingClaSPSegmentation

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
    det = ClaSSDetector()  # warm-up = 10,000 points, longer than x
    assert det.update(x).shape[0] == 0
    assert det.n_seen_ == x.shape[0]
    with pytest.raises(AttributeError):
        det.window_size_  # noqa: B018
    # predict ends the warm-up with the series (authors' protocol)
    assert det.predict(x).shape[0] == 1


def test_n_warmup_is_capped_at_the_sliding_window():
    x = _two_shapes()
    capped = ClaSSDetector(sliding_window_size=1000, n_warmup=5000).update(x)
    reference = ClaSSDetector(sliding_window_size=1000, n_warmup=1000).update(x)
    np.testing.assert_array_equal(capped["position"], reference["position"])
    np.testing.assert_array_equal(capped["detection_time"], reference["detection_time"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_timepoints": 2000, "n_warmup": 2000},
        {"n_timepoints": 1000, "n_warmup": 300, "jump": 3},
        {"n_timepoints": 2000, "n_warmup": 2000, "distance": "euclidean_distance"},
        {"n_timepoints": 2000, "n_warmup": 2000, "validation": "score_threshold"},
    ],
)
def test_same_change_points_and_detection_times_as_claspy(kwargs):
    pytest.importorskip("claspy.streaming.segmentation")
    x = np.concatenate([_two_shapes(seed=1), _two_shapes(seed=2)[::-1]])
    positions, times = _claspy_events(x, **kwargs)
    params = dict(kwargs)
    params["sliding_window_size"] = params.pop("n_timepoints")
    events = ClaSSDetector(**params).update(x)
    np.testing.assert_array_equal(events["position"], positions)
    np.testing.assert_array_equal(events["detection_time"], times)


def test_predict_on_a_short_series_follows_the_authors_protocol():
    pytest.importorskip("claspy.streaming.segmentation")
    x = _two_shapes(n_each=700)
    positions, _ = _claspy_events(x, n_warmup=x.shape[0])
    np.testing.assert_array_equal(ClaSSDetector().predict(x), positions)


def test_invalid_parameters_fail_at_the_first_update():
    det = ClaSSDetector(jump=0)
    with pytest.raises(ValueError, match="jump"):
        det.update(np.zeros(10))


def test_multivariate_input_is_rejected():
    with pytest.raises(ValueError, match="Multivariate"):
        ClaSSDetector().update(np.zeros((10, 2)))


def test_excl_radius_must_exceed_k_neighbours():
    # claspy fails at the first scoring, after the warm-up; tsseg at the start
    with pytest.raises(ValueError, match="excl_radius"):
        ClaSSDetector(k_neighbours=5).update(np.zeros(10))
