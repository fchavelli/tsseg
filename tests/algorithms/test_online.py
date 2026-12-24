# SPDX-License-Identifier: AGPL-3.0-only
"""Generic contract of the online detectors (``capability:online``).

Parametrised over the online detectors of ``tsseg.algorithms.__all__`` and a
toy CUSUM defined here only, which exercises the base class without adding a
public detector. Checks: causality, invariance to the block split, no
reference kept to the caller's array, replay by ``predict``, pickling
mid-stream, ``reset_stream``/``reset``/``clone`` and the event contract.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import tsseg.algorithms as algorithms
from tsseg.algorithms.base_online import (
    EVENT_DTYPE,
    BaseOnlineSegmenter,
    make_events,
)


class ToyCUSUMDetector(BaseOnlineSegmenter):
    """Two-sided CUSUM of a mean shift, restarted after each alarm (tests only).

    Each segment standardises its points with the mean and standard deviation
    of its first ``n_reference`` points. An alarm is raised when a channel's
    upper or lower CUSUM exceeds ``threshold``; the change point is the point
    after the last time that statistic was zero (Page's estimate), and a new
    segment starts after the alarm.
    """

    _tags = {
        "capability:univariate": True,
        "capability:multivariate": True,
        "online:memory": "constant",
    }
    _stream_attributes = ("_state",)

    def __init__(self, *, drift=0.5, threshold=8.0, n_reference=20, axis=0):
        self.drift = drift
        self.threshold = threshold
        self.n_reference = n_reference
        super().__init__(axis=axis)

    def _new_segment(self, start):
        c = self.n_channels_
        return {
            "start": start,
            "count": 0,
            "sum": np.zeros(c),
            "sumsq": np.zeros(c),
            "pos": np.zeros(c),
            "neg": np.zeros(c),
            "zero_pos": np.full(c, start),
            "zero_neg": np.full(c, start),
        }

    def _init_stream(self):
        self._state = self._new_segment(0)

    def _update(self, X):
        positions, times, scores = [], [], []
        for i, x in enumerate(np.asarray(X, dtype=float)):
            t = self.n_seen_ + i
            st = self._state
            if st["count"] < self.n_reference:
                st["count"] += 1
                st["sum"] += x
                st["sumsq"] += x * x
                st["zero_pos"][:] = t
                st["zero_neg"][:] = t
                continue
            mean = st["sum"] / st["count"]
            std = np.sqrt(np.maximum(st["sumsq"] / st["count"] - mean**2, 1e-12))
            z = (x - mean) / std
            st["pos"] = np.maximum(0.0, st["pos"] + z - self.drift)
            st["neg"] = np.maximum(0.0, st["neg"] - z - self.drift)
            st["zero_pos"][st["pos"] == 0] = t
            st["zero_neg"][st["neg"] == 0] = t
            stat = np.maximum(st["pos"], st["neg"])
            if stat.max() > self.threshold:
                ch = int(np.argmax(stat))
                last_zero = (
                    st["zero_pos"][ch]
                    if st["pos"][ch] >= st["neg"][ch]
                    else st["zero_neg"][ch]
                )
                positions.append(int(last_zero) + 1)
                times.append(t)
                scores.append(float(stat.max()))
                self._state = self._new_segment(t + 1)
        return make_events(positions, times, scores)


def _online_detectors():
    found = {"ToyCUSUMDetector": ToyCUSUMDetector}
    for name in algorithms.__all__:
        cls = getattr(algorithms, name)
        if cls.get_class_tag("capability:online", tag_value_default=False):
            found[name] = cls
    return found


ONLINE = _online_detectors()


def _make(cls):
    params = cls._get_test_params() if hasattr(cls, "_get_test_params") else {}
    if isinstance(params, list):
        params = params[0]
    try:
        return cls(**params)
    except ModuleNotFoundError as exc:  # optional dependency missing
        pytest.skip(str(exc))


def _series(cls, seed=0, n=1600):
    """Shape changes every 400 points (sine, square, noise, sawtooth)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    parts = [
        np.sin(t / 4),
        np.sign(np.sin(t / 9)),
        0.4 * rng.standard_normal(n),
        (t % 23) / 11.5 - 1,
    ]
    x = np.concatenate([p[:400] + 2.0 * k for k, p in enumerate(parts)])
    x = x + 0.05 * rng.standard_normal(x.shape[0])
    if cls.get_class_tag("capability:univariate") and not cls.get_class_tag(
        "capability:multivariate"
    ):
        return x
    return np.column_stack([x, x[::-1].copy()])


def assert_events_equal(actual, expected):
    """Field-wise equality (NaN scores compare equal)."""
    assert actual.dtype == expected.dtype == EVENT_DTYPE
    for field in EVENT_DTYPE.names:
        np.testing.assert_array_equal(actual[field], expected[field])


def _stream(det, X, blocks):
    out = [det.update(X[a:b]) for a, b in zip(blocks[:-1], blocks[1:], strict=True)]
    return np.concatenate(out) if out else make_events([], [])


@pytest.fixture(params=sorted(ONLINE), ids=sorted(ONLINE))
def online(request):
    cls = ONLINE[request.param]
    return cls, _series(cls)


def test_toy_detects_shifts():
    X = _series(ToyCUSUMDetector)
    events = ToyCUSUMDetector().update(X)
    assert events.shape[0] >= 3
    assert np.all(events["detection_time"] - events["position"] >= 0)


def test_event_contract(online):
    cls, X = online
    det = _make(cls)
    events = det.update(X)
    assert events.dtype == EVENT_DTYPE
    assert det.n_seen_ == X.shape[0]
    assert_events_equal(det.events_, events)
    pos, tau = events["position"], events["detection_time"]
    assert np.all(pos > 0) and np.all(pos <= tau) and np.all(tau < X.shape[0])
    assert np.all(np.diff(pos) > 0) and np.all(np.diff(tau) >= 0)
    assert events.shape[0] > 0, "the test series should trigger detections"


def test_block_split_invariance(online):
    cls, X = online
    n = X.shape[0]
    reference = _make(cls).update(X)
    rng = np.random.default_rng(1)
    cuts = np.sort(rng.choice(np.arange(1, n), size=25, replace=False))
    for blocks in ([0, *cuts.tolist(), n], list(range(0, n, 1)) + [n]):
        events = _stream(_make(cls), X, blocks)
        assert_events_equal(events, reference)


@pytest.mark.slow
@pytest.mark.parametrize("block", [1, 7])
def test_reused_input_buffer(online, block):
    """The stream keeps no reference to the caller's array after ``update``.

    Streaming code often refills one preallocated buffer at each step: the
    events must equal those of a single call on the whole series.
    """
    cls, X = online
    n = X.shape[0]
    reference = _make(cls).update(X)
    det = _make(cls)
    buffer = np.empty((block, *X.shape[1:]))
    events = []
    for start in range(0, n, block):
        k = min(block, n - start)
        buffer[:k] = X[start : start + k]
        events.append(det.update(buffer[:k]))
    assert_events_equal(np.concatenate(events), reference)


def test_causality(online):
    cls, X = online
    n = X.shape[0]
    full = _make(cls).update(X)
    rng = np.random.default_rng(2)
    for t in (n // 3, n // 2, (3 * n) // 4):
        noisy = X.copy()
        noisy[t:] = rng.standard_normal(noisy[t:].shape)
        for other in (_make(cls).update(X[:t]), _make(cls).update(noisy)):
            assert_events_equal(
                other[other["detection_time"] < t], full[full["detection_time"] < t]
            )


def test_predict_replays_without_touching_the_stream(online):
    cls, X = online
    n = X.shape[0]
    det = _make(cls)
    det.update(X[: n // 2])
    before = det.events_.copy()
    pred = det.predict(X)
    np.testing.assert_array_equal(pred, _make(cls).update(X)["position"])
    assert pred.dtype == np.int64
    assert_events_equal(det.events_, before)
    assert det.n_seen_ == n // 2
    det.update(X[n // 2 :])
    assert_events_equal(det.events_, _make(cls).update(X))


def test_pickle_mid_stream(online):
    cls, X = online
    if cls.get_class_tag("cant_pickle", tag_value_default=False):
        pytest.skip("cant_pickle")
    n = X.shape[0]
    det = _make(cls)
    det.update(X[: n // 2])
    copy = pickle.loads(pickle.dumps(det))
    assert_events_equal(det.update(X[n // 2 :]), copy.update(X[n // 2 :]))
    assert_events_equal(det.events_, copy.events_)


def test_reset_stream_reset_and_clone(online):
    cls, X = online
    reference = _make(cls).update(X)
    det = _make(cls)
    det.update(X[: X.shape[0] // 3])
    det.reset_stream()
    assert det.n_seen_ == 0 and det.events_.shape[0] == 0
    for name in det._stream_attributes:
        assert name not in vars(det)
    assert_events_equal(det.update(X), reference)
    assert_events_equal(det.clone().update(X), reference)
    det.reset()
    assert det.n_seen_ == 0
    assert_events_equal(det.update(X), reference)


def test_channel_count_is_fixed(online):
    cls, X = online
    det = _make(cls)
    det.update(X[:10])
    other = np.zeros((5, 3)) if X.ndim == 1 else np.zeros(5)
    with pytest.raises(ValueError):
        det.update(other)


def test_scalar_and_empty_updates(online):
    cls, X = online
    if X.ndim != 1:
        X = X[:, :1]
    det = _make(cls)
    assert det.update(X[:0]).shape == (0,)
    events = np.concatenate([det.update(float(v)) for v in np.ravel(X[:300])])
    assert_events_equal(events, _make(cls).update(X[:300]))


def test_returned_events_are_a_copy():
    det = ToyCUSUMDetector()
    events = det.update(_series(ToyCUSUMDetector))
    events["position"][:] = 0
    assert np.all(det.events_["position"] > 0)


class _MarkerDetector(BaseOnlineSegmenter):
    """Emit an event for each positive point after time zero."""

    def __init__(self):
        super().__init__(axis=0)

    def _update(self, X):
        times = np.flatnonzero(X[:, 0] > 0) + self.n_seen_
        times = times[times > 0]
        return make_events(times, times)


def test_event_log_allocations_grow_linearly(monkeypatch):
    """Count event-array allocation, independent of machine speed."""
    n = 1025
    allocated = 0
    empty, concatenate = np.empty, np.concatenate

    def count_allocation(allocate):
        def counted(*args, **kwargs):
            nonlocal allocated
            result = allocate(*args, **kwargs)
            if result.dtype == EVENT_DTYPE:
                allocated += result.size
            return result

        return counted

    with monkeypatch.context() as patch:
        patch.setattr(np, "empty", count_allocation(empty))
        patch.setattr(np, "concatenate", count_allocation(concatenate))
        detector = _MarkerDetector()
        for _ in range(n):
            detector.update(1.0)
        events = detector.events_

    np.testing.assert_array_equal(events["position"], np.arange(1, n))
    assert allocated <= 8 * n


def test_event_log_preserves_writable_snapshots():
    detector = _MarkerDetector()
    detector.update(np.ones(3))
    detector.update(1.0)
    snapshot = detector.events_
    assert type(snapshot) is np.ndarray
    assert snapshot.flags.owndata and snapshot.flags.writeable
    snapshot["score"][-1] = 2.0

    assert not detector.update(np.array([])).size
    assert not detector.update(0.0).size
    assert detector.events_ is snapshot
    new_events = detector.update(1.0)
    new_events["score"][:] = 1.0
    snapshot["score"][-1] = 3.0
    assert_events_equal(
        snapshot, make_events([1, 2, 3], [1, 2, 3], [np.nan, np.nan, 3])
    )
    assert_events_equal(
        detector.events_,
        make_events([1, 2, 3, 5], [1, 2, 3, 5], [np.nan, np.nan, 2, np.nan]),
    )
    detector.reset_stream()
    assert_events_equal(detector.events_, make_events([], []))
    np.testing.assert_array_equal(snapshot["position"], [1, 2, 3])


def test_event_log_checkpoint_keeps_array_and_resumes():
    detector = _MarkerDetector()
    detector.update(np.ones(3))
    detector.update(1.0)

    restored = pickle.loads(pickle.dumps(detector))
    np.testing.assert_array_equal(restored.events_["position"], [1, 2, 3])
    block = np.array([1.0, 0.0, 1.0])
    assert_events_equal(detector.update(block), restored.update(block))
    assert_events_equal(detector.events_, restored.events_)
    state = detector.__getstate__()
    assert_events_equal(state["events_"], detector.events_)


def test_event_log_replay_includes_final_events():
    class FinalMarker(_MarkerDetector):
        def _finish_stream(self):
            last = self.n_seen_ - 1
            return make_events([last], [last])

    detector = FinalMarker()
    detector.update(np.ones(3))
    detector.update(1.0)
    np.testing.assert_array_equal(detector.predict(np.array([1, 1, 1, 0])), [1, 2, 3])
    assert detector.n_seen_ == 4
    np.testing.assert_array_equal(detector.events_["position"], [1, 2, 3])


class _ScriptedDetector(BaseOnlineSegmenter):
    """Return the given events for a block, whatever the data."""

    _tags = {"fit_is_empty": False, "capability:multivariate": True}
    script = make_events([4], [8])

    def __init__(self, *, axis=0):
        super().__init__(axis=axis)

    def _update(self, X):
        return self.script


@pytest.mark.parametrize(
    ("events", "error", "message"),
    [
        pytest.param([], TypeError, "EVENT_DTYPE", id="list"),
        pytest.param(np.zeros(1), TypeError, "EVENT_DTYPE", id="dtype"),
        pytest.param(
            make_events([7], [12]).reshape(1, 1), TypeError, "1D", id="two-dimensional"
        ),
        pytest.param(make_events([0], [11]), RuntimeError, "contract", id="origin"),
        pytest.param(make_events([13], [12]), RuntimeError, "contract", id="ahead"),
        pytest.param(make_events([7], [9]), RuntimeError, "contract", id="past-block"),
        pytest.param(make_events([7], [20]), RuntimeError, "contract", id="future"),
        pytest.param(make_events([4], [12]), RuntimeError, "contract", id="repeated"),
        pytest.param(
            make_events([7, 7], [12, 14]), RuntimeError, "contract", id="duplicates"
        ),
        pytest.param(
            make_events([7, 8], [14, 13]), RuntimeError, "contract", id="time-order"
        ),
    ],
)
def test_broken_contract_is_reported(monkeypatch, events, error, message):
    """The second block covers the points 10 to 19; the log holds ``(4, 8)``."""
    X = np.zeros(10)
    detector = _ScriptedDetector().fit(X)
    detector.update(X)
    monkeypatch.setattr(_ScriptedDetector, "script", events)
    with pytest.raises(error, match=message):
        detector.update(X)
    # The refused events leave no trace in the stream.
    assert detector.n_seen_ == 10
    assert detector.events_.tolist()[0][:2] == (4, 8)
    assert detector.events_.size == 1


def test_final_events_follow_the_contract(monkeypatch):
    X = np.zeros(10)
    detector = _ScriptedDetector().fit(X)
    monkeypatch.setattr(
        _ScriptedDetector, "_finish_stream", lambda self: make_events([5], [7])
    )
    with pytest.raises(RuntimeError, match="online contract"):
        detector.predict(X)
    assert detector.n_seen_ == detector.events_.size == 0


@pytest.mark.parametrize("axis", [0, 1])
def test_stream_has_the_channels_of_fit(axis):
    X = np.zeros((10, 2) if axis == 0 else (2, 10))
    detector = _ScriptedDetector(axis=axis).fit(X)
    with pytest.raises(
        ValueError, match=r"fitted on 2 channel\(s\), got a stream of 1"
    ):
        detector.update(np.zeros(10))
    assert detector.n_seen_ == detector.events_.size == 0
    assert detector.update(X)["detection_time"].tolist() == [8]


def test_events_need_one_detection_time_per_position():
    with pytest.raises(ValueError, match="same length"):
        make_events([3, 5], [4])


def test_online_tags():
    det = ToyCUSUMDetector()
    assert det.get_tag("capability:online") is True
    assert det.get_tag("capability:semi_supervised") is False
    assert algorithms.PeltDetector().get_tag("capability:online") is False
