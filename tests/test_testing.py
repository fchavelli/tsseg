# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the reusable checks with working and deliberately broken estimators."""

from itertools import cycle

import numpy as np
import pytest
from sklearn.utils.validation import check_is_fitted

from tsseg.algorithms import DynpDetector, GridCPDetector, NEWMADetector, PeltDetector
from tsseg.algorithms.base import BaseSegmenter
from tsseg.algorithms.base_online import BaseOnlineSegmenter, make_events
from tsseg.testing import check_segmenter


class _ThresholdStates(BaseSegmenter):
    _tags = {
        "fit_is_empty": False,
        "returns_dense": False,
        "capability:multivariate": True,
    }

    def __init__(self, *, weights=None, axis=0):
        self.weights = weights
        super().__init__(axis=axis)

    def _fit(self, X, y):
        self.threshold_ = X[:, 0].mean()

    def _predict(self, X):
        return (X[:, 0] > self.threshold_).astype(int)


class _GuidedStates(_ThresholdStates):
    _tags = {"requires_y": True}

    def _fit(self, X, y):
        self.threshold_ = X[y == 0, 0].mean()


class _JumpStream(BaseOnlineSegmenter):
    _stream_attributes = ("_previous",)
    _tags = {"capability:multivariate": True}

    def __init__(self, *, axis=0):
        super().__init__(axis=axis)

    def _init_stream(self):
        self._previous = None

    def _update(self, X):
        positions = []
        for i, x in enumerate(X[:, 0], start=self.n_seen_):
            if self._previous is not None and abs(x - self._previous) >= 2:
                positions.append(i)
            self._previous = x
        return make_events(positions, positions)


SMALL_STREAM = np.array([-1.0, -1, 2, 2, -2, -2, 2, 2])


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("dtype", ["float16", ">f8"])
def test_fitted_multivariate_states_and_changed_series(axis, dtype):
    X = np.column_stack((SMALL_STREAM, 2 * SMALL_STREAM)).astype(dtype)
    X = X if axis == 0 else X.T
    test = X[:5] if axis == 0 else X[:, :5]
    X.flags.writeable = False
    y = np.repeat([0, 1], 4)
    segmenter = _GuidedStates(axis=axis).fit(X, y)
    expected_threshold = segmenter.threshold_
    original_prediction = segmenter.predict(X)

    assert check_segmenter(segmenter, X, y, X_predict=test) is None

    check_is_fitted(segmenter)
    assert segmenter.threshold_ == expected_threshold
    np.testing.assert_array_equal(segmenter.predict(X), original_prediction)
    np.testing.assert_array_equal(y, np.repeat([0, 1], 4))


@pytest.mark.slow
@pytest.mark.parametrize(
    "segmenter",
    [
        PeltDetector(jump=1, min_size=2, backend="python"),
        DynpDetector(n_cps=2, jump=1, min_size=2, backend="python"),
        GridCPDetector(n_calibration=24, threshold=1.5),
        NEWMADetector(window_size=16, n_features=12, random_state=2),
    ],
)
def test_builtin_detectors(segmenter):
    X = np.tile(np.repeat([0.0, 3.0, -3.0], 40), 2)
    X += np.random.default_rng(8).normal(scale=0.3, size=X.size)
    check_segmenter(segmenter, X, X_predict=X[14:-9])
    assert not segmenter.is_fitted
    if isinstance(segmenter, BaseOnlineSegmenter):
        assert segmenter.n_seen_ == 0 and segmenter.events_.size == 0


def test_events_with_missing_scores_and_time_axis_one():
    X = np.stack([SMALL_STREAM, -SMALL_STREAM])
    segmenter = _JumpStream(axis=1)
    segmenter.update(X[:, :3])
    original_events = segmenter.events_.copy()

    check_segmenter(segmenter, X)

    assert segmenter.n_seen_ == 3
    np.testing.assert_array_equal(
        segmenter.events_["position"], original_events["position"]
    )


class _FinishEvent(_JumpStream):
    def _finish_stream(self):
        stop = self.n_seen_ - 1
        return make_events([stop], [stop])


def test_offline_finalization_can_add_events():
    X = np.zeros(8)
    segmenter = _FinishEvent()
    assert segmenter.update(X).size == 0
    np.testing.assert_array_equal(segmenter.predict(X), [7])
    check_segmenter(segmenter, X)


class _CopiesConstructorParameter(_ThresholdStates):
    def __init__(self, *, weights=(1,), axis=0):
        super().__init__(weights=list(weights), axis=axis)


class _MutatesParameter(_ThresholdStates):
    def _fit(self, X, y):
        super()._fit(X, y)
        self.weights.append(2)


class _MutatesTrainingSeries(_ThresholdStates):
    def _fit(self, X, y):
        X[0, 0] = 99
        super()._fit(X, y)


class _BadBoundaries(_ThresholdStates):
    _tags = {"returns_dense": True}

    def _predict(self, X):
        return np.array([3, 2], dtype=np.uint64)


class _CachesFitLabels(_ThresholdStates):
    def _fit(self, X, y):
        super()._fit(X, y)
        self.labels_ = super()._predict(X)

    def _predict(self, X):
        return self.labels_


class _IgnoresAxisOverride(_ThresholdStates):
    def fit_predict(self, X, y=None, axis=None):
        return super().fit_predict(X, y)


class _LosesFittedFlag(_ThresholdStates):
    def __getstate__(self):
        return dict(super().__getstate__(), is_fitted=False)


@pytest.mark.parametrize(
    ("segmenter", "error", "message"),
    [
        (_CopiesConstructorParameter(), RuntimeError, "constructor"),
        (
            _MutatesParameter(weights=[1]),
            AssertionError,
            "fit changed the estimator parameters",
        ),
        (_MutatesTrainingSeries(), AssertionError, "mutated X"),
        (_BadBoundaries(), AssertionError, "strictly increasing internal indices"),
        (_CachesFitLabels(), AssertionError, "one state per point"),
        (_IgnoresAxisOverride(), AssertionError, "one state per point"),
        (_LosesFittedFlag(), AssertionError, "is_fitted should be True"),
    ],
)
def test_reports_broken_offline_contracts(segmenter, error, message):
    X = np.column_stack((SMALL_STREAM, 2 * SMALL_STREAM))
    with pytest.raises(error, match=message):
        check_segmenter(segmenter, X, X_predict=X[:-2])
    np.testing.assert_array_equal(X[:, 0], SMALL_STREAM)
    if isinstance(segmenter, _MutatesParameter):
        assert segmenter.weights == [1]


class _BlockDependent(_JumpStream):
    def _update(self, X):
        self._previous = None
        return super()._update(X)


class _LosesCheckpoint(_JumpStream):
    def __getstate__(self):
        return dict(super().__getstate__(), _previous=None)


class _ReturnsLiveLog(_JumpStream):
    def update(self, X, axis=None):
        super().update(X, axis=axis)
        return self.events_


class _CalibratedStream(_JumpStream):
    """An online detector that needs ``fit`` before ``update`` and ``predict``."""

    _tags = {"fit_is_empty": False}

    def _fit(self, X, y):
        self.scale_ = np.ptp(X)


class _StreamsBeforeFit(_CalibratedStream):
    def update(self, X, axis=None):
        return X if not self.is_fitted else super().update(X, axis=axis)


def test_online_detector_that_needs_fit():
    check_segmenter(_CalibratedStream(), SMALL_STREAM)
    with pytest.raises(AssertionError, match="NotFittedError not raised"):
        check_segmenter(_StreamsBeforeFit(), SMALL_STREAM)


class _MiscountsPoints(_JumpStream):
    def update(self, X, axis=None):
        events = super().update(X, axis=axis)
        self.n_seen_ += 1
        return events


class _ReturnsPositions(_JumpStream):
    def update(self, X, axis=None):
        return super().update(X, axis=axis)["position"]


class _AlarmsBeforeTheChange(_JumpStream):
    """Bypass the checks of the base class with an alarm that comes too early."""

    def update(self, X, axis=None):
        events = super().update(X, axis=axis)
        events["detection_time"] -= 1
        return events


class _AlarmsAfterTheBlock(_JumpStream):
    def update(self, X, axis=None):
        events = super().update(X, axis=axis)
        events["detection_time"] += len(X)
        return events


class _PredictUsesTheStream(_JumpStream):
    def predict(self, X, axis=None):
        prediction = super().predict(X, axis=axis)
        if self.n_seen_:
            self.n_seen_ += 1
        return prediction


@pytest.mark.parametrize(
    ("segmenter", "message"),
    [
        (_MiscountsPoints(), "did not count all time points"),
        (_ReturnsPositions(), "one-dimensional EVENT_DTYPE array"),
        (_AlarmsBeforeTheChange(), "invalid positions or detection times"),
        (_AlarmsAfterTheBlock(), "invalid positions or detection times"),
        (_PredictUsesTheStream(), "predict changed the live stream position"),
        (_BlockDependent(), "events depend on chunking or reset"),
        (_LosesCheckpoint(), "pickle changed the continuation"),
        (_ReturnsLiveLog(), "share memory with the event log"),
    ],
)
def test_reports_broken_stream_contracts(segmenter, message):
    with pytest.raises(AssertionError, match=message):
        check_segmenter(segmenter, SMALL_STREAM)


class _UnpicklableNondeterministic(_ThresholdStates):
    _tags = {"cant_pickle": True, "non_deterministic": True}

    def _fit(self, X, y):
        self.value_ = 0

    def _predict(self, X):
        self.value_ += 1
        return np.full(X.shape[0], self.value_, dtype=int)

    def __getstate__(self):
        raise TypeError("cannot serialize fitted resources")


class _UnpicklableNondeterministicStream(_JumpStream):
    """Shift the events of a stream by 0 or 1; two streams in a row may agree."""

    _tags = {"cant_pickle": True, "non_deterministic": True}
    _draws = cycle([0, 0, 1, 1])

    def _init_stream(self):
        super()._init_stream()
        self._shift = next(self._draws)

    def _update(self, X):
        events = super()._update(X)
        events["position"] -= self._shift
        return events

    def __getstate__(self):
        raise TypeError("cannot serialize the stream")


def test_declared_capability_exceptions():
    check_segmenter(
        _UnpicklableNondeterministic(), SMALL_STREAM, X_predict=SMALL_STREAM[:3]
    )
    check_segmenter(_UnpicklableNondeterministicStream(), SMALL_STREAM)


@pytest.mark.parametrize("X", [np.empty(0), np.zeros((1, 1, 1)), np.array(["x"])])
def test_rejects_invalid_fixture(X):
    with pytest.raises(ValueError, match="X must"):
        check_segmenter(_ThresholdStates(), X)
    with pytest.raises(ValueError, match="X_predict must"):
        check_segmenter(_ThresholdStates(), SMALL_STREAM, X_predict=X)


def test_rejects_other_objects():
    with pytest.raises(TypeError, match="X must be a NumPy array"):
        check_segmenter(_ThresholdStates(), SMALL_STREAM.tolist())
    with pytest.raises(TypeError, match="instance of BaseSegmenter"):
        check_segmenter(_ThresholdStates, SMALL_STREAM)
