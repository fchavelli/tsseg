# SPDX-License-Identifier: AGPL-3.0-only
"""Fitted-state agreement independent of diagnostic trailing-underscore fields."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from sklearn.base import clone as sklearn_clone
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from tsseg.algorithms.base import BaseSegmenter
from tsseg.algorithms.base_online import BaseOnlineSegmenter, make_events
from tsseg.algorithms.param_schema import Closed, Interval, ParamDef


class _FittedSegmenter(BaseSegmenter):
    _tags = {"fit_is_empty": False, "capability:multivariate": True}
    _parameter_schema = {"window": ParamDef(Interval(int, 1, None, Closed.LEFT))}

    def __init__(self, *, fail=False, window=2, axis=0):
        self.fail = fail
        self.window = window
        super().__init__(axis=axis)

    def _fit(self, X, y=None):
        self.mean_ = X.mean(axis=0)
        if self.fail:
            raise RuntimeError("inference failed after allocating diagnostics")
        return self

    def _predict(self, X):
        return np.flatnonzero(np.diff(X[:, 0] > self.mean_[0])) + 1


class _StatelessSegmenter(_FittedSegmenter):
    _tags = {"fit_is_empty": True}

    def _predict(self, X):
        return np.flatnonzero(np.diff(X[:, 0] > X[:, 0].mean())) + 1


class _RequiresYSegmenter(_FittedSegmenter):
    _tags = {"requires_y": True}


class _CalibratedOnlineSegmenter(BaseOnlineSegmenter):
    _tags = {"fit_is_empty": False, "capability:multivariate": True}
    _stream_attributes = ("_above",)

    def __init__(self, *, fail=False, axis=0):
        self.fail = fail
        super().__init__(axis=axis)

    def _fit(self, X, y=None):
        self.mean_ = X.mean(axis=0)
        if self.fail:
            raise RuntimeError("calibration failed")
        return self

    def _init_stream(self):
        self._above = False

    def _update(self, X):
        positions = []
        for i, value in enumerate(X[:, 0]):
            t = self.n_seen_ + i
            above = value > self.mean_[0]
            if t > 0 and above and not self._above:
                positions.append(t)
            self._above = above
        return make_events(positions, positions, np.ones(len(positions)))


class _UncalibratedOnlineSegmenter(_CalibratedOnlineSegmenter):
    _tags = {"fit_is_empty": True}

    def _init_stream(self):
        super()._init_stream()
        self.mean_ = np.zeros(self.n_channels_)


def _assert_fitted(est, expected):
    assert est.is_fitted is expected
    if expected:
        assert check_is_fitted(est) is None
        assert est._check_is_fitted() is None
        assert isinstance(est.get_fitted_params(), dict)
    else:
        for check in (
            check_is_fitted,
            lambda obj: obj._check_is_fitted(),
            lambda obj: obj.get_fitted_params(),
        ):
            with pytest.raises(NotFittedError):
                check(est)


@pytest.fixture(params=[0, 1], ids=["time-rows", "time-columns"])
def series(request):
    values = np.column_stack([np.tile([-2.0, -1.0, 2.0, 3.0], 5), np.arange(20.0)])
    return request.param, values if request.param == 0 else values.T


@pytest.mark.parametrize(
    "cls",
    [
        _FittedSegmenter,
        _StatelessSegmenter,
        _CalibratedOnlineSegmenter,
        _UncalibratedOnlineSegmenter,
    ],
)
def test_fresh_fit_reset_clone_and_pickle_agree(cls, series):
    axis, X = series
    est = cls(axis=axis)
    assert est.metadata_ == {}  # Kept for constructor/reset compatibility.
    _assert_fitted(est, False)
    _assert_fitted(pickle.loads(pickle.dumps(est)), False)
    assert est.fit(X) is est
    _assert_fitted(est, True)
    prediction = est.predict(X)
    restored = pickle.loads(pickle.dumps(est))
    _assert_fitted(restored, True)
    np.testing.assert_array_equal(restored.predict(X), prediction)
    changed = X + 20
    np.testing.assert_array_equal(restored.predict(changed), est.predict(changed))
    for clone in (est.clone(), sklearn_clone(est)):
        _assert_fitted(clone, False)
        clone.fit(X)
        _assert_fitted(clone, True)
        np.testing.assert_array_equal(clone.predict(X), prediction)
    est.reset()
    assert est.metadata_ == {}
    _assert_fitted(est, False)
    _assert_fitted(pickle.loads(pickle.dumps(est)), False)
    est.fit(X)
    _assert_fitted(est, True)


@pytest.mark.parametrize("previous_fit", [False, True])
@pytest.mark.parametrize("failure", ["input", "schema", "y", "inference"])
def test_failed_fit_does_not_promote_partial_diagnostics(series, previous_fit, failure):
    axis, X = series
    est = _FittedSegmenter(axis=axis)
    if previous_fit:
        est.fit(X)
    if failure == "input":
        X = np.array(["invalid"])
        match, error, kwargs = "dtype", ValueError, {}
    elif failure == "schema":
        est.set_params(window=0)
        match, error, kwargs = "parameter validation", ValueError, {}
    elif failure == "y":
        match, error, kwargs = "1D", ValueError, {"y": np.zeros((20, 2))}
    else:
        est.set_params(fail=True)
        match, error, kwargs = "inference failed", RuntimeError, {}
    with pytest.raises(error, match=match):
        est.fit(X, **kwargs)
    _assert_fitted(est, False)
    _assert_fitted(pickle.loads(pickle.dumps(est)), False)
    with pytest.raises(NotFittedError):
        est.predict(X)


def test_rejected_missing_y_preserves_existing_state(series):
    """The existing pre-reset requires_y check does not modify an old fit."""
    axis, X = series
    est = _RequiresYSegmenter(axis=axis)
    with pytest.raises(ValueError, match="requires_y"):
        est.fit(X)
    _assert_fitted(est, False)
    est.fit(X, y=np.zeros(20))
    expected = est.predict(X)
    with pytest.raises(ValueError, match="requires_y"):
        est.fit(X)
    _assert_fitted(est, True)
    np.testing.assert_array_equal(est.predict(X), expected)


def test_retained_diagnostics_are_not_proof_of_fit(series):
    axis, X = series
    est = _FittedSegmenter(axis=axis).fit(X)
    est.reset(keep="mean_")
    assert hasattr(est, "mean_")
    _assert_fitted(est, False)
    # Explicit attribute queries retain scikit-learn's documented semantics.
    assert check_is_fitted(est, attributes="mean_") is None
    with pytest.raises(NotFittedError):
        check_is_fitted(est, attributes="absent_")


def test_stateless_predict_before_fit_does_not_promote_fit(series):
    axis, X = series
    est = _StatelessSegmenter(axis=axis)
    expected = est.predict(X)
    assert est.metadata_["n_channels"] == 2
    _assert_fitted(est, False)
    np.testing.assert_array_equal(est.fit_predict(X), expected)
    _assert_fitted(est, True)
    est.reset()
    np.testing.assert_array_equal(est.predict(X), expected)
    _assert_fitted(est, False)


def test_online_update_before_fit_and_resume(series):
    axis, X = series
    first = X[:10] if axis == 0 else X[:, :10]
    second = X[10:] if axis == 0 else X[:, 10:]
    for fitted in (False, True):
        est = _UncalibratedOnlineSegmenter(axis=axis)
        if fitted:
            est.fit(X)
        _assert_fitted(est, fitted)
        est.update(first)
        _assert_fitted(est, fitted)
        restored = pickle.loads(pickle.dumps(est))
        _assert_fitted(restored, fitted)
        np.testing.assert_array_equal(est.update(second), restored.update(second))
        np.testing.assert_array_equal(est.events_, restored.events_)
        assert est.n_seen_ == restored.n_seen_ == 20
        est.reset_stream()
        _assert_fitted(est, fitted)
        assert est.n_seen_ == 0
        est.reset()
        _assert_fitted(est, False)
        est.update(X)
        _assert_fitted(est, False)


def test_calibrated_online_fit_failure_reset_stream_and_resume(series):
    axis, X = series
    est = _CalibratedOnlineSegmenter(axis=axis)
    for method in (est.update, est.predict):
        with pytest.raises(NotFittedError):
            method(X)
    est.fit(X)
    est.update(X)
    expected = est.events_.copy()
    assert len(expected) > 0
    est.reset_stream()
    _assert_fitted(est, True)
    restored = pickle.loads(pickle.dumps(est))
    np.testing.assert_array_equal(restored.update(X), expected)
    est.set_params(fail=True)
    with pytest.raises(RuntimeError, match="calibration failed"):
        est.fit(X)
    assert est.n_seen_ == 0
    assert hasattr(est, "mean_")
    _assert_fitted(est, False)
    _assert_fitted(pickle.loads(pickle.dumps(est)), False)


def test_legacy_state_without_fit_flag_does_not_use_diagnostics(series):
    axis, X = series
    est = _FittedSegmenter(axis=axis).fit(X)
    del est.is_fitted
    with pytest.raises(NotFittedError):
        check_is_fitted(est)
    with pytest.raises(NotFittedError):
        est._check_is_fitted()
