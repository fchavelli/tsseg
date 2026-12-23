# SPDX-License-Identifier: AGPL-3.0-only
"""Contract checks for TSSEG-compatible estimators."""

from __future__ import annotations

import pickle
from copy import deepcopy
from typing import Any, TypeVar

import numpy as np
from joblib import hash as parameter_hash
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from .algorithms.base import BaseSegmenter
from .algorithms.base_online import EVENT_DTYPE, BaseOnlineSegmenter

__all__ = ["check_segmenter"]

_SegmenterT = TypeVar("_SegmenterT", bound=BaseSegmenter)


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _copy_series(X: Any, name: str) -> np.ndarray:
    if not isinstance(X, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if X.ndim not in (1, 2) or X.size == 0:
        raise ValueError(f"{name} must be a nonempty one- or two-dimensional series")
    if not (np.issubdtype(X.dtype, np.integer) or np.issubdtype(X.dtype, np.floating)):
        raise ValueError(f"{name} must have an integer or floating-point dtype")
    # Exercise strided inputs while giving the checker its own buffer.
    copy: np.ndarray = np.empty((*X.shape, 2), dtype=X.dtype)[..., 0]
    copy[...] = X
    return copy


def _check_fitted(segmenter: BaseSegmenter, expected: bool) -> None:
    _require(segmenter.is_fitted is expected, f"is_fitted should be {expected}")
    if expected:
        check_is_fitted(segmenter)
        _require(
            isinstance(segmenter.get_fitted_params(deep=False), dict),
            "get_fitted_params must return a dict after fit",
        )
    else:
        with np.testing.assert_raises(NotFittedError):
            check_is_fitted(segmenter)
        with np.testing.assert_raises(NotFittedError):
            segmenter.get_fitted_params(deep=False)


def _check_prediction(
    segmenter: BaseSegmenter, prediction: np.ndarray, n_points: int
) -> None:
    _require(
        isinstance(prediction, np.ndarray)
        and prediction.ndim == 1
        and np.issubdtype(prediction.dtype, np.integer),
        "predict must return a one-dimensional integer array",
    )
    if segmenter.get_tag("returns_dense"):
        _require(
            np.all((prediction > 0) & (prediction < n_points))
            and np.all(prediction[1:] > prediction[:-1]),
            "change points must be strictly increasing internal indices",
        )
    else:
        _require(prediction.size == n_points, "predict must return one state per point")


def _assert_events_equal(
    actual: np.ndarray, expected: np.ndarray, message: str
) -> None:
    _require(actual.dtype == expected.dtype == EVENT_DTYPE, message)
    assert EVENT_DTYPE.names is not None  # structured dtype
    for field in EVENT_DTYPE.names:
        np.testing.assert_array_equal(actual[field], expected[field], err_msg=message)


def _check_update(segmenter: BaseOnlineSegmenter, X: np.ndarray) -> np.ndarray:
    start = segmenter.n_seen_
    stop = start + X.shape[segmenter.axis if X.ndim == 2 else 0]
    previous = segmenter.events_.copy()
    events = segmenter.update(X)
    _require(segmenter.n_seen_ == stop, "update did not count all time points")
    _require(
        isinstance(events, np.ndarray)
        and events.ndim == 1
        and events.dtype == EVENT_DTYPE,
        "update must return a one-dimensional EVENT_DTYPE array",
    )
    positions, times = events["position"], events["detection_time"]
    last_position = previous["position"][-1] if previous.size else 0
    _require(
        np.all((positions > last_position) & (positions <= times))
        and np.all((times >= start) & (times < stop))
        and np.all(positions[1:] > positions[:-1])
        and np.all(times[1:] >= times[:-1]),
        "update emitted invalid positions or detection times",
    )
    _assert_events_equal(
        segmenter.events_,
        np.concatenate((previous, events)),
        "update changed the event log",
    )
    _require(
        not np.shares_memory(events, segmenter.events_),
        "update returned events that share memory with the event log",
    )
    return events.copy()


def _restore(segmenter: _SegmenterT) -> _SegmenterT:
    restored: _SegmenterT = pickle.loads(pickle.dumps(segmenter))
    _require(type(restored) is type(segmenter), "pickle changed the estimator type")
    _require(
        parameter_hash(restored.get_params(deep=False))
        == parameter_hash(segmenter.get_params(deep=False)),
        "pickle changed the estimator parameters",
    )
    _check_fitted(restored, True)
    return restored


def _check_stream(
    segmenter: BaseOnlineSegmenter,
    X: np.ndarray,
    n_points: int,
    expected: np.ndarray,
    deterministic: bool,
    can_pickle: bool,
) -> None:
    axis = segmenter.axis if X.ndim == 2 else 0
    first, second = np.split(X, [(n_points + 1) // 2], axis=axis)
    prefix = _check_update(segmenter, first)
    seen = segmenter.n_seen_
    prediction = segmenter.predict(X)
    _check_prediction(segmenter, prediction, n_points)
    if deterministic:
        np.testing.assert_array_equal(
            prediction, expected, err_msg="live state changed predict"
        )
    _require(segmenter.n_seen_ == seen, "predict changed the live stream position")
    _assert_events_equal(
        segmenter.events_, prefix, "predict changed the live event log"
    )

    restored = _restore(segmenter) if can_pickle else None
    tail = _check_update(segmenter, second)
    if restored is not None:
        _require(restored.n_seen_ == seen, "pickle changed the live stream position")
        _assert_events_equal(
            restored.events_, prefix, "pickle changed the live event log"
        )
        _assert_events_equal(
            _check_update(restored, second), tail, "pickle changed the continuation"
        )

    _require(segmenter.reset_stream() is segmenter, "reset_stream must return self")
    _check_fitted(segmenter, True)
    _require(
        segmenter.n_seen_ == 0 and segmenter.events_.size == 0,
        "reset_stream kept live state",
    )
    whole = _check_update(segmenter, X)
    if deterministic:
        _assert_events_equal(
            np.concatenate((prefix, tail)), whole, "events depend on chunking or reset"
        )


def check_segmenter(
    segmenter: BaseSegmenter,
    X: np.ndarray,
    y: Any | None = None,
    *,
    X_predict: np.ndarray | None = None,
) -> None:
    """Check the estimator contract on small, representative time series.

    Checks run on fresh clones and private input copies. They exercise
    scikit-learn cloning and fitted status, parameter preservation, TSSEG
    prediction shape and time axes, reproducibility, and pickle round-trips.
    Online checks also exercise event timing, chunked replay, stream reset,
    and continuation from a pickled checkpoint.

    ``fit_is_empty`` allows prediction before fit. ``non_deterministic``
    exempts comparisons across independent predictions and stream replays.
    Pickled online checkpoints still need to continue identically.
    ``cant_pickle`` exempts serialization checks. The supplied series determine
    which input regimes and emitted events are exercised.

    Parameters
    ----------
    segmenter : BaseSegmenter
        Configured estimator. Choose its parameters, dependencies and random
        seed as you would for the series under test.
    X : np.ndarray
        Nonempty numeric series of rank one or two for fitting and prediction.
        For rank two, use the time axis configured on ``segmenter``. Supply
        enough points to exercise the detector's fit and warm-up.
    y : array-like or None, default=None
        Optional targets to pass to ``fit`` and ``fit_predict``. Set any
        required guidance parameters on ``segmenter`` before calling.
    X_predict : np.ndarray or None, default=None
        Optional second series in the same axis convention, for prediction
        after fitting on ``X``. A different length can expose predictions
        that incorrectly reuse the fit series. Online checks replay this
        series when supplied.

    Raises
    ------
    AssertionError
        A checked contract is violated. Estimator exceptions also propagate.
    """
    if not isinstance(segmenter, BaseSegmenter):
        raise TypeError("segmenter must be an instance of BaseSegmenter")
    training = _copy_series(X, "X")
    test = training if X_predict is None else _copy_series(X_predict, "X_predict")
    axis = segmenter.axis
    n_training = training.shape[axis if training.ndim == 2 else 0]
    n_test = test.shape[axis if test.ndim == 2 else 0]

    fitted = clone(segmenter)
    _require(
        fitted is not segmenter and type(fitted) is type(segmenter),
        "clone must return a fresh estimator of the same type",
    )
    _check_fitted(fitted, False)
    params = fitted.get_params(deep=False)
    _require(isinstance(params, dict), "get_params must return a dict")
    original_params = parameter_hash(params)
    _require(fitted.set_params(**params) is fitted, "set_params must return self")
    _require(
        parameter_hash(fitted.get_params(deep=False)) == original_params,
        "set_params changed the supplied parameters",
    )

    online = isinstance(fitted, BaseOnlineSegmenter)
    if fitted.get_tag("fit_is_empty"):
        _check_prediction(fitted, fitted.predict(training), n_training)
        _check_fitted(fitted, False)
    else:
        with np.testing.assert_raises(NotFittedError):
            fitted.predict(training)
        if online:
            with np.testing.assert_raises(NotFittedError):
                fitted.update(training)

    _require(fitted.fit(training, deepcopy(y)) is fitted, "fit must return self")
    _require(
        parameter_hash(fitted.get_params(deep=False)) == original_params,
        "fit changed the estimator parameters",
    )
    np.testing.assert_array_equal(training, X, err_msg="fit or predict mutated X")
    _check_fitted(fitted, True)
    training.flags.writeable = test.flags.writeable = False

    deterministic = not fitted.get_tag("non_deterministic")
    expected = fitted.predict(training)
    _check_prediction(fitted, expected, n_training)
    expected = expected.copy()
    # Fit on the same series with the other time axis and a fresh estimator.
    replay = segmenter.clone()
    _require(
        replay is not segmenter and type(replay) is type(segmenter),
        "TSSEG clone must return a fresh estimator of the same type",
    )
    _check_fitted(replay, False)
    repeated = replay.fit_predict(training.T, deepcopy(y), axis=1 - axis)
    _check_prediction(replay, repeated, n_training)
    _check_fitted(replay, True)
    if deterministic:
        np.testing.assert_array_equal(
            repeated, expected, err_msg="fit_predict or axis parity"
        )

    if X_predict is not None:
        expected = fitted.predict(test)
        _check_prediction(fitted, expected, n_test)
        expected = expected.copy()

    can_pickle = not fitted.get_tag("cant_pickle")
    if online:
        _check_stream(fitted, test, n_test, expected, deterministic, can_pickle)
    elif can_pickle:
        restored = _restore(fitted)
        prediction = restored.predict(test)
        _check_prediction(restored, prediction, n_test)
        if deterministic:
            np.testing.assert_array_equal(
                prediction, expected, err_msg="pickle changed predict"
            )

    with np.testing.assert_raises(ValueError):
        fitted.predict(np.zeros((2, 2, 2)))
    np.testing.assert_array_equal(training, X, err_msg="predict or update mutated X")
    if X_predict is not None:
        np.testing.assert_array_equal(
            test, X_predict, err_msg="predict or update mutated X_predict"
        )
    _require(fitted.reset() is fitted, "reset must return self")
    _check_fitted(fitted, False)
