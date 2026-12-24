# SPDX-License-Identifier: AGPL-3.0-only
"""Ruptures wrappers preserve cost parameters for scikit-learn cloning."""

from __future__ import annotations

import pickle

import joblib
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tsseg.algorithms import (
    BinSegDetector,
    BottomUpDetector,
    DynpDetector,
    PeltDetector,
    WindowDetector,
)
from tsseg.algorithms.ruptures.detection import Binseg, BottomUp, Dynp, Pelt, Window

DETECTORS = [
    PeltDetector,
    BinSegDetector,
    BottomUpDetector,
    DynpDetector,
    WindowDetector,
]
COST_PARAMS = [None, {}, {"gamma": 0.3}]


def _make(cls, **kwargs):
    params = {"model": "rbf", "jump": 2, "backend": "python"}
    params.update({"penalty": 2.0} if cls is PeltDetector else {"n_cps": 2})
    if cls is WindowDetector:
        params["width"] = 20
    params.update(kwargs)
    return cls(**params)


def _signal(split=40):
    X = np.random.default_rng(18).normal(0, 0.2, (120, 2))
    X[split:80] += [4.0, -3.0]
    return X


@pytest.mark.parametrize("cls", DETECTORS)
@pytest.mark.parametrize("cost_params", COST_PARAMS)
def test_sklearn_clone_preserves_cost_parameters(cls, cost_params):
    detector = _make(cls, cost_params=cost_params)
    copied = clone(detector)
    assert type(copied) is cls
    assert not copied.is_fitted
    assert joblib.hash(copied.get_params()) == joblib.hash(detector.get_params())
    assert detector.cost_params is cost_params
    if cost_params is not None:
        assert copied.cost_params is not cost_params


@pytest.mark.slow
@pytest.mark.parametrize("cls", DETECTORS)
@pytest.mark.parametrize("cost_params", COST_PARAMS)
def test_nested_pipeline_can_clone_fit_and_predict(cls, cost_params):
    detector = _make(cls)
    pipeline = Pipeline(
        [("scale", StandardScaler()), ("segment", Pipeline([("detector", detector)]))]
    )
    pipeline.set_params(segment__detector__cost_params=cost_params)
    copied = clone(pipeline)
    X = _signal()
    copied.fit(X)
    expected = _make(cls, cost_params=cost_params).fit_predict(
        StandardScaler().fit_transform(X)
    )
    np.testing.assert_array_equal(copied.predict(X), expected)
    assert not detector.is_fitted
    assert detector.cost_params is cost_params
    assert joblib.hash(clone(copied).get_params()) == joblib.hash(pipeline.get_params())


@pytest.mark.parametrize("cls", DETECTORS)
def test_set_params_refit_and_reset_keep_the_supplied_objects(cls):
    detector = _make(cls, cost_params={"gamma": 0.1}).fit(_signal())
    for cost_params in [{"gamma": 0.7}, {}, None]:
        assert detector.set_params(cost_params=cost_params) is detector
        assert detector.get_params()["cost_params"] is cost_params
        expected = _make(cls, cost_params=cost_params).fit_predict(_signal())
        np.testing.assert_array_equal(detector.fit_predict(_signal()), expected)
        assert detector.cost_params is cost_params
        detector.reset()
        assert not detector.is_fitted
        assert detector.cost_params is cost_params
        clone(detector)


@pytest.mark.parametrize("cls", DETECTORS)
@pytest.mark.parametrize("make_clone", [clone, lambda detector: detector.clone()])
def test_cloned_cost_parameters_and_fitted_cost_are_independent(cls, make_clone):
    params = {"gamma": 0.3}
    original = _make(cls, cost_params=params).fit(_signal())
    expected = original.predict(_signal()).copy()
    copied = make_clone(original)
    copied.cost_params["gamma"] = 0.9
    copied.fit_predict(_signal(60))
    assert params == {"gamma": 0.3}
    assert original.cost_params is params
    assert copied._estimator.cost is not original._estimator.cost
    assert copied._estimator.cost.gamma == 0.9
    assert original._estimator.cost.gamma == 0.3
    np.testing.assert_array_equal(original.predict(_signal()), expected)


@pytest.mark.slow
@pytest.mark.parametrize("cls", DETECTORS)
@pytest.mark.parametrize("cost_params", COST_PARAMS)
@pytest.mark.parametrize("backend", ["python", "auto"])
def test_cost_parameters_match_vendored_solver_and_survive_pickle(
    cls, cost_params, backend
):
    X = _signal()
    options = {"model": "rbf", "jump": 2, "params": cost_params, "backend": backend}
    if cls is WindowDetector:
        options["width"] = 20
    solver = dict(zip(DETECTORS, [Pelt, Binseg, BottomUp, Dynp, Window]))[cls]
    reference = solver(**options).fit(X.copy())
    if cls is PeltDetector:
        expected = reference.predict(pen=2.0)
    else:
        expected = reference.predict(n_bkps=2)
    expected = np.asarray(expected[:-1])  # remove only the terminal endpoint
    detector = _make(cls, cost_params=cost_params, backend=backend)
    before = joblib.hash(detector.get_params())
    np.testing.assert_array_equal(detector.fit_predict(X), expected)
    assert joblib.hash(detector.get_params()) == before
    assert detector.cost_params is cost_params
    restored = pickle.loads(pickle.dumps(detector))
    np.testing.assert_array_equal(restored.predict(X), expected)
    changed = _signal(60)
    fresh = _make(cls, cost_params=cost_params, backend=backend)
    np.testing.assert_array_equal(restored.predict(changed), fresh.fit_predict(changed))
    assert not clone(restored).is_fitted


@pytest.mark.slow
@pytest.mark.parametrize("cls", DETECTORS)
@pytest.mark.parametrize("backend", ["python", "auto"])
@pytest.mark.parametrize("dtype", ["float16", "float32", ">f8"])
@pytest.mark.parametrize("layout", ["flat", "time-major", "channel-major"])
def test_empty_cost_parameters_preserve_readonly_strided_inputs(
    cls, backend, dtype, layout
):
    storage = _signal().astype(dtype)
    X = storage[::2]
    if layout == "flat":
        X = X[:, 0]
    elif layout == "channel-major":
        X = X.T
    axis = int(layout == "channel-major")
    X.flags.writeable = False
    before = X.copy()
    cost_params = {}
    detector = _make(cls, cost_params=cost_params, backend=backend, axis=axis)
    reference = _make(cls, backend=backend, axis=axis)
    expected = reference.fit_predict(X.astype(float))
    np.testing.assert_array_equal(detector.fit_predict(X), expected)
    np.testing.assert_array_equal(X, before)
    assert not X.flags.writeable
    assert X.dtype == before.dtype
    assert detector.cost_params is cost_params
    assert cost_params == {}
    assert not np.shares_memory(detector._estimator.cost.signal, storage)
