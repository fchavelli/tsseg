# SPDX-License-Identifier: AGPL-3.0-only
"""Direct-refitting offline detectors must notice edits to reused input buffers."""

from __future__ import annotations

import random

import numpy as np
import pytest

from tsseg.algorithms import (
    BinSegDetector,
    BottomUpDetector,
    DynpDetector,
    PeltDetector,
    WindowDetector,
)

DETECTORS = [
    BinSegDetector,
    BottomUpDetector,
    DynpDetector,
    PeltDetector,
    WindowDetector,
]


def _signal(split):
    X = np.random.default_rng(18).normal(0, 0.05, (160, 2))
    X += [-3.0, 4.0]
    X[split:] += [7.0, -7.0]
    return X


def _make_detector(cls, backend, axis, model):
    params = {
        "backend": backend,
        "axis": axis,
        "model": model,
        "jump": 1,
        "min_size": 2,
    }
    if cls is PeltDetector:
        params.update(penalty=10.0, pen_scale=None)
    else:
        params["n_cps"] = 1
    if cls is WindowDetector:
        params["width"] = 20
    return cls(**params)


@pytest.mark.slow
@pytest.mark.parametrize("cls", DETECTORS)
@pytest.mark.parametrize("backend", ["python", "numba"])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("model", ["l2", "cosine"])
@pytest.mark.parametrize("entrypoint", ["fit", "fit_predict", "predict_refit"])
def test_prediction_notices_reused_buffer_edits(cls, backend, axis, model, entrypoint):
    if backend == "numba":
        pytest.importorskip("numba")
    orient = (lambda X: X) if axis == 0 else (lambda X: X.T)
    X = orient(_signal(40)).copy()
    detector = _make_detector(cls, backend, axis, model)
    if entrypoint == "fit":
        detector.fit(X)
    else:
        detector.fit_predict(X)
    if entrypoint == "predict_refit":
        # Refit on a new buffer first, then edit that buffer twice. A snapshot
        # taken only by the original fit would miss these later changes.
        X = orient(_signal(60)).copy()
        np.testing.assert_array_equal(
            detector.predict(X),
            _make_detector(cls, backend, axis, model).fit_predict(X.copy()),
        )

    for split in [80, 120]:
        changed = orient(_signal(split))
        X[...] = changed
        # A fresh oracle fit clears class-wide search caches in some solvers.
        # Predict first so the oracle cannot hide stale cached results.
        actual = detector.predict(X)
        expected = _make_detector(cls, backend, axis, model).fit_predict(changed.copy())
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(X, changed)


@pytest.mark.parametrize("cls", DETECTORS)
@pytest.mark.parametrize("backend", ["python", "numba"])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("model", ["l2", "cosine"])
def test_caller_edits_leave_owned_fitted_signal_unchanged(cls, backend, axis, model):
    if backend == "numba":
        pytest.importorskip("numba")
    orient = (lambda X: X) if axis == 0 else (lambda X: X.T)
    X = orient(_signal(40)).copy()
    original = X.copy()
    detector = _make_detector(cls, backend, axis, model).fit(X)
    # Populate lazy cost/search caches before the caller edits its buffer.
    expected = detector.predict(original).copy()
    X[...] = orient(_signal(120))
    np.testing.assert_array_equal(detector.predict(original), expected)


@pytest.mark.parametrize("cls", DETECTORS)
@pytest.mark.parametrize("backend", ["python", "numba"])
@pytest.mark.parametrize("axis", [0, 1])
def test_equal_valued_input_reuses_fitted_estimator(cls, backend, axis, monkeypatch):
    if backend == "numba":
        pytest.importorskip("numba")
    X = _signal(40)
    if axis == 1:
        X = X.T
    detector = _make_detector(cls, backend, axis, "l2").fit(X)
    estimator = detector._estimator
    expected = detector.predict(X)

    def unexpected_refit(*args, **kwargs):
        pytest.fail("An equal-valued input must reuse the fitted estimator")

    monkeypatch.setattr(estimator, "fit", unexpected_refit)
    if cls is BinSegDetector:
        monkeypatch.setattr(detector, "_make_estimator", unexpected_refit)
    equal = X.copy()
    equal.flags.writeable = False
    np.testing.assert_array_equal(detector.predict(equal), expected)
    assert detector._estimator is estimator


@pytest.mark.slow
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("refit_first", [False, True])
def test_tscp2_refit_notices_reused_buffer_edits(axis, refit_first, _training_rng):

    tf = pytest.importorskip("tensorflow")
    pytest.importorskip("tcn")
    from tsseg.algorithms import TSCP2Detector

    params = dict(
        window_size=8,
        epochs=1,
        batch_size=16,
        code_size=4,
        nb_filters=4,
        dilations=(1,),
        nb_stacks=1,
        random_state=0,
        refit_on_predict=True,
        axis=axis,
    )
    orient = (lambda X: X) if axis == 0 else (lambda X: X.T)
    try:
        X = orient(_signal(40)).copy()
        detector = TSCP2Detector(**params).fit(X)
        if refit_first:
            X = orient(_signal(60)).copy()
            detector.predict(X)
        for split in [80, 120]:
            old_encoder = detector._encoder
            detector.predict(X.copy())
            assert detector._encoder is old_encoder
            X[...] = orient(_signal(split))
            expected = TSCP2Detector(**params).fit(X.copy())
            prediction = detector.predict(X)
            assert detector.threshold_ == expected.threshold_
            np.testing.assert_array_equal(prediction, expected.predict(X))
            for actual, reference in zip(
                detector._encoder.get_weights(),
                expected._encoder.get_weights(),
                strict=True,
            ):
                np.testing.assert_array_equal(actual, reference)
            assert detector._encoder is not old_encoder
    finally:
        tf.keras.backend.clear_session()


@pytest.fixture
def _training_rng():
    # Capture before TensorFlow/TCN's first lazy import as well as before fits.
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    try:
        yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)
