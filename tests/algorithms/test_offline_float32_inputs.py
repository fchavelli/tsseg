# SPDX-License-Identifier: AGPL-3.0-only
"""Offline CLaP/ClaSP accept float32 values just like their float64 copies."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

pytest.importorskip("numba")

from tsseg.algorithms.clap.clap_detector import ClapDetector  # noqa: E402
from tsseg.algorithms.clap.clasp_detector import ClaspDetector  # noqa: E402


@pytest.fixture(autouse=True)
def _preserve_numpy_random_state():
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("detector_class", "parameters"),
    [
        (ClaspDetector, {"n_change_points": 1, "n_estimators": 1}),
        (ClaspDetector, {"n_estimators": 1}),
        (ClapDetector, {"n_change_points": 1}),
        (ClapDetector, {}),
        (ClapDetector, {"change_points": [40]}),
    ],
    ids=["clasp-guided", "clasp-learned", "clap-guided", "clap-learned", "clap-exact"],
)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize(
    "fit_predict", [True, False], ids=["fit-predict", "fit-then-predict"]
)
def test_float32_matches_the_same_values_as_float64(
    detector_class, parameters, axis, fit_predict
):
    if detector_class is ClapDetector:
        pytest.importorskip("aeon")
        parameters = dict(parameters, classifier="quant", n_splits=2, random_state=0)
    data = np.random.default_rng(0).normal(size=(80, 2)).astype(np.float32)
    data[40:] += 4
    if axis == 1:
        data = data.T
    original = data.copy()
    data.flags.writeable = False
    options = dict(parameters, window_size=4, n_jobs=1, axis=axis)
    reference = detector_class(**options).fit(data.astype(np.float64))
    expected = reference.predict(data.astype(np.float64))
    detector = detector_class(**options)

    if fit_predict:
        actual = detector.fit_predict(data)
    else:
        detector.fit(data)
        actual = detector.predict(data)

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(detector.change_points_, reference.change_points_)
    np.testing.assert_array_equal(data, original)
    raw_time_major = original if axis == 0 else original.T
    np.testing.assert_array_equal(detector._X, raw_time_major)
    assert detector._X.dtype == np.float32
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_array_equal(detector.predict(data.copy()), expected)
