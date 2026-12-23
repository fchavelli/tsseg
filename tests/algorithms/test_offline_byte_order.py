# SPDX-License-Identifier: AGPL-3.0-only
"""Offline numerical backends accept equivalent non-native float64 inputs."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("numba")

import tsseg.algorithms as algorithms  # noqa: E402


@pytest.fixture(autouse=True)
def _preserve_numpy_random_state():
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("n_channels", [1, 2])
@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        (
            "ClapDetector",
            {"n_change_points": 2, "window_size": 6, "n_splits": 2, "n_jobs": 1},
        ),
        (
            "ClaspDetector",
            {
                "n_change_points": 2,
                "window_size": 6,
                "n_estimators": 1,
                "n_jobs": 1,
            },
        ),
        ("EAggloDetector", {}),
        ("EAggloDetector", {"member": np.repeat(np.arange(12), 8)}),
    ],
    ids=["clap", "clasp", "eagglo-singletons", "eagglo-blocks"],
)
def test_non_native_float64_matches_native_input(name, kwargs, n_channels, axis):
    if name == "ClapDetector":
        pytest.importorskip("aeon")

    rng = np.random.default_rng(154)
    native = rng.normal(0, 0.3, (96, n_channels))
    native[32:64] += 3.0
    native[64:] -= 2.0
    if axis == 1:
        native = native.T
    swapped = native.astype(native.dtype.newbyteorder("S"))
    assert not swapped.dtype.isnative
    original_bytes = swapped.tobytes()
    np.testing.assert_array_equal(swapped, native)

    cls = getattr(algorithms, name)
    np.random.seed(0)
    reference = cls(axis=axis, **kwargs).fit(native)
    np.random.seed(0)
    detector = cls(axis=axis, **kwargs).fit(swapped)

    expected = reference.predict(native)
    result = detector.predict(swapped)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(detector.predict(native), expected)
    for attribute, value in vars(reference).items():
        if attribute.endswith("_") and not attribute.startswith("_"):
            if isinstance(value, np.ndarray):
                actual = getattr(detector, attribute)
                assert actual.dtype == value.dtype
                np.testing.assert_array_equal(actual, value)
    assert swapped.tobytes() == original_bytes
    assert not swapped.dtype.isnative
