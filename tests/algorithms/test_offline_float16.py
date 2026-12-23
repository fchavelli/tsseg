# SPDX-License-Identifier: AGPL-3.0-only
"""Supported half-precision inputs reach offline numerical kernels safely."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

pytest.importorskip("numba")

from tsseg.algorithms import (  # noqa: E402
    ClapDetector,
    ClaspDetector,
    EAggloDetector,
    GreedyGaussianDetector,
)
from tsseg.algorithms.ggs.detector import _GGS  # noqa: E402


@pytest.fixture(autouse=True)
def _preserve_numpy_random_state():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def _signal(n_channels):
    rng = np.random.default_rng(25)
    return np.concatenate(
        [rng.normal(mean, 0.2, (60, n_channels)) for mean in (0, 4, -2)]
    ).astype(np.float16)


def _detector(name, axis):
    if name == "clap":
        pytest.importorskip("aeon")
        return ClapDetector(n_change_points=2, window_size=10, n_jobs=1, axis=axis)
    if name == "clasp":
        return ClaspDetector(n_change_points=2, window_size=10, n_jobs=1, axis=axis)
    if name == "eagglo":
        return EAggloDetector(member=np.repeat(np.arange(18), 10), axis=axis)
    return GreedyGaussianDetector(k_max=2, max_shuffles=10, random_state=12, axis=axis)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["clap", "clasp", "eagglo", "ggs"])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("entrypoint", ["fit_predict", "fit_then_predict"])
@pytest.mark.parametrize("n_channels", [1, 2])
@pytest.mark.parametrize("byte_order", ["=", "S"], ids=["native", "swapped"])
def test_float16_matches_same_values_in_float64(
    name, axis, entrypoint, n_channels, byte_order
):
    """Promote working values while keeping the caller and raw snapshots intact."""
    raw = _signal(n_channels)
    raw = raw.astype(raw.dtype.newbyteorder(byte_order))
    outputs, warning_messages = [], []
    for dtype in [np.dtype(np.float64), raw.dtype]:
        x = raw.astype(dtype)
        if axis == 1:
            x = x.T
        x.setflags(write=False)
        before = x.tobytes()
        detector = _detector(name, axis)
        np.random.seed(12)
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                if entrypoint == "fit_predict":
                    output = detector.fit_predict(x)
                else:
                    detector.fit(x)
                    output = detector.predict(x)
        finally:
            assert x.tobytes() == before
            assert x.dtype == dtype
            assert not x.flags.writeable
        outputs.append(output)
        warning_messages.append([str(w.message) for w in captured])
        if name != "ggs":
            snapshot = detector._X
            if name == "eagglo":
                snapshot = snapshot.to_numpy()
            assert snapshot.dtype == dtype
            np.testing.assert_array_equal(snapshot, raw)
            assert not np.shares_memory(snapshot, x)
    np.testing.assert_array_equal(outputs[1], outputs[0])
    assert warning_messages[1] == warning_messages[0] == []


@pytest.mark.parametrize("n_channels", [1, 2])
@pytest.mark.parametrize("byte_order", ["=", "S"], ids=["native", "swapped"])
def test_float16_ggs_split_matches_direct_covariance_objective(n_channels, byte_order):
    """Half-precision outer products must not destroy covariance definiteness."""
    data = _signal(n_channels)
    data = data.astype(data.dtype.newbyteorder(byte_order))
    reference = data.astype(float)
    ggs = _GGS(lamb=1.0)
    direct = {
        i: ggs.log_likelihood(reference[:i]) + ggs.log_likelihood(reference[i:])
        for i in range(2, len(data) - 1)
    }
    expected_index = min(direct, key=direct.get)
    index, gain = ggs.add_new_change_point(data)
    assert index == expected_index
    assert gain == pytest.approx(
        direct[index] - ggs.log_likelihood(reference), rel=1e-10, abs=1e-10
    )
