# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise worker failure handling without invoking unsafe native code."""

import os
import time

import numpy as np
import pytest

from tsseg.algorithms.beast._isolation import _run_in_subprocess


def _add(a, b):
    return a + b


def _crash():
    os._exit(7)


def _fail():
    raise ValueError("native stand-in failed")


@pytest.mark.slow
def test_worker_result():
    assert _run_in_subprocess(_add, 2, 3, timeout=30) == 5


@pytest.mark.slow
def test_worker_crash_is_explicit():
    with pytest.raises(RuntimeError, match="worker exited"):
        _run_in_subprocess(_crash, timeout=30)


@pytest.mark.slow
def test_worker_exception_is_explicit():
    with pytest.raises(RuntimeError, match="ValueError: native stand-in failed"):
        _run_in_subprocess(_fail, timeout=30)


def test_worker_timeout_is_explicit():
    with pytest.raises(RuntimeError, match="native_timeout"):
        _run_in_subprocess(time.sleep, 10, timeout=0.05)


def test_seasonal_routing_uses_canonical_axis(monkeypatch):
    from tsseg.algorithms import BeastDetector
    from tsseg.algorithms.beast import detector as module

    monkeypatch.setattr(
        BeastDetector, "_tags", {**BeastDetector._tags, "python_dependencies": None}
    )
    received = {}

    def isolated(function, parameters, data, *, timeout):
        received.update(parameters=parameters, shape=data.shape, timeout=timeout)
        return np.array([20], dtype=np.int64)

    monkeypatch.setattr(module, "_run_in_subprocess", isolated)
    result = BeastDetector(season="harmonic", axis=1, native_timeout=5).fit_predict(
        np.zeros((2, 40))
    )
    np.testing.assert_array_equal(result, [20])
    assert received["shape"] == (40, 2)
    assert received["parameters"]["axis"] == 0
    assert received["parameters"]["isolate_seasonal"] is False
    assert received["timeout"] == 5
