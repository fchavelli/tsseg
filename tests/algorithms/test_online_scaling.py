# SPDX-License-Identifier: AGPL-3.0-only
"""Standardisation on the start of the stream (``n_scaling``)."""

from __future__ import annotations

import numpy as np
import pytest

from tsseg.algorithms import BOCDOnlineDetector, BOCPDMSDetector

DETECTORS = [BOCDOnlineDetector, BOCPDMSDetector]


def _stream(n_channels: int = 2) -> np.ndarray:
    x = np.random.default_rng(0).standard_normal((700, n_channels))
    x[300:] += 4.0
    x[500:] -= 4.0
    return x


@pytest.mark.parametrize("cls", DETECTORS)
def test_scaling_is_the_standardisation_by_the_first_points(cls):
    x = _stream()
    start = x[:100]
    expected = cls().update((x - start.mean(axis=0)) / start.std(axis=0, ddof=1))
    events = cls(n_scaling=100).update(x)
    np.testing.assert_array_equal(events["position"], expected["position"])
    np.testing.assert_array_equal(events["detection_time"], expected["detection_time"])
    assert events.shape[0] == 2


@pytest.mark.parametrize("cls", DETECTORS)
@pytest.mark.parametrize("scale, shift", [(1e-3, 0.0), (1e3, 0.0), (1.0, 1e5)])
def test_scaling_ignores_the_units(cls, scale, shift):
    x = _stream()
    reference = cls(n_scaling=100).predict(x)
    np.testing.assert_array_equal(
        cls(n_scaling=100).predict(scale * x + shift), reference
    )


@pytest.mark.parametrize("cls", DETECTORS)
def test_scaling_is_block_invariant_and_reports_after_the_start(cls):
    x = _stream(1)
    whole = cls(n_scaling=350).update(x)
    assert whole["detection_time"][0] == 349  # the change at 300 was held back
    det = cls(n_scaling=350)
    parts = [det.update(x[i : i + 37]) for i in range(0, len(x), 37)]
    np.testing.assert_array_equal(np.concatenate(parts), whole)


@pytest.mark.parametrize("cls", DETECTORS)
def test_scaling_of_a_series_shorter_than_the_start(cls):
    x = _stream(1)[:450]
    det = cls(n_scaling=1000)
    assert det.update(x).shape[0] == 0
    positions = det.predict(x)
    assert positions.size == 1 and abs(positions[0] - 300) <= 3


@pytest.mark.parametrize("cls", DETECTORS)
def test_scaling_of_a_constant_channel(cls):
    x = _stream()
    x[:, 1] = 0.1
    positions = cls(n_scaling=100).predict(x)
    assert np.min(np.abs(positions - 300)) <= 3


@pytest.mark.parametrize("cls", DETECTORS)
def test_scaling_does_not_keep_the_array_of_the_caller(cls):
    x = _stream(1)
    det, block = cls(n_scaling=100), np.empty((1, 1))
    for value in x:
        block[0] = value
        det.update(block)
    np.testing.assert_array_equal(det.events_, cls(n_scaling=100).update(x))
