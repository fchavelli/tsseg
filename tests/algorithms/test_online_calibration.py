# SPDX-License-Identifier: AGPL-3.0-only
"""Threshold calibration on the start of the stream (``n_calibration``).

FOCuS, NP-FOCuS, gridcp and Bagel set their threshold on a training period
at the start of the stream: ``threshold_factor`` times the largest statistic
seen on it, never below the given threshold (Romano et al., 2023, Section 5).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tsseg.algorithms import (
    BagelDetector,
    FOCuSDetector,
    GridCPDetector,
    NPFOCuSDetector,
)

DETECTORS = [FOCuSDetector, GridCPDetector, BagelDetector, NPFOCuSDetector]


#: Default thresholds, the lower bounds of the calibrated ones.
FLOOR = {FOCuSDetector: 20.0, GridCPDetector: 2.8, BagelDetector: 4.0}


def _known(cls, **params):
    """The detector on the given scale: FOCuS otherwise estimates ``sigma``."""
    if cls is FOCuSDetector:
        params["sigma"] = 1.0
    return cls(**params)


def _quiet(cls):
    """The detector without calibration nor alarms: its raw statistics."""
    if cls is NPFOCuSDetector:
        return cls(threshold_sum=np.inf, threshold_max=np.inf, n_calibration=0)
    return cls(threshold=1e300, n_calibration=0)


def _peaks(cls, x) -> tuple[float, ...]:
    """Largest value of each statistic, over its default threshold.

    NP-FOCuS has two statistics, each with its own threshold.
    """
    quiet = _quiet(cls)
    peaks = [0.0, 0.0]
    for value in x:
        quiet.update(np.atleast_1d(value))
        if cls is NPFOCuSDetector:
            ratios = quiet.statistic_ / 79.6, quiet.max_statistic_ / 12.0
        else:
            ratios = (quiet.statistic_ / FLOOR[cls],) * 2
        peaks = [max(p, r) if math.isfinite(r) else p for p, r in zip(peaks, ratios)]
    return tuple(peaks)


def _thresholds(det) -> float:
    """Threshold in use, over the default one."""
    if isinstance(det, NPFOCuSDetector):
        return det.threshold_sum_ / 79.6
    return det.threshold_ / FLOOR[type(det)]


@pytest.mark.parametrize("cls", DETECTORS)
def test_threshold_follows_the_training_period_rule(cls):
    rng = np.random.default_rng(1)
    t = np.arange(600)
    x = np.sin(2 * np.pi * t / 150) + 0.1 * rng.standard_normal(t.size)
    peak, other = _peaks(cls, x[:300])
    det = _known(cls)
    det.update(x[:299])
    assert det.events_.shape[0] == 0
    assert _thresholds(det) == math.inf
    det.update(x[299:])
    expected = max(1.0, 1.5 * peak)
    assert expected > 1.0  # the smooth stream raises the threshold
    assert _thresholds(det) == pytest.approx(expected, rel=1e-12)
    if isinstance(det, NPFOCuSDetector):
        # each threshold on its own statistic
        expected = max(1.0, 1.5 * other)
        assert det.threshold_max_ == pytest.approx(12.0 * expected, rel=1e-12)


@pytest.mark.parametrize("cls", DETECTORS)
def test_white_noise_keeps_the_given_threshold(cls):
    # The statistics of a short training period of white noise stay below
    # the threshold calibrated on white noise: the calibration keeps it.
    x = np.random.default_rng(2).standard_normal(400)
    det = cls()
    det.update(x)
    assert 1.0 <= _thresholds(det) < 1.5


@pytest.mark.parametrize("cls", DETECTORS)
def test_smooth_stream_does_not_alarm_at_every_oscillation(cls):
    rng = np.random.default_rng(0)
    t = np.arange(4000)
    x = np.sin(2 * np.pi * t / 200) + 0.05 * rng.standard_normal(t.size)
    assert cls(n_calibration=0).update(x).shape[0] >= 30
    assert cls().update(x).shape[0] == 0


@pytest.mark.parametrize("cls", DETECTORS)
@pytest.mark.parametrize("change", [290, 600])
def test_changes_after_and_near_the_end_of_calibration(cls, change):
    # A change ten points before the end of the training period is still
    # detected: the run continues after it.
    rng = np.random.default_rng(change)
    x = rng.standard_normal(1200)
    x[change:] += 3.0
    events = cls().update(x)
    assert events.shape[0] >= 1
    assert abs(int(events["position"][0]) - change) <= 5
    assert int(events["detection_time"][0]) >= 300


@pytest.mark.parametrize("cls", [FOCuSDetector, BagelDetector, NPFOCuSDetector])
def test_change_inside_calibration_is_reported_after_it(cls):
    # A change in the middle of the training period raises the threshold,
    # but the run continues after it: the change is reported once the
    # period ends, and a later change of the same size is still detected.
    rng = np.random.default_rng(7)
    x = rng.standard_normal(1600)
    x[150:900] += 5.0
    events = cls().update(x)
    positions = events["position"].astype(int)
    assert abs(positions[0] - 150) <= 10
    assert int(events["detection_time"][0]) >= 300
    assert np.min(np.abs(positions - 900)) <= 10


@pytest.mark.parametrize("cls", DETECTORS)
def test_change_inside_calibration_does_not_mute_the_detector(cls):
    # Segments of 200 points: the first change falls in the training period.
    # It explains the largest statistic of the period, so it is left out of
    # the threshold, and the later changes of the same size are detected.
    rng = np.random.default_rng(11)
    x = rng.standard_normal(1400)
    x += 3.0 * ((np.arange(x.size) // 200) % 2)
    det = cls()
    positions = det.update(x)["position"].astype(int)
    assert _thresholds(det) < 1.5
    for change in range(400, x.size, 200):
        assert np.min(np.abs(positions - change)) <= 5


@pytest.mark.parametrize("cls", DETECTORS)
def test_oscillation_is_not_taken_for_a_change(cls):
    # The statistic stays high on both sides of any cut of an oscillation:
    # the threshold follows the rule on the whole period.
    rng = np.random.default_rng(12)
    x = np.sin(2 * np.pi * np.arange(300) / 100) + 0.05 * rng.standard_normal(300)
    peak, _ = _peaks(cls, x)
    det = _known(cls)
    det.update(x)
    assert _thresholds(det) == pytest.approx(1.5 * peak, rel=1e-12)


@pytest.mark.parametrize("cls", DETECTORS)
def test_calibration_does_not_keep_the_array_of_the_caller(cls):
    rng = np.random.default_rng(13)
    x = rng.standard_normal(700)
    x[150:] += 4.0
    x[500:] -= 4.0
    det, block = cls(), np.empty(1)
    for value in x:
        block[0] = value  # refilled after each update
        det.update(block)
    np.testing.assert_array_equal(det.events_, cls().update(x))


@pytest.mark.parametrize("cls", DETECTORS)
def test_calibration_is_block_invariant(cls):
    rng = np.random.default_rng(5)
    t = np.arange(1500)
    x = np.sin(t / 15) + 0.1 * rng.standard_normal(t.size)
    x[900:] += 4.0
    whole = cls().update(x)
    det = cls()
    parts = [det.update(x[i : i + 37]) for i in range(0, x.size, 37)]
    np.testing.assert_array_equal(np.concatenate(parts), whole)


def test_bagel_calibration_within_the_warmup_keeps_the_threshold():
    x = np.random.default_rng(6).standard_normal(300)
    det = BagelDetector(n_warmup=100, n_calibration=100)
    det.update(x[:1])
    assert det.threshold_ == 4.0
    det = BagelDetector(n_warmup=100, n_calibration=0)
    det.update(x[:1])
    assert det.threshold_ == 4.0


@pytest.mark.parametrize("cls", DETECTORS)
def test_calibration_parameters_are_validated(cls):
    with pytest.raises(ValueError):
        cls(n_calibration=-1).update(np.zeros(5))
    with pytest.raises(ValueError):
        cls(threshold_factor=0.0).update(np.zeros(5))
