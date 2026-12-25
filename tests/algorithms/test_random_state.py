# SPDX-License-Identifier: AGPL-3.0-only
"""Detectors with a seed are repeatable and leave the caller's draws alone."""

from __future__ import annotations

import numpy as np
import pytest

import tsseg
import tsseg.algorithms as algorithms
from tsseg.algorithms._random import numpy_state

# Small settings, on a series of 400 points and two channels.
SETTINGS = {
    "ClapDetector": {"window_size": 20},
    "ClaspDetector": {"window_size": 20},
    "E2USDDetector": {"window_size": 32, "step": 16, "nb_steps": 2, "random_state": 3},
    "HdpHsmmDetector": {"n_iter": 3, "random_state": 3},
    "ICIDDetector": {"t": 20, "random_state": 3},
    "Time2StateDetector": {
        "window_size": 32,
        "step": 16,
        "nb_steps": 2,
        "random_state": 3,
    },
}


def _series():
    X = np.random.default_rng(0).normal(size=(400, 2))
    X[200:] += 3
    return X


@pytest.mark.parametrize("name", SETTINGS)
def test_seeded_detector_leaves_the_global_generators_alone(name):
    record = next(r for r in tsseg.list_detectors() if r["name"] == name)
    if not record["available"]:
        pytest.skip(f"{name} needs {record['extras']}")
    X = _series()
    detector = getattr(algorithms, name)(**SETTINGS[name])
    torch = pytest.importorskip("torch") if "torch" in record["dependencies"] else None

    np.random.seed(11)
    expected = np.random.random()
    np.random.seed(11)
    if torch is not None:
        torch.manual_seed(11)
        expected_torch = torch.rand(1).item()
        torch.manual_seed(11)
    first = detector.fit(X).predict(X)
    assert np.random.random() == expected
    if torch is not None:
        assert torch.rand(1).item() == expected_torch

    np.testing.assert_array_equal(detector.predict(X), first)
    np.testing.assert_array_equal(detector.clone().fit_predict(X), first)


@pytest.mark.parametrize("name", ["HdpHsmmDetector", "ICIDDetector"])
def test_unseeded_detector_follows_the_global_generator(name):
    cls, params = getattr(algorithms, name), dict(SETTINGS[name])
    seeded = cls(**params)
    seed = params.pop("random_state")
    unseeded = cls(**params)
    assert unseeded.get_tag("non_deterministic") is True
    assert seeded.get_tag("non_deterministic") is False
    assert unseeded.clone().set_params(random_state=1).get_tag("non_deterministic") is (
        False
    )
    X = _series()
    with numpy_state(seed):
        followed = unseeded.fit_predict(X)
    np.testing.assert_array_equal(followed, seeded.fit_predict(X))


def test_numpy_state_restores_the_caller_after_an_error():
    np.random.seed(5)
    expected = np.random.random()
    np.random.seed(5)
    with pytest.raises(RuntimeError), numpy_state(1):
        np.random.random()
        raise RuntimeError
    assert np.random.random() == expected
