# SPDX-License-Identifier: AGPL-3.0-only
"""Pytest configuration and shared fixtures for the algorithm test suite.

This module auto-discovers **every** public detector listed in
``tsseg.algorithms.__all__`` and exposes them as parametrised fixtures so that
new algorithms are tested automatically — no manual registration required.

Algorithm-specific overrides (custom constructor kwargs, optional dependencies,
etc.) are declared in :data:`ALGORITHM_OVERRIDES`.  Anything *not* listed there
falls back to sensible defaults (default constructor, no special dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import tsseg.algorithms as _algorithms_module
from tsseg.algorithms.utils import SUPERVISION_PARAMS, set_supervision

# ======================================================================
# Per-algorithm overrides
# ======================================================================


@dataclass(frozen=True)
class AlgorithmOverride:
    """Declare any non-default behaviour for a specific detector.

    Attributes
    ----------
    init_kwargs : dict
        Extra keyword arguments passed to the constructor.
        ``None`` means "use the default constructor with no args".
    dependencies : tuple[str, ...]
        Optional third-party packages.  The algorithm is skipped when any
        of these is missing from the current environment.
    semi_supervised : bool
        If ``True``, the generic tests run the algorithm in guided mode:
        :func:`apply_supervision` sets its counts from the labels, and
        ``fit`` receives ``y``.  For detectors without an unsupervised mode.
    skip_reason : str | None
        If set, the algorithm is unconditionally skipped with this message.
    """

    init_kwargs: dict[str, Any] | None = None
    dependencies: tuple[str, ...] = ()
    semi_supervised: bool = False
    skip_reason: str | None = None


# Only algorithms that *cannot* be instantiated with a bare ``Cls()`` need
# an entry here.  Everything else is discovered and tested automatically.
ALGORITHM_OVERRIDES: dict[str, AlgorithmOverride] = {
    "AutoPlaitDetector": AlgorithmOverride(dependencies=("numba",)),
    # --- Rbeast (tsseg[beast]) -----------------------------------------
    "BeastDetector": AlgorithmOverride(dependencies=("Rbeast",)),
    "ChangeForestDetector": AlgorithmOverride(dependencies=("changeforest",)),
    "DynpDetector": AlgorithmOverride(semi_supervised=True),
    # n_cps is required (no unsupervised rule in the SST papers); the default
    # window (200) reports no change point in the first 399 points
    "SSTDetector": AlgorithmOverride(
        semi_supervised=True, init_kwargs={"window_size": 50, "random_state": 0}
    ),
    # seeded, so that the determinism tests of the suite apply
    "LaplacianDetector": AlgorithmOverride(init_kwargs={"random_state": 0}),
    # Seeded Monte Carlo thresholds: computed once per number of channels.
    "OCDDetector": AlgorithmOverride(init_kwargs={"random_state": 0}),
    # 100 Gibbs iterations instead of 1000: with the 3 states of the
    # synthetic series, a fit took 90 s (8 s with 100).
    "HidalgoDetector": AlgorithmOverride(
        semi_supervised=True, init_kwargs={"n_iter": 100}
    ),
    # --- Need an explicit stopping criterion --------------------------
    "ClaspDetector": AlgorithmOverride(
        init_kwargs={"n_change_points": 2, "window_size": 10},
        dependencies=("numba",),
    ),
    "ClaSSDetector": AlgorithmOverride(dependencies=("numba",)),
    "WindowDetector": AlgorithmOverride(init_kwargs={"n_cps": 2}),
    "GaussianHMMDetector": AlgorithmOverride(
        init_kwargs={"random_state": 0, "max_states": 4},
    ),
    "EspressoDetector": AlgorithmOverride(
        init_kwargs={"n_segments": 3, "window_size": 10},
    ),
    # Without n_states, TICC is fitted for each number of states up to
    # max_states (8 by default): three candidates keep the tests short.
    "TiccDetector": AlgorithmOverride(
        init_kwargs={"window_size": 3, "max_states": 3},
    ),
    # --- Optional heavy dependencies ----------------------------------
    "ClapDetector": AlgorithmOverride(dependencies=("numba", "aeon")),
    "EAggloDetector": AlgorithmOverride(dependencies=("numba",)),
    "E2USDDetector": AlgorithmOverride(dependencies=("torch",)),
    "FLOSSDetector": AlgorithmOverride(dependencies=("stumpy",)),
    "FLUSSDetector": AlgorithmOverride(dependencies=("stumpy",)),
    "TrendFilteringDetector": AlgorithmOverride(dependencies=("osqp",)),
    "ProphetDetector": AlgorithmOverride(dependencies=("prophet",)),
    "SNLDSDetector": AlgorithmOverride(
        dependencies=("tensorflow", "tensorflow_probability", "tf_keras"),
        init_kwargs={"n_train_steps": 3},
    ),
    "Time2StateDetector": AlgorithmOverride(dependencies=("torch",)),
    "TireDetector": AlgorithmOverride(dependencies=("torch",)),
    "KLCPDDetector": AlgorithmOverride(
        dependencies=("torch",), init_kwargs={"max_epochs": 2}
    ),
    "TGLADDetector": AlgorithmOverride(
        dependencies=("torch",),
        init_kwargs={"window_size": 100, "stride": 50, "epochs": 100},
    ),
    "TSCP2Detector": AlgorithmOverride(
        dependencies=("tensorflow", "tcn"),
        # Two epochs instead of 100: the contract does not depend on the
        # quality of the encoder, and each test took 3 to 6 minutes.
        init_kwargs={"random_state": 0, "epochs": 2},
    ),
}

_DEFAULT = AlgorithmOverride()

# Detectors that take more than about 7 s over the generic tests, training or
# compilation included. The tests parametrised by one of them are marked ``slow``:
# ``make test-fast`` leaves them out, the CI runs them.
SLOW_DETECTORS = frozenset(
    {
        "BagelDetector",
        "BOCDOnlineDetector",
        "BOCPDMSDetector",
        "ClapDetector",
        "ClaspDetector",
        "ClaSSDetector",
        "E2USDDetector",
        "FLOSSDetector",
        "FLUSSDetector",
        "GreedyGaussianDetector",
        "HdpHsmmDetector",
        "HidalgoDetector",
        "ICIDDetector",
        "KLCPDDetector",
        "NPFOCuSDetector",
        "ProphetDetector",
        "RuLSIFDetector",
        "SNLDSDetector",
        "TGLADDetector",
        "TiccDetector",
        "Time2StateDetector",
        "TireDetector",
        "TSCP2Detector",
    }
)
_HERE = Path(__file__).resolve().parent
# Generic modules that never run a detector: they stay in the fast tests.
_STATIC_MODULES = frozenset(
    {
        "test_constructor_compatibility",
        "test_docstrings",
        "test_get_test_params",
        "test_sklearn_clone",
        "test_tags",
    }
)


@pytest.hookimpl(tryfirst=True)  # before pytest applies the -m filter
def pytest_collection_modifyitems(items):
    """Mark the tests parametrised by a slow detector (name or class) as ``slow``."""
    for item in items:
        if item.path.parent != _HERE or item.path.stem in _STATIC_MODULES:
            continue
        params = getattr(getattr(item, "callspec", None), "params", {})
        names = {v.__name__ for v in params.values() if isinstance(v, type)}
        names.update(v for v in params.values() if isinstance(v, str))
        if names & SLOW_DETECTORS:
            item.add_marker(pytest.mark.slow)


# ======================================================================
# Helpers
# ======================================================================


def _override_for(name: str) -> AlgorithmOverride:
    return ALGORITHM_OVERRIDES.get(name, _DEFAULT)


def _dependency_missing(dep: str) -> bool:
    try:
        return find_spec(dep) is None
    except ModuleNotFoundError:
        return True


def make_instance(cls, override: AlgorithmOverride | None = None):
    """Instantiate a detector, respecting override kwargs."""
    if override is None:
        override = _DEFAULT
    kwargs = override.init_kwargs or {}
    return cls(**kwargs)


# ``SUPERVISION_PARAMS`` lists the constructor parameters through which
# detectors take the guidance; a new guided detector whose count goes by another
# name must be added there (``test_supervision_sets_a_constructor_parameter``
# checks it). It is imported here for the tests that read it.


def apply_supervision(instance, y: np.ndarray) -> None:
    """Pass the counts of ``y`` to a detector, as guided mode does.

    Calls :func:`tsseg.algorithms.utils.set_supervision` with the labels
    ``y``, mimicking what a benchmark harness does in guided (semi-supervised)
    mode. Unlike it, does nothing for a detector that takes no count (a guided
    detector of ``_GUIDED_WITHOUT_COUNT``, for instance).
    """
    params = instance.get_params(deep=False)
    if any(name in params for name in SUPERVISION_PARAMS):
        set_supervision(instance, y)


# ======================================================================
# Session-scoped synthetic data
# ======================================================================


def _segmented_signal(
    rng: np.random.Generator,
    n_samples: int,
    change_points: np.ndarray,
    means: list[np.ndarray],
    scales: list[np.ndarray],
) -> np.ndarray:
    """Generate a piecewise-Gaussian signal with known change points."""
    segments, start = [], 0
    for end, mu, sigma in zip(
        list(change_points) + [n_samples], means, scales, strict=True
    ):
        seg = rng.normal(loc=mu, scale=sigma, size=(end - start, mu.shape[0]))
        segments.append(seg)
        start = end
    return np.concatenate(segments, axis=0).astype(np.float64)


@pytest.fixture(scope="session")
def synthetic_data():
    """Three-segment synthetic series (univariate + multivariate).

    Change points at index 300 and 700 in a length-1000 signal with well-
    separated segment means so that virtually any algorithm can detect them.
    """
    rng = np.random.default_rng(42)
    n = 1000
    cps = np.array([300, 700])
    labels = np.zeros(n, dtype=int)
    labels[cps[0] : cps[1]] = 1
    labels[cps[1] :] = 2

    uni = _segmented_signal(
        rng,
        n,
        cps,
        means=[np.array([-0.8]), np.array([0.5]), np.array([-0.1])],
        scales=[np.array([0.2]), np.array([0.25]), np.array([0.1])],
    )
    multi = _segmented_signal(
        rng,
        n,
        cps,
        means=[
            np.array([-0.8, 0.4]),
            np.array([0.5, -0.3]),
            np.array([-0.1, 0.6]),
        ],
        scales=[
            np.array([0.2, 0.18]),
            np.array([0.25, 0.22]),
            np.array([0.22, 0.2]),
        ],
    )
    return {
        "univariate": {"X": uni, "y": labels.copy(), "change_points": cps.copy()},
        "multivariate": {"X": multi, "y": labels.copy(), "change_points": cps.copy()},
        "n_samples": n,
    }


# ======================================================================
# Core parametrised fixture — one test-id per algorithm
# ======================================================================


@pytest.fixture(params=_algorithms_module.__all__)
def algorithm(request):
    """Yield ``(name, cls, override, instance)`` for every registered algorithm.

    Algorithms whose optional dependencies are missing are skipped
    automatically.
    """
    name: str = request.param
    ovr = _override_for(name)

    if ovr.skip_reason:
        pytest.skip(ovr.skip_reason)
    for dep in ovr.dependencies:
        if _dependency_missing(dep):
            pytest.skip(f"Missing optional dependency '{dep}' for {name}")

    try:
        cls = getattr(_algorithms_module, name)
    except (ImportError, ModuleNotFoundError) as exc:
        pytest.skip(f"Cannot import {name}: {exc}")

    instance = make_instance(cls, ovr)
    return name, cls, ovr, instance
