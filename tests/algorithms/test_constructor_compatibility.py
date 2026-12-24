# SPDX-License-Identifier: AGPL-3.0-only
"""Detector constructors are keyword-only, with ``axis: int = 0`` last.

Until 0.5.x, 17 of the constructors listed in ``FORMERLY_POSITIONAL`` kept
their old positional mapping and emitted ``FutureWarning``. Since 0.6.0 a
positional call to any detector raises ``TypeError`` before any parameter is
bound.
"""

import inspect
import warnings

import numpy as np
import pytest

import tsseg.algorithms as algorithms
from tsseg.algorithms._dependencies import check_python_dependencies

# Constructors migrated to keyword-only parameters in 0.5.0. All but
# RandomDetector kept a positional mapping until 0.6.0.
FORMERLY_POSITIONAL = (
    "AutoPlaitDetector",
    "BeastDetector",
    "BOCDDetector",
    "ChangeFinderDetector",
    "ClapDetector",
    "ClaspDetector",
    "E2USDDetector",
    "EAggloDetector",
    "EspressoDetector",
    "FLUSSDetector",
    "GreedyGaussianDetector",
    "HdpHsmmDetector",
    "ICIDDetector",
    "InformationGainDetector",
    "RandomDetector",
    "TiccDetector",
    "Time2StateDetector",
    "TireDetector",
)


@pytest.fixture(params=FORMERLY_POSITIONAL)
def detector_class(request):
    return getattr(algorithms, request.param)


def _require_dependencies(cls):
    try:
        check_python_dependencies(cls)
    except ModuleNotFoundError as exc:
        pytest.skip(str(exc))


def test_formerly_positional_names_are_public():
    assert set(FORMERLY_POSITIONAL) <= set(algorithms.__all__)


def test_canonical_signature_is_keyword_only_with_axis_last(detector_class):
    parameters = list(inspect.signature(detector_class).parameters.values())
    assert all(p.kind == inspect.Parameter.KEYWORD_ONLY for p in parameters)
    assert parameters[-1].name == "axis"
    assert parameters[-1].default == 0
    assert parameters[-1].annotation in (int, "int")


def test_constructor_is_not_wrapped(detector_class):
    # The 0.5.x compatibility adapter was a functools.wraps decorator.
    assert not hasattr(detector_class.__init__, "__wrapped__")


def test_keyword_calls_clone_and_reset_without_future_warnings(detector_class):
    cls = detector_class
    _require_dependencies(cls)
    kwargs = {"axis": 1}
    if "random_state" in inspect.signature(cls).parameters:
        kwargs["random_state"] = 7
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        instance = cls(**kwargs)
        parameters = instance.get_params(deep=False)
        assert parameters["axis"] == 1
        clone = instance.clone()
        np.testing.assert_equal(clone.get_params(deep=False), parameters)
        instance.reset()
        np.testing.assert_equal(instance.get_params(deep=False), parameters)
    assert not [w for w in caught if issubclass(w.category, FutureWarning)]


@pytest.mark.parametrize("name", algorithms.__all__)
def test_every_public_detector_has_the_canonical_signature(name):
    cls = getattr(algorithms, name)
    parameters = list(inspect.signature(cls).parameters.values())
    assert all(p.kind == inspect.Parameter.KEYWORD_ONLY for p in parameters), name
    assert parameters[-1].name == "axis", name


@pytest.mark.parametrize("name", algorithms.__all__)
def test_positional_arguments_raise_without_a_warning(name):
    # Python rejects the call before the constructor body runs, so no
    # dependency is needed and no parameter is silently rebound.
    cls = getattr(algorithms, name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(TypeError, match="positional argument"):
            cls(0)
    assert not caught
