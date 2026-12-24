# SPDX-License-Identifier: AGPL-3.0-only
"""Tag contract validation.

Every ``BaseSegmenter`` exposes metadata through *tags*.  This module ensures
that every algorithm declares the minimum required tags and that declared
values are consistent.
"""

from __future__ import annotations

import re

import pytest

VALID_DETECTOR_TYPES = {"change_point_detection", "state_detection"}

# Tags a detector may declare: those of the base classes plus the
# segmentation tags.  A key outside this set is a typo or a retired tag.
KNOWN_TAGS = {
    # BaseAeonEstimator
    "python_version",
    "python_dependencies",
    "cant_pickle",
    "non_deterministic",
    "algorithm_type",
    "capability:missing_values",
    "capability:multithreading",
    # BaseSeriesEstimator
    "capability:univariate",
    "capability:multivariate",
    "X_inner_type",
    # BaseSegmenter
    "fit_is_empty",
    "requires_y",
    "returns_dense",
    "capability:online",
    # BaseOnlineSegmenter
    "online:memory",
    # aeon collection tag, declared by a few detectors
    "capability:unequal_length",
    # Declared by every detector
    "detector_type",
    "capability:unsupervised",
    "capability:semi_supervised",
}

# An importable top-level module name, e.g. "torch" or "tensorflow_probability".
_MODULE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class TestTagContract:
    """Validate the tag metadata exposed by each algorithm."""

    def test_returns_dense_present(self, algorithm):
        """``returns_dense`` tag must be declared (bool)."""
        _name, _cls, _ovr, instance = algorithm
        val = instance.get_tag(
            "returns_dense", raise_error=False, tag_value_default=None
        )
        assert val is not None, f"Missing tag 'returns_dense' on {_name}"
        assert isinstance(val, bool)

    def test_detector_type_valid(self, algorithm):
        """``detector_type`` must be one of the recognised values."""
        _name, _cls, _ovr, instance = algorithm
        val = instance.get_tag(
            "detector_type", raise_error=False, tag_value_default=None
        )
        assert val is not None, f"Missing tag 'detector_type' on {_name}"
        assert val in VALID_DETECTOR_TYPES, (
            f"{_name}: detector_type='{val}' not in {VALID_DETECTOR_TYPES}"
        )

    def test_at_least_one_capability(self, algorithm):
        """At least one ``capability:*`` tag must be ``True``."""
        _name, _cls, _ovr, instance = algorithm
        tags = instance.get_tags()
        caps = {k: v for k, v in tags.items() if k.startswith("capability:")}
        assert caps, f"{_name} has no capability tags at all"
        assert any(caps.values()), f"{_name}: all capability tags are False"

    def test_univariate_or_multivariate(self, algorithm):
        """At least one of univariate / multivariate must be supported."""
        _name, _cls, _ovr, instance = algorithm
        uni = instance.get_tag(
            "capability:univariate", raise_error=False, tag_value_default=False
        )
        multi = instance.get_tag(
            "capability:multivariate", raise_error=False, tag_value_default=False
        )
        assert uni or multi, f"{_name} supports neither univariate nor multivariate"

    def test_returns_dense_consistent_with_detector_type(self, algorithm):
        """``returns_dense`` should be consistent with ``detector_type``.

        - ``change_point_detection`` → ``returns_dense=True``
        - ``state_detection``        → ``returns_dense=False``
        """
        _name, _cls, _ovr, instance = algorithm
        dtype = instance.get_tag("detector_type", raise_error=False)
        rdense = instance.get_tag("returns_dense", raise_error=False)
        if dtype is None or rdense is None:
            pytest.skip("Tags missing")
        if dtype == "change_point_detection":
            assert rdense is True, (
                f"{_name}: detector_type='change_point_detection' but returns_dense=False"
            )
        elif dtype == "state_detection":
            assert rdense is False, (
                f"{_name}: detector_type='state_detection' but returns_dense=True"
            )

    def test_fit_is_empty_is_bool(self, algorithm):
        """``fit_is_empty`` must be a bool when present."""
        _name, _cls, _ovr, instance = algorithm
        val = instance.get_tag(
            "fit_is_empty", raise_error=False, tag_value_default=None
        )
        if val is not None:
            assert isinstance(val, bool)

    def test_no_unknown_tags(self, algorithm):
        """Every declared tag is a known tag (no retired or misspelt keys)."""
        _name, _cls, _ovr, instance = algorithm
        unknown = set(instance.get_tags()) - KNOWN_TAGS
        assert not unknown, f"{_name} declares unknown tags: {sorted(unknown)}"

    def test_supervision_tags_declared(self, algorithm):
        """Both supervision tags are declared as bools, at least one ``True``.

        ``capability:unsupervised`` and ``capability:semi_supervised`` have no
        default in the base classes: each detector states both.
        """
        _name, _cls, _ovr, instance = algorithm
        values = {}
        for tag in ("capability:unsupervised", "capability:semi_supervised"):
            val = instance.get_tag(tag, raise_error=False, tag_value_default=None)
            assert isinstance(val, bool), f"{_name}: '{tag}' must be a bool"
            values[tag] = val
        assert any(values.values()), (
            f"{_name} is neither unsupervised nor semi-supervised"
        )

    def test_python_dependencies_format(self, algorithm):
        """``python_dependencies`` is ``None`` or a list of module names."""
        _name, _cls, _ovr, instance = algorithm
        deps = instance.get_tag(
            "python_dependencies", raise_error=False, tag_value_default=None
        )
        if deps is None:
            return
        assert isinstance(deps, list) and deps, (
            f"{_name}: python_dependencies must be None or a non-empty list, "
            f"got {deps!r}"
        )
        for dep in deps:
            assert isinstance(dep, str) and _MODULE_NAME.fullmatch(dep), (
                f"{_name}: {dep!r} is not an importable module name"
            )

    def test_python_dependencies_match_test_overrides(self, algorithm):
        """The tag lists exactly the optional modules the test suite skips on.

        ``ALGORITHM_OVERRIDES[name].dependencies`` skips a detector when an
        optional module is missing; the tag must declare the same modules so
        that callers (e.g. a demo listing available detectors) can do the same.
        """
        _name, _cls, ovr, instance = algorithm
        deps = instance.get_tag(
            "python_dependencies", raise_error=False, tag_value_default=None
        )
        declared = set(deps) if isinstance(deps, list) else set()
        assert declared == set(ovr.dependencies), (
            f"{_name}: python_dependencies={deps!r} but the test suite skips on "
            f"{sorted(ovr.dependencies)}"
        )
