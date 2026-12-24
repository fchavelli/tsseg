# SPDX-License-Identifier: AGPL-3.0-only AND BSD-3-Clause
# This module is adapted from aeon (https://github.com/aeon-toolkit/aeon),
# distributed under the license below. tsseg as a whole is distributed under
# the GNU Affero General Public License v3.0 (LICENSE at the repository root).
#
# BSD 3-Clause License
#
# Copyright (c) The aeon developers.
# Copyright (c) 2022 The sktime developers.
#
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Local base classes for tsseg algorithms.

This module vendors a minimal subset of the aeon estimator stack needed by
tsseg's detectors. It provides replacements for :class:`BaseSegmenter` and its
superclasses while avoiding a runtime dependency on the external ``aeon``
package. The implementation is transplanted from ``aeon`` commit history but
trimmed to the functionality used within this repository.

Notes
-----
Two key simplifications are applied compared to upstream aeon:

* Soft dependency checks are no-ops. The original aeon base classes verify
  additional packages via :func:`aeon.utils.validation._dependencies`. Since
  tsseg does not expose a plugin system, we skip those checks.
* Only array and pandas based inputs are supported. aeon supports a larger
  zoo of container types; here we keep the numpy/pandas conversion pathway that
  is exercised by the detectors.

The public API matches aeon's counterparts closely, so detector subclasses can
inherit without modifications. Any missing method raises a meaningful error to
help diagnose future divergence.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterable
from copy import deepcopy
from typing import Any, TypeVar

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.base import clone as sklearn_clone
from sklearn.exceptions import NotFittedError
from sklearn.utils import check_random_state

from ._dependencies import check_python_dependencies

# Public surface of this module.
__all__ = ["BaseAeonEstimator", "BaseSeriesEstimator", "BaseSegmenter"]

# Methods that return ``self`` or a copy keep the type of the detector.
_EstimatorT = TypeVar("_EstimatorT", bound="BaseAeonEstimator")
_SegmenterT = TypeVar("_SegmenterT", bound="BaseSegmenter")

# ---------------------------------------------------------------------------
# Type metadata
# ---------------------------------------------------------------------------

# These constants mirror ``aeon.utils.data_types`` but are intentionally minimal.
SERIES_INPUT_TYPES = (pd.Series, pd.DataFrame, np.ndarray)
SERIES_INNER_TYPES = {"np.ndarray", "pd.DataFrame"}


def _infer_inner_type(name: str) -> str:
    """Return the simplified name of a supported inner type."""

    if name.startswith("numpy") or name == "ndarray":
        return "np.ndarray"
    if name in {"Series", "DataFrame"}:
        return f"pd.{name}"
    return name


def _clone_parameter(value: Any) -> Any:
    """Copy a constructor parameter for :meth:`BaseAeonEstimator.clone`.

    Same copy as scikit-learn's ``clone(value, safe=False)``: containers are
    copied element by element, estimators are cloned and any other object is
    deep-copied. A tsseg estimator is cloned by its own ``clone``, which,
    unlike scikit-learn's, accepts a constructor that converts a parameter.
    """
    value_type = type(value)
    if value_type is dict:
        return {key: _clone_parameter(item) for key, item in value.items()}
    if value_type in (list, tuple, set, frozenset):
        return value_type([_clone_parameter(item) for item in value])
    if isinstance(value, BaseAeonEstimator):
        return value.clone()
    if hasattr(value, "get_params") and not isinstance(value, type):
        return sklearn_clone(value, safe=False)
    return deepcopy(value)


# ---------------------------------------------------------------------------
# Base estimator hierarchy
# ---------------------------------------------------------------------------


# Former tag name -> current one. The former names are accepted in ``_tags`` and
# ``set_tags``, and give a FutureWarning in ``get_tag`` and ``get_class_tag``.
_RENAMED_TAGS = {
    "capability:unsupervised": "capability:non_guided",
    "capability:semi_supervised": "capability:guided",
}


def _with_current_names(tags: dict[str, Any]) -> dict[str, Any]:
    return {_RENAMED_TAGS.get(name, name): value for name, value in tags.items()}


def _current_name(tag_name: str) -> str:
    if tag_name not in _RENAMED_TAGS:
        return tag_name
    current = _RENAMED_TAGS[tag_name]
    warnings.warn(
        f"the tag {tag_name!r} is renamed {current!r}; the former name will be "
        "removed in a future release",
        FutureWarning,
        stacklevel=3,
    )
    return current


class BaseAeonEstimator(BaseEstimator, ABC):
    """Minimal clone/reset/tag functionality matching aeon's BaseAeonEstimator."""

    _tags: dict[str, Any] = {
        "python_version": None,
        "python_dependencies": None,
        "cant_pickle": False,
        "non_deterministic": False,
        "algorithm_type": None,
        "capability:missing_values": False,
        "capability:multithreading": False,
    }

    def __init__(self) -> None:
        self.is_fitted = False
        self._tags_dynamic: dict[str, Any] = {}

        super().__init__()

    # ------------------------------------------------------------------
    # Tag utilities
    # ------------------------------------------------------------------

    @classmethod
    def get_class_tags(cls) -> dict[str, Any]:
        """Collect class tags respecting inheritance order."""

        collected: dict[str, Any] = {}
        for parent in reversed(cls.__mro__[:-2]):
            if hasattr(parent, "_tags"):
                collected.update(_with_current_names(parent._tags))
        return deepcopy(collected)

    @classmethod
    def get_class_tag(
        cls,
        tag_name: str,
        raise_error: bool = True,
        tag_value_default: Any | None = None,
    ) -> Any:
        """Return a tag value declared on the class hierarchy."""

        tag_name = _current_name(tag_name)
        tags = cls.get_class_tags()
        if tag_name in tags:
            return tags[tag_name]
        if raise_error:
            raise ValueError(f"Tag with name {tag_name} could not be found.")
        return tag_value_default

    def get_tags(self) -> dict[str, Any]:
        """Return tags with dynamic overrides applied."""

        tags = self.get_class_tags()
        tags.update(self._tags_dynamic)
        return deepcopy(tags)

    def get_tag(
        self,
        tag_name: str,
        raise_error: bool = True,
        tag_value_default: Any | None = None,
    ) -> Any:
        """Return a single tag value, including dynamic overrides."""

        tag_name = _current_name(tag_name)
        tags = self.get_tags()
        if tag_name in tags:
            return tags[tag_name]
        if raise_error:
            raise ValueError(f"Tag with name {tag_name} could not be found.")
        return tag_value_default

    def set_tags(self: _EstimatorT, **tag_dict: Any) -> _EstimatorT:
        """Set dynamic tags and return ``self`` for chaining."""

        self._tags_dynamic.update(_with_current_names(deepcopy(tag_dict)))
        return self

    # ------------------------------------------------------------------
    # Fitted parameter helpers
    # ------------------------------------------------------------------

    def get_fitted_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the fitted attributes, those whose name ends with ``_``.

        Parameters
        ----------
        deep : bool, default=True
            Whether to add those of a fitted attribute that is itself an
            estimator, under ``<attribute>__<name>``.

        Returns
        -------
        dict
            Value of each fitted attribute, by name.
        """
        self._check_is_fitted()
        return self._collect_fitted_params(self, deep)

    def _collect_fitted_params(self, est: Any, deep: bool) -> dict[str, Any]:
        params: dict[str, Any] = {}
        keys = [
            attr for attr in dir(est) if attr.endswith("_") and not attr.startswith("_")
        ]
        for key in keys:
            try:
                value = getattr(est, key)
            except AttributeError:
                continue

            params[key] = value
            if deep and isinstance(value, BaseEstimator):
                nested = self._collect_fitted_params(value, deep)
                params.update({f"{key}__{k}": v for k, v in nested.items()})
        return params

    # ------------------------------------------------------------------
    # Reset/clone utilities
    # ------------------------------------------------------------------

    def reset(
        self: _EstimatorT, keep: str | Iterable[str] | None = None
    ) -> _EstimatorT:
        """Return to the state after construction, with the current parameters.

        Parameters
        ----------
        keep : str or iterable of str, optional
            Attributes to keep. The estimator is unfitted all the same.

        Returns
        -------
        BaseAeonEstimator
            The estimator itself.
        """
        params = self.get_params(deep=False)
        attrs = [attr for attr in vars(self).keys() if "__" not in attr]

        if keep is None:
            keep_set: set[str] = set()
        elif isinstance(keep, str):
            keep_set = {keep}
        else:
            keep_set = set(keep)

        # scikit-learn pipelines attach this context for the duration of fit
        # and remove it themselves when fit exits.
        keep_set.add("_parent_callback_ctx")

        for attr in attrs:
            if attr not in keep_set:
                delattr(self, attr)

        self.__init__(**params)  # type: ignore[misc]
        return self

    def clone(
        self: _EstimatorT, random_state: int | np.random.RandomState | None = None
    ) -> _EstimatorT:
        """Return an unfitted estimator with the same parameters.

        Parameters
        ----------
        random_state : int, RandomState instance or None, default=None
            Seed of the clone. If not None and the estimator has a
            ``random_state`` parameter, the clone gets an integer drawn from
            ``check_random_state(random_state)`` instead, as in aeon; the same
            seed gives the same integer. If None, the clone keeps the
            ``random_state`` of the estimator.

        Returns
        -------
        BaseAeonEstimator
            New instance of ``type(self)`` built from copies of
            ``self.get_params(deep=False)``; the estimator itself is unchanged.

        Notes
        -----
        The parameters are copied as scikit-learn's ``clone`` (used by aeon)
        copies them: an estimator, also inside a dict, list, tuple or set, is
        cloned unfitted; any other object is deep-copied, so the clone shares
        no mutable parameter (dict, list, array, ``RandomState``...) with the
        estimator. Unlike scikit-learn's ``clone``, a constructor that
        converts a parameter (a list into a tuple, say) is accepted.

        With ``random_state``, as in aeon, an integer is drawn for each
        ``random_state`` and ``<name>__random_state`` key of
        ``get_params(deep=True)``, in sorted order: the estimator's own
        ``random_state`` is passed to the constructor, those of the estimators
        it takes as parameters are set with ``set_params``. A seed parameter
        with another name, such as ``seed``, is not set, as in aeon.
        """
        params = {
            name: _clone_parameter(value)
            for name, value in self.get_params(deep=False).items()
        }
        nested_seeds = {}
        if random_state is not None:
            rng = check_random_state(random_state)
            for key in sorted(self.get_params(deep=True)):
                if key == "random_state" or key.endswith("__random_state"):
                    nested_seeds[key] = rng.randint(np.iinfo(np.int32).max)
            if "random_state" in nested_seeds:
                params["random_state"] = nested_seeds.pop("random_state")
        estimator = type(self)(**params)
        if nested_seeds:
            estimator.set_params(**nested_seeds)
        return estimator

    # ------------------------------------------------------------------
    # Fitted status utilities
    # ------------------------------------------------------------------

    def __sklearn_is_fitted__(self) -> bool:
        """Report completed fitting using the same flag as tsseg's guards.

        Constructor metadata and partial diagnostics from a failed fit are
        not evidence of fitting. ``fit_is_empty`` permits prediction (and
        online updates) before fitting; it does not set ``is_fitted``.
        """
        return bool(getattr(self, "is_fitted", False))

    def _check_is_fitted(self) -> None:
        if not self.__sklearn_is_fitted__():
            raise NotFittedError(
                f"This instance of {self.__class__.__name__} has not been fitted yet;"
                " please call `fit` first."
            )


class BaseSeriesEstimator(BaseAeonEstimator):
    """Base class for single-series estimators with numpy/pandas support."""

    _tags: dict[str, Any] = {
        "capability:univariate": True,
        "capability:multivariate": False,
        "X_inner_type": "np.ndarray",
        "capability:missing_values": False,
    }

    def __init__(self, axis: int) -> None:
        if axis not in (0, 1):
            raise ValueError("axis should be 0 or 1")
        self.axis = axis
        self.metadata_: dict[str, Any] = {}
        super().__init__()

    # ------------------------------------------------------------------
    # Data preparation helpers
    # ------------------------------------------------------------------

    def _preprocess_series(self, X: Any, axis: int, store_metadata: bool) -> Any:
        metadata = self._check_X(X, axis)
        if store_metadata:
            self.metadata_ = metadata
            # Build a data-context dict consumable by param_schema validation.
            self._data_context = self._build_data_context(X, axis, metadata)
        return self._convert_X(X, axis)

    @staticmethod
    def _build_data_context(
        X: Any, axis: int, metadata: dict[str, Any]
    ) -> dict[str, Any]:
        """Extract data dimensions as a plain dict for constraint evaluation."""
        ctx: dict[str, Any] = {}
        ctx["n_channels"] = metadata.get("n_channels", 1)
        if isinstance(X, np.ndarray):
            ctx["n_samples"] = X.shape[0] if axis == 0 else X.shape[-1]
        elif hasattr(X, "shape"):
            ctx["n_samples"] = X.shape[0] if axis == 0 else X.shape[-1]
        else:
            ctx["n_samples"] = len(X)
        return ctx

    def _check_X(
        self, X: Any, axis: int, *, allow_empty: bool = False
    ) -> dict[str, Any]:
        if axis not in (0, 1):
            raise ValueError(f"Input axis should be 0 or 1, saw {axis}")

        if isinstance(X, np.ndarray):
            if not (
                np.issubdtype(X.dtype, np.integer)
                or np.issubdtype(X.dtype, np.floating)
            ):
                raise ValueError("dtype for np.ndarray must be float or int")
        elif isinstance(X, pd.Series):
            if not pd.api.types.is_numeric_dtype(X):
                raise ValueError("pd.Series dtype must be numeric")
        elif isinstance(X, pd.DataFrame):
            if not all(pd.api.types.is_numeric_dtype(X[col]) for col in X.columns):
                raise ValueError("pd.DataFrame dtype must be numeric")
        else:
            raise ValueError(
                f"Input type of X should be one of {SERIES_INPUT_TYPES}, saw {type(X)}"
            )

        metadata: dict[str, Any] = {}

        if getattr(X, "ndim", 1) > 2:
            raise ValueError("X must have at most 2 dimensions for multivariate data")

        if X.ndim == 0:
            raise ValueError("X must be a one- or two-dimensional time series")
        if any(size == 0 for size in X.shape) and (
            not allow_empty or (X.ndim == 2 and X.shape[1 - axis] == 0)
        ):
            raise ValueError("X must contain at least one time point and one channel")

        if getattr(X, "ndim", 1) == 1:
            metadata["multivariate"] = False
            metadata["n_channels"] = 1
        else:
            channel_idx = 0 if axis == 1 else 1
            metadata["multivariate"] = X.shape[channel_idx] > 1
            metadata["n_channels"] = X.shape[channel_idx]

        if isinstance(X, np.ndarray):
            metadata["missing_values"] = np.isnan(X).any()
        else:
            metadata["missing_values"] = (
                X.isna().any().any() if isinstance(X, pd.DataFrame) else X.isna().any()
            )

        if metadata["missing_values"] and not self.get_tag("capability:missing_values"):
            raise ValueError(
                f"Missing values not supported by {self.__class__.__name__}"
            )
        if metadata["multivariate"] and not self.get_tag("capability:multivariate"):
            raise ValueError(
                f"Multivariate data not supported by {self.__class__.__name__}"
            )
        if not metadata["multivariate"] and not self.get_tag("capability:univariate"):
            raise ValueError(
                f"Univariate data not supported by {self.__class__.__name__}"
            )

        return metadata

    def _convert_X(self, X: Any, axis: int) -> Any:
        """Convert ``X`` to the inner type, with the time points along the rows.

        ``axis`` is the time axis of the input. Whatever ``self.axis``, the
        result has shape ``(n_timepoints, n_channels)``, a univariate series
        included: this is the layout ``_fit`` and ``_predict`` receive.
        """
        if axis not in (0, 1):
            raise ValueError(f"Input axis should be 0 or 1, saw {axis}")

        # Adding a channel dimension must not turn a vector into axis-1 input.
        transpose = axis == 1 and getattr(X, "ndim", None) == 2
        inner_type_name = self.get_tag("X_inner_type")
        if isinstance(inner_type_name, list):
            inner_type_name = inner_type_name[0]
        target = _infer_inner_type(inner_type_name.split(".")[-1])

        if isinstance(X, pd.Series):
            if target == "np.ndarray":
                X = X.to_numpy()
            else:
                X = X.to_frame()
        elif isinstance(X, pd.DataFrame):
            if target == "np.ndarray":
                X = X.to_numpy()
        elif isinstance(X, np.ndarray):
            if target == "pd.DataFrame":
                X = pd.DataFrame(X)
        else:
            raise ValueError(
                f"Unsupported inner type {target} derived from {inner_type_name}"
            )

        if isinstance(X, np.ndarray):
            if X.ndim == 1:
                X = X[:, np.newaxis]
            elif transpose:
                X = X.T
        elif isinstance(X, pd.DataFrame):
            if transpose:
                X = X.transpose()

        return X


class BaseSegmenter(BaseSeriesEstimator):
    """Base class for segmentation algorithms, based on aeon's API.

    Subclasses implement ``_predict`` and, unless their tag ``fit_is_empty`` is
    ``True``, ``_fit``. Both receive an array of shape
    ``(n_timepoints, n_channels)``, whatever the layout of the input.

    Parameters
    ----------
    axis : {0, 1}
        Time axis of two-dimensional inputs: ``0`` for
        ``(n_timepoints, n_channels)``, ``1`` for ``(n_channels, n_timepoints)``.

    Attributes
    ----------
    is_fitted : bool
        Whether ``fit`` has completed.
    """

    _tags: dict[str, Any] = {
        "X_inner_type": "np.ndarray",
        "fit_is_empty": True,
        "requires_y": False,
        "returns_dense": True,
        "python_dependencies": None,
        # True for the online detectors of tsseg.algorithms.base_online
        "capability:online": False,
    }

    # Declarative parameter constraints — override in subclasses.
    # See :mod:`tsseg.algorithms.param_schema` for the constraint vocabulary.
    _parameter_schema: dict[str, Any] = {}

    def __init__(self, axis: int) -> None:
        # As aeon's ``_check_estimator_deps``: a detector's module imports
        # without its optional dependencies, which are checked here.
        check_python_dependencies(self)
        super().__init__(axis=axis)

    # Public API -------------------------------------------------------

    def fit(
        self: _SegmenterT, X: Any, y: Any | None = None, axis: int | None = None
    ) -> _SegmenterT:
        """Fit the detector to a series.

        Does nothing but set ``is_fitted`` when the tag ``fit_is_empty`` is
        ``True``: ``predict`` then does all the work.

        Parameters
        ----------
        X : np.ndarray, pd.Series or pd.DataFrame
            Numeric series, one-dimensional or two-dimensional.
        y : array-like, optional
            Read only by a detector whose tag ``requires_y`` is ``True``, which
            no detector of tsseg is. To give the number of change points or
            states, see :func:`~tsseg.algorithms.utils.set_supervision`.
        axis : {0, 1}, optional
            Time axis of ``X``; defaults to the ``axis`` of the constructor.

        Returns
        -------
        BaseSegmenter
            The detector itself.

        Raises
        ------
        ValueError
            If ``X`` has a type, a shape or missing values that the detector
            does not accept, or if a parameter is out of its bounds.
        """
        if self.get_tag("fit_is_empty"):
            self.is_fitted = True
            return self

        if self.get_tag("requires_y") and y is None:
            raise ValueError("Tag requires_y is true, but fit called with y=None")

        self.reset()

        if axis is None:
            axis = self.axis

        X_inner = self._preprocess_series(X, axis, store_metadata=True)

        # --- Parameter validation (opt-in via _parameter_schema) ---------
        self._validate_parameter_schema()

        if y is not None:
            self._check_y(y)

        self._fit(X=X_inner, y=y)
        self.is_fitted = True
        return self

    def _validate_parameter_schema(self) -> None:
        """Run declarative parameter validation if a schema is declared.

        Called automatically from :meth:`fit` after preprocessing (so that
        ``_data_context`` is available).  Does nothing when
        ``_parameter_schema`` is empty.
        """
        from .param_schema import validate_params

        data_ctx = getattr(self, "_data_context", None)
        errors = validate_params(self, data_ctx=data_ctx)
        if errors:
            raise ValueError(
                f"{self.__class__.__name__} parameter validation failed:\n"
                + "\n".join(f"  - {e}" for e in errors)
            )

    def predict(self, X: Any, axis: int | None = None) -> np.ndarray:
        """Segment a series.

        Parameters
        ----------
        X : np.ndarray, pd.Series or pd.DataFrame
            Numeric series, one-dimensional or two-dimensional.
        axis : {0, 1}, optional
            Time axis of ``X``; defaults to the ``axis`` of the constructor.

        Returns
        -------
        np.ndarray
            For change point detection (tag ``returns_dense`` is ``True``), the
            sorted indices of the first point of each new segment, without
            ``0`` and ``n_timepoints``. For state detection, one integer label
            per time point; only the equality of two labels has a meaning.

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If the detector must be fitted first (tag ``fit_is_empty`` is
            ``False``).
        """
        if not self.get_tag("fit_is_empty"):
            self._check_is_fitted()

        if axis is None:
            axis = self.axis

        X_inner = self._preprocess_series(X, axis, store_metadata=True)

        # Validate on predict for fit_is_empty detectors that skip fit()
        if self.get_tag("fit_is_empty"):
            self._validate_parameter_schema()

        return self._predict(X_inner)

    def fit_predict(
        self, X: Any, y: Any | None = None, axis: int | None = None
    ) -> np.ndarray:
        """Fit the detector to a series and segment it.

        Same parameters as :meth:`fit`, same result as :meth:`predict`.
        """
        self.fit(X, y, axis=axis)
        return self.predict(X, axis=axis)

    # Hooks for subclasses ---------------------------------------------

    @classmethod
    def get_parameter_schema(cls) -> dict[str, Any]:
        """Return the resolved parameter schema (MRO-merged).

        See :func:`tsseg.algorithms.param_schema.get_parameter_schema`.
        """
        from .param_schema import get_parameter_schema as _get_schema

        return _get_schema(cls)

    def _fit(self, X: Any, y: Any | None) -> Any:
        return self

    @abstractmethod
    def _predict(self, X: Any) -> np.ndarray: ...

    # Helper utilities -------------------------------------------------

    def _check_y(self, y: Any) -> None:
        if isinstance(y, np.ndarray):
            if y.ndim > 1:
                raise ValueError("y input as np.ndarray should be 1D")
            if not (
                np.issubdtype(y.dtype, np.integer)
                or np.issubdtype(y.dtype, np.floating)
            ):
                raise ValueError("y input must contain floats or ints")
        elif isinstance(y, pd.Series):
            if not pd.api.types.is_numeric_dtype(y):
                raise ValueError("y input as pd.Series must be numeric")
        elif isinstance(y, pd.DataFrame):
            if y.shape[1] != 1:
                raise ValueError(
                    "y input as pd.DataFrame should have a single column series, "
                    f"saw {y.shape[1]} columns"
                )
            if not all(pd.api.types.is_numeric_dtype(y[col]) for col in y.columns):
                raise ValueError("y input as pd.DataFrame must be numeric")
        else:
            raise ValueError(
                f"Error in input type for y: it should be one of {SERIES_INPUT_TYPES}, saw {type(y)}"
            )

    # Convenience converters -------------------------------------------

    @classmethod
    def to_classification(cls, change_points: list[int], length: int) -> np.ndarray:
        """Return an array of ``length`` zeros with a 1 at each change point."""
        labels = np.zeros(length, dtype=int)
        labels[change_points] = 1
        return labels

    @classmethod
    def to_clusters(cls, change_points: list[int], length: int) -> np.ndarray:
        """Return one label per time point, numbering the segments from 0."""
        labels = np.zeros(length, dtype=int)
        for cp in change_points:
            labels[cp:] += 1
        return labels
