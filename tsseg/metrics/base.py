# SPDX-License-Identifier: AGPL-3.0-only
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np


class BaseMetric(ABC):
    """Base class for all metrics.

    ``compute`` takes the truth, the prediction and the keyword arguments that
    each metric names in its own signature.
    """

    def __init__(self, **kwargs: Any) -> None:
        """
        Initializes the metric with optional parameters.
        """
        for key, value in kwargs.items():
            setattr(self, key, value)

    @abstractmethod
    def compute(
        self,
        y_true: Sequence[int] | np.ndarray,
        y_pred: Sequence[int] | np.ndarray,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Computes the value of the metric.

        Args:
            y_true: Ground truth labels or change points.
            y_pred: Predicted labels or change points.
            **kwargs: Additional arguments for metric computation.

        Returns:
            A dictionary containing metric names and their values.
        """
        pass

    def __call__(
        self,
        y_true: Sequence[int] | np.ndarray,
        y_pred: Sequence[int] | np.ndarray,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Shortcut to call the compute method."""
        return self.compute(y_true, y_pred, **kwargs)
