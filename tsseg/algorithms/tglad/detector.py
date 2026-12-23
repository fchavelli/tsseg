# SPDX-License-Identifier: AGPL-3.0-only
"""tGLAD change point detector (Imani and Shrivastava, AALTD 2023)."""

from __future__ import annotations

import warnings

import numpy as np

from ..base import BaseSegmenter
from ..param_schema import (
    Closed,
    DataDependent,
    DependsOn,
    HasType,
    Interval,
    ParamDef,
)

__all__ = ["TGLADDetector"]


def _window_starts(n_timepoints: int, window_size: int, stride: int) -> np.ndarray:
    """Starts of the windows; the last window ends with the series."""
    last = n_timepoints - window_size
    starts = np.arange(0, last + 1, stride)
    return starts if starts[-1] == last else np.append(starts, last)


def _centred_windows(X: np.ndarray, starts: np.ndarray, window_size: int):
    """Yield each window with its channels min-max scaled, then centred.

    A channel that is constant in a window gives zeros.
    """
    for start in starts:
        window = X[start : start + window_size]
        low = window.min(axis=0)
        span = window.max(axis=0) - low
        scaled = (window - low) / np.where(span > 0, span, 1.0)
        yield (scaled - scaled.mean(axis=0)) * (span > 0)


def _window_correlations(
    X: np.ndarray, starts: np.ndarray, window_size: int, eval_offset: float
) -> np.ndarray:
    """Correlation matrix of the channels in each window.

    A channel that is constant in a window is uncorrelated with the others.
    When the smallest eigenvalue is below ``eval_offset``, the diagonal is
    raised by the difference.
    """
    n_channels = X.shape[1]
    correlations = np.empty((len(starts), n_channels, n_channels))
    for i, window in enumerate(_centred_windows(X, starts, window_size)):
        norms = np.sqrt((window**2).sum(axis=0))
        window = window / np.where(norms > 0, norms, 1.0)
        correlations[i] = window.T @ window
        np.fill_diagonal(correlations[i], 1.0)
    smallest = np.linalg.eigvalsh(correlations)[:, 0]
    shift = np.maximum(eval_offset - smallest, 0.0)
    return correlations + shift[:, None, None] * np.eye(n_channels)


def _single_channel_summaries(
    X: np.ndarray, starts: np.ndarray, window_size: int, eval_offset: float
) -> np.ndarray:
    """Precision of the only channel, min-max scaled, in each window.

    The minimum of the uGLAD loss for a variance ``s`` is ``1 / s``: there is
    nothing to train. A constant window takes ``eval_offset`` as variance.
    """
    variances = np.array(
        [(window**2).mean() for window in _centred_windows(X, starts, window_size)]
    )
    return 1.0 / np.where(variances > 0, variances, eval_offset)


def _graph_summaries(precisions: np.ndarray) -> np.ndarray:
    """Sum of the partial correlations of each graph, each pair counted once."""
    scale = np.sqrt(np.diagonal(precisions, axis1=1, axis2=2))
    partial = -precisions / (scale[:, :, None] * scale[:, None, :])
    rows, columns = np.triu_indices(precisions.shape[1], k=1)
    return partial[:, rows, columns].sum(axis=1)


def _second_differences(summaries: np.ndarray) -> np.ndarray:
    """Absolute second difference at each window, 0 at the first and the last."""
    scores = np.zeros(len(summaries))
    if len(summaries) > 2:
        scores[1:-1] = np.abs(np.diff(summaries, n=2))
    return scores


def _select(
    scores: np.ndarray, starts: np.ndarray, threshold: float, min_spacing: int
) -> np.ndarray:
    """Starts of the windows whose score reaches ``threshold``, spaced out."""
    change_points: list[int] = []
    for start in starts[scores >= threshold]:
        if not change_points or start - change_points[-1] >= min_spacing:
            change_points.append(int(start))
    return np.asarray(change_points, dtype=np.int64)


class TGLADDetector(BaseSegmenter):
    r"""Change point detection from the conditional independence graphs of windows.

    The series is cut into overlapping windows. For each window, tGLAD
    estimates a precision matrix :math:`\Theta`, whose partial correlations
    :math:`-\Theta_{pq} / \sqrt{\Theta_{pp} \Theta_{qq}}` are the edges of a
    conditional independence graph over the channels. The precision matrices
    of a batch of windows come from one uGLAD model: a graphical lasso solver
    unrolled into a small network, trained on that batch without labels.

    The score of a window is the absolute second difference, across windows,
    of the sum of the partial correlations (steps C1 and C2 of the paper). A
    change point is the start of each window whose score reaches
    ``threshold``.

    Parameters
    ----------
    window_size : int, default=512
        Number of time steps per window.
    stride : int, default=128
        Step between successive windows. The last window ends with the series.
    batch_size : int, default=8
        Number of successive windows that share one uGLAD model.
    threshold : float, default=0.5
        Minimum score of a window that gives a change point.
    min_spacing : int, optional
        Minimum distance (in samples) between two change points. Defaults to
        ``stride`` when ``None``.
    epochs : int, default=2000
        Number of training epochs per batch. Fewer epochs run faster but
        shrink the partial correlations, and with them the scores (see Notes).
    learning_rate : float, default=0.001
        Learning rate of Adam.
    glad_iterations : int, default=5
        Number of unrolled iterations of GLAD (``L`` in the uGLAD paper).
    eval_offset : float, default=0.01
        Smallest eigenvalue allowed for the correlation matrix of a window:
        when it is lower (nearly collinear channels), the diagonal is raised
        by the difference.
    random_state : int or None, default=None
        Seed of the initial weights of the uGLAD models. ``None`` uses 0, so
        the detector is deterministic by default.
    verbose : bool, default=False
        Print the training loss about ten times per batch, and the runtime.
    axis : int, default=0
        Time axis of ``X``. ``0`` assumes ``(n_timepoints, n_channels)``.

    Attributes
    ----------
    change_points_ : np.ndarray
        Change points of the series given to ``fit``.
    change_scores_ : np.ndarray
        Score of each window; 0 for the first and the last, which have no
        second difference.

    Notes
    -----
    - Scale: a graph is estimated from the correlation matrix of its window,
      so the result does not depend on the unit of a channel. A channel that
      is constant in a window has no edge there.
    - Training length: the loss of uGLAD (eq. 5 of [2]_) has no sparsity
      penalty; its minimum is the inverse of the correlation matrix. The
      soft thresholds of the network, which are learned, shrink the partial
      correlations at first and less and less as the training goes on. Fewer
      epochs thus give smaller scores, for the same ``threshold``.
    - Several change points per transition: every window whose score reaches
      ``threshold`` gives a change point at its start, at least
      ``min_spacing`` apart, so the windows around one transition can give
      one each. The allocation algorithm of the paper instead marks the
      points around each such window as a transition.
    - Univariate series: one channel has no partial correlation. The summary
      of a window is then the precision of that channel after min-max scaling
      in the window, a fallback that is not in the papers. It follows the
      shape of the distribution of the values in the window, not their
      variance, and varies by far more than the default ``threshold`` within
      a stationary segment, so that most windows give a change point.

    TGLAD segments the series given to ``fit``: ``predict(X)`` returns those
    change points when ``X`` has the same values, and otherwise segments ``X``
    with a new fit (new uGLAD models, trained on ``X``), with a warning,
    leaving the fitted attributes unchanged.

    References
    ----------
    .. [1] S. Imani and H. Shrivastava, "Are uGLAD? Time will tell!", AALTD
       workshop at ECML-PKDD, 2023. https://arxiv.org/abs/2303.11647
    .. [2] H. Shrivastava, U. Chajewska, R. Abraham and X. Chen, "uGLAD:
       Sparse graph recovery by optimizing deep unrolled networks", 2022.
       https://arxiv.org/abs/2205.11610
    .. [3] H. Shrivastava et al., "GLAD: Learning sparse graph recovery",
       ICLR 2020. https://arxiv.org/abs/1906.00271
    """

    _tags = {
        "capability:univariate": True,
        "capability:multivariate": True,
        "fit_is_empty": False,
        "returns_dense": True,
        "detector_type": "change_point_detection",
        "python_dependencies": ["torch"],
        "capability:unsupervised": True,
        "capability:semi_supervised": False,
    }

    _parameter_schema = {
        "window_size": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of time steps per window.",
            group="windowing",
        ),
        "stride": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Step between successive windows.",
            group="windowing",
        ),
        "batch_size": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of successive windows that share one uGLAD model.",
            group="training",
        ),
        "threshold": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Window score threshold for emitting a change point.",
        ),
        "min_spacing": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Minimum distance between emitted change points.",
            nullable=True,
        ),
        "epochs": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of training epochs per batch.",
            group="training",
        ),
        "learning_rate": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Learning rate of Adam.",
            group="training",
        ),
        "glad_iterations": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of unrolled GLAD iterations.",
            group="training",
        ),
        "eval_offset": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Smallest eigenvalue allowed for a window correlation matrix.",
        ),
        "random_state": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Seed of the initial weights (None uses 0).",
            group="training",
            nullable=True,
        ),
        "verbose": ParamDef(
            constraint=HasType((bool,)),
            description="Print the training loss.",
            ui_hidden=True,
        ),
        "_cross_constraints": [
            DependsOn("stride <= window_size", "stride must be <= window_size"),
            DataDependent(
                "window_size <= n_samples",
                "Series must have at least window_size samples",
            ),
        ],
    }

    def __init__(
        self,
        *,
        window_size: int = 512,
        stride: int = 128,
        batch_size: int = 8,
        threshold: float = 0.5,
        min_spacing: int | None = None,
        epochs: int = 2000,
        learning_rate: float = 1e-3,
        glad_iterations: int = 5,
        eval_offset: float = 0.01,
        random_state: int | None = None,
        verbose: bool = False,
        axis: int = 0,
    ) -> None:
        self.window_size = window_size
        self.stride = stride
        self.batch_size = batch_size
        self.threshold = threshold
        self.min_spacing = min_spacing
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.glad_iterations = glad_iterations
        self.eval_offset = eval_offset
        self.random_state = random_state
        self.verbose = verbose
        super().__init__(axis=axis)

    def _fit(self, X, y=None):
        X = np.array(X, dtype=np.float64)
        starts = _window_starts(len(X), self.window_size, self.stride)
        if X.shape[1] == 1:
            summaries = _single_channel_summaries(
                X, starts, self.window_size, self.eval_offset
            )
        else:
            summaries = _graph_summaries(self._precisions(X, starts))
        spacing = self.stride if self.min_spacing is None else self.min_spacing
        self._X = X
        self.change_scores_ = _second_differences(summaries)
        self.change_points_ = _select(
            self.change_scores_, starts, self.threshold, spacing
        )
        return self

    def _precisions(self, X: np.ndarray, starts: np.ndarray) -> np.ndarray:
        """Precision matrix of each window, from one uGLAD model per batch."""
        from . import _core

        correlations = _window_correlations(
            X, starts, self.window_size, self.eval_offset
        )
        return np.concatenate(
            [
                _core.recover_precisions(
                    correlations[first : first + self.batch_size],
                    epochs=self.epochs,
                    learning_rate=self.learning_rate,
                    n_iterations=self.glad_iterations,
                    seed=self.random_state or 0,
                    verbose=self.verbose,
                )
                for first in range(0, len(starts), self.batch_size)
            ]
        )

    def _predict(self, X):
        """Return the change points of ``X``.

        If the values of ``X`` differ from those given to ``fit``, ``X`` is
        segmented with a new fit, with a warning, and the fitted attributes
        are left unchanged.
        """
        if np.array_equal(X, self._X):
            return self.change_points_.copy()
        warnings.warn(
            "Input data X differs from that given to fit(): segmenting X with "
            "a new fit, without updating the fitted attributes. To store them, "
            "use fit(X) or fit_predict(X).",
            UserWarning,
            stacklevel=3,
        )
        # X is already time-major, whatever self.axis
        return self.clone().fit(X, axis=0).change_points_
