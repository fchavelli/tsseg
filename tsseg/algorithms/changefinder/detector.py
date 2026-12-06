"""ChangeFinder: two-stage outlier-to-change-point detection.

Implements the ChangeFinder algorithm from:
    Takeuchi & Yamanishi, "A Unifying Framework for Detecting Outliers and
    Change Points from Time Series", IEEE TKDE, 2006.

The algorithm operates in two stages:
    1. An SDAR model learns the time series online.  Each observation receives
       an outlier score (log-loss or quadratic loss).  A moving average of
       these scores produces a smoothed score series.
    2. A second SDAR model learns the smoothed score series.  A second moving
       average yields the final change-point score at each time step.

Change points are then selected by peak-picking on the final score curve.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import argrelextrema

from tsseg.algorithms._constructor import _deprecate_positional_args

from ..base import BaseSegmenter
from ..param_schema import (
    Closed,
    DataDependent,
    Interval,
    ParamDef,
    StrOptions,
)
from ..utils import (
    _fuse_channel_change_points,
    _tolerance_samples,
    consensus_change_points,
    multivariate_l2_norm,
)
from .sdar import SDAR


class ChangeFinderDetector(BaseSegmenter):
    """ChangeFinder change-point detector (Takeuchi & Yamanishi, 2006).

    Two-stage online method that reduces change-point detection to outlier
    detection.  An AR model with exponential discounting (SDAR) computes
    outlier scores; a moving average smooths them; a second SDAR + moving
    average produces a change-point score curve.  Peaks in the curve are
    returned as change points.

    Parameters
    ----------
    order : int, default=5
        AR order for both SDAR stages.
    discount : float, default=0.005
        Discounting rate *r* in (0, 1).  Controls how quickly the model
        forgets past observations.
    smooth_window : int, default=7
        Length *T* of the moving-average windows applied after each SDAR
        stage.
    score : str, default="logarithmic"
        Scoring function: ``"logarithmic"`` (negative log-likelihood) or
        ``"quadratic"`` (squared prediction error).
    score_model : {"predictive", "legacy"}, default="predictive"
        Predictive logarithmic loss uses the model learned before the point,
        including its residual variance. ``"legacy"`` reproduces historical
        updated-variance scoring. Quadratic loss is unchanged. Fixed thresholds
        and saved benchmark scores must be recalibrated when switching modes.
    n_cps : int or None, default=None
        Number of change points to return: the ``n_cps`` highest local maxima
        of the score curve that lie at least ``min_distance`` apart, whether
        they pass the threshold or not (fewer only when the curve has fewer
        such maxima).  If ``None``, all peaks above the threshold are
        returned.
    threshold : float or None, default=None
        Minimum score for a peak to be accepted as a change point when
        ``n_cps`` is ``None``.  When ``None``, a data-driven threshold of
        ``mean + threshold_factor * std`` of the non-zero scores is used.
    threshold_factor : float, default=2.0
        Number of standard deviations above the mean score of the
        data-driven threshold (used when ``threshold`` is ``None``).
    min_distance : int, default=10
        Minimum number of samples between successive change points.
    min_distance_fraction : float, default=0.0
        Minimum distance between successive change points as a fraction of
        the series length; the larger of ``min_distance`` and
        ``min_distance_fraction * n`` applies.
    multivariate_strategy : str, default="l2"
        Strategy for multivariate inputs: ``"l2"`` reduces to univariate
        via L2 norm; ``"ensembling"`` runs independently per channel and
        aggregates.
    tolerance : int or float, default=0.01
        Tolerance for aggregating change points across channels (ensembling
        strategy only); a float below 1 is a fraction of the series length.
        Without ``n_cps``, 0 means the minimum distance between change points.
    consensus : float, default=0.0
        Ensembling without ``n_cps``: a change point is returned only if at
        least ``consensus`` of the channels (one at least) support it. With
        ``n_cps``, at most ``n_cps`` change points, the best supported ones,
        are returned instead (fewer if the dropped ones leave too few).
    axis : int, default=0
        Time axis.

    References
    ----------
    .. [1] J. Takeuchi and K. Yamanishi, "A unifying framework for detecting
       outliers and change points from time series," IEEE TKDE, vol. 18,
       no. 4, pp. 482-492, 2006.
    """

    _tags = {
        "capability:univariate": True,
        "capability:multivariate": True,
        "fit_is_empty": True,
        "returns_dense": True,
        "detector_type": "change_point_detection",
        "capability:unsupervised": True,
        "capability:semi_supervised": True,
    }

    _parameter_schema = {
        "order": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="AR order for SDAR models.",
        ),
        "discount": ParamDef(
            constraint=Interval(float, 0, 1, Closed.NEITHER),
            description="Discounting rate r in (0, 1).",
        ),
        "smooth_window": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Moving-average window length T.",
        ),
        "score": ParamDef(
            constraint=StrOptions({"logarithmic", "quadratic"}),
            description="Scoring function for outlier scores.",
        ),
        "score_model": ParamDef(
            constraint=StrOptions({"predictive", "legacy"}),
            description="Previous-model predictive loss or legacy updated variance.",
        ),
        "n_cps": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Number of change points to return.",
            nullable=True,
        ),
        "threshold": ParamDef(
            constraint=Interval(float, 0, None, Closed.LEFT),
            description="Minimum peak score to accept as change point.",
            nullable=True,
        ),
        "threshold_factor": ParamDef(
            constraint=Interval(float, 0, None, Closed.LEFT),
            description="Standard deviations above the mean of the data-driven threshold.",
        ),
        "min_distance": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Minimum samples between successive change points.",
        ),
        "min_distance_fraction": ParamDef(
            constraint=Interval(float, 0, 1, Closed.LEFT),
            description="Minimum distance between change points, fraction of the length.",
        ),
        "multivariate_strategy": ParamDef(
            constraint=StrOptions({"l2", "ensembling"}),
            description="Strategy for multivariate data.",
        ),
        "tolerance": ParamDef(
            constraint=Interval(float, 0, None, Closed.LEFT),
            description="Tolerance for aggregating CPs in ensembling.",
        ),
        "consensus": ParamDef(
            constraint=Interval(float, 0, 1, Closed.BOTH),
            description="Fraction of channels that must agree (ensembling, no n_cps).",
        ),
        "_cross_constraints": [
            DataDependent(
                "order < n_samples",
                "AR order must be smaller than the series length.",
            ),
            DataDependent(
                "smooth_window < n_samples",
                "Smooth window must be smaller than the series length.",
            ),
        ],
    }

    @_deprecate_positional_args(
        "order",
        "discount",
        "smooth_window",
        "score",
        "n_cps",
        "threshold",
        "min_distance",
        "multivariate_strategy",
        "tolerance",
        "threshold_factor",
        "min_distance_fraction",
        "consensus",
        "axis",
    )
    def __init__(
        self,
        *,
        order: int = 5,
        discount: float = 0.005,
        smooth_window: int = 7,
        score: str = "logarithmic",
        n_cps: int | None = None,
        threshold: float | None = None,
        min_distance: int = 10,
        multivariate_strategy: str = "l2",
        tolerance: int | float = 0.01,
        threshold_factor: float = 2.0,
        min_distance_fraction: float = 0.0,
        consensus: float = 0.0,
        score_model: str = "predictive",
        axis: int = 0,
    ) -> None:
        self.order = order
        self.discount = discount
        self.smooth_window = smooth_window
        self.score = score
        self.score_model = score_model
        self.n_cps = n_cps
        self.threshold = threshold
        self.min_distance = min_distance
        self.multivariate_strategy = multivariate_strategy
        self.tolerance = tolerance
        self.threshold_factor = threshold_factor
        self.min_distance_fraction = min_distance_fraction
        self.consensus = consensus
        super().__init__(axis=axis)

    # ------------------------------------------------------------------
    # Core change-point scoring
    # ------------------------------------------------------------------

    def _changefinder_scores(self, signal: np.ndarray) -> np.ndarray:
        """Run the two-stage ChangeFinder pipeline on a 1-D signal.

        Returns the final change-point score curve (same length as *signal*).
        """
        n = len(signal)
        k = self.order
        T = self.smooth_window

        # ---- Stage 1: SDAR on raw signal ----
        sdar1 = SDAR(order=k, discount=self.discount)
        init_len = min(max(2 * k, 30), n)
        sdar1._init_from_batch(signal[:init_len])

        scores1 = np.zeros(n)
        for t in range(init_len, n):
            scores1[t], _ = sdar1.score_observation(
                signal[t], score=self.score, score_model=self.score_model
            )

        # Back-fill the init region with the median score so that stage 2
        # does not see an artificial jump from 0 to real scores.
        valid = scores1[init_len:]
        if len(valid) > 0:
            fill_val = float(np.median(valid))
            scores1[:init_len] = fill_val

        # ---- Moving average (stage 1 → smoothed scores) ----
        y = self._moving_average(scores1, T)

        # ---- Stage 2: SDAR on smoothed score series ----
        # Start stage 2 after a warm-up that covers init + smoothing
        warmup = init_len + T
        sdar2 = SDAR(order=k, discount=self.discount)
        init_len2 = min(max(2 * k, 30), n - warmup) if warmup < n else 0
        if init_len2 < k + 1:
            # Not enough data for a meaningful second stage
            return scores1

        sdar2._init_from_batch(y[warmup : warmup + init_len2])
        start2 = warmup + init_len2

        scores2 = np.zeros(n)
        for t in range(start2, n):
            scores2[t], _ = sdar2.score_observation(
                y[t], score=self.score, score_model=self.score_model
            )

        # ---- Moving average (stage 2 → final CP scores) ----
        cp_scores = self._moving_average(scores2, T)
        return cp_scores

    @staticmethod
    def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
        """Causal moving average with a rectangular window."""
        if window <= 1:
            return x.copy()
        kernel = np.ones(window) / window
        # Use 'full' mode then trim to preserve alignment
        smoothed = np.convolve(x, kernel, mode="full")[: len(x)]
        return smoothed

    # ------------------------------------------------------------------
    # Peak-based change-point selection
    # ------------------------------------------------------------------

    def _min_distance_samples(self, n: int) -> int:
        """Minimum distance between change points, in samples."""
        return max(
            int(self.min_distance), int(round(self.min_distance_fraction * n)), 1
        )

    def _select_peaks(self, scores: np.ndarray) -> np.ndarray:
        """Select change points as peaks of the score curve.

        The local maxima are taken by decreasing score, each at least
        ``min_distance`` from those already kept.  Without ``n_cps``, those
        above the threshold are returned.  With ``n_cps``, the first
        ``n_cps`` are returned; when fewer pass the threshold, the local
        maxima below it complete the selection, so that the output no longer
        depends on the threshold.
        """
        n = len(scores)
        min_dist = self._min_distance_samples(n)

        # Find local maxima
        order = max(min_dist // 2, 1)
        peaks = argrelextrema(scores, np.greater, order=order)[0]

        if len(peaks) == 0:
            return np.empty(0, dtype=np.int64)

        # Threshold
        if self.threshold is not None:
            thr = self.threshold
        else:
            # Data-driven: mean + threshold_factor * std of non-zero scores
            valid = scores[scores > 0]
            if len(valid) > 0:
                thr = float(np.mean(valid) + self.threshold_factor * np.std(valid))
            else:
                thr = 0.0
        above = scores[peaks] > thr

        # Candidates: the local maxima above the threshold; with n_cps, when
        # fewer than n_cps of them are kept, the local maxima below it
        # complete the selection.  Each group is taken by decreasing score,
        # with min_distance enforced.
        groups = [peaks[above]]
        if self.n_cps is not None:
            groups.append(peaks[~above])
        selected: list[int] = []
        for group in groups:
            for cp in group[np.argsort(scores[group])[::-1]]:
                if self.n_cps is not None and len(selected) >= self.n_cps:
                    break
                if cp < min_dist or cp > n - min_dist:
                    continue
                if selected and min(abs(cp - s) for s in selected) < min_dist:
                    continue
                selected.append(int(cp))

        selected.sort()
        return np.asarray(selected, dtype=np.int64)

    # ------------------------------------------------------------------
    # BaseSegmenter interface
    # ------------------------------------------------------------------

    def _predict(self, X: np.ndarray) -> np.ndarray:
        data = np.asarray(X, dtype=float)
        if data.ndim == 1:
            data = data[:, np.newaxis]

        n_samples, n_channels = data.shape

        if self.n_cps == 0 or n_samples < self.order + 2:
            return np.empty(0, dtype=np.int64)

        if n_channels > 1 and self.multivariate_strategy == "ensembling":
            return self._predict_ensembling(data)

        # Univariate or L2 reduction
        if n_channels > 1:
            signal = multivariate_l2_norm(data)
        else:
            signal = data.ravel()

        scores = self._changefinder_scores(signal)
        return self._select_peaks(scores)

    def _predict_ensembling(self, data: np.ndarray) -> np.ndarray:
        n_samples, n_channels = data.shape
        per_channel = [
            self._select_peaks(self._changefinder_scores(data[:, d]))
            for d in range(n_channels)
        ]
        if self.n_cps is None:
            return self._consensus_change_points(per_channel, n_samples)

        return _fuse_channel_change_points(
            per_channel,
            _tolerance_samples(self.tolerance, n_samples),
            n_cp=self.n_cps,
        )

    def _consensus_change_points(
        self, per_channel: list[np.ndarray], n_samples: int
    ) -> np.ndarray:
        """Change points detected by at least ``consensus`` of the channels."""
        if isinstance(self.tolerance, float) and 0 < self.tolerance < 1:
            tol = int(self.tolerance * n_samples)
        else:
            tol = int(self.tolerance)
        if tol <= 0:
            tol = self._min_distance_samples(n_samples)
        return consensus_change_points(per_channel, tol, self.consensus)

    @classmethod
    def _get_test_params(cls, parameter_set: str = "default"):
        return {
            "order": 3,
            "discount": 0.05,
            "smooth_window": 5,
            "min_distance": 10,
        }
