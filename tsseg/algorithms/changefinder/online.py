# SPDX-License-Identifier: AGPL-3.0-only
"""ChangeFinder online: the two-stage SDAR score with causal alarms."""

from __future__ import annotations

import math

import numpy as np

from ..base_online import BaseOnlineSegmenter, make_events
from ..param_schema import Closed, Interval, ParamDef, StrOptions
from ..utils import multivariate_l2_norm
from .sdar import SDAR

__all__ = ["ChangeFinderOnlineDetector"]


class _ScoreStream:
    """ChangeFinder score of :class:`ChangeFinderDetector`, point by point.

    Stage 1 learns an SDAR model on the first ``n_init`` points, then scores
    every later point; the stage-1 scores are averaged over ``T`` points (the
    series ``y``). Stage 2 learns a second SDAR model on ``y`` from index
    ``n_init + T`` during ``n_init`` points, then scores ``y``; the change
    point score is the average of the stage-2 scores over ``T`` points, the
    scores before stage 2 counting as zeros. Each index takes the value of
    ``ChangeFinderDetector._changefinder_scores`` on any series long enough
    for stage 2 to start (``2 * n_init + T`` points).
    """

    def __init__(
        self,
        order: int,
        discount: float,
        T: int,
        score: str,
        score_model: str = "predictive",
    ) -> None:
        self.T = T
        self.use_log = score == "logarithmic"
        self.score = score
        self.score_model = score_model
        self.n_init = max(2 * order, 30)
        self.warmup = self.n_init + T  # first index of y fed to stage 2
        self.start2 = self.warmup + self.n_init  # first stage-2 score
        self.sdar1 = SDAR(order=order, discount=discount)
        self.sdar2 = SDAR(order=order, discount=discount)
        self.init1: list[float] = []
        self.init2: list[float] = []
        self.kernel = np.ones(T) / T
        self.ring1 = np.zeros(T)  # last T stage-1 scores, oldest first
        self.ring2 = np.zeros(T)  # last T stage-2 scores, zeros before start2
        self.t = 0  # index of the next point

    def _loss(self, model: SDAR, value: float) -> tuple[float, float]:
        return model.score_observation(
            value, score=self.score, score_model=self.score_model
        )

    def _average(self, ring: np.ndarray) -> float:
        # Same convolution as ChangeFinderDetector._moving_average, so that
        # both give the same floating point values.
        if self.T <= 1:
            return float(ring[-1])
        return float(np.convolve(ring, self.kernel, mode="valid")[0])

    @staticmethod
    def _push(ring: np.ndarray, value: float) -> None:
        ring[:-1] = ring[1:]
        ring[-1] = value

    def step(self, value: float) -> tuple[float | None, float]:
        """Ingest one point; return its stage-1 score and its change score.

        The stage-1 score is ``None`` during the stage-1 initialisation and the
        change score is 0 before stage 2 starts.
        """
        t = self.t
        self.t += 1
        if t < self.n_init:
            self.init1.append(value)
            if t == self.n_init - 1:
                self.sdar1._init_from_batch(np.asarray(self.init1))
                self.init1 = []
            return None, 0.0

        s1, _ = self._loss(self.sdar1, value)
        self._push(self.ring1, s1)
        if t < self.warmup:
            return s1, 0.0
        y = self._average(self.ring1)
        if t < self.start2:
            self.init2.append(y)
            if t == self.start2 - 1:
                self.sdar2._init_from_batch(np.asarray(self.init2))
                self.init2 = []
            return s1, 0.0

        s2, _ = self._loss(self.sdar2, y)
        self._push(self.ring2, s2)
        return s1, self._average(self.ring2)


#: Scores that the data-driven threshold learns from before the first alarm.
_N_SCORES = 100


class _AlarmStream:
    """Score stream, threshold and alarm rule of one stream."""

    def __init__(self, detector: ChangeFinderOnlineDetector) -> None:
        self.scores = _ScoreStream(
            detector.order,
            detector.discount,
            detector.smooth_window,
            detector.score,
            detector.score_model,
        )
        T = detector.smooth_window
        #: first index whose change score averages T stage-2 scores
        self.first_alarm = self.scores.start2 + T - 1
        self.threshold = detector.threshold
        self.factor = float(detector.threshold_factor)
        self.min_distance = int(detector.min_distance)
        # stage-1 scores of the last T points, to place the change point
        self.recent = np.full(T, -np.inf)
        # discounted mean and variance of the scores
        self.rate = float(detector.discount)
        self.count = 0
        self.mean = 0.0
        self.variance = 0.0
        self.was_above = False
        self.last_position = 0
        self.last_detection = None

    def current_threshold(self) -> float:
        if self.threshold is not None:
            return float(self.threshold)
        if self.count < _N_SCORES:
            return math.inf
        return self.mean + self.factor * math.sqrt(self.variance)

    def _learn(self, score: float) -> None:
        """Update the discounted moments (plain averages on the first scores)."""
        self.count += 1
        weight = max(self.rate, 1.0 / self.count)
        delta = score - self.mean
        self.mean += weight * delta
        self.variance = (1.0 - weight) * (self.variance + weight * delta * delta)

    def step(self, t: int, value: float) -> tuple[int, float] | None:
        """Ingest the point of index ``t``; return ``(position, score)``."""
        s1, score = self.scores.step(value)
        if s1 is None:
            return None
        self.recent[:-1] = self.recent[1:]
        self.recent[-1] = s1
        if t < self.scores.start2:
            return None

        above = score > self.current_threshold()
        if self.threshold is None and t >= self.first_alarm:
            # After the comparison: a score does not raise its own threshold.
            self._learn(score)
        crossed = above and not self.was_above
        self.was_above = above
        if not crossed or t < self.first_alarm:
            return None
        if (
            self.last_detection is not None
            and t - self.last_detection < self.min_distance
        ):
            return None

        # Place the change point at the largest stage-1 score among the last
        # T points, after the previous change point.
        lookback = self.recent.shape[0]
        first = max(t - lookback + 1, self.last_position + 1)
        window = self.recent[first - (t - lookback + 1) :]
        position = first + int(np.argmax(window))
        self.last_position = position
        self.last_detection = t
        return position, score


class ChangeFinderOnlineDetector(BaseOnlineSegmenter):
    """ChangeFinder online change point detector (Takeuchi & Yamanishi, 2006).

    The online counterpart of :class:`ChangeFinderDetector`: the same
    two-stage score, computed as the stream arrives, and an alarm each time
    the score crosses a threshold. A first SDAR model (autoregressive, with
    discounted learning) scores each point by its prediction loss; these
    scores are averaged over the last ``smooth_window`` points; a second SDAR
    model scores that averaged series, and the average of its losses over the
    last ``smooth_window`` points is the change point score. Each alarm is
    emitted once, as an event whose detection time is the point that raised
    it and whose position is the point of largest first-stage score among
    the last ``smooth_window`` points.

    Parameters
    ----------
    order : int, default=5
        AR order of both SDAR models.
    discount : float, default=0.005
        Discounting rate *r* in (0, 1) of both SDAR models: larger values
        forget the past faster.
    smooth_window : int, default=7
        Length *T* of both moving averages, and of the look-back window that
        places a change point.
    score : {"logarithmic", "quadratic"}, default="logarithmic"
        Loss of both stages: Gaussian negative log-likelihood or squared
        prediction error.
    score_model : {"predictive", "legacy"}, default="predictive"
        Use the previous model's variance for predictive logarithmic loss.
        ``"legacy"`` reproduces historical updated-variance scores. Recalibrate
        fixed thresholds and recompute results when changing modes; quadratic
        loss is unchanged.
    threshold : float or None, default=None
        Alarm threshold on the change point score. ``None`` uses, at each
        point, ``mean + threshold_factor * std`` of the past scores, which are
        forgotten at the rate ``discount``; no alarm is raised on the first
        100 scores. With the logarithmic loss, scores can be negative, and so
        can a fixed threshold.
    threshold_factor : float, default=5.5
        Number of standard deviations of the data-driven threshold. The
        default gives about 10 false alarms per 10,000 points of white noise.
    min_distance : int, default=20
        Refractory period: an alarm is ignored if it comes less than
        ``min_distance`` points after the previous one (the paper's alarm
        policy, Section 5.2, with 20 points).
    axis : int, default=0
        Time axis of the input.

    Notes
    -----
    **Score.** The change point score at each index equals that of
    :class:`ChangeFinderDetector` with the same ``order``, ``discount``,
    ``smooth_window`` and ``score``: both use the same SDAR code, and every
    value depends on past points only. As in the batch class, the
    default logarithmic loss uses the mean and residual variance learned up
    to the previous point (equation (1), Fig. 1). ``score_model="legacy"``
    instead uses variance already updated with that point, preserving old
    results. The first ``max(2 * order, 30)`` points
    initialise the first model (Yule-Walker estimates) and the second model
    is initialised on as many averaged scores, where the paper learns online
    from the start (Section 3.1) with dummy scores for the first averages
    (equation (3)), so the score is zero on
    the first ``2 * max(2 * order, 30) + smooth_window`` points (67 by
    default) and alarms start ``smooth_window - 1`` points later (73 by
    default), or 100 points after that with the data-driven threshold (173
    by default). Shorter series give no change point (the batch class falls
    back to the first-stage score on them).

    **Alarms.** An alarm is raised when the score goes from at most the
    threshold to above it, unless it comes less than ``min_distance`` points
    after the previous alarm; a crossing ignored this way is not raised
    later. The batch class instead keeps, over the whole series, the local
    maxima above a threshold computed on all the scores. The paper raises an
    alarm at every point above the threshold, outside the refractory period,
    so a score that stays above the threshold raises one alarm every
    ``min_distance`` points; here it raises one. The paper sets its
    threshold by hand, with no data-driven rule. The data-driven threshold
    uses the discounted mean and variance of the past scores, at the rate
    ``discount`` of the models. The scores have no upper bound: averaged over
    the whole stream, one outlier would silence the detector for good. A score
    joins these moments after its comparison with the threshold.

    **Position.** ChangeFinder does not estimate where a change starts (the
    paper scores alarms by their time). The position of an event is the
    index of the largest first-stage score among the last ``smooth_window``
    points, after the previous change point: a change raises the prediction
    losses of its first points, which the moving averages then delay. When
    the alarm comes ``smooth_window`` points or more after the change, the
    change has left the look-back window and the position falls after it.

    **Defaults.** Those of :class:`ChangeFinderDetector`, so that both give
    the same scores by default. The paper's simulations (Section 5) use an
    AR order of 2 at the first stage and 3 at the second, ``r = 0.02``,
    ``T = 5``, the logarithmic loss at the first stage and the quadratic loss
    at the second; one order and one loss for both stages cannot express
    them. ``min_distance=20`` is the paper's alarm policy.

    **Multivariate series** are reduced, point by point, to the L2 norm of
    their channels (``multivariate_strategy="l2"`` of the batch class).

    References
    ----------
    .. [1] J. Takeuchi and K. Yamanishi, "A unifying framework for detecting
       outliers and change points from time series," IEEE TKDE, vol. 18,
       no. 4, pp. 482-492, 2006. https://doi.org/10.1109/TKDE.2006.1599387

    Examples
    --------
    >>> import numpy as np
    >>> from tsseg.algorithms import ChangeFinderOnlineDetector
    >>> rng = np.random.default_rng(0)
    >>> X = np.concatenate([rng.normal(0, 1, 500), rng.normal(5, 1, 500)])
    >>> det = ChangeFinderOnlineDetector()
    >>> events = np.concatenate([det.update(X[i : i + 100]) for i in range(0, 1000, 100)])
    >>> events.dtype.names
    ('position', 'detection_time', 'score')
    """

    _tags = {
        "capability:univariate": True,
        "capability:multivariate": True,
        "online:memory": "constant",
    }

    _parameter_schema = {
        "order": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="AR order of both SDAR models.",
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
            description="Loss of both stages.",
        ),
        "score_model": ParamDef(
            constraint=StrOptions({"predictive", "legacy"}),
            description="Previous-model predictive loss or legacy updated variance.",
        ),
        "threshold": ParamDef(
            constraint=Interval(float, None, None, Closed.NEITHER),
            nullable=True,
            description="Alarm threshold (None = mean + factor * std of the past).",
        ),
        "threshold_factor": ParamDef(
            constraint=Interval(float, 0, None, Closed.LEFT),
            description="Standard deviations of the data-driven threshold.",
        ),
        "min_distance": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Refractory period between two alarms, in points.",
        ),
    }

    _stream_attributes = ("_stream",)

    def __init__(
        self,
        *,
        order: int = 5,
        discount: float = 0.005,
        smooth_window: int = 7,
        score: str = "logarithmic",
        threshold: float | None = None,
        threshold_factor: float = 5.5,
        min_distance: int = 20,
        score_model: str = "predictive",
        axis: int = 0,
    ) -> None:
        self.order = order
        self.discount = discount
        self.smooth_window = smooth_window
        self.score = score
        self.score_model = score_model
        self.threshold = threshold
        self.threshold_factor = threshold_factor
        self.min_distance = min_distance
        super().__init__(axis=axis)

    def _init_stream(self) -> None:
        self._stream = _AlarmStream(self)

    def _update(self, X: np.ndarray) -> np.ndarray:
        data = np.asarray(X, dtype=np.float64)
        signal = multivariate_l2_norm(data) if data.shape[1] > 1 else data[:, 0]
        stream = self._stream
        positions, times, scores = [], [], []
        for i, value in enumerate(signal):
            t = self.n_seen_ + i
            alarm = stream.step(t, float(value))
            if alarm is not None:
                positions.append(alarm[0])
                times.append(t)
                scores.append(alarm[1])
        return make_events(positions, times, scores)

    @property
    def threshold_(self) -> float:
        """Threshold in use at the last point ingested."""
        stream = self.__dict__.get("_stream")
        if stream is None:
            raise AttributeError("threshold_ is set once the stream has started")
        return stream.current_threshold()

    @classmethod
    def _get_test_params(cls, parameter_set: str = "default"):
        """Parameters for the generic tests (those of ChangeFinderDetector)."""
        return {
            "order": 3,
            "discount": 0.05,
            "smooth_window": 5,
            "min_distance": 10,
        }
