"""gridcp: online change point detection on a dynamic geometric grid.

The grid update and the per-coordinate Gaussian scores follow the authors'
package gridcp 0.1.0 (``gridcp/detector.py``, ``_update_grid`` and
``GridDetector.update``; ``gridcp/utils.py``, ``v2``;
``gridcp/scores/_cusum.py``, ``_gaussian_mean.py``, ``_gaussian_variance.py``,
``_gaussian_mean_or_variance.py`` and ``_aggregation.py``),
https://github.com/peraugustmoen/gridcp (commit ``3c9fd00``), Copyright (c)
2026 Per August J. Moen, Sebastian G. Nielsen, Espen B. Urheim, Martin Tveten
and Ingrid K. Glad, distributed under the MIT License. See the ``LICENSE``
file of this directory.
"""

from __future__ import annotations

import math

import numpy as np

from ..base_online import BaseOnlineSegmenter, _CalibratedThreshold, make_events
from ..param_schema import Closed, HasType, Interval, ParamDef, StrOptions

__all__ = ["GridCPDetector"]

#: Degrees of freedom of the per-coordinate statistic of each score.
_DF = {
    "cusum": 1,
    "gaussian_mean": 1,
    "gaussian_variance": 1,
    "gaussian_mean_or_variance": 2,
}

#: Fewest points on each side of a split for the statistic to be defined.
_MIN_SIDE = {
    "cusum": 1,
    "gaussian_mean": 3,
    "gaussian_variance": 1,
    "gaussian_mean_or_variance": 3,
}

#: Scores that do not change when a constant is added to the stream: their
#: runs are centred on their first point (the variance score assumes a zero
#: mean, so its stream is used as is).
_SHIFT_INVARIANT = {"cusum", "gaussian_mean", "gaussian_mean_or_variance"}


def _v2(r: int) -> int:
    """Exponent of the largest power of 2 that divides ``r`` (gridcp ``v2``)."""
    return (r & -r).bit_length() - 1


class _GridRun:
    """Running sums and dynamic grid of the points since the last reset.

    ``grid`` holds the split points ``n1`` (number of points before the
    split, in ``1 .. n - 1`` once ``n >= 2``) and ``snapshots`` the sums of
    the points before each split, ``(sum x, sum x**2)``. The grid follows
    ``_update_grid`` of gridcp: before each point, the current sums join the
    grid as the newest split, and at most one older split is dropped, so the
    grid keeps ``O(log n)`` splits whose lags ``n - n1`` are spaced
    geometrically (Moen 2026, Lemma 1).
    """

    __slots__ = ("n", "s1", "s2", "grid", "snapshots", "origin")

    def __init__(self, n_channels: int) -> None:
        self.n = 0
        self.s1 = np.zeros(n_channels)
        self.s2 = np.zeros(n_channels)
        self.grid: list[int] = []
        self.snapshots: list[tuple[np.ndarray, np.ndarray]] = []
        self.origin: np.ndarray | None = None

    def update(self, x: np.ndarray) -> None:
        n = self.n
        grid, snapshots = self.grid, self.snapshots
        if n in (1, 2):
            # Drop the placeholder split 0 (n = 1), then the split 1 (n = 2).
            grid.pop(0)
            snapshots.pop(0)
        elif n > 2:
            ind = 2 * (_v2(n) + 1)
            if ind < len(grid):
                removed = len(grid) - ind - 1
                grid.pop(removed)
                snapshots.pop(removed)
        grid.append(n)
        snapshots.append((self.s1, self.s2))
        self.n = n + 1
        self.s1 = self.s1 + x
        self.s2 = self.s2 + x * x


def _per_coordinate(score: str, run: _GridRun) -> tuple[np.ndarray, np.ndarray]:
    """Raw per-coordinate statistics at every split, and the valid splits.

    Returns the ``(G, p)`` likelihood ratio statistics (twice the log
    likelihood ratio, before centring), zero where a coordinate is
    degenerate, and a ``(G,)`` mask of the splits with enough points on each
    side and at least one non-degenerate coordinate.
    """
    t = run.n
    n1 = np.asarray(run.grid, dtype=np.float64)[:, None]
    n2 = t - n1
    before_s1 = np.stack([s for s, _ in run.snapshots])
    after_s1 = run.s1 - before_s1
    min_side = _MIN_SIDE[score]
    enough = (n1[:, 0] >= min_side) & (n2[:, 0] >= min_side)

    if score == "cusum":
        # Squared CUSUM, sqrt(n1 n2 / t) (mean before - mean after), eq. (2).
        before_weight = np.sqrt(n2 / (t * n1))
        after_weight = np.sqrt(n1 / (t * n2))
        raw = (before_weight * before_s1 - after_weight * after_s1) ** 2
        return np.where(enough[:, None], raw, 0.0), enough

    before_s2 = np.stack([s for _, s in run.snapshots])
    after_s2 = run.s2 - before_s2
    if score == "gaussian_mean":
        # Profile likelihood ratio of a change in mean, common unknown
        # variance (Appendix A.2, eqs. (9) and (10)).
        null = (run.s2 - run.s1 * run.s1 / t) / t
        null = np.broadcast_to(null, before_s1.shape)
        alt = (
            (before_s2 - before_s1 * before_s1 / n1)
            + (after_s2 - after_s1 * after_s1 / n2)
        ) / t
        ok = (null > 0.0) & (alt > 0.0)
        raw = t * np.log(np.where(ok, null, 1.0)) - t * np.log(np.where(ok, alt, 1.0))
    else:
        if score == "gaussian_variance":
            # Variances about a known zero mean (Appendix A.2).
            total = run.s2 / t
            before = before_s2 / n1
            after = after_s2 / n2
        else:  # gaussian_mean_or_variance
            total = (run.s2 - run.s1 * run.s1 / t) / t
            before = (before_s2 - before_s1 * before_s1 / n1) / n1
            after = (after_s2 - after_s1 * after_s1 / n2) / n2
        total = np.broadcast_to(total, before.shape)
        ok = (total > 0.0) & (before > 0.0) & (after > 0.0)
        raw = (
            t * np.log(np.where(ok, total, 1.0))
            - n1 * np.log(np.where(ok, before, 1.0))
            - n2 * np.log(np.where(ok, after, 1.0))
        )
    ok &= enough[:, None]
    raw = np.where(ok, raw, 0.0)
    return raw, ok.any(axis=1)


def _penalised_scores(
    score: str, aggregation: str, enable_penalty: bool, run: _GridRun
) -> np.ndarray:
    """Centred, aggregated and penalised score at every split of the grid."""
    raw, valid = _per_coordinate(score, run)
    n_channels = raw.shape[1]
    df = _DF[score]
    if aggregation == "max":
        column = raw.max(axis=1)
        n_terms = n_channels
    else:  # sum
        column = raw.sum(axis=1)
        n_terms, df = 1, n_channels * df
    if enable_penalty:
        # Chi-squared penalty (5): log(tM) + sqrt(df log(tM)).
        log_tm = math.log(run.n * n_terms)
        penalty = log_tm + math.sqrt(df * log_tm)
    else:
        penalty = 1.0
    return np.where(valid, (column - df) / penalty, 0.0)


class _GridCPStream:
    """Grid run, reset after each alarm (the stream state of the detector)."""

    __slots__ = (
        "score",
        "aggregation",
        "enable_penalty",
        "threshold",
        "run",
        "start",
        "statistic",
    )

    def __init__(self, score, aggregation, enable_penalty, threshold, n_channels):
        self.score = score
        self.aggregation = aggregation
        self.enable_penalty = enable_penalty
        self.threshold = threshold
        self.start = 0  # global index of the first point of the current run
        self.run = _GridRun(n_channels)
        self.statistic = 0.0

    def step(self, x: np.ndarray) -> tuple[int, float] | None:
        """Ingest one point; return ``(position, score)`` on an alarm."""
        run = self.run
        if self.score in _SHIFT_INVARIANT:
            if run.origin is None:
                # A copy: ``x`` is a view of the caller's array, which may be
                # refilled after ``update`` returns.
                run.origin = np.array(x, dtype=np.float64)
            x = x - run.origin
        run.update(x)
        if run.n < 2:
            self.statistic = 0.0
            return None
        scores = _penalised_scores(
            self.score, self.aggregation, self.enable_penalty, run
        )
        best = int(np.argmax(scores))
        self.statistic = float(scores[best])
        if self.statistic > self.threshold:
            position = self.start + run.grid[best]
            # Full reset at the alarm (paper, Sections 3.2 and 7).
            self.start += run.n
            self.run = _GridRun(run.s1.shape[0])
            return position, self.statistic
        return None


class GridCPDetector(BaseOnlineSegmenter):
    """gridcp online change point detector (Moen et al., 2026).

    Runs an offline two-sample test online by evaluating it, after each new
    point, only at a sparse *dynamic geometric grid* of split points: dense
    near the present and sparse further in the past, with ``O(log n)`` splits
    whose running sums are recycled from one point to the next, so that the
    cost per point and the memory grow as ``log n`` (Section 2.3 of the
    paper; Moen, 2026). An alarm is raised when the penalised score at some
    split exceeds ``threshold`` (equation (4)); the change point reported is
    the split of maximum score, and the detector is then reset (all sums and
    splits discarded) and restarts at the next point, as in the paper's
    example with several changes (Section 3.2).

    Parameters
    ----------
    score : {"gaussian_mean", "cusum", "gaussian_variance", \
"gaussian_mean_or_variance"}, default="gaussian_mean"
        Test statistic, the likelihood ratio of a change in a Gaussian model
        (Section 4.1, Appendix A.2), computed per channel:

        - ``"gaussian_mean"``: change in mean, unknown variance constant
          across the change (score ``GaussianMean`` of gridcp, diagonal
          covariance). The default: the score of the paper's real-data
          example (Section 3.2).
        - ``"cusum"``: change in mean, known unit variance (squared CUSUM,
          equation (2)): standardise the stream first, with a scale
          estimated on a change-free stretch (the detector has no
          calibration ``fit``).
        - ``"gaussian_variance"``: change in variance, known zero mean:
          centre the stream first, likewise.
        - ``"gaussian_mean_or_variance"``: change in mean and/or variance,
          both unknown.
    threshold : float, default=2.8
        Detection threshold ``lambda`` on the penalised score (equation (4)).
        With ``n_calibration > 0`` (the default) it is a lower bound: the
        threshold in use, ``threshold_``, is the larger of ``threshold`` and
        the calibrated one (see ``n_calibration``).
        The default is the threshold of the paper's example of Section 3.2
        (``"gaussian_mean"`` with the penalty, on the well-log data), which
        the authors calibrated on that series itself, by bootstrap (Figure 2,
        Section 5.3), to a false alarm probability of 5%. A threshold is
        specific to the data, the score, the aggregation, the penalty, the
        number of channels and the stream length it was calibrated for:
        calibrate it (Section 5 of the paper) for other settings. With
        ``enable_penalty=False`` the default is far too low (an alarm on
        almost every white-noise stream of a few hundred points).
    aggregation : {"max", "sum"}, default="max"
        How the per-channel statistics are combined (Section 4): ``"max"``
        (sensitive to a change in few channels) or ``"sum"`` (a change spread
        over many channels). Ignored for univariate streams.
    enable_penalty : bool, default=True
        Divide the centred score by the chi-squared penalty
        ``log(t M) + sqrt(df log(t M))`` (equation (5)), which grows with
        the number ``t`` of points since the last reset, as the authors
        recommend for a target false alarm probability (Section 5.1).
        ``False`` uses the constant penalty 1, for a target average run
        length (Section 5.2); ``threshold`` is then on the scale of the
        centred likelihood ratio and must be set accordingly (25 gave no
        alarm on 200 white-noise streams of 675 points).
    n_calibration : int, default=300
        Number of points at the start of the stream used as a training
        period: no change is detected on them, and the threshold is then set
        to ``threshold_factor`` times the largest penalised score they reach,
        or ``threshold`` if that is larger. The paper calibrates the
        threshold on the series to monitor (by bootstrap, Section 5.3); this
        is the training-period rule of FOCuS (Romano et al., 2023, Section
        5), which needs no simulation. The score of white noise rarely
        exceeds the default ``threshold``, which stays; that of a smooth or
        autocorrelated stream (motion capture, sensor data), which the
        Gaussian model of independent points does not describe, raises it,
        so that the detector does not alarm every few points. The training
        period must be free of changes. A change of a few standard
        deviations in it is reported after the period, possibly far from
        its position (the grid is sparse in the past). A large change (tens
        of standard deviations, as a step in noise-free synthetic data) can
        silence the detector for the rest of the stream: its score at the
        exact split, while that split is in the dense end of the grid, sets
        the threshold, which the coarser splits that follow do not reach,
        and the run, never reset, mixes the segments of the later changes
        with it. ``0`` uses ``threshold`` from the first point.
    threshold_factor : float, default=1.5
        Multiple of the largest score of the calibration period. Ignored
        when ``n_calibration=0``.
    axis : int, default=0
        Time axis of the input.

    Attributes
    ----------
    statistic_ : float
        Largest penalised score over the grid at the last point ingested,
        since the last reset (0 before two points).
    n_candidates_ : int
        Number of split points in the grid of the current run (0 right after
        a reset).
    threshold_ : float
        Threshold in use: ``inf`` during the calibration period, then the
        calibrated one (``threshold`` if ``n_calibration=0``).

    Notes
    -----
    **Scores.** At a split with ``n1`` points before and ``n2 = t - n1``
    after it, each score is twice the log likelihood ratio of a change at
    the split, per channel, from running sums of ``x`` and ``x**2``
    (Appendix A.2): the squared CUSUM ``n1 n2 / t (mean1 - mean2)**2`` for
    ``"cusum"``; ``t (log s2_null - log s2_pooled)`` for ``"gaussian_mean"``,
    with ``s2_pooled`` the variance pooled within the two segments
    (equation (10)); ``t log s2 - n1 log s2_1 - n2 log s2_2`` for the
    variance scores (variances about zero for ``"gaussian_variance"``, about
    the segment means for ``"gaussian_mean_or_variance"``). The ``"max"``
    aggregation takes the largest channel statistic (``M`` = number of
    channels, ``df`` = per-channel degrees of freedom, 1, or 2 for
    ``"gaussian_mean_or_variance"``), ``"sum"`` their sum (``M = 1``,
    ``df`` times the number of channels); the result is centred by ``df``
    and divided by the penalty. Splits with fewer than three points on
    either side (one for ``"cusum"`` and ``"gaussian_variance"``) score 0,
    and so do channels whose variance estimate is not positive, as in
    gridcp (Appendix A.2 does not cover them): a segment of constant values,
    such as a noise-free step, does not raise the variance scores. An alarm
    needs a score strictly greater than ``threshold``.

    **Grid.** The splits follow ``_update_grid`` of gridcp exactly: after
    ``t`` points the lags ``t - n1`` form the set ``G(t)`` of Moen (2026),
    whose sizes grow as ``2 log2 t``; for any lag ``d`` up to ``t / 2``, the
    grid holds a lag between ``d / 2`` and ``d`` (Lemma 1 of that paper,
    Section 2.3 here).

    **Change points.** The paper reports alarm times; the detector reports,
    as the event position, the split of maximum score at the alarm (the
    ``max_split_point`` output of gridcp, shifted to the global index), and
    the alarm time as the detection time. This position is an estimate on
    the grid only: when the change is detected quickly, it is often the last
    split allowed by the minimum segment size (two points before the alarm
    for ``"gaussian_mean"``); when it is detected late, its lag is within a
    factor 2 of the true one. The paper warns that such localisation may
    place the change too early (Section 7). After an alarm the detector
    restarts from scratch at the next point: the paper's choice (Sections
    3.2 and 7), which never mixes pre-change points into the new run, at
    the price of skipping changes closer to each other than the detection
    delay.

    **Precision.** Unlike gridcp, the shift-invariant scores (all but
    ``"gaussian_variance"``) sum the points of each run after subtracting
    its first point. The statistics are unchanged, but the running sums of
    ``x**2`` stay small, so a stream far from zero loses no precision.

    **Not implemented.** The full-covariance scores (``GaussianMean`` with
    ``cov_estimate="full"``, ``GaussianMeanOrCovariance``), the regression
    scores, the exponential family GLR and NPFOCuS scores, the
    ``"max-sum"`` and per-channel aggregations (several thresholds), and the
    Monte Carlo threshold calibration of the package.

    References
    ----------
    .. [1] P. A. J. Moen, S. G. Nielsen, E. B. Urheim, M. Tveten and I. K.
       Glad, "gridcp: Fast online changepoint detection in Python,"
       arXiv:2608.18695, 2026.
    .. [2] P. A. J. Moen, "A grid-based methodology for fast online
       changepoint detection," arXiv:2504.09573, 2026.

    Examples
    --------
    >>> import numpy as np
    >>> from tsseg.algorithms import GridCPDetector
    >>> rng = np.random.default_rng(0)
    >>> X = np.concatenate([rng.normal(0, 1, 500), rng.normal(2, 1, 500)])
    >>> det = GridCPDetector()
    >>> events = np.concatenate([det.update(X[i : i + 100]) for i in range(0, 1000, 100)])
    >>> events.dtype.names
    ('position', 'detection_time', 'score')
    """

    _tags = {
        "capability:univariate": True,
        "capability:multivariate": True,
        "online:memory": "growing",
    }

    _parameter_schema = {
        "score": ParamDef(
            constraint=StrOptions(set(_DF)),
            description="Gaussian likelihood ratio test statistic.",
        ),
        "threshold": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Detection threshold on the penalised score.",
        ),
        "aggregation": ParamDef(
            constraint=StrOptions({"max", "sum"}),
            description="Combination of the per-channel statistics.",
        ),
        "enable_penalty": ParamDef(
            constraint=HasType((bool,)),
            description="Divide the score by the chi-squared penalty.",
        ),
        "n_calibration": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Points at the start of the stream on which the "
            "threshold is calibrated (0: threshold as given).",
        ),
        "threshold_factor": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Calibrated threshold, as a multiple of the largest "
            "score of the calibration period.",
        ),
    }

    _stream_attributes = ("_stream", "_calibration")

    def __init__(
        self,
        *,
        score: str = "gaussian_mean",
        threshold: float = 2.8,
        aggregation: str = "max",
        enable_penalty: bool = True,
        n_calibration: int = 300,
        threshold_factor: float = 1.5,
        axis: int = 0,
    ) -> None:
        self.score = score
        self.threshold = threshold
        self.aggregation = aggregation
        self.enable_penalty = enable_penalty
        self.n_calibration = n_calibration
        self.threshold_factor = threshold_factor
        super().__init__(axis=axis)

    def _init_stream(self) -> None:
        self._calibration = _CalibratedThreshold(
            self.threshold, self.n_calibration, self.threshold_factor
        )
        self._stream = _GridCPStream(
            self.score,
            self.aggregation,
            bool(self.enable_penalty),
            self._calibration.value,
            self.n_channels_,
        )

    def _update(self, X: np.ndarray) -> np.ndarray:
        values = np.asarray(X, dtype=np.float64)
        stream, calibration = self._stream, self._calibration
        positions, times, scores = [], [], []
        for i in range(values.shape[0]):
            t = self.n_seen_ + i
            alarm = stream.step(values[i])
            if alarm is not None:
                positions.append(alarm[0])
                times.append(t)
                scores.append(alarm[1])
            if t < calibration.n_points:
                calibration.observe(t, stream.statistic)
                stream.threshold = calibration.value
        return make_events(positions, times, scores)

    def _stream_state(self) -> _GridCPStream:
        stream = self.__dict__.get("_stream")
        if stream is None:
            raise AttributeError("set once the stream has started")
        return stream

    @property
    def statistic_(self) -> float:
        """Largest penalised score at the last point, since the last reset."""
        return self._stream_state().statistic

    @property
    def n_candidates_(self) -> int:
        """Number of split points in the grid of the current run."""
        return len(self._stream_state().run.grid)

    @property
    def threshold_(self) -> float:
        """Threshold in use (``inf`` during the calibration period)."""
        return self._stream_state().threshold

    @classmethod
    def _get_test_params(cls, parameter_set: str = "default"):
        """Parameters for the generic tests (the defaults)."""
        return {"threshold": 2.8}
