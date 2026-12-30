# SPDX-License-Identifier: AGPL-3.0-only AND GPL-3.0-or-later
"""NP-FOCuS: non-parametric online change detection by functional pruning.

One Bernoulli FOCuS per quantile, on the indicators of the points below that
quantile, following the authors' package focus-cpt 0.1.11
(``include/NonparametricInfo.h``, ``NonparametricInfo``;
``include/CostsNonparametric.h``, ``compute_costs_npfocus_typed``;
``include/Costs.h``, ``compute_costs_bernoulli_helper``),
https://github.com/gtromano/unified_focus (commit ``f65f781``), Copyright (C)
G. Romano, K. Ward, Y. Fan, G. Rigaill, V. Runge, P. Fearnhead and I. A.
Eckley, distributed under the GNU General Public License, version 3 or (at
your option) any later version. See the ``LICENSE`` file of this directory.
"""

from __future__ import annotations

import math
import warnings
from functools import partial

import numpy as np

from ..base_online import BaseOnlineSegmenter, _CalibratedThreshold, make_events
from ..param_schema import Closed, Interval, ParamDef
from .detector import _FOCuSRun

__all__ = ["NPFOCuSDetector"]


def _max_loglik(successes: float, length: float) -> float:
    """Bernoulli log-likelihood of ``successes`` in ``length`` trials at the MLE.

    ``max_l`` of ``compute_costs_bernoulli_helper``: zero for an empty block
    and when every trial (or none) is a success.
    """
    if length <= 0 or successes == 0.0 or successes == length:
        return 0.0
    rate = successes / length
    return successes * math.log(rate) + (length - successes) * math.log1p(-rate)


def _bernoulli_statistic(run: _FOCuSRun) -> tuple[float, int]:
    """Log likelihood ratio of the best change in rate, and its change time.

    ``compute_costs_bernoulli_helper`` without ``theta0`` on the candidates of
    a two-sided univariate run (equations (10) and (11) of the paper): for a
    candidate ``(tau, s)``, ``l(s, tau) + l(S - s, n - tau) - l(S, n)``, zero
    when ``tau`` is ``n``. Indicators often tie: the change time is the
    earliest of the candidates within ``1e-9`` (relative) of the maximum.
    """
    n, S = run.n, run.S
    whole = _max_loglik(S, n)
    costs = []
    for taus, sums in ((run.r_tau, run.r_s), (run.l_tau, run.l_s)):
        for tau, s in zip(taus, sums, strict=True):
            right_len = n - tau
            if right_len <= 0:
                cost = 0.0
            else:
                cost = _max_loglik(s, tau) + _max_loglik(S - s, right_len) - whole
            costs.append((cost, tau))
    best = max(cost for cost, _ in costs)
    tol = 1e-9 * max(1.0, abs(best))
    return best, min(tau for cost, tau in costs if cost >= best - tol)


def geometric_quantile_levels(n_quantiles: int, n_points: int) -> np.ndarray:
    """Probabilities of the quantiles of NP-FOCuS (Section 2.6 of the paper).

    ``1 / (1 + (2n - 1) * exp(-(2m - 1) / M * log(2n - 1)))`` for
    ``m = 1, ..., M``, with ``n`` the number of training points (Haynes et
    al., 2017): denser in the tails.
    """
    m = np.arange(1, n_quantiles + 1)
    c = math.log(2 * n_points - 1)
    return 1.0 / (1.0 + (2 * n_points - 1) * np.exp(-(2 * m - 1) / n_quantiles * c))


def _bernoulli_loglik(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """:func:`_max_loglik` on arrays."""
    k, n = np.broadcast_arrays(k, n)
    out = np.zeros(k.shape)
    mixed = (k > 0) & (k < n)
    k, n = k[mixed], n[mixed]
    rate = k / n
    out[mixed] = k * np.log(rate) + (n - k) * np.log1p(-rate)
    return out


# Number of runs from which :class:`_BernoulliRunArray` is the faster one.
_MIN_ARRAY_RUNS = 60


class _BernoulliRunList:
    """One :class:`_FOCuSRun` per indicator."""

    def __init__(self, n_runs: int) -> None:
        self.runs = [_FOCuSRun(centred=False) for _ in range(n_runs)]

    def update(self, below: np.ndarray) -> tuple[list[float], list[int]]:
        """Ingest one point; return the statistics and their change times."""
        stats, taus = [], []
        for indicator, run in zip(below.tolist(), self.runs, strict=True):
            run.push(1.0 if indicator else 0.0)
            stat, tau = _bernoulli_statistic(run)
            stats.append(stat)
            taus.append(tau)
        return stats, taus

    def n_candidates(self) -> int:
        return sum(run.n_candidates() for run in self.runs)


class _BernoulliRunArray:
    """The runs of :class:`_BernoulliRunList` in arrays, for many indicators.

    Rows ``0`` to ``n_runs - 1`` hold the candidates of the right sides, the
    following ones those of the left sides: change times ``tau`` and cumulative
    sums ``s``, of which the first ``size`` of each row are kept.
    """

    def __init__(self, n_runs: int) -> None:
        self.n_runs = n_runs
        self.n = 0
        self.S = np.zeros(n_runs)
        self.tau = np.zeros((2 * n_runs, 16))
        self.s = np.zeros((2 * n_runs, 16))
        self.size = np.ones(2 * n_runs, dtype=np.intp)

    def update(self, below: np.ndarray) -> tuple[list[float], list[int]]:
        """Ingest one point; return the statistics and their change times."""
        self._push(below)
        return self._statistics()

    def _push(self, below: np.ndarray) -> None:
        self.n += 1
        self.S = self.S + below
        n, tau, s, size = self.n, self.tau, self.s, self.size
        S = np.concatenate([self.S, self.S])
        # _FOCuSRun._prune, on the rows that can still lose a candidate.
        rows = np.flatnonzero(size > 1)
        while rows.size:
            last = size[rows] - 1
            ratio1 = (S[rows] - s[rows, last]) / (n - tau[rows, last])
            ratio0 = (S[rows] - s[rows, last - 1]) / (n - tau[rows, last - 1])
            drop = np.where(rows < self.n_runs, ratio1 <= ratio0, ratio1 >= ratio0)
            rows = rows[drop]
            size[rows] -= 1
            rows = rows[size[rows] > 1]
        if size.max() == tau.shape[1]:
            self.tau = tau = np.concatenate([tau, np.zeros_like(tau)], axis=1)
            self.s = s = np.concatenate([s, np.zeros_like(s)], axis=1)
        every = np.arange(2 * self.n_runs)
        tau[every, size] = n
        s[every, size] = S
        size += 1

    def _statistics(self) -> tuple[list[float], list[int]]:
        n, half, width = self.n, self.n_runs, int(self.size.max())
        tau, s = self.tau[:, :width], self.s[:, :width]
        S = np.concatenate([self.S, self.S])[:, None]
        kept = np.arange(width) < self.size[:, None]
        valid = kept & (tau < n)
        cost = _bernoulli_loglik(np.where(valid, s, 0.0), np.where(valid, tau, 0.0))
        cost += _bernoulli_loglik(
            np.where(valid, S - s, 0.0), np.where(valid, n - tau, 0.0)
        )
        cost -= np.where(valid, _bernoulli_loglik(S, np.float64(n)), 0.0)
        cost[~kept] = -np.inf
        # Both sides of a run on one row.
        cost = np.concatenate([cost[:half], cost[half:]], axis=1)
        tau = np.concatenate([tau[:half], tau[half:]], axis=1)
        best = cost.max(axis=1)
        tied = cost >= (best - 1e-9 * np.maximum(1.0, np.abs(best)))[:, None]
        first = np.where(tied, tau, np.inf).min(axis=1).astype(int)
        return best.tolist(), first.tolist()

    def n_candidates(self) -> int:
        return int(self.size.sum())


def _bernoulli_runs(n_runs: int) -> _BernoulliRunList | _BernoulliRunArray:
    cls = _BernoulliRunList if n_runs < _MIN_ARRAY_RUNS else _BernoulliRunArray
    return cls(n_runs)


class _NPFOCuSStream:
    """NP-FOCuS restarted at each detected change, with the points since then.

    One Bernoulli FOCuS run per channel and quantile; the statistics of all
    the runs are pooled by their sum and their maximum.
    """

    def __init__(
        self,
        quantiles: np.ndarray | None,
        n_quantiles: int,
        probation: int,
    ) -> None:
        self.fixed = quantiles  # (n_channels, n_quantiles) or None
        self.n_quantiles = n_quantiles
        self.probation = 1 if quantiles is not None else probation
        # Thresholds of the sum and of the maximum (inf: no detection).
        self.thresholds = (math.inf, math.inf)
        self.offset = 0  # stream index of the first point of the current run
        self.buffer: list[np.ndarray] = []  # points of the current run
        self.statistics = (0.0, 0.0)
        self._start_run()

    def _start_run(self) -> None:
        self.statistics = (0.0, 0.0)
        self.quantiles = self.fixed
        self.runs = None
        if self.fixed is not None:
            self.runs = _bernoulli_runs(self.fixed.size)

    def _estimate_quantiles(self) -> None:
        train = np.asarray(self.buffer[: self.probation])
        levels = geometric_quantile_levels(self.n_quantiles, self.probation)
        # (n_quantiles, n_channels) -> one row of quantiles per channel
        self.quantiles = np.ascontiguousarray(np.quantile(train, levels, axis=0).T)
        self.runs = _bernoulli_runs(self.quantiles.size)

    def step(self, x: np.ndarray) -> list[tuple[int, float]]:
        """Ingest one point; return the ``(position, statistic)`` detected."""
        self.buffer.append(x)
        events = []
        i = len(self.buffer) - 1
        while i < len(self.buffer):
            if self.runs is None:
                if len(self.buffer) < self.probation:
                    break
                self._estimate_quantiles()
                i = 0
            below = (self.buffer[i][:, None] <= self.quantiles).ravel()
            stats, taus = self.runs.update(below)
            i += 1
            total, top = math.fsum(stats), max(stats)
            self.statistics = (total, top)
            if i < self.probation:
                continue
            if total > self.thresholds[0] or top > self.thresholds[1]:
                # Restart at the change of the run with the largest
                # statistic and replay the points after it.
                tau = taus[stats.index(top)]
                events.append((self.offset + tau, total))
                self.offset += tau
                del self.buffer[:tau]
                self._start_run()
                i = 0
        return events


class NPFOCuSDetector(BaseOnlineSegmenter):
    """NP-FOCuS non-parametric online change point detector (Romano et al., 2024).

    NP-FOCuS detects a change in the distribution of a stream of
    independent points, without distributional assumption, by monitoring its
    empirical distribution function at ``M`` quantiles ``q_1, ..., q_M``: for
    each quantile it runs Bernoulli FOCuS (the exact likelihood ratio of a
    change in the rate of the indicators ``y_t <= q_m``, with unknown pre- and
    post-change rates, equation (11) of the paper, computed by functional
    pruning) and aggregates the ``M`` statistics by their sum and their
    maximum. A change is detected when the sum exceeds ``threshold_sum`` or
    the maximum exceeds ``threshold_max`` (Algorithm 3; strictly, as in the
    package, where the paper writes ``>=``). The detector then
    restarts at the estimated change and replays the points after it. On a
    multivariate stream, each channel has its own ``M`` quantiles and the
    ``M`` statistics of every channel are pooled in the same sum and maximum
    (see Notes).

    Parameters
    ----------
    threshold_sum : float, default=79.6
        Threshold on the sum of the quantile statistics (``xi_sum``); more
        powerful for changes that move many quantiles (location, scale).
        ``numpy.inf`` disables it. With ``n_calibration > 0`` (the default)
        both thresholds are lower bounds, each raised by the calibration on
        its own statistic (see ``n_calibration``).
    threshold_max : float, default=12.0
        Threshold on the largest quantile statistic (``xi_max``); more
        powerful for changes in a tail. ``numpy.inf`` disables it. The default
        pair is calibrated by tsseg with the procedure of Section 2.6 of the
        paper (Monte Carlo, ratio of the two thresholds kept, joint scaling)
        for an average run length of 10,000 points on independent Gaussian
        points, with the default ``n_quantiles`` and ``probation`` (the
        setting of the paper's simulations, Section 4.1): 500 series of
        10,000 points give 76.3 and 11.5 alone, scaled by 1.044 together.
        The paper reports no threshold values. Statistics are log likelihood ratios (not
        twice). The pair is calibrated for one channel: on ``p`` channels
        the sum pools about ``p`` times more statistics, so raise the
        thresholds, or let the calibration raise them.
    n_quantiles : int, default=15
        Number of quantiles ``M`` estimated on the probation period; the paper
        finds little gain beyond 15 (Section 2.6, Figure 5). Ignored when
        ``quantiles`` is given.
    probation : int, default=100
        Number of points of each segment used to estimate the quantiles (100
        in the paper's simulations, Section 4.1): at the empirical
        probabilities of :func:`geometric_quantile_levels`, denser in the
        tails. No change is detected before the end of the probation period
        of a segment, whose points also enter the statistics. After a
        detection the quantiles are estimated again on the first
        ``probation`` points after the estimated change (a tsseg rule: the
        paper, Section 5, only notes that they must be estimated again, for
        instance on a rolling window of the last ``probation`` points).
        Ignored when ``quantiles`` is given.
    quantiles : array-like of float or None, default=None
        Known quantile values (e.g. from historical data), used for every
        segment, without probation period: a 1D array for every channel, or
        one row per channel (shape ``(n_channels, M)``).
    n_calibration : int, default=300
        Number of points at the start of the stream used as a training
        period: no change is detected on them, and each threshold is then
        ``threshold_factor`` times the largest value that its statistic
        reached on them, when that is above the given one (the training-period
        rule of FOCuS, Romano et al., 2023, Section 5, applied to the sum and
        to the maximum separately: the sum pools the statistics of every
        channel, so a common factor would raise the threshold of the maximum
        far above its values). It must exceed ``probation``, the statistics
        starting after it; otherwise the thresholds are used as given, with a
        warning. The statistics of
        independent points rarely exceed the default thresholds, which
        stay; those of a smooth or autocorrelated stream (motion capture,
        sensor data), whose points are not independent, raise them, so that
        the detector does not alarm at every oscillation.
        A change in the training period would raise the thresholds and mute the
        detector. When the largest statistic drops by half or more once the
        period is cut at the change, the two sides set the thresholds instead.
        Otherwise (several changes, or a change in an oscillating stream) the
        thresholds can stay high, and smaller later changes are then missed.
        The change itself is reported after the period, since the run continues
        and its statistics keep growing. ``0`` uses the thresholds as given
        from the first point.
    threshold_factor : float, default=1.5
        Multiple of the largest statistics of the calibration period. Ignored
        when ``n_calibration=0``.
    axis : int, default=0
        Time axis of the input.

    Attributes
    ----------
    statistic_ : float
        Sum statistic at the last point ingested, since the last restart.
    max_statistic_ : float
        Max statistic at the last point ingested, since the last restart.
    quantiles_ : np.ndarray
        Quantiles of the current segment (set once its probation is over);
        one row per channel on a multivariate stream.
    threshold_sum_, threshold_max_ : float
        Thresholds in use: ``inf`` during the calibration period, then the
        calibrated ones (the given ones if ``n_calibration=0``).
    n_candidates_ : int
        Number of candidate change times kept, over every quantile.

    Notes
    -----
    **Statistic.** For quantile ``q_m``, with ``n`` points since the last
    restart, ``x_t = 1(y_t <= q_m)`` and ``l(k, t)`` the Bernoulli
    log-likelihood of ``k`` successes in ``t`` trials at its maximum, the
    statistic is the maximum over the change time ``tau`` of
    ``l(S_tau, tau) + l(S_n - S_tau, n - tau) - l(S_n, n)``. Candidates are
    pruned as in the package, by the convex hull of the cumulative sums of
    the indicators (the univariate pruning of :class:`FOCuSDetector`); the
    statistic is exact (tests compare it with the maximum over every change
    time). The event score is the sum statistic.

    **Position.** The paper and the package return a stopping time only. To
    give a change point and restart, this detector takes the change time that
    maximises the statistic of the quantile with the largest statistic (also
    when the sum triggers), as :class:`FOCuSDetector` does for its statistic.

    **Multivariate streams.** The paper and the package are univariate. The
    detector treats the quantiles of every channel as the quantiles of one
    channel: each channel ``c`` has the ``M`` quantiles of its own probation
    points, each pair ``(c, m)`` its own Bernoulli FOCuS run and change
    time, and the sum and the maximum run over all ``p * M`` statistics.
    This is the paper's aggregation over quantiles, which already maximises
    each statistic over its own change time; a change in the distribution
    of any channel moves its quantile statistics. Dependence between the
    channels is not modelled.

    **Quantiles.** Empirical quantiles (``numpy.quantile``, linear
    interpolation, R's default) of the first ``probation`` points of each
    segment. Points equal to a quantile count below it (``y_t <= q_m``, as
    in the package and Section 2.1 of the paper; Algorithm 3 writes ``<``).
    On discrete data quantiles may coincide; each copy counts in the sum, as
    in the package.

    **Memory.** The points since the last restart are kept for the replay:
    memory grows with the length of the current segment.

    References
    ----------
    .. [1] G. Romano, I. A. Eckley and P. Fearnhead, "A log-linear
       nonparametric online changepoint detection algorithm based on
       functional pruning," IEEE Transactions on Signal Processing, vol. 72,
       pp. 594-606, 2024. https://doi.org/10.1109/TSP.2023.3343550
       (arXiv:2302.02718)
    .. [2] G. Romano, K. Ward, Y. Fan, G. Rigaill, V. Runge, I. A. Eckley and
       P. Fearnhead, "focus and focus-cpt: fast online changepoint detection
       in R and Python," arXiv:2607.19961, 2026.
    .. [3] K. Haynes, P. Fearnhead and I. A. Eckley, "A computationally
       efficient nonparametric approach for changepoint detection,"
       Statistics and Computing, vol. 27, pp. 1293-1305, 2017.

    Examples
    --------
    >>> import numpy as np
    >>> from tsseg.algorithms import NPFOCuSDetector
    >>> rng = np.random.default_rng(0)
    >>> X = np.concatenate([rng.normal(0, 1, 500), rng.standard_t(1, 500) + 2])
    >>> det = NPFOCuSDetector()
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
        "threshold_sum": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Threshold on the sum of the quantile statistics.",
        ),
        "threshold_max": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Threshold on the largest quantile statistic.",
        ),
        "n_quantiles": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of quantiles estimated on the probation period.",
        ),
        "probation": ParamDef(
            constraint=Interval(int, 2, None, Closed.LEFT),
            description="Points of each segment used to estimate the quantiles.",
        ),
        "n_calibration": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Points at the start of the stream on which the "
            "thresholds are calibrated (0: thresholds as given).",
        ),
        "threshold_factor": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Calibrated thresholds, as a multiple of the largest "
            "statistics of the calibration period.",
        ),
    }

    _stream_attributes = ("_stream", "_calibrations")

    def __init__(
        self,
        *,
        threshold_sum: float = 79.6,
        threshold_max: float = 12.0,
        n_quantiles: int = 15,
        probation: int = 100,
        quantiles=None,
        n_calibration: int = 300,
        threshold_factor: float = 1.5,
        axis: int = 0,
    ) -> None:
        self.threshold_sum = threshold_sum
        self.threshold_max = threshold_max
        self.n_quantiles = n_quantiles
        self.probation = probation
        self.quantiles = quantiles
        self.n_calibration = n_calibration
        self.threshold_factor = threshold_factor
        super().__init__(axis=axis)

    def _fixed_quantiles(self) -> np.ndarray | None:
        """``quantiles`` as one sorted row per channel, or None."""
        if self.quantiles is None:
            return None
        quantiles = np.asarray(self.quantiles, dtype=np.float64)
        p = self.n_channels_
        if quantiles.ndim <= 1:
            quantiles = np.tile(quantiles.reshape(1, -1), (p, 1))
        elif quantiles.ndim != 2 or quantiles.shape[0] != p:
            raise ValueError(
                f"quantiles must be 1D (every channel) or of shape "
                f"(n_channels, n_quantiles) = ({p}, ...), got {quantiles.shape}"
            )
        if quantiles.size == 0 or not np.all(np.isfinite(quantiles)):
            raise ValueError("quantiles must be a non-empty array of finite values")
        return np.ascontiguousarray(np.sort(quantiles, axis=1))

    def _init_stream(self) -> None:
        if self.quantiles is None and 0 < self.n_calibration <= self.probation:
            warnings.warn(
                f"n_calibration ({self.n_calibration}) must exceed probation "
                f"({self.probation}): the thresholds are calibrated on the "
                "statistics that follow the probation period, and are used as "
                "given here",
                UserWarning,
                stacklevel=2,
            )
        # One calibration per threshold, each on its own statistic.
        self._calibrations = [
            _CalibratedThreshold(floor, self.n_calibration, self.threshold_factor)
            for floor in (self.threshold_sum, self.threshold_max)
        ]
        self._stream = self._new_stream()
        self._stream.thresholds = tuple(c.value for c in self._calibrations)

    def _new_stream(self) -> _NPFOCuSStream:
        return _NPFOCuSStream(
            self._fixed_quantiles(), int(self.n_quantiles), int(self.probation)
        )

    def _replay(
        self, which: int, points: list[np.ndarray], level: float
    ) -> tuple[float, int | None]:
        """See :meth:`_CalibratedThreshold.observe`, for one of the statistics."""
        stream = self._new_stream()
        stream.thresholds = (level, math.inf) if which == 0 else (math.inf, level)
        peak = 0.0
        for point in points:
            found = stream.step(point)
            if found:
                return peak, found[0][0]
            peak = max(peak, stream.statistics[which])
        return peak, None

    def _update(self, X: np.ndarray) -> np.ndarray:
        stream = self._stream
        positions, times, scores = [], [], []
        # A copy: the stream keeps the points of the current run.
        for t, point in enumerate(np.array(X, dtype=np.float64), start=self.n_seen_):
            for position, score in stream.step(point):
                positions.append(position)
                times.append(t)
                scores.append(score)
            if t < self.n_calibration:
                for which, calibration in enumerate(self._calibrations):
                    calibration.observe(
                        t,
                        stream.statistics[which],
                        point,
                        partial(self._replay, which),
                        stream.probation,
                    )
                stream.thresholds = tuple(c.value for c in self._calibrations)
        return make_events(positions, times, scores)

    def _stream_state(self) -> _NPFOCuSStream:
        stream = self.__dict__.get("_stream")
        if stream is None:
            raise AttributeError("set once the stream has started")
        return stream

    @property
    def statistic_(self) -> float:
        """Sum statistic at the last point ingested, since the last restart."""
        return self._stream_state().statistics[0]

    @property
    def max_statistic_(self) -> float:
        """Max statistic at the last point ingested, since the last restart."""
        return self._stream_state().statistics[1]

    @property
    def quantiles_(self) -> np.ndarray:
        """Quantiles of the current segment (one row per channel if several)."""
        quantiles = self._stream_state().quantiles
        if quantiles is None:
            raise AttributeError("set once the probation period is over")
        return quantiles[0].copy() if quantiles.shape[0] == 1 else quantiles.copy()

    @property
    def threshold_sum_(self) -> float:
        """Threshold in use on the sum (``inf`` during the calibration)."""
        return self._stream_state().thresholds[0]

    @property
    def threshold_max_(self) -> float:
        """Threshold in use on the maximum (``inf`` during the calibration)."""
        return self._stream_state().thresholds[1]

    @property
    def n_candidates_(self) -> int:
        """Number of candidate change times kept, over every quantile."""
        runs = self._stream_state().runs
        return 0 if runs is None else runs.n_candidates()

    @classmethod
    def _get_test_params(cls, parameter_set: str = "default"):
        """Parameters for the generic tests (the defaults)."""
        return {}
