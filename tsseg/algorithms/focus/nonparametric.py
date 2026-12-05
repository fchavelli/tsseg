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

import numpy as np

from ..base_online import BaseOnlineSegmenter, make_events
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


class _NPFOCuSStream:
    """NP-FOCuS restarted at each detected change, with the points since then."""

    def __init__(
        self,
        quantiles: np.ndarray | None,
        n_quantiles: int,
        probation: int,
        threshold_sum: float,
        threshold_max: float,
    ) -> None:
        self.fixed = quantiles
        self.n_quantiles = n_quantiles
        self.probation = 1 if quantiles is not None else probation
        self.threshold_sum = threshold_sum
        self.threshold_max = threshold_max
        self.offset = 0  # stream index of the first point of the current run
        self.buffer: list[float] = []  # points of the current run
        self.statistics = (0.0, 0.0)
        self._start_run()

    def _start_run(self) -> None:
        self.statistics = (0.0, 0.0)
        self.quantiles = self.fixed
        self.runs = None
        if self.fixed is not None:
            self.runs = [_FOCuSRun(centred=False) for _ in self.fixed]

    def _estimate_quantiles(self) -> None:
        train = np.asarray(self.buffer[: self.probation])
        levels = geometric_quantile_levels(self.n_quantiles, self.probation)
        self.quantiles = np.quantile(train, levels)
        self.runs = [_FOCuSRun(centred=False) for _ in self.quantiles]

    def step(self, x: float) -> list[tuple[int, float]]:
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
            value = self.buffer[i]
            stats, taus = [], []
            for q, run in zip(self.quantiles, self.runs, strict=True):
                run.push(1.0 if value <= q else 0.0)
                stat, tau = _bernoulli_statistic(run)
                stats.append(stat)
                taus.append(tau)
            i += 1
            total, top = math.fsum(stats), max(stats)
            self.statistics = (total, top)
            if i < self.probation:
                continue
            if total > self.threshold_sum or top > self.threshold_max:
                # Restart at the change of the quantile with the largest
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

    NP-FOCuS detects a change in the distribution of a univariate stream of
    independent points, without distributional assumption, by monitoring its
    empirical distribution function at ``M`` quantiles ``q_1, ..., q_M``: for
    each quantile it runs Bernoulli FOCuS (the exact likelihood ratio of a
    change in the rate of the indicators ``y_t <= q_m``, with unknown pre- and
    post-change rates, equation (11) of the paper, computed by functional
    pruning) and aggregates the ``M`` statistics by their sum and their
    maximum. A change is detected when the sum exceeds ``threshold_sum`` or
    the maximum exceeds ``threshold_max`` (Algorithm 3; strictly, as in the
    package, where the paper writes ``>=``). The detector then
    restarts at the estimated change and replays the points after it.

    Parameters
    ----------
    threshold_sum : float, default=79.6
        Threshold on the sum of the quantile statistics (``xi_sum``); more
        powerful for changes that move many quantiles (location, scale).
        ``numpy.inf`` disables it.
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
        twice).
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
        segment, without probation period.
    axis : int, default=0
        Time axis of the input.

    Attributes
    ----------
    statistic_ : float
        Sum statistic at the last point ingested, since the last restart.
    max_statistic_ : float
        Max statistic at the last point ingested, since the last restart.
    quantiles_ : np.ndarray
        Quantiles of the current segment (set once its probation is over).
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
        "capability:multivariate": False,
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
    }

    _stream_attributes = ("_stream",)

    def __init__(
        self,
        *,
        threshold_sum: float = 79.6,
        threshold_max: float = 12.0,
        n_quantiles: int = 15,
        probation: int = 100,
        quantiles=None,
        axis: int = 0,
    ) -> None:
        self.threshold_sum = threshold_sum
        self.threshold_max = threshold_max
        self.n_quantiles = n_quantiles
        self.probation = probation
        self.quantiles = quantiles
        super().__init__(axis=axis)

    def _init_stream(self) -> None:
        quantiles = None
        if self.quantiles is not None:
            quantiles = np.sort(np.asarray(self.quantiles, dtype=np.float64).ravel())
            if quantiles.size == 0 or not np.all(np.isfinite(quantiles)):
                raise ValueError("quantiles must be a non-empty array of finite values")
        self._stream = _NPFOCuSStream(
            quantiles,
            int(self.n_quantiles),
            int(self.probation),
            float(self.threshold_sum),
            float(self.threshold_max),
        )

    def _update(self, X: np.ndarray) -> np.ndarray:
        values = np.asarray(X, dtype=np.float64)[:, 0]
        stream = self._stream
        positions, times, scores = [], [], []
        for i, value in enumerate(values.tolist()):
            t = self.n_seen_ + i
            for position, stat in stream.step(value):
                positions.append(position)
                times.append(t)
                scores.append(stat)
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
        """Quantiles of the current segment."""
        quantiles = self._stream_state().quantiles
        if quantiles is None:
            raise AttributeError("set once the probation period is over")
        return quantiles.copy()

    @property
    def n_candidates_(self) -> int:
        """Number of candidate change times kept, over every quantile."""
        runs = self._stream_state().runs or []
        return sum(run.n_candidates() for run in runs)

    @classmethod
    def _get_test_params(cls, parameter_set: str = "default"):
        """Parameters for the generic tests (the defaults)."""
        return {}
