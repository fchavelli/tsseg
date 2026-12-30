# SPDX-License-Identifier: AGPL-3.0-only AND GPL-3.0-only
"""ocd: high-dimensional, multiscale online changepoint detection.

The statistics, their online update and the Monte Carlo thresholds follow the
authors' R package ocd 1.1 (``R/algorithms.R``: ``ocd_update`` and
``MC_ocd``; ``R/ocd.R``: ``new_OCD``, ``getData.OCD``, ``checkChange`` and
``update_param``), https://CRAN.R-project.org/package=ocd, by Yudong Chen,
Tengyao Wang and Richard J. Samworth, distributed under the GNU General Public
License, version 3. See the ``LICENSE`` file of this directory.
"""

from __future__ import annotations

import functools
import math

import numpy as np

from ..base_online import BaseOnlineSegmenter, make_events
from ..param_schema import Closed, HasType, Interval, ParamDef, StrOptions

__all__ = ["OCDDetector"]

#: Statistics of ocd, in the order of their thresholds: the diagonal
#: statistic and the off-diagonal dense and sparse statistics.
STATISTICS = ("diag", "off_d", "off_s")

#: Statistics used by each ``sparsity`` mode (``new_OCD``).
_USED = {
    "auto": np.array([True, True, True]),
    "dense": np.array([True, True, False]),
    "sparse": np.array([True, False, True]),
}

#: Largest number of (run, channel, scale) triples updated at once by the
#: Monte Carlo calibration (memory bound of a batch of simulated streams).
_MC_BATCH = 50_000


def _scales(n_channels: int, beta: float) -> np.ndarray:
    """Signed dyadic grid of alternatives, ``B`` and ``B0`` (``ocd_update``).

    ``beta / sqrt(2**l log2(2p))`` for ``l = 0, ..., floor(log2 p) + 1``
    and their opposites (Algorithm 1 of the paper).
    """
    n_levels = n_channels.bit_length() + 1  # floor(log2 p) + 2
    half = beta / np.sqrt(2.0 ** np.arange(n_levels) * math.log2(2 * n_channels))
    return np.concatenate([half, -half])


class _OCDRuns:
    """Tail lengths and tail sums of ``ocd_update`` for independent streams.

    ``tails[r, j, k]`` is the tail length ``t`` of coordinate ``j`` at scale
    ``scales[k]`` in stream ``r``. As in the R package (and Section 2.1 of
    the paper), the tail sums are stored once per distinct tail length of a
    stream: ``sums[c]`` is the sum of the last ``sum_tails[c]`` points of
    stream ``sum_runs[c]``, and ``column[r, j, k]`` points to the column of
    ``tails[r, j, k]``. Every stream starts with zero tails.
    """

    __slots__ = (
        "scales",
        "a2",
        "tails",
        "column",
        "sums",
        "sum_runs",
        "sum_tails",
        "_channel",
    )

    def __init__(self, n_runs: int, n_channels: int, beta: float) -> None:
        self.scales = _scales(n_channels, beta)
        # Squared hard threshold of the sparse statistic, a = sqrt(2 log p).
        self.a2 = 2.0 * math.log(n_channels)
        shape = (n_runs, n_channels, self.scales.shape[0])
        self.tails = np.zeros(shape, dtype=np.int64)
        self.column = np.broadcast_to(np.arange(n_runs)[:, None, None], shape).copy()
        self.sums = np.zeros((n_runs, n_channels))
        self.sum_runs = np.arange(n_runs)
        self.sum_tails = np.zeros(n_runs, dtype=np.int64)
        self._channel = np.arange(n_channels)[None, :, None]

    def update(self, x: np.ndarray, used: np.ndarray, locate: bool = False):
        """Ingest one point per stream, ``x`` of shape ``(n_runs, n_channels)``.

        Returns the ``(n_runs, 3)`` statistics ``(S_diag, S_off_d, S_off_s)``
        (0 for the statistics not in ``used``) and, if ``locate``, the
        ``(n_runs, 3)`` tail lengths of the (channel, scale) pairs that
        attain them.
        """
        n_runs = self.tails.shape[0]
        b = self.scales
        sums = self.sums + x[self.sum_runs]
        tails = self.tails + 1
        # Diagonal statistics b A^{j,j} - b^2 t / 2, before the reset.
        diag = sums[self.column, self._channel] * b - tails * (b * b / 2.0)
        tails = np.where(diag > 0.0, tails, 0)
        # One column of tail sums per distinct (stream, tail length): the
        # sums of the tails that survive are unchanged, the others are 0.
        width = int(tails.max()) + 1
        key = (np.arange(n_runs)[:, None, None] * width + tails).ravel()
        distinct, first, inverse = np.unique(
            key, return_index=True, return_inverse=True
        )
        self.sum_runs = distinct // width
        self.sum_tails = distinct % width
        self.sums = sums[self.column.ravel()[first]]
        self.sums[self.sum_tails == 0] = 0.0
        self.tails = tails
        self.column = inverse.reshape(tails.shape)

        stats = np.zeros((n_runs, 3))
        where = np.zeros((n_runs, 3), dtype=np.int64)
        flat_diag = diag.reshape(n_runs, -1)
        stats[:, 0] = np.maximum(flat_diag.max(axis=1), 0.0)
        if locate:
            where[:, 0] = tails.reshape(n_runs, -1)[
                np.arange(n_runs), flat_diag.argmax(axis=1)
            ]
        if used[1] or used[2]:
            # Normalised squared tail sums A^2 / max(t, 1), per column.
            g = self.sums**2 / np.maximum(self.sum_tails, 1)[:, None]
            for index, a2 in ((1, 0.0), (2, self.a2)):
                if not used[index]:
                    continue
                if index == 2:
                    g = np.where(g > a2, g, 0.0)
                # Q = sum over the other coordinates j' != j of the column of
                # the anchor (j, b) (the R package takes the column sum minus
                # the smallest anchor entry, which is the same maximum).
                q = g.sum(axis=1)[self.column] - g[self.column, self._channel]
                flat_q = q.reshape(n_runs, -1)
                best = flat_q.argmax(axis=1)
                stats[:, index] = flat_q[np.arange(n_runs), best]
                if locate:
                    where[:, index] = tails.reshape(n_runs, -1)[np.arange(n_runs), best]
        return stats, where


def _simulate_thresholds(
    n_channels: int,
    patience: int,
    beta: float,
    sparsity: str,
    n_mc: int,
    random_state: int | None,
) -> tuple[float, float, float]:
    """Monte Carlo thresholds of ``MC_ocd`` (Section 4.1 of the paper).

    Simulates ``n_mc`` streams of ``patience`` points from ``N(0, I_p)``,
    takes for each statistic the ``1/e`` quantile of its peaks, then
    multiplies these by the ``1/e`` quantile of the peak of the largest
    normalised statistic, on the same streams (as ``MC_ocd``). Statistics
    that stay at 0 (the off-diagonal ones when ``p = 1``) get an infinite
    threshold.
    """
    used = _USED[sparsity]
    rng = np.random.default_rng(random_state)
    peaks = np.zeros((n_mc, 3))
    n_scales = 2 * (n_channels.bit_length() + 1)
    batch = max(1, min(n_mc, _MC_BATCH // (n_channels * n_scales)))
    for start in range(0, n_mc, batch):
        stop = min(start + batch, n_mc)
        runs = _OCDRuns(stop - start, n_channels, beta)
        peak = peaks[start:stop]
        for _ in range(patience):
            stats, _ = runs.update(
                rng.standard_normal((stop - start, n_channels)), used
            )
            np.maximum(peak, stats, out=peak)
    q = math.exp(-1.0)
    individual = np.quantile(peaks, q, axis=0)
    active = used & (individual > 0.0)
    if not active.any():
        raise ValueError(
            f"patience={patience} is too short to calibrate the thresholds: "
            "no statistic exceeded 0 on the simulated streams"
        )
    multiplier = np.quantile((peaks[:, active] / individual[active]).max(axis=1), q)
    thresholds = np.full(3, np.inf)
    thresholds[active] = individual[active] * multiplier
    return tuple(float(t) for t in thresholds)


_cached_thresholds = functools.lru_cache(maxsize=64)(_simulate_thresholds)


def _baseline_length(n_baseline: int | None, n_channels: int) -> int:
    """``n_baseline``, or ``max(200, 100 p)`` by default.

    The mean error of the baseline estimate has a norm of about
    ``sqrt(p / n_baseline)`` standard deviations: 100 points per channel keep
    it near 0.1. It still shortens the run length (about 2,300 points on four
    channels of white noise, where a known baseline gives about 5,800).
    """
    if n_baseline is None:
        return max(200, 100 * n_channels)
    return int(n_baseline)


class _OCDStream:
    """Baseline estimation, monitoring and restart (the stream state)."""

    __slots__ = (
        "n_channels",
        "beta",
        "used",
        "thresholds",
        "n_baseline",
        "count",
        "mean",
        "m2",
        "scale",
        "runs",
        "statistic",
        "declared",
    )

    def __init__(self, n_channels, beta, sparsity, thresholds, n_baseline):
        self.n_channels = n_channels
        self.beta = beta
        self.used = _USED[sparsity]
        self.thresholds = np.where(self.used, thresholds, np.inf)
        self.n_baseline = n_baseline
        self.declared = False
        self._new_run()

    def _new_run(self) -> None:
        self.count = 0
        self.mean = np.zeros(self.n_channels)
        self.m2 = np.zeros(self.n_channels)
        self.scale = np.ones(self.n_channels)
        self.runs = None
        self.statistic = 0.0
        if self.n_baseline == 0:
            self._start_monitoring()

    def _start_monitoring(self) -> None:
        if self.count >= 2:
            sd = np.sqrt(self.m2 / (self.count - 1))
            # A constant channel keeps its raw scale (the R package divides
            # by 0).
            self.scale = np.where(sd > 0.0, sd, 1.0)
        self.runs = _OCDRuns(1, self.n_channels, self.beta)

    def step(self, x: np.ndarray, t: int) -> tuple[int, float] | None:
        """Ingest the point of global index ``t``; return an alarm, if any."""
        if self.declared:
            return None
        if self.runs is None:
            # Baseline mean and standard deviation (Welford's update; the
            # sample standard deviation of update_param, 1 for one point).
            self.count += 1
            delta = x - self.mean
            self.mean = self.mean + delta / self.count
            self.m2 = self.m2 + delta * (x - self.mean)
            if self.count == self.n_baseline:
                self._start_monitoring()
            return None
        z = (x - self.mean) / self.scale
        stats, tails = self.runs.update(z[None, :], self.used, locate=True)
        normalised = stats[0] / self.thresholds
        best = int(np.argmax(normalised))
        self.statistic = float(normalised[best])
        if self.statistic >= 1.0:  # checkChange
            position = max(t - int(tails[0, best]) + 1, 1)
            score = self.statistic
            if self.n_baseline == 0:
                # A known baseline no longer holds after the change: stop at
                # the first declaration, as Algorithm 1 and the R package.
                self.declared = True
            else:
                self._new_run()
            return position, score
        return None


class OCDDetector(BaseOnlineSegmenter):
    """ocd: high-dimensional, multiscale online changepoint detection.

    Online detection of a change in the mean of a multivariate Gaussian
    stream (Chen, Wang and Samworth, 2022). In each coordinate ``j`` and for
    each alternative mean ``b`` of a signed dyadic grid of scales, a
    one-sided CUSUM tracks the likelihood ratio of ``N(b, 1)`` against
    ``N(0, 1)`` over the best tail of the stream, of length ``t``. Three
    statistics aggregate these tests: the *diagonal* statistic (the largest
    CUSUM, for a change concentrated in one coordinate) and two
    *off-diagonal* statistics that sum, over the other coordinates, the
    squared means of the same tail (for a change spread over coordinates):
    *dense* (no thresholding) and *sparse* (terms below ``2 log p`` set to
    0). A change is declared as soon as one statistic exceeds its threshold.
    The cost per point and the memory do not grow with the stream
    (``O(p^2 log p)`` in the worst case, ``O(p |T|)`` with ``|T|`` distinct
    tail lengths in practice).

    Before monitoring, the detector estimates the mean and standard
    deviation of each channel on ``n_baseline`` points, then standardises
    the stream with them. After a detection it restarts from scratch: a new
    baseline on the next ``n_baseline`` points, then monitoring (with
    ``n_baseline=0``, a known baseline, it stops at the first detection).

    Parameters
    ----------
    beta : float, default=1.0
        Lower bound on the Euclidean norm of the mean change to detect, in
        units of the baseline standard deviations; it sets the grid of
        alternatives (``beta / sqrt(2**l log2(2p))``). Default of the R
        package. The paper finds the detector robust to a ``beta`` four
        times too large or too small (Table 3).
    sparsity : {"auto", "dense", "sparse"}, default="auto"
        Statistics used: all three (``"auto"``, adaptive to the sparsity of
        the change, Section 3.3), the diagonal and dense ones (``"dense"``)
        or the diagonal and sparse ones (``"sparse"``). Default of the R
        package.
    patience : int, default=5000
        Target average run length without change (the patience ``gamma``)
        of the Monte Carlo thresholds. Default of the R package and value of
        the paper's simulations (Section 4). Ignored if ``thresholds`` is
        given.
    n_mc : int, default=100
        Number of simulated streams of the Monte Carlo calibration
        (``MC_reps`` of the R package, whose default this is). Ignored if
        ``thresholds`` is given.
    thresholds : tuple of 3 floats, optional
        Thresholds ``(T_diag, T_off_d, T_off_s)`` of the three statistics,
        instead of the Monte Carlo calibration; the threshold of a statistic
        that ``sparsity`` leaves out is ignored, and ``float("inf")``
        disables a statistic.
    n_baseline : int, optional
        Number of points, at the start of the stream and after each
        detection, on which the baseline mean and standard deviation of each
        channel are estimated (no detection meanwhile). The estimate must be
        precise compared with ``beta``: its mean error has a norm of about
        ``sqrt(p / n_baseline)`` standard deviations, which the detector
        takes for a change. ``None`` (default) uses ``max(200, 100 p)``
        points (the paper used 3840 points for 39 channels, Section 4.4).
        0 skips the estimation: the stream must then be standardised
        already (mean 0, unit variance, as the R package assumes by
        default), and the detector stops at its first declaration, as
        Algorithm 1 and the R package (a known baseline no longer holds
        after the change).
    random_state : int, optional
        Seed of the Monte Carlo calibration. ``None`` (default) draws new
        thresholds at each stream start, so each ``predict``, ``fit`` and
        ``reset_stream`` runs the calibration again (the tag
        ``non_deterministic`` is then set, unless ``thresholds`` is given);
        an integer computes them once per process and setting.
    axis : int, default=0
        Time axis of the input.

    Attributes
    ----------
    thresholds_ : np.ndarray
        Thresholds ``(T_diag, T_off_d, T_off_s)`` of the stream (``inf`` for
        a statistic left out).
    statistic_ : float
        Largest statistic divided by its threshold at the last point
        ingested (0 during a baseline estimation); a change is declared when
        it reaches 1.

    Notes
    -----
    **Statistics.** Let ``z`` be the standardised stream. For each channel
    ``j`` and scale ``b`` the tail length ``t`` grows by one at each point
    and returns to 0 whenever the CUSUM ``b A_jj - b^2 t / 2 <= 0``, where
    ``A_kj`` is the sum of ``z_k`` over the last ``t`` points: ``t`` is the
    start of the best likelihood ratio test of ``N(b, 1)`` against
    ``N(0, 1)`` in channel ``j`` (equations (2) and (3)). The diagonal
    statistic is the largest CUSUM over ``j`` and ``b``; the off-diagonal
    statistics are the largest, over the anchors ``(j, b)``, of
    ``sum_{k != j} A_kj^2 / max(t, 1)``, with the terms below ``a^2 = 2 log
    p`` set to 0 for the sparse one (the practical choice of the paper,
    Section 4; the theory uses ``8 log(p - 1)``). The scales are
    ``beta / sqrt(2**l log2(2p))`` for ``l = 0, ..., floor(log2 p) + 1``
    and their opposites (``B`` and ``B0`` of Algorithm 1). As in the R
    package, the off-diagonal statistics take their maximum over all these
    scales, where Algorithm 1 leaves out ``B0`` (``l = floor(log2 p) + 1``).
    For a univariate stream the off-diagonal statistics are empty sums: only
    the diagonal one is used.

    **Thresholds.** Section 4.1 of the paper, as ``MC_ocd``: ``n_mc``
    streams of ``patience`` points are drawn from ``N(0, I_p)``; for each
    statistic, its threshold is first the ``1/e`` quantile of its peak over
    a stream (an exponential first exceedance time then has mean
    ``patience``), then all are multiplied by the ``1/e`` quantile of the
    peak of the largest statistic divided by its threshold, so that the
    combined detector has the target patience. Like the R package, the
    multiplier is taken on the same streams (the paper draws new ones). The
    thresholds depend on the number of channels, ``beta``, ``sparsity``,
    ``patience`` and ``n_mc``; with an integer ``random_state`` they are
    computed once per process and setting. The calibration ingests
    ``n_mc * patience`` simulated points (with the defaults, on one core:
    under a second for one channel, about 3 s for 10 channels and 3 minutes
    for 100 channels).

    **Baseline, restart and change points (tsseg rules).** The R package
    estimates the baseline on data the user designates, monitors, and stops
    at the first declaration; it reports no change point location. Here the
    baseline is the first ``n_baseline`` points of the stream and of each
    segment after a detection (sample standard deviation; a constant channel
    keeps a unit scale, one point gives a unit scale as in ``update_param``).
    The event position is the first point of the tail of the
    (channel, scale) pair that attains the statistic with the largest
    normalised value at the declaration (``detection_time - t + 1``), the
    start of the likelihood ratio test that fired; the detection time is the
    declaration; the score is the normalised statistic (at least 1). For
    an off-diagonal statistic the tail is that of the anchor channel's
    CUSUM, which may start before the change when the anchor carries little
    of it. Changes closer than the detection delay plus ``n_baseline`` to
    the previous detection are missed. With ``n_baseline=0`` the detector
    emits at most one event.

    **Assumptions.** The method assumes independent Gaussian observations
    with a diagonal covariance and a change in mean only; the paper whitens
    temporal dependence first (residuals of an autoregressive fit, Section
    4.4). The Monte Carlo thresholds assume a standard Gaussian baseline;
    estimating the baseline on few points, heavy tails or autocorrelation
    shorten the run length below ``patience``. The ``1/e`` quantiles of
    ``n_mc = 100`` peaks are themselves noisy (the paper does not state its
    number of simulated streams).

    **Not implemented.** The variant ``ocd'`` of Algorithm 2 (used by the
    theory), the theoretical thresholds of Theorems 1, 3 and 5, and the
    competing methods of the R package (Mei, Xie and Siegmund, Chan).

    References
    ----------
    .. [1] Y. Chen, T. Wang and R. J. Samworth, "High-dimensional, multiscale
       online changepoint detection," Journal of the Royal Statistical
       Society: Series B, vol. 84, no. 1, pp. 234-266, 2022.
       doi:10.1111/rssb.12447.
    .. [2] Y. Chen, T. Wang and R. J. Samworth, "ocd: High-Dimensional
       Multiscale Online Changepoint Detection," R package version 1.1,
       2020, https://CRAN.R-project.org/package=ocd.

    Examples
    --------
    >>> import numpy as np
    >>> from tsseg.algorithms import OCDDetector
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(1000, 3))
    >>> X[500:, 0] += 1.5
    >>> det = OCDDetector(random_state=0)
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
        "beta": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Lower bound on the norm of the mean change.",
        ),
        "sparsity": ParamDef(
            constraint=StrOptions(set(_USED)),
            description="Statistics used (all, diagonal+dense, diagonal+sparse).",
        ),
        "patience": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Target average run length of the Monte Carlo thresholds.",
        ),
        "n_mc": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of simulated streams of the calibration.",
        ),
        "thresholds": ParamDef(
            constraint=HasType((tuple, list)),
            description="Thresholds of the three statistics (None: Monte Carlo).",
            nullable=True,
        ),
        "n_baseline": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Points of baseline estimation (None: max(200, 100 p)).",
            nullable=True,
        ),
        "random_state": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Seed of the Monte Carlo calibration.",
            nullable=True,
        ),
    }

    _stream_attributes = ("_stream",)

    def __init__(
        self,
        *,
        beta: float = 1.0,
        sparsity: str = "auto",
        patience: int = 5000,
        n_mc: int = 100,
        thresholds: tuple[float, float, float] | None = None,
        n_baseline: int | None = None,
        random_state: int | None = None,
        axis: int = 0,
    ) -> None:
        self.beta = beta
        self.sparsity = sparsity
        self.patience = patience
        self.n_mc = n_mc
        self.thresholds = thresholds
        self.n_baseline = n_baseline
        self.random_state = random_state
        super().__init__(axis=axis)
        if random_state is None and thresholds is None:
            self.set_tags(non_deterministic=True)

    def _resolve_thresholds(self) -> np.ndarray:
        if self.thresholds is not None:
            values = np.asarray(self.thresholds, dtype=np.float64)
            if values.shape != (3,) or not np.all(values > 0.0):
                raise ValueError(
                    "thresholds must hold 3 positive values (T_diag, T_off_d, "
                    f"T_off_s), got {self.thresholds!r}"
                )
            return values
        args = (
            int(self.n_channels_),
            int(self.patience),
            float(self.beta),
            str(self.sparsity),
            int(self.n_mc),
        )
        if self.random_state is None:
            return np.array(_simulate_thresholds(*args, None))
        return np.array(_cached_thresholds(*args, int(self.random_state)))

    def _init_stream(self) -> None:
        self._stream = _OCDStream(
            int(self.n_channels_),
            float(self.beta),
            str(self.sparsity),
            self._resolve_thresholds(),
            _baseline_length(self.n_baseline, int(self.n_channels_)),
        )

    def _update(self, X: np.ndarray) -> np.ndarray:
        values = np.asarray(X, dtype=np.float64)
        stream = self._stream
        positions, times, scores = [], [], []
        for i in range(values.shape[0]):
            alarm = stream.step(values[i], self.n_seen_ + i)
            if alarm is not None:
                positions.append(alarm[0])
                times.append(self.n_seen_ + i)
                scores.append(alarm[1])
        return make_events(positions, times, scores)

    def _stream_state(self) -> _OCDStream:
        stream = self.__dict__.get("_stream")
        if stream is None:
            raise AttributeError("set once the stream has started")
        return stream

    @property
    def thresholds_(self) -> np.ndarray:
        """Thresholds ``(T_diag, T_off_d, T_off_s)`` of the stream."""
        return self._stream_state().thresholds.copy()

    @property
    def statistic_(self) -> float:
        """Largest normalised statistic at the last point ingested."""
        return self._stream_state().statistic

    @classmethod
    def _get_test_params(cls, parameter_set: str = "default"):
        """Parameters for the generic tests (seeded calibration)."""
        return {"random_state": 0}
