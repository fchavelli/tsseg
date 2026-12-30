# SPDX-License-Identifier: AGPL-3.0-only AND GPL-3.0-or-later
"""FOCuS and MD-FOCuS: online detection of a change in mean by functional pruning.

The candidate pruning and the Gaussian likelihood ratio follow the Gaussian
core of the authors' package focus-cpt 0.1.11 (``include/Info.h``,
``OneSideUnivariateInfo`` and ``UnivariateInfo``; ``include/MultivariateInfo.h``,
``MultivariateInfo`` and ``generate_circular_combinations``;
``include/Costs.h``, ``compute_costs_gaussian_helper``),
https://github.com/gtromano/unified_focus
(commit ``f65f781``), Copyright (C) G. Romano, K. Ward, Y. Fan, G. Rigaill,
V. Runge, P. Fearnhead and I. A. Eckley, distributed under the GNU General
Public License, version 3 or (at your option) any later version. See the
``LICENSE`` file of this directory.
"""

from __future__ import annotations

import math
from functools import partial

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from ..base_online import BaseOnlineSegmenter, _CalibratedStream, _StartScaler
from ..param_schema import Closed, HasType, Interval, ParamDef

__all__ = ["FOCuSDetector"]


class _FOCuSRun:
    """FOCuS for the points since the last restart (unknown pre-change mean).

    Each side keeps the candidate change times ``tau`` (number of points
    before the change) and the cumulative sums ``s`` at those times: the
    vertices of the lower (right side, increases) or upper (left side,
    decreases) convex hull of the random walk of the cumulative sums. Both
    sides start with the candidate ``(0, 0)``, which is never pruned.
    """

    __slots__ = ("n", "S", "r_tau", "r_s", "l_tau", "l_s", "origin")

    def __init__(self, centred: bool = True) -> None:
        # First point of the run, subtracted from every point (0 if not centred).
        self.origin = None if centred else 0.0
        self.n = 0
        self.S = 0.0
        self.r_tau = [0]
        self.r_s = [0.0]
        self.l_tau = [0]
        self.l_s = [0.0]

    def _prune(self, taus: list, sums: list, right: bool) -> None:
        # OneSideUnivariateInfo::prune_right_by_monotonicity: drop the last
        # candidate while its post-change mean is not beyond that of the
        # previous one (no greater for increases, no smaller for decreases).
        n, S = self.n, self.S
        while len(taus) > 1:
            ratio1 = (S - sums[-1]) / (n - taus[-1])
            ratio0 = (S - sums[-2]) / (n - taus[-2])
            if (ratio1 <= ratio0) if right else (ratio1 >= ratio0):
                taus.pop()
                sums.pop()
            else:
                break

    def update(self, x: float) -> tuple[float, int]:
        """Ingest one point; return the statistic and its change time."""
        self.push(x)
        return self.statistic()

    def push(self, x: float) -> None:
        """Ingest one point and prune, without computing the statistic.

        The points are summed after subtracting the first point of the run:
        the statistic and the pruning do not change under a shift of the
        points, and the sums stay small, so a stream far from zero (relative
        to ``sigma``) loses no precision.
        """
        if self.origin is None:
            self.origin = x
        self.n += 1
        self.S += x - self.origin
        self._prune(self.r_tau, self.r_s, right=True)
        self.r_tau.append(self.n)
        self.r_s.append(self.S)
        self._prune(self.l_tau, self.l_s, right=False)
        self.l_tau.append(self.n)
        self.l_s.append(self.S)

    def statistic(self) -> tuple[float, int]:
        """Likelihood ratio of the best change, and that change's time.

        ``compute_costs_gaussian_helper`` without ``theta0``: for a candidate
        ``(tau, s)``, ``s**2 / tau + (S - s)**2 / (n - tau) - S**2 / n``,
        zero when ``tau`` is 0 or ``n``. Candidates are scanned right side
        first, then left side; the first maximum wins.
        """
        n, S = self.n, self.S
        term3 = (S * S) / n
        best, best_tau = -math.inf, 0
        for taus, sums in ((self.r_tau, self.r_s), (self.l_tau, self.l_s)):
            for tau, s in zip(taus, sums, strict=True):
                right_len = n - tau
                if tau <= 0 or right_len <= 0:
                    cost = 0.0
                else:
                    d = S - s
                    cost = (s * s) / tau + (d * d) / right_len - term3
                    if math.isnan(cost):
                        cost = 0.0
                if cost > best:
                    best, best_tau = cost, tau
        return best, best_tau

    def n_candidates(self) -> int:
        return len(self.r_tau) + len(self.l_tau)


def _hull_vertices(points: np.ndarray) -> np.ndarray:
    """Indices of the vertices of the convex hull of ``points`` (rows).

    The hull is computed with Qhull (QuickHull, as in the paper and the
    package) in the affine span of the points: each column is scaled to unit
    spread and the points are projected on their principal axes, so that
    degenerate sets (a constant or duplicated channel) keep their exact
    vertices instead of failing or being joggled. Vertices do not change under
    these affine maps. If Qhull fails, every point is kept (no pruning, the
    statistic stays exact).
    """
    n_points = points.shape[0]
    every = np.arange(n_points)
    centred = points - points.mean(axis=0)
    spread = np.abs(centred).max(axis=0)
    centred = centred[:, spread > 0] / spread[spread > 0]
    if centred.shape[1] == 0:
        return every
    _, sing, vt = np.linalg.svd(centred, full_matrices=False)
    rank = int(np.sum(sing > sing[0] * 1e-10))
    coords = centred @ vt[:rank].T
    if rank == 1:
        return np.unique([np.argmin(coords[:, 0]), np.argmax(coords[:, 0])])
    if n_points <= rank + 1:
        return every
    try:
        return np.sort(ConvexHull(coords).vertices)
    except (QhullError, ValueError):
        return every


def _circular_projections(n_channels: int, size: int) -> list[np.ndarray]:
    """Channel subsets ``{d, d + 1, ..., d + size - 1}`` (mod ``n_channels``).

    ``generate_circular_combinations`` of the package: one subset per
    starting channel.
    """
    return [np.arange(start, start + size) % n_channels for start in range(n_channels)]


class _MDFOCuSRun:
    """MD-FOCuS for the points since the last restart (unknown pre-change mean).

    Candidates are the change times ``tau`` with the cumulative sums ``S_tau``
    (one per channel) of the centred points. Algorithm 1 of Pishchagina et
    al. (2026): the candidate ``n - 1`` is added at step ``n``, the statistic
    is maximised over the candidates, and when there are more than
    ``max_size`` of them, only the vertices of the convex hull of the points
    ``(tau, S_tau)`` are kept (Theorem 5) and ``max_size`` becomes
    ``floor(alpha * kept + beta)``, with ``alpha = 2`` and ``beta = 1``
    (Section 4.3). With ``projections``, the kept candidates are the union of
    the hull vertices of the points ``(tau, S_tau[J])`` for each channel
    subset ``J``, in one shared candidate list (the package's approximation;
    Appendix H of the paper keeps one list per block of disjoint channels).
    """

    __slots__ = ("n", "S", "taus", "sums", "origin", "max_size", "projections")

    _ALPHA = 2
    _BETA = 1

    def __init__(self, n_channels: int, projections: list | None) -> None:
        self.origin = None
        self.n = 0
        self.S = np.zeros(n_channels)
        self.taus = np.zeros(0, dtype=np.int64)
        self.sums = np.zeros((0, n_channels))
        self.projections = projections
        hull_dim = n_channels if projections is None else len(projections[0])
        self.max_size = hull_dim + 2  # Algorithm 1: maxSize > p + 1

    def update(self, x: np.ndarray) -> tuple[float, int]:
        """Ingest one point; return the statistic and its change time."""
        if self.origin is None:
            self.origin = x.copy()
        self.taus = np.append(self.taus, self.n)
        self.sums = np.vstack([self.sums, self.S])
        self.n += 1
        self.S = self.S + (x - self.origin)
        result = self.statistic()
        if self.taus.shape[0] > self.max_size:
            self._prune()
            self.max_size = int(self._ALPHA * self.taus.shape[0] + self._BETA)
        return result

    def statistic(self) -> tuple[float, int]:
        """Likelihood ratio of the best change, and that change's time.

        Sum over the channels of the univariate statistic, for a change at
        the same time in every channel (``compute_costs_gaussian_helper``
        without ``theta0``); zero for ``tau`` = 0. Ties go to the oldest
        candidate.
        """
        n, S, taus, sums = self.n, self.S, self.taus, self.sums
        right = n - taus
        valid = (taus > 0) & (right > 0)
        cost = np.zeros(taus.shape[0])
        with np.errstate(divide="ignore", invalid="ignore"):
            t = taus[valid]
            s = sums[valid]
            d = S - s
            cost[valid] = (
                np.einsum("ij,ij->i", s, s) / t
                + np.einsum("ij,ij->i", d, d) / right[valid]
                - float(S @ S) / n
            )
        cost[np.isnan(cost)] = 0.0
        best = int(np.argmax(cost))
        return float(cost[best]), int(taus[best])

    def _prune(self) -> None:
        points = np.column_stack([self.taus.astype(np.float64), self.sums])
        if self.projections is None:
            keep = _hull_vertices(points)
        else:
            keep = np.unique(
                np.concatenate(
                    [
                        _hull_vertices(points[:, np.concatenate([[0], J + 1])])
                        for J in self.projections
                    ]
                )
            )
        self.taus = self.taus[keep]
        self.sums = self.sums[keep]

    def n_candidates(self) -> int:
        return int(self.taus.shape[0])


# Above this number of channels, evaluating every change time is faster than
# computing convex hulls to drop some of them.
_MAX_HULL_CHANNELS = 3


class _MDFOCuSScan:
    """MD-FOCuS without pruning: every change time since the last restart.

    The convex hull in dimension ``p + 1`` prunes little and costs more than it
    saves beyond a few channels: a hull of ``m`` points can have of the order
    of ``m**((p + 1) // 2)`` facets. Evaluating the statistic at every change
    time takes ``O(n p)`` array operations per point, and gives the same maximum:
    the pruning removes only candidates that cannot reach it (Theorem 5).
    """

    __slots__ = ("n", "S", "origin", "_sums", "_norms", "_taus")

    _CAPACITY = 256

    def __init__(self, n_channels: int) -> None:
        self.origin = None
        self.n = 0
        self.S = np.zeros(n_channels)
        self._sums = np.empty((self._CAPACITY, n_channels))
        self._norms = np.empty(self._CAPACITY)
        self._taus = np.arange(self._CAPACITY, dtype=np.float64)

    def update(self, x: np.ndarray) -> tuple[float, int]:
        """Ingest one point; return the statistic and its change time."""
        if self.origin is None:
            self.origin = x.copy()
        if self.n == len(self._norms):
            self._sums = np.concatenate([self._sums, np.empty_like(self._sums)])
            self._norms = np.concatenate([self._norms, np.empty_like(self._norms)])
            self._taus = np.arange(len(self._norms), dtype=np.float64)
        self._sums[self.n] = self.S
        self._norms[self.n] = self.S @ self.S
        self.n += 1
        self.S = self.S + (x - self.origin)
        return self.statistic()

    def statistic(self) -> tuple[float, int]:
        """Likelihood ratio of the best change, and that change's time.

        The squared distances are first expanded, which needs one matrix
        product, then computed directly for the change times that rounding
        leaves as possible maxima. Ties go to the oldest.
        """
        n = self.n
        if n < 2:
            return 0.0, 0
        t = self._taus[1:n]
        total = float(self.S @ self.S)
        left = self._norms[1:n]
        right = left - 2.0 * (self._sums[1:n] @ self.S)
        right += total
        right /= n - t
        cost = left / t
        cost += right
        # Rounding of the expansion: relative to the squared norms it cancels.
        slack = 1e-12 * (total + float(left.max()))
        near = np.flatnonzero(cost >= cost.max() - slack)
        s = self._sums[1:n][near]
        d = self.S - s
        exact = (
            np.einsum("ij,ij->i", s, s) / t[near]
            + np.einsum("ij,ij->i", d, d) / (n - t[near])
            - total / n
        )
        best = int(np.argmax(exact))
        if not exact[best] > 0:
            return 0.0, 0
        return float(exact[best]), int(near[best]) + 1

    def n_candidates(self) -> int:
        return self.n


class _FOCuSStream:
    """FOCuS restarted at each detected change, with the points since then.

    With ``raised``, the threshold after a change is multiplied by
    :meth:`factor`, which fades as the run grows.
    """

    def __init__(
        self, threshold: float, new_run=_FOCuSRun, raised: bool = False
    ) -> None:
        self.threshold = threshold
        self.new_run = new_run
        self.raised = raised
        self.offset = 0  # stream index of the first point of the current run
        self.buffer: list = []  # points of the current run
        self.run = new_run()
        self.statistic = 0.0

    def factor(self) -> float:
        """``log(t) / log(t - s)`` for ``t`` points and a last change at ``s``."""
        if not self.raised or self.offset == 0:
            return 1.0
        n = self.run.n
        return math.log(self.offset + n) / math.log(max(n, 2)) if n else math.inf

    def step(self, x: float) -> list[tuple[int, float]]:
        """Ingest one point; return the ``(position, statistic)`` detected."""
        self.buffer.append(x)
        events = []
        i = len(self.buffer) - 1
        while i < len(self.buffer):
            stat, tau = self.run.update(self.buffer[i])
            self.statistic = stat
            i += 1
            if stat > self.threshold * self.factor():
                # Restart at the estimated change (paper, Section 5) and
                # replay the points after it, the current one included.
                events.append((self.offset + tau, stat))
                self.offset += tau
                del self.buffer[:tau]
                self.run = self.new_run()
                i = 0
        return events


class FOCuSDetector(_CalibratedStream, BaseOnlineSegmenter):
    """FOCuS and MD-FOCuS online change point detector (Romano et al., 2023).

    Functional Online CuSUM detects a change in the mean of a Gaussian stream
    with known variance and unknown pre- and post-change means; on a
    multivariate stream it is MD-FOCuS (Pishchagina et al., 2025), for a
    change at the same time in the means of every channel. At each point it computes, exactly, the likelihood ratio statistic
    of a single change at any past time against no change (Section 3 of the
    paper, equation (11)), by keeping only the candidate change times that
    can still maximise it: the vertices of the convex hull of the cumulative
    sums, about ``2 * log(n)`` of them on average (Theorems 3 and 4). A
    change is detected when the statistic exceeds ``threshold``; its position
    is the candidate that maximises the statistic, and the detector restarts
    there, replaying the points since the change (Section 5), so that it
    detects the next one. On ``p`` channels the statistic is the sum of the
    channel statistics for a common change time (twice the log likelihood
    ratio of a change in the mean vector, equation (1) of the MD-FOCuS
    paper), and the candidates kept are the vertices of the convex hull of
    the points ``(tau, S_tau)`` in dimension ``p + 1`` (Theorem 5), about
    ``(2 / p!) * log(n)**p`` of them on average (Corollary 1).

    Parameters
    ----------
    threshold : float, default=20.0
        Detection threshold on the likelihood ratio statistic ``LR_n`` of
        equation (11), computed on the stream divided by ``sigma``: twice the
        log likelihood ratio, the scale of the authors' package. Algorithm 1
        and Figures 4 and 7 of the paper threshold half of it, so
        ``threshold`` is twice the paper's lambda. With ``n_calibration > 0``
        (the default) it is a lower bound: the threshold in use,
        ``threshold_``, is the larger of ``threshold`` and the calibrated one
        (see ``n_calibration``). The default is the threshold of the first
        example of the package (Romano et al., 2026, Section 3); on white
        noise it gives about one false alarm per 10,000 points. The paper's
        simulations use thresholds for an average run length of 10**6
        (lambda about 14.5, ``threshold`` about 29). Larger values give fewer
        false alarms and longer delays. On ``p`` channels the statistic has
        about ``p`` degrees of freedom: raise the threshold with ``p``
        (the package's multivariate example uses 30 for 3 channels; the
        MD-FOCuS paper calibrates it by Monte Carlo, Section 4.7), or let
        the calibration raise it.
    sigma : float or None, default=None
        Standard deviation of the noise, the same for every channel: the
        stream is divided by ``sigma`` before detection. The model assumes it
        known (Section 3); the statistic of a stream on another scale is not
        comparable with ``threshold``. ``None`` divides each channel by its
        standard deviation on the ``n_calibration`` first points, which are
        held back until then (without calibration, the stream is used as it
        is). A change of level in these points makes that value too large.
        With a calibration, a given value only sets the lower bound of the
        threshold, ``threshold * sigma**2`` in the units of the stream: once
        the calibrated threshold is above it, smaller values give the same
        alarms. The stream need not be centred: the statistic does not
        depend on its level.
    projection_dim : int or None, default=None
        Multivariate streams only. ``None`` gives the exact statistic: with
        the convex hull in dimension ``p + 1`` up to 3 channels, and at every
        change time above, where the hull costs more than it saves (it is
        practical up to about five channels, Section 4.5 of the MD-FOCuS
        paper). An integer ``k`` keeps
        the union of the hull vertices of the projections on the ``p``
        circular subsets of ``k`` consecutive channels, the approximation of
        the authors' package (``generate_circular_combinations``): fewer
        candidates, so the statistic is a lower bound of the exact one.
        ``k >= p`` is exact. The paper's approximation (Section 4.5, Appendix
        H, with ``k = 2`` for 50 and 100 channels) uses disjoint blocks of
        ``k`` channels, each with its own candidate list.
    n_calibration : int, default=300
        Number of points at the start of the stream used as a training
        period: no change is detected on them, and the threshold is then set
        to ``threshold_factor`` times the largest statistic they reach, or
        ``threshold`` if that is larger. This is the rule of the paper's
        application (Section 5, Appendix D: lambda is 1.5 times the largest
        statistic of a training period). The statistic of white noise rarely
        exceeds the default ``threshold`` and leaves it unchanged; that of a
        smooth or autocorrelated stream (motion capture, sensor data), which
        the model of independent points does not describe, raises it, so
        that the detector does not alarm at every oscillation.
        A change in the training period would raise the threshold and mute the
        detector. When the largest statistic drops by half or more once the
        period is cut at the change, the two sides set the threshold instead.
        Otherwise (several changes, or a change in an oscillating stream) the
        threshold can stay high, and smaller later changes are then missed. The
        change itself is reported after the period, since the run continues and
        its statistic keeps growing. ``0`` uses ``threshold`` from the first
        point.
    threshold_factor : float, default=1.5
        Multiple of the largest statistic of the calibration period (the
        paper's 1.5). Ignored when ``n_calibration=0``.
    raise_after_change : bool, default=True
        Multiply the threshold by ``log(t) / log(t - s)`` after a change, where
        ``t`` counts the points of the stream and ``s`` those before the last
        change. This is the rule of the paper's application (Section 5), which
        computes the factor once per change; here it fades as the segment grows,
        so that one short segment does not mute the detector. It limits the
        series of alarms after a change of variance or on a smooth stream.
        ``False`` keeps the threshold fixed.
    axis : int, default=0
        Time axis of the input.

    Attributes
    ----------
    statistic_ : float
        Statistic at the last point ingested, since the last restart.
    n_candidates_ : int
        Number of candidate change times kept (univariate: both sides, each
        with the start of the run; multivariate: the hull vertices and the
        candidates added since the last pruning, or every point since the last
        restart above 3 channels with ``projection_dim=None``).
    threshold_ : float
        Threshold in use: ``inf`` during the calibration period, then the
        calibrated one (``threshold`` if ``n_calibration=0``), with the factor of
        ``raise_after_change``.

    Notes
    -----
    **Statistic.** For candidate change times ``tau`` among the ``n`` points
    since the last restart, with cumulative sums ``S_tau`` and ``S_n`` of the
    standardised points, the statistic is the maximum over ``tau`` of
    ``S_tau**2 / tau + (S_n - S_tau)**2 / (n - tau) - S_n**2 / n``: the
    likelihood ratio statistic ``LR_n`` of equation (11), with the means
    before and after the change estimated. Candidates are pruned as in the
    authors' package, which keeps, for increases and for decreases, the
    candidates whose post-change mean estimate grows (resp. shrinks) towards
    the latest ones (on a univariate stream, the convex hull in dimension 2);
    the statistic is exact (tests compare it with the
    maximum over every change time). Unlike the package, each run subtracts
    its first point before summing, which leaves the statistic unchanged but
    keeps it accurate on streams far from zero. A change is detected when the statistic
    is strictly greater than ``threshold``, as in the package (the paper's
    Algorithm 1 uses ``>=``). Ties between candidates go to the first in the
    package's order (increases, then decreases, oldest first).

    **Multivariate streams (MD-FOCuS).** The statistic is the maximum over
    ``tau`` of ``sum_d [S_tau,d**2 / tau + (S_n,d - S_tau,d)**2 / (n - tau)
    - S_n,d**2 / n]``. Candidates are pruned as in Algorithm 1 of the paper:
    the candidate set grows by one per point and, once it holds more than
    ``max_size`` candidates, is reduced to the vertices of the convex hull
    (QuickHull, via ``scipy.spatial.ConvexHull``), after which ``max_size``
    becomes ``2 * kept + 1`` (``alpha = 2``, ``beta = 1``, starting from ``p + 2``: the paper's
    values, Section 4.3 and Appendix F.2; the package counts steps instead).
    A projection whose points are collinear keeps its two ends (the package
    skips it). The schedule only changes the cost: the statistic
    is exact (tests compare it with the maximum over every change time). The
    hull is computed in the affine span of the points, so a constant or
    duplicated channel keeps the pruning exact. Ties go to the oldest
    candidate. Above 3 channels, with ``projection_dim=None``, nothing is pruned:
    the statistic is evaluated at every change time since the last restart, one
    matrix product per point. The outputs are the same; the cost per point grows
    with the length of the run instead of the size of the hulls. A univariate
    stream uses the univariate pruning above, so its
    outputs are those of FOCuS.

    **Several changes.** The paper and the package detect one change and
    stop. To detect several, the paper's application (Section 5) restarts
    FOCuS at the estimated change; this detector does the same, replaying the
    points after the change, so a change already among them can be detected
    at once, with the same detection time. The paper also inflates the
    threshold after each detection, by a factor
    ``log(tau_s) / log(tau_s - tau_{s-1})`` for its anomaly benchmark (of the
    estimated changes in Section 5, of the stopping times in Appendix D);
    see ``raise_after_change`` for the version used here.

    **Memory.** The candidates are few, but the points since the last
    restart are kept for the replay: memory grows with the length of the
    current segment. The cost per point is that of the candidates (about
    ``2 * log(n)``), plus the replay of the points after a detected change.

    **Not implemented.** FOCuS0 (known pre-change mean, Section 2), which
    cannot restart without a known mean for every segment; its bounded-cost
    variant that evaluates at most P candidates on a grid of means (end of
    Section 2.2.2); the robust
    biweight loss of R-FOCuS (Section 4.1), used by the paper on the AWS
    Cloudwatch data; the other models of the package (Poisson, Bernoulli,
    Gamma, autoregressive); the sparse and thresholded statistics of the
    MD-FOCuS paper (Section 4.5, a change in only ``s`` channels) and its
    known pre-change mean variant. The non-parametric detector of the
    package is :class:`NPFOCuSDetector`.

    References
    ----------
    .. [1] G. Romano, I. A. Eckley, P. Fearnhead and G. Rigaill, "Fast online
       changepoint detection via functional pruning CUSUM statistics,"
       Journal of Machine Learning Research, vol. 24, no. 81, pp. 1-36,
       2023. https://jmlr.org/papers/v24/21-1230.html
    .. [2] L. Pishchagina, G. Romano, P. Fearnhead, V. Runge and G. Rigaill,
       "Online multivariate changepoint detection: leveraging links with
       computational geometry," Journal of the Royal Statistical Society
       Series B: Statistical Methodology, vol. 88, no. 1, pp. 171-194, 2026.
       https://doi.org/10.1093/jrsssb/qkaf046 (arXiv:2311.01174)
    .. [3] G. Romano, K. Ward, Y. Fan, G. Rigaill, V. Runge, I. A. Eckley and
       P. Fearnhead, "focus and focus-cpt: fast online changepoint detection
       in R and Python," arXiv:2607.19961, 2026.

    Examples
    --------
    >>> import numpy as np
    >>> from tsseg.algorithms import FOCuSDetector
    >>> rng = np.random.default_rng(0)
    >>> X = np.concatenate([rng.normal(0, 1, 500), rng.normal(2, 1, 500)])
    >>> det = FOCuSDetector()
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
        "threshold": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Detection threshold on the likelihood ratio statistic.",
        ),
        "sigma": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            nullable=True,
            description="Standard deviation of the noise (None: estimated on "
            "the calibration period).",
        ),
        "projection_dim": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            nullable=True,
            description="Size of the channel subsets of the approximate "
            "multivariate pruning (None: exact).",
        ),
        "n_calibration": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Points at the start of the stream on which the "
            "threshold is calibrated (0: threshold as given).",
        ),
        "threshold_factor": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Calibrated threshold, as a multiple of the largest "
            "statistic of the calibration period.",
        ),
        "raise_after_change": ParamDef(
            constraint=HasType((bool,)),
            description="Raise the threshold after a change, less and less.",
        ),
    }

    _stream_attributes = ("_stream", "_calibration", "_scaler")

    def __init__(
        self,
        *,
        threshold: float = 20.0,
        sigma: float | None = None,
        projection_dim: int | None = None,
        n_calibration: int = 300,
        threshold_factor: float = 1.5,
        raise_after_change: bool = True,
        axis: int = 0,
    ) -> None:
        self.threshold = threshold
        self.sigma = sigma
        self.projection_dim = projection_dim
        self.n_calibration = n_calibration
        self.threshold_factor = threshold_factor
        self.raise_after_change = raise_after_change
        super().__init__(axis=axis)

    def _init_stream(self) -> None:
        self._start_calibrated_stream(
            self.threshold, self.n_calibration, self.threshold_factor
        )
        self._scaler = _StartScaler(self.n_calibration, centre=False)

    def _new_stream(self, n_points: int | None = None) -> _FOCuSStream:
        p = self.n_channels_
        if p == 1:
            new_run = _FOCuSRun
        else:
            k = self.projection_dim
            projections = None if k is None or k >= p else _circular_projections(p, k)
            if projections is None and p > _MAX_HULL_CHANNELS:
                new_run = partial(_MDFOCuSScan, p)
            else:
                new_run = partial(_MDFOCuSRun, p, projections)
        return _FOCuSStream(self.threshold, new_run, bool(self.raise_after_change))

    def _step(self, stream, point, t: int) -> list[tuple[int, float]]:
        return stream.step(point)

    def _update(self, X: np.ndarray) -> np.ndarray:
        values, start = np.asarray(X, dtype=np.float64), self.n_seen_
        if self.sigma is not None:
            values = values / float(self.sigma)
        elif self.n_calibration > 0:
            values, start = self._scaler.scale(values, start)
        return self._update_calibrated(
            values[:, 0].tolist() if values.shape[1] == 1 else list(values), start
        )

    def _stream_state(self) -> _FOCuSStream:
        stream = self.__dict__.get("_stream")
        if stream is None:
            raise AttributeError("set once the stream has started")
        return stream

    @property
    def statistic_(self) -> float:
        """Statistic at the last point ingested, since the last restart."""
        return self._stream_state().statistic

    @property
    def n_candidates_(self) -> int:
        """Number of candidate change times kept."""
        return self._stream_state().run.n_candidates()

    @property
    def threshold_(self) -> float:
        """Threshold in use (``inf`` during the calibration period)."""
        stream = self._stream_state()
        return stream.threshold * stream.factor()

    @classmethod
    def _get_test_params(cls, parameter_set: str = "default"):
        """Parameters for the generic tests (the defaults)."""
        return {"threshold": 20.0}
