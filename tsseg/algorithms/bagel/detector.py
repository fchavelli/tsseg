# SPDX-License-Identifier: AGPL-3.0-only AND GPL-2.0-or-later
"""Bagel: Bayesian online change point detection for linear models.

The sequential analysis (``_core.py``) is a NumPy port of the C++ core of
bagel-changepoint 1.8.2, https://github.com/zoeyyang404/bagel-changepoint,
Copyright (C) D. Grose, Z. Yang and P. Fearnhead, distributed under the GNU
General Public License, version 2 or (at your option) any later version. See
the ``LICENSE`` file of this directory. The restart after a detection, the
training of the prior on the warm-up and the model presets of this module
follow the paper's application (Section 4); the standardisation of the stream
by the warm-up is a tsseg addition.
"""

from __future__ import annotations

import math

import numpy as np

from ..base_online import BaseOnlineSegmenter, _CalibratedStream
from ..param_schema import Closed, Interval, ParamDef, StrOptions
from ._core import BagelEngine, MeanModel, SlopeModel, exact_posterior

__all__ = ["BagelDetector"]

#: Training prior of the base parameters and of an unknown variance, on the
#: standardised stream (paper, Section 4: N(0, 100 sigma**2 I), IG(2, 1)).
_TRAIN_SCALE = 100.0
_TRAIN_NU = 2.0
_TRAIN_IOTA = 1.0
#: Largest weight ``nu`` (half the number of points) that the past keeps in the
#: prior of the variance after a detection: that of about 100 points.
_MAX_NU = 50.0


class _BagelStream:
    """Warm-up, then successive Bagel analyses restarted at each detection."""

    def __init__(self, det: BagelDetector) -> None:
        self.model = (
            MeanModel(det.change_scale)
            if det.model == "mean"
            else SlopeModel(det.change_scale, det.time_scale)
        )
        self.known = det.variance == "known"
        self.sigma = det.sigma
        self.n_warmup = int(det.n_warmup)
        self.threshold = float(det.threshold)
        self.p0 = float(det.p0)
        self.max_particles = int(det.max_particles)
        self.warmup: list[float] = []
        self.centre = 0.0
        self.scale = 1.0
        self.engine: BagelEngine | None = None
        self.start = 0  # stream index of the first point of the analysis
        self.points: list[float] = []  # standardised points of the analysis
        self.prior = None  # (mu, S, nu, iota) of the base parameters
        self.statistic = math.nan
        if self.n_warmup == 0:
            self._begin_monitoring(0)

    def _begin_monitoring(self, start: int) -> None:
        """Training posterior of the warm-up, prior of the first analysis."""
        w = np.asarray(self.warmup, dtype=np.float64)
        if w.size:
            self.centre = float(w.mean())
        if self.known:
            self.scale = float(self.sigma)
        elif w.size >= 2 and float(w.std(ddof=1)) > 0:
            self.scale = float(w.std(ddof=1))
        d1 = self.model.d1
        mu, S = np.zeros(d1), _TRAIN_SCALE * np.eye(d1)
        z = (w - self.centre) / self.scale
        mu, S, nu, iota = exact_posterior(
            self.model, mu, S, _TRAIN_NU, _TRAIN_IOTA, z, tau=len(z)
        )
        self.max_nu = max(_MAX_NU, nu)  # the warm-up keeps its full weight
        # Base parameters at the first monitored point (level of the trend).
        mu, S = self.model.reanchor(mu, S, 0, len(z))
        self.prior = (mu, S, nu, iota)
        self.warmup = []
        self._new_analysis(start)

    def _new_analysis(self, start: int) -> None:
        mu, S, nu, iota = self.prior
        self.engine = BagelEngine(
            self.model,
            mu,
            S,
            self.p0,
            self.max_particles,
            1.0 if self.known else None,
            nu,
            iota,
        )
        self.start = start
        self.points = []

    def step(self, x: float, t: int) -> tuple[int, float] | None:
        """Ingest point ``t`` of the stream; return ``(position, score)``."""
        if self.engine is None:
            self.warmup.append(x)
            if len(self.warmup) < self.n_warmup:
                return None
            if not self.known and min(self.warmup) == max(self.warmup):
                # No scale yet: wait for the stream to move.
                del self.warmup[0]
                return None
            self._begin_monitoring(t + 1)
            return None
        z = (x - self.centre) / self.scale
        self.points.append(z)
        log_w0 = self.engine.update(z)
        self.statistic = -log_w0
        # At the first point of an analysis there is no change candidate (the
        # core returns log p0 there, unnormalised): no alarm is possible.
        if not self.statistic > self.threshold or self.engine.taus.size == 0:
            return None
        # Section 4: the change is fixed at its MAP location, and the exact
        # posterior of the post-change parameters given it is the prior of
        # the base parameters of the next analysis, from the next point.
        tau = self.engine.map_location()
        mu, S, nu, iota = exact_posterior(
            self.model, *self.prior, np.asarray(self.points), tau
        )
        A = self.model.transforms(np.array([tau]))[0]
        mu, S = self.model.reanchor(A @ mu, A @ S @ A.T, tau, len(self.points))
        if nu > self.max_nu:
            # Same mean of the precision, less weight: the spread of the next
            # segments may differ from that of the past.
            nu, iota = self.max_nu, iota * self.max_nu / nu
        self.prior = (mu, S, nu, iota)
        position = self.start + tau
        self._new_analysis(t + 1)
        return position, self.statistic


class BagelDetector(_CalibratedStream, BaseOnlineSegmenter):
    """Bagel online change point detector (Yang, Fearnhead and Grose, 2026).

    Bagel computes, after each point, the Bayesian posterior of whether and
    when a single change occurred in a linear Gaussian model: a change in
    mean (``model="mean"``) or in level and slope (``model="slope"``), with
    conjugate priors. Each candidate change time is a particle with its
    posterior of the parameters; the posterior is exact until the particles
    exceed a budget, and to bound posterior updates Bagel then
    merges neighbouring candidates whose post-change parameters are close
    (the pair that minimises the weight times the total variation distance
    between their posteriors), and keeps the relative weights inside each
    merged group, so the posterior of the change location is recovered. A
    change is detected when ``-log w0``, with ``w0`` the posterior probability
    of no change, exceeds ``threshold``; its position is the posterior mode of
    the change location. The analysis then restarts, with the posterior of the
    post-change parameters as the prior of the next segment (Section 4 of
    the paper).

    Parameters
    ----------
    model : {"mean", "slope"}, default="mean"
        ``"mean"``: piecewise constant mean (Example 1 of the paper).
        ``"slope"``: piecewise linear trend, with a change in level and in
        slope (Example 2, with the parametrisation of Section 4).
    threshold : float, default=4.0
        Detection threshold on ``-log w0``, the statistic of the paper's
        Figure 5 (an alarm when the posterior probability of a change exceeds
        ``1 - exp(-threshold)``, about 0.982 for 4). The paper calibrates it
        on change-free data (Sections 3.2 and 4). The default is calibrated
        the same way, for the other defaults with ``model="mean"``: on
        Gaussian white noise, 1 % of streams of 2,000 points after the warm-up
        have a false alarm (99th percentile of the largest statistic, 4.03
        over 500 streams). Section 3.2 targets 5 % (here 1.78); a lower rate
        is used because the restart after each detection, with a prior
        learnt from few points, adds alarms (on 40 streams with three changes
        of 1 to 3 standard deviations, 15 spurious detections at 1.8, 2 at
        4). With ``model="slope"`` the percentiles are 1.79 and 3.28 (300
        streams). The calibration holds for ``p0=0.9``: another ``p0``
        shifts the statistic (Section 2.1.3), so recalibrate the threshold.
        With ``n_calibration > 0`` (the default) it is a lower bound: the
        threshold in use, ``threshold_``, is the larger of ``threshold`` and
        the calibrated one (see ``n_calibration``).
    change_scale : float, default=1.0
        Prior variance of each change parameter (change in level, and in
        slope per ``time_scale`` points), in units of the noise variance.
        The default is the paper's choice in Section 4 (prior variance of the
        changes equal to the noise variance; for the slope, per day of 288
        points there). Smaller values favour small changes.
    p0 : float, default=0.9
        Prior probability of no change, constant over time (Section 2.1.3);
        0.9 in the paper's simulations (Appendices D and E.1).
    max_particles : int, default=100
        Particle budget of the merging step, the no-change particle included,
        as in the authors' package, whose default it is (Algorithm 1 of the
        paper counts the change candidates only, so ``max_particles=M`` keeps
        ``M - 1`` of them; ``M = 100`` in Section 4). The cost per point is
        proportional to it.
    variance : {"unknown", "known"}, default="unknown"
        ``"unknown"``: noise variance with a conjugate inverse-gamma prior,
        learnt from the stream. ``"known"``: noise standard deviation
        ``sigma``.
    sigma : float, optional
        Known noise standard deviation, in the units of the stream; required
        with ``variance="known"``, ignored otherwise.
    n_warmup : int, default=100
        Number of first points treated as change-free training data (Section
        4 trains on one day, 288 points): they set the centre and scale of
        the stream and, from the vague
        prior ``N(0, 100 sigma**2 I)`` and ``sigma**2 ~ IG(2, 1)``, the prior
        of the base parameters. No change is detected among them. With an
        unknown variance, the warm-up lasts until its last ``n_warmup`` points
        are not all equal: a constant start has no scale. With 0,
        the stream is analysed unscaled from its first point with that vague
        prior.
    time_scale : float, default=100.0
        Number of points per unit of time in the slope features
        (``model="slope"`` only; the paper's application counts time in days
        of 288 points).
    n_calibration : int, default=300
        Number of points at the start of the stream, the warm-up included,
        used to calibrate the threshold on the stream itself (the paper
        calibrates it on change-free data, Sections 3.2 and 4): no change is
        detected on them, and the threshold is then set to
        ``threshold_factor`` times the largest statistic reached after the
        warm-up, or ``threshold`` if that is larger (the training-period
        rule of FOCuS, Romano et al., 2023, Section 5). The statistic of
        white noise rarely exceeds the default ``threshold``, which stays;
        that of a smooth or autocorrelated stream (motion capture, sensor
        data), which the model of independent points does not describe,
        raises it, so that the detector does not alarm at every oscillation.
        A change in the calibration period would raise the threshold and mute
        the detector. When the largest statistic drops by half or more once the
        period is cut at the change, the two sides set the threshold instead.
        Otherwise (several changes, or a change in an oscillating stream) the
        threshold can stay high, and smaller later changes are then missed. The
        change itself is reported after the period, since the analysis
        continues after it. A value not above ``n_warmup`` (``0`` included)
        uses ``threshold``.
    threshold_factor : float, default=1.5
        Multiple of the largest statistic of the calibration period. Ignored
        when ``n_calibration <= n_warmup``.
    axis : int, default=0
        Time axis of the input.

    Attributes
    ----------
    statistic_ : float
        ``-log w0`` at the last point ingested (NaN during the warm-up).
    threshold_ : float
        Threshold in use: ``inf`` during the calibration period, then the
        calibrated one (``threshold`` if ``n_calibration <= n_warmup``).

    Notes
    -----
    **Model.** ``y_t = a_t' beta + b_{t,tau}' gamma + sigma eps_t`` (Section
    2.1.1), with ``a_t = 1`` and ``b_{t,tau} = 1{t > tau}`` for a change in
    mean, and ``a_t = (1, (t - 1) / s)``, ``b_{t,tau} = (1, (t - tau) / s)``
    after the change for a change in level and slope (``s = time_scale``,
    time counted from the start of the analysis). The change parameters
    ``gamma`` are independent of ``beta``, with prior
    ``N(0, change_scale * sigma**2 I)``. The prior of the change location
    given a change before ``t`` is uniform (``p = 1`` in Section 2.1.3, the
    paper's simulations and the only case of the authors' core).

    **Merging.** The weights follow Theorem 2.1 and the posteriors Theorems
    2.2 to 2.4. When the particles exceed ``max_particles``, the pair of
    neighbouring change candidates that minimises equation (1), the weight
    of the older one times the total variation distance between the
    posteriors of their post-change parameters (post-change mean; level at
    the first point after the change and slope), is merged into the newer
    one. The distance is exact for a change in mean with known variance
    (Proposition 1), and Pinsker's bound on the Gaussian (Lemma 2.5) or
    normal-inverse-gamma (Lemma 2.6) divergence otherwise, as in the
    package. Tests compare the sequential analysis with the authors' C++
    core: equal to rounding.

    **Several changes.** One analysis detects at most one change. As in the
    paper's application (Section 4), at a detection the change is fixed at
    the posterior mode of its location, the exact posterior of the
    post-change parameters given that location (recomputed from the points
    of the analysis) becomes the prior of the base parameters, and a new
    analysis starts at the next point, with the same threshold. The points
    between the change and the detection inform that prior and are not
    monitored again. Unlike the paper, the prior of the variance then weighs
    at most as much as 100 points (or as the warm-up, if longer), with the
    same mean of the precision: with the whole past, a segment with a larger
    spread than the previous ones raised one alarm after another.

    **Warm-up.** The paper trains the prior on a change-free day (Section 4).
    Here the first ``n_warmup`` points play that role: the stream is centred
    on their mean and, with an unknown variance, divided by their standard
    deviation (by ``sigma`` with a known one), then the base model is fitted
    to them from the vague prior above. Detection is thus invariant to the
    location and scale of the stream.

    **Memory.** The points of the current analysis are kept, to recompute
    the posterior at a detection, as well as the relative weights of the
    merged candidates: memory grows with the length of the current segment.
    Posterior updates cost O(max_particles) for fixed model dimension, but
    merging historical location weights can copy O(n) entries per point.
    Cumulative bookkeeping can be quadratic in segment length n; the total
    update cost is not constant, even with a fixed particle budget.

    **Not implemented.** The pruning strategies the paper compares Bagel
    with (LP-P, LP-M), a geometric prior on the change location (``p < 1``),
    the continuous change in slope and the seasonal models (Examples 2 and
    3; Section 4 adds a daily harmonic), user-defined features and priors,
    and multivariate series (Bagel is univariate).

    References
    ----------
    .. [1] Z. Yang, P. Fearnhead and D. Grose, "Bagel: A Fast Bayesian Online
       Changepoint Detection Algorithm for Linear Models via Posterior
       Merging," arXiv:2611.03230, 2026.

    Examples
    --------
    >>> import numpy as np
    >>> from tsseg.algorithms import BagelDetector
    >>> rng = np.random.default_rng(0)
    >>> X = np.concatenate([rng.normal(0, 1, 500), rng.normal(2, 1, 500)])
    >>> det = BagelDetector()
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
        "model": ParamDef(
            constraint=StrOptions({"mean", "slope"}),
            description="Linear model: change in mean, or in level and slope.",
        ),
        "threshold": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Detection threshold on -log of the no-change probability.",
        ),
        "change_scale": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Prior variance of the changes, in noise variance units.",
        ),
        "p0": ParamDef(
            constraint=Interval(float, 0, 1, Closed.NEITHER),
            description="Prior probability of no change.",
        ),
        "max_particles": ParamDef(
            constraint=Interval(int, 3, None, Closed.LEFT),
            description="Particle budget, the no-change particle included.",
        ),
        "variance": ParamDef(
            constraint=StrOptions({"unknown", "known"}),
            description="Unknown (inverse-gamma prior) or known noise variance.",
        ),
        "sigma": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Known noise standard deviation (variance='known').",
            nullable=True,
        ),
        "n_warmup": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Change-free training points at the start of the stream.",
        ),
        "time_scale": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Points per time unit of the slope features.",
        ),
        "n_calibration": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Points at the start of the stream on which the "
            "threshold is calibrated (n_warmup or less: threshold as given).",
        ),
        "threshold_factor": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Calibrated threshold, as a multiple of the largest "
            "statistic of the calibration period.",
        ),
    }

    _stream_attributes = ("_stream", "_calibration")

    def __init__(
        self,
        *,
        model: str = "mean",
        threshold: float = 4.0,
        change_scale: float = 1.0,
        p0: float = 0.9,
        max_particles: int = 100,
        variance: str = "unknown",
        sigma: float | None = None,
        n_warmup: int = 100,
        time_scale: float = 100.0,
        n_calibration: int = 300,
        threshold_factor: float = 1.5,
        axis: int = 0,
    ) -> None:
        self.model = model
        self.threshold = threshold
        self.change_scale = change_scale
        self.p0 = p0
        self.max_particles = max_particles
        self.variance = variance
        self.sigma = sigma
        self.n_warmup = n_warmup
        self.time_scale = time_scale
        self.n_calibration = n_calibration
        self.threshold_factor = threshold_factor
        super().__init__(axis=axis)

    def _init_stream(self) -> None:
        if self.variance == "known" and self.sigma is None:
            raise ValueError("BagelDetector with variance='known' needs sigma")
        # The statistic is NaN during the warm-up: a calibration period that
        # ends with it sees no statistic and keeps ``threshold``.
        n_points = self.n_calibration if self.n_calibration > self.n_warmup else 0
        self._start_calibrated_stream(self.threshold, n_points, self.threshold_factor)

    def _new_stream(self, n_points: int | None = None) -> _BagelStream:
        stream = _BagelStream(self)
        if n_points is not None:
            # A side of the calibration period: a full warm-up would leave few
            # points, or none, with a statistic.
            stream.n_warmup = min(stream.n_warmup, max(10, n_points // 4))
        return stream

    def _step(self, stream, point, t: int) -> list[tuple[int, float]]:
        found = stream.step(point, t)
        return [] if found is None else [found]

    def _first_statistic(self) -> int:
        return max(min(int(self.n_warmup), 10), 1)

    def _update(self, X: np.ndarray) -> np.ndarray:
        return self._update_calibrated(np.asarray(X, dtype=np.float64)[:, 0].tolist())

    @property
    def statistic_(self) -> float:
        """``-log w0`` at the last point ingested (NaN during the warm-up)."""
        stream = self.__dict__.get("_stream")
        if stream is None:
            raise AttributeError("set once the stream has started")
        return stream.statistic

    @property
    def threshold_(self) -> float:
        """Threshold in use (``inf`` during the calibration period)."""
        stream = self.__dict__.get("_stream")
        if stream is None:
            raise AttributeError("set once the stream has started")
        return stream.threshold

    @classmethod
    def _get_test_params(cls, parameter_set: str = "default"):
        """Parameters for the generic tests (the defaults)."""
        return {"threshold": 4.0}
