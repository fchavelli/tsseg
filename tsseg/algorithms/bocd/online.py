# SPDX-License-Identifier: AGPL-3.0-only AND MIT
"""Bayesian online change point detection (Adams & MacKay, 2007)."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln, logsumexp

from ..base_online import BaseOnlineSegmenter, _StartScaler, make_events
from ..param_schema import Closed, Interval, ParamDef

__all__ = ["BOCDOnlineDetector"]


class _RunLengthFilter:
    """Run length posterior of Algorithm 1 of Adams & MacKay, in log space.

    Index ``r`` of the arrays is the run length: the number of points of the
    current run, the last point ingested included. ``log_post[r]`` is
    ``log P(r_t = r | x_{1:t})``. The Gaussian model of each channel has an
    unknown mean and variance under a Normal-Gamma prior; given the run, the
    channels are independent, and the predictive of a point is the product of
    one Student-t density per channel.
    """

    def __init__(self, detector: BOCDOnlineDetector, n_channels: int) -> None:
        hazard = 1.0 / float(detector.hazard_lambda)
        self.log_h = math.log(hazard)
        self.log_1mh = math.log1p(-hazard)
        self.prune = float(detector.prune_threshold)
        self.mu0 = float(detector.mu)
        self.kappa0 = float(detector.kappa)
        self.alpha0 = float(detector.alpha)
        self.beta0 = float(detector.beta)
        self.d = n_channels
        # P(r_0 = 0) = 1: the stream starts with a change point (Algorithm 1).
        self.log_post = np.zeros(1)
        self.mu = np.full((1, n_channels), self.mu0)
        self.beta = np.full((1, n_channels), self.beta0)
        self._gamma_cache = np.empty(0)

    def _gamma_terms(self, n: int) -> np.ndarray:
        """``gammaln(alpha_r + 1/2) - gammaln(alpha_r)`` for ``r < n``."""
        cache = self._gamma_cache
        if cache.shape[0] < n:
            size = max(n, 2 * cache.shape[0], 64)
            alpha = self.alpha0 + 0.5 * np.arange(size)
            self._gamma_cache = cache = gammaln(alpha + 0.5) - gammaln(alpha)
        return cache[:n]

    def step(self, x: np.ndarray) -> None:
        """Ingest one point ``x`` of shape ``(n_channels,)`` (steps 2 to 8)."""
        n = self.log_post.shape[0]
        runs = np.arange(n, dtype=np.float64)
        kappa = self.kappa0 + runs
        alpha = self.alpha0 + 0.5 * runs
        # Student-t predictive of the Normal-Gamma model, with 2 * alpha
        # degrees of freedom and squared scale beta (kappa + 1) / (alpha kappa).
        spread = 2.0 * self.beta * ((kappa + 1.0) / kappa)[:, None]
        dev = x[None, :] - self.mu
        log_pred = (
            self.d * self._gamma_terms(n)
            - 0.5 * np.log(math.pi * spread).sum(axis=1)
            - (alpha + 0.5) * np.log1p(dev * dev / spread).sum(axis=1)
        )
        log_joint = self.log_post + log_pred
        log_post = np.empty(n + 1)
        log_post[0] = logsumexp(log_joint) + self.log_h  # change point
        log_post[1:] = log_joint + self.log_1mh  # growth
        log_post -= logsumexp(log_post)

        mu = np.empty((n + 1, self.d))
        beta = np.empty((n + 1, self.d))
        mu[0] = self.mu0
        beta[0] = self.beta0
        ratio = (kappa / (kappa + 1.0))[:, None]
        mu[1:] = self.mu + dev / (kappa + 1.0)[:, None]
        beta[1:] = self.beta + 0.5 * ratio * dev * dev

        if self.prune > 0.0:
            # Discard the longest run lengths whose total mass is below the
            # threshold (Section 2.4), then renormalise.
            tail = np.cumsum(np.exp(log_post[::-1]))
            n_drop = int(np.searchsorted(tail, self.prune, side="left"))
            if 0 < n_drop < n + 1:
                keep = n + 1 - n_drop
                log_post = log_post[:keep] - logsumexp(log_post[:keep])
                mu = mu[:keep]
                beta = beta[:keep]
        self.log_post = log_post
        self.mu = mu
        self.beta = beta


class _AlarmStream:
    """Run length filter and emission rule of one stream."""

    def __init__(self, detector: BOCDOnlineDetector, n_channels: int) -> None:
        self.filter = _RunLengthFilter(detector, n_channels)
        self.min_distance = int(detector.min_distance)
        self.min_probability = float(detector.min_probability)
        self.last_position = 0

    def step(self, t: int, x: np.ndarray) -> tuple[int, float] | None:
        """Ingest the point of index ``t``; return ``(position, score)``."""
        self.filter.step(x)
        # The run of length 0 holds no point yet and always has the mass
        # 1 / hazard_lambda, whatever the data: decide on the others.
        log_post = self.filter.log_post[1:]
        if log_post.shape[0] == 0:
            return None  # all pruned
        log_post = log_post - logsumexp(log_post)
        run = int(np.argmax(log_post)) + 1
        start = t - run + 1
        if start - self.last_position < self.min_distance:
            return None
        # Posterior probability of the runs that the rule would accept: they
        # hold at least one point and start at least min_distance points
        # after the previous change point (the most probable one is among
        # them).
        longest = t - self.last_position - self.min_distance + 1
        score = min(float(np.exp(logsumexp(log_post[:longest]))), 1.0)
        if score < self.min_probability:
            return None
        self.last_position = start
        return start, score


class BOCDOnlineDetector(BaseOnlineSegmenter):
    """Bayesian online change point detection (Adams & MacKay, 2007).

    The causal counterpart of :class:`BOCDDetector`. At each point, the
    detector updates the posterior distribution of the *run length*, the
    number of points since the last change point, by the recursion of
    Algorithm 1 of the paper: each run either grows by one point or ends,
    with a constant hazard ``1 / hazard_lambda``, and each point is weighed
    by its predictive density under the statistics of its run. Segments are
    Gaussian with unknown mean and variance, under a conjugate Normal-Gamma
    prior, so that the predictive is a Student-t density. A change point is
    emitted when the most probable run length starts after the previous
    change point and the probability of a change since then reaches
    ``min_probability``: its position is the first point of that run and its
    detection time the point that met both conditions.

    Parameters
    ----------
    hazard_lambda : float, default=250
        Expected segment length ``lambda`` of the geometric prior on the
        intervals between change points; the hazard is ``1 / lambda``
        (strictly above 1).
    mu : float, default=0.0
        Prior mean of the observations of a segment, in data units.
    kappa : float, default=1.0
        Strength of the prior mean, in pseudo-observations.
    alpha : float, default=0.1
        Shape of the Gamma prior on the precision of a segment.
    beta : float, default=0.01
        Rate of the Gamma prior on the precision, in squared data units.
    prune_threshold : float, default=1e-4
        Mass of the longest run lengths discarded after each point (the
        tail of the posterior, Section 2.4 of the paper); ``0`` keeps every
        run length and computes the exact posterior.
    min_distance : int, default=25
        Minimum number of points between two change points, and before the
        first one: a most probable run that starts closer to the previous
        change point emits nothing.
    min_probability : float, default=0.99
        Posterior probability that a change point occurred since the previous
        one (the score of the event) from which it is emitted. ``0`` emits as
        soon as the most probable run is a new one, whatever its probability.
    n_scaling : int, default=0
        Number of points at the start of the stream used to standardise each
        channel (mean 0, standard deviation 1), so that the priors fit data in
        any unit. These points are held back, then processed together: no change
        is reported before the last of them. ``0`` uses the data as they are.
    axis : int, default=0
        Time axis of the input.

    Attributes
    ----------
    run_length_posterior_ : np.ndarray
        Posterior probabilities ``P(r_t = r | x_{1:t})`` of the run lengths
        ``r = 0, 1, ...`` after the last point ingested.

    Notes
    -----
    **Run length.** After the point of index ``t`` (counted from 0), a run
    length ``r >= 1`` means that the current segment holds the points
    ``t - r + 1`` to ``t``; ``r = 0`` means that a segment starts at the
    next point. As in Algorithm 1 of the paper, the stream starts with a
    change point (``P(r_0 = 0) = 1``), the probability of ending a run is
    computed with the predictive of that run (steps 4 and 5), and a new run
    restarts from the prior (step 8). With a constant hazard, the posterior
    probability of ``r = 0`` is always ``1 / hazard_lambda``: a change
    becomes visible on the points that follow it, and the most probable run
    length never drops to exactly zero. Figure 1(b) of the paper counts
    run lengths one point later (``r_t = 0`` at the first point of a
    segment); positions here follow Algorithm 1.

    **Emission rule.** The paper derives the posterior of the run length and
    states no rule to declare a change point; its figures show the posterior,
    whose most probable run length drops to a few points at the abrupt
    changes (the "drops to zero run-length" of Section 3.1). This detector
    emits an event when the most probable run length ``r_hat >= 1`` starts
    at least ``min_distance`` points after the previous change point (or the
    start of the stream) and the posterior probability of the runs the rule
    accepts, those of at least one point that start at least ``min_distance``
    points after the previous change point, is at least ``min_probability``.
    Both are taken among the runs of at least one point, ``r = 0`` left out:
    it always has the mass ``1 / hazard_lambda``, whatever the data.
    The position is ``t - r_hat + 1`` and the score that probability. Events
    are final: if the most probable run later goes back to a longer one, the
    event stays. As the evidence accumulates, the most probable start of a
    new run often moves by a few points; with ``min_distance=1`` each move
    to a later point would emit a new event. ``min_distance=25`` is the
    minimum segment length of :class:`BOCDDetector`. On white noise, the
    defaults emit no false alarm on ten series of 10,000 standard normal
    points (about 4.5 per 10,000 points with ``min_probability=0``). On
    autocorrelated points, which the model does not describe, they still emit
    many.

    **Multivariate series.** Each channel has its own mean and variance and
    the channels are independent given the run length (a diagonal Gaussian
    model); the prior is the same for every channel. The paper's examples
    are univariate.

    **Pruning.** With ``prune_threshold > 0``, the longest run lengths whose
    total posterior mass is below the threshold are discarded after each
    point and the rest is renormalised (Section 2.4, with the paper's value
    ``1e-4``): the cost per point is then of the order of the expected run
    length, but still linear in the number of points seen in the worst case
    (no change), as the memory.

    **Defaults.** ``hazard_lambda=250`` is the paper's value for the well-log
    and Dow Jones examples (Sections 3.1 and 3.2; the Dow Jones model has a
    zero mean, which this model only approaches as ``kappa`` grows). The
    paper chooses the priors for each data set, in data units; none of the
    defaults ``mu=0, kappa=1, alpha=0.1, beta=0.01`` comes from it: they
    are those of the example of the hildensia/bayesian_changepoint_detection
    library (MIT), used there with ``lambda=250``. The data are not
    standardised (an online detector cannot use the whole series): set the
    priors to the scale of the data. The heavy tails of the prior predictive
    (``2 * alpha = 0.2`` degrees of freedom) let a new run start far from
    ``mu``, but not everywhere: on three segments with mean shifts of four
    noise standard deviations, the defaults find both changes on the series
    and on the series times 1,000, and none on the series times 0.001 or
    plus 100,000. ``n_scaling=100`` finds both in the four cases.

    **Not implemented.** The predictive distribution of the next point
    (equation (1), step 9 of Algorithm 1, drawn in Figures 2 and 3), the
    initialisation by the survival function when the stream starts inside a
    segment (Section 2.2) and non-constant hazards (equation (5)).

    **Cost.** ``O(n_runs * n_channels)`` per point, where ``n_runs`` is the
    number of run lengths kept (all ``t + 2`` of them without pruning).

    References
    ----------
    .. [1] R. P. Adams and D. J. C. MacKay, "Bayesian online changepoint
       detection," arXiv:0710.3742, 2007. https://arxiv.org/abs/0710.3742
    .. [2] K. P. Murphy, "Conjugate Bayesian analysis of the Gaussian
       distribution," technical report, 2007.

    Examples
    --------
    >>> import numpy as np
    >>> from tsseg.algorithms import BOCDOnlineDetector
    >>> rng = np.random.default_rng(0)
    >>> X = np.concatenate([rng.normal(0, 1, 300), rng.normal(5, 1, 300)])
    >>> det = BOCDOnlineDetector()
    >>> events = np.concatenate([det.update(X[i : i + 100]) for i in range(0, 600, 100)])
    >>> events.dtype.names
    ('position', 'detection_time', 'score')
    """

    _tags = {
        "capability:univariate": True,
        "capability:multivariate": True,
        "online:memory": "growing",
    }

    _parameter_schema = {
        "hazard_lambda": ParamDef(
            constraint=Interval(float, 1, None, Closed.NEITHER),
            description="Expected segment length (constant hazard 1/lambda).",
        ),
        "mu": ParamDef(
            constraint=Interval(float, None, None, Closed.NEITHER),
            description="Prior mean of the observations of a segment.",
        ),
        "kappa": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Strength of the prior mean (pseudo-observations).",
        ),
        "alpha": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Shape of the Gamma prior on the precision.",
        ),
        "beta": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Rate of the Gamma prior on the precision.",
        ),
        "prune_threshold": ParamDef(
            constraint=Interval(float, 0, 1, Closed.LEFT),
            description="Tail mass of run lengths discarded (0 = exact).",
        ),
        "min_distance": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Minimum number of points between two change points.",
        ),
        "min_probability": ParamDef(
            constraint=Interval(float, 0, 1, Closed.LEFT),
            description="Posterior probability of a change from which it is emitted.",
        ),
        "n_scaling": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Points at the start of the stream used to standardise "
            "the channels (0: data as they are).",
        ),
    }

    _stream_attributes = ("_stream", "_scaler")

    def __init__(
        self,
        *,
        hazard_lambda: float = 250.0,
        mu: float = 0.0,
        kappa: float = 1.0,
        alpha: float = 0.1,
        beta: float = 0.01,
        prune_threshold: float = 1e-4,
        min_distance: int = 25,
        min_probability: float = 0.99,
        n_scaling: int = 0,
        axis: int = 0,
    ) -> None:
        self.hazard_lambda = hazard_lambda
        self.mu = mu
        self.kappa = kappa
        self.alpha = alpha
        self.beta = beta
        self.prune_threshold = prune_threshold
        self.min_distance = min_distance
        self.min_probability = min_probability
        self.n_scaling = n_scaling
        super().__init__(axis=axis)

    def _init_stream(self) -> None:
        self._stream = _AlarmStream(self, self.n_channels_)
        self._scaler = _StartScaler(self.n_scaling)

    def _update(self, X: np.ndarray) -> np.ndarray:
        data, start = np.asarray(X, dtype=np.float64), self.n_seen_
        if self.n_scaling > 0:
            data, start = self._scaler.scale(data, start)
        return self._detect(data, start, self.n_scaling - 1)

    def _finish_stream(self) -> np.ndarray:
        return self._detect(self._scaler.flush(), 0, self.n_seen_ - 1)

    def _detect(self, data: np.ndarray, start: int, earliest: int) -> np.ndarray:
        """Events of the points from ``start`` on, reported from ``earliest`` on."""
        stream = self._stream
        positions, times, scores = [], [], []
        for i in range(data.shape[0]):
            t = start + i
            alarm = stream.step(t, data[i])
            if alarm is not None:
                positions.append(alarm[0])
                times.append(max(t, earliest))
                scores.append(alarm[1])
        return make_events(positions, times, scores)

    @property
    def run_length_posterior_(self) -> np.ndarray:
        """Posterior of the run length after the last point ingested."""
        stream = self.__dict__.get("_stream")
        if stream is None:
            raise AttributeError(
                "run_length_posterior_ is set once the stream has started"
            )
        return np.exp(stream.filter.log_post)
