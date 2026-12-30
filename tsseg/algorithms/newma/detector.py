# SPDX-License-Identifier: AGPL-3.0-only
"""NEWMA: model-free online change point detection with two EWMAs.

Reimplemented from the paper only (Keriven, Garreau and Poli, IEEE TSP 2020,
arXiv:1805.08061v4): Algorithm 3 (Figure 3), the choice of the forgetting
factors of Section 3.3, the random Fourier features of Section 4 and the
adaptive threshold of Section 5.3 (Figure 7). No code of the authors is used.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..base_online import BaseOnlineSegmenter, make_events
from ..param_schema import Closed, Interval, ParamDef

__all__ = ["NEWMADetector"]

#: Points processed at once after the warm-up (memory: chunk * 2 * n_features).
_CHUNK = 512
#: The median trick uses at most this many warm-up points (evenly spaced).
_MEDIAN_POINTS = 2000


def _slow_factor(big: float, window_size: int) -> float:
    """``lambda_{Lambda, B}`` of Section 3.3.

    The unique ``lambda`` in ``(0, 1 / (B + 1))`` with
    ``log(Lambda / lambda) / log((1 - lambda) / (1 - Lambda)) = B``, i.e.
    ``f(lambda) = f(Lambda)`` for ``f(x) = x (1 - x)**B``, solved in
    ``log(lambda)`` (the paper uses a gradient descent).
    """
    from scipy.optimize import brentq

    B = float(window_size)
    target = math.log(big) + B * math.log1p(-big)

    def g(u: float) -> float:
        return u + B * math.log1p(-math.exp(u)) - target

    # g(target - 1) <= -1 < 0 and g(log(1 / (B + 1))) >= 0 (maximum of f).
    u = brentq(g, target - 1.0, -math.log(B + 1.0), xtol=1e-14, rtol=1e-14)
    small = math.exp(u)
    if small <= 0.0:
        raise ValueError(
            f"forgetting_factor={big} is too large for window_size={window_size}: "
            "the slow forgetting factor underflows"
        )
    return small


def _criterion(big: float, window_size: int) -> float:
    """Objective of the heuristic of Section 3.3 (``Lambda*`` minimises it)."""
    try:
        small = _slow_factor(big, window_size)
    except ValueError:  # lambda underflows (Lambda near 1): its limit, 0
        small = 0.0
    B = window_size
    num = math.sqrt(small + big) + (1 - small) ** (2 * B) - (1 - big) ** (2 * B)
    den = (1 - small) ** B - (1 - big) ** B
    return num / den


@lru_cache(maxsize=64)
def _default_factors(window_size: int) -> tuple[float, float]:
    """``(Lambda*, lambda*)`` of Section 3.3 for a window size ``B``.

    ``Lambda*`` minimises
    ``(sqrt(lambda + Lambda) + (1 - lambda)**(2B) - (1 - Lambda)**(2B))
    / ((1 - lambda)**B - (1 - Lambda)**B)`` over ``(1 / (B + 1), 1)``, with
    ``lambda = lambda_{Lambda, B}``: a search over a fine grid (the paper's
    exhaustive search), refined by a bounded scalar minimisation.
    """
    from scipy.optimize import minimize_scalar

    lo = 1.0 / (window_size + 1.0)
    grid = lo + (1.0 - lo) * np.logspace(-8, 0, 2001)[:-1]
    values = [_criterion(float(big), window_size) for big in grid]
    i = int(np.argmin(values))
    left = grid[i - 1] if i > 0 else lo + (grid[0] - lo) / 2
    right = grid[i + 1]
    res = minimize_scalar(
        lambda big: _criterion(big, window_size),
        bounds=(float(left), float(right)),
        method="bounded",
        options={"xatol": 1e-12},
    )
    big = float(res.x) if res.fun <= values[i] else float(grid[i])
    return big, _slow_factor(big, window_size)


def _median_bandwidth(X: np.ndarray) -> float:
    """Median of the Euclidean distances between the points (median trick)."""
    from scipy.spatial.distance import pdist

    if X.shape[0] > _MEDIAN_POINTS:
        idx = np.linspace(0, X.shape[0] - 1, _MEDIAN_POINTS).round().astype(int)
        X = X[idx]
    dist = pdist(X)
    positive = dist[dist > 0]
    if positive.size == 0:
        return 1.0
    median = float(np.median(dist))
    return median if median > 0 else float(np.median(positive))


class _NEWMAState:
    """Stream state: warm-up buffer, then the two EWMAs and the threshold."""

    def __init__(self) -> None:
        self.buffer: list[np.ndarray] | None = []
        self.n_buffered = 0
        self.frequencies: np.ndarray | None = None
        self.bandwidth = math.nan
        self.zi_fast: np.ndarray | None = None  # lfilter states of z and z'
        self.zi_slow: np.ndarray | None = None
        self.zi_mean = np.zeros(1)  # lfilter states of mu and mu^(2)
        self.zi_moment2 = np.zeros(1)
        self.mean = 0.0
        self.moment2 = 0.0
        self.flag = False
        self.last_event: int | None = None  # time of the last alarm emitted
        self.statistic = math.nan
        self.threshold = math.nan


class NEWMADetector(BaseOnlineSegmenter):
    """NEWMA online change point detector (Keriven, Garreau and Poli, 2020).

    No-prior-knowledge EWMA compares two exponentially weighted moving
    averages of an embedding ``Psi(x_t)`` of the stream, with a fast and a
    slow forgetting factor ``Lambda > lambda`` (Algorithm 3):
    ``z_t = (1 - Lambda) z_{t-1} + Lambda Psi(x_t)``,
    ``z'_t = (1 - lambda) z'_{t-1} + lambda Psi(x_t)``. Their difference is
    that of a weighted average of ``Psi`` over the last ``window_size``
    points and one over the points before (Proposition 1), so the statistic
    ``S_t = ||z_t - z'_t||`` grows after a change in the distribution of
    the stream, without storing any point. ``Psi`` is the random Fourier
    feature map of a Gaussian kernel (Section 4), so ``S_t`` is about
    ``C`` times the maximum mean discrepancy between recent and older points
    (Proposition 3, with ``C = (1 - lambda)**B - (1 - Lambda)**B``). A change
    is flagged when ``S_t`` crosses a threshold, adaptive by default
    (Section 5.3).

    Parameters
    ----------
    window_size : int, default=250
        Window size ``B`` of Proposition 1: the number of recent points that
        NEWMA compares with older ones, the user-facing parameter of the
        paper (Section 3.3). The default is the window of its synthetic
        experiment (Section 6.2; 150 for its audio data, Section 6.3). Choose
        at most one sixth of the shortest segment to detect: with a longer
        window, the averages still hold the previous change.
    forgetting_factor : float, optional
        Fast forgetting factor ``Lambda``, in ``(1 / (window_size + 1), 1)``;
        the slow one ``lambda`` is then the unique value that keeps the
        window size ``B`` (Section 3.3). ``None`` (default) chooses
        ``Lambda`` by the heuristic of Section 3.3 (``Lambda* = 0.00811``,
        ``lambda* = 0.00157`` for ``window_size=250``).
    n_features : int, optional
        Number ``m`` of random Fourier features. ``None`` (default):
        ``ceil((Lambda + lambda)**-2 / 4)``, the paper's choice (Section 6.2,
        from Proposition 3): 2,670 for ``window_size=250``.
    bandwidth : float, optional
        Bandwidth ``sigma`` of the Gaussian kernel
        ``exp(-||x - x'||**2 / (2 sigma**2))``. ``None`` (default): the
        median trick of the paper (Section 4.2), the median of the Euclidean
        distances between the warm-up points.
    n_warmup : int, optional
        Number of warm-up points, at least 2: no change is reported before
        them. They are kept to estimate the bandwidth and to start both
        averages at their mean feature, then replayed through the averages
        and the adaptive threshold. ``None`` (default): ``2 * window_size``,
        the time from which the paper considers NEWMA applicable
        (Section 3.3).
    threshold : float, optional
        Fixed threshold ``tau`` on ``S_t`` (Algorithm 3). ``None`` (default)
        uses the adaptive threshold of Section 5.3.
    adaptive_rate : float, optional
        Rate ``alpha`` of the exponentially weighted estimates of the mean
        and second moment of ``S_t**2`` (Figure 7). The paper does not state
        the value of its experiments; ``None`` (default) uses the slow
        forgetting factor ``lambda``.
    threshold_coef : float, default=1.64
        Coefficient ``a`` of the adaptive threshold
        ``S_t**2 >= mu_t + a sigma_t``: the quantile of the standard normal
        distribution for the target rate of points above it; 1.64 (5%) is
        the paper's example (Section 5.3).
    min_distance : int, optional
        An alarm less than ``min_distance`` points after the previous one is
        dropped, as a repeated report of the same change. ``None`` (default):
        ``window_size // 2``. ``0`` reports every excursion above the
        threshold. A longer distance gives fewer repeated alarms, but a change
        that follows a false alarm more closely is missed.
    random_state : int, optional
        Seed of the random frequencies. ``None``: a new draw for each
        stream (the tag ``non_deterministic`` is then set).
    axis : int, default=0
        Time axis of the input.

    Attributes
    ----------
    statistic_ : float
        ``S_t = ||z_t - z'_t||`` at the last point ingested (NaN during the
        warm-up).
    threshold_ : float
        Threshold on ``S_t`` at the last point ingested: ``tau``, or
        ``sqrt(mu_t + a sigma_t)`` for the adaptive threshold.
    bandwidth_ : float
        Kernel bandwidth used by the stream (after the warm-up).
    forgetting_factors_ : tuple of float
        ``(Lambda, lambda)`` used by the stream.

    Notes
    -----
    **Embedding.** ``Psi(x) = m**-0.5 (exp(i w_j . x))_{j=1..m}`` with
    frequencies ``w_j`` drawn from ``N(0, sigma**-2 I_d)`` (equation (4)),
    computed as the real vector of its cosines and sines, whose Euclidean
    norm is the Hermitian norm of the paper. The channels of a multivariate
    stream are the coordinates of ``x``; they are not rescaled.

    **Warm-up.** The paper starts both averages at a common ``z_0`` and
    chooses the bandwidth on initial training data, without further detail.
    Here, the first ``n_warmup`` points give the bandwidth (median trick)
    and ``z_0 = z'_0``, their mean feature (an estimate of ``E Psi(x)``,
    which makes the initialisation term ``epsilon_2`` of Proposition 2
    small); they are then fed to the averages and to the threshold, as any
    other point, but no change is reported before the end of the warm-up.
    A stream shorter than ``n_warmup`` gives no change point.

    **Adaptive threshold** (Figure 7). ``mu_t = (1 - alpha) mu_{t-1} +
    alpha S_t**2`` and ``mu^(2)_t = (1 - alpha) mu^(2)_{t-1} + alpha S_t**4``,
    both from 0 as in the paper, ``sigma_t = sqrt(mu^(2)_t - mu_t**2)``; the
    point is flagged when ``S_t**2 > mu_t + a sigma_t`` (the paper writes
    ``>=``; strictly here, since both sides are 0 on a constant start, where a
    flag would hide the first change). A fixed
    ``threshold`` flags ``S_t >= tau``.

    **Events.** The paper flags every point above the threshold. An event
    is emitted at each point flagged whose predecessor is not (start of an
    excursion above the threshold), with the statistic ``S_t`` as score,
    unless it comes less than ``min_distance`` points after the previous
    event: a statistic close to the threshold crosses it many times for one
    change. Dropped excursions do not extend that delay.
    NEWMA does not estimate where a change starts (the paper measures
    detection delays): the position of an event is its detection time.

    **Defaults.** ``window_size``, ``n_features``, the bandwidth and
    ``threshold_coef`` follow the paper. The heuristic of Section 3.3, as
    written, gives ``Lambda* = 0.00811`` for ``B = 250``; Figure 10 of the
    paper reports ``Lambda* = 0.00606`` and ``m = 3457`` for the same
    window, a value that this formula does not give (Figure 10(c) shows
    similar results for ``Lambda`` between 0.0043 and 0.0079).
    ``adaptive_rate``, the warm-up and ``min_distance`` are tsseg's choices.

    **Cost.** ``O(m d)`` per point and ``O(m d)`` memory, independent of
    the length of the stream (the paper's Tables 1 and 2, with dense random
    Fourier features: the ``d x m`` frequencies are stored); the warm-up
    keeps ``n_warmup`` points. Not implemented: the Fastfood and optical
    features of Section 4.3, other embeddings ``Psi``, and the theoretical
    thresholds of Sections 5.1 and 5.2.

    References
    ----------
    .. [1] N. Keriven, D. Garreau and I. Poli, "NEWMA: a new method for
       scalable model-free online change-point detection," IEEE Transactions
       on Signal Processing, vol. 68, pp. 3515-3528, 2020.
       https://arxiv.org/abs/1805.08061

    Examples
    --------
    >>> import numpy as np
    >>> from tsseg.algorithms import NEWMADetector
    >>> rng = np.random.default_rng(0)
    >>> X = np.concatenate([rng.normal(0, 1, (1500, 2)), rng.normal(3, 1, (1500, 2))])
    >>> det = NEWMADetector(window_size=100, random_state=0)
    >>> events = np.concatenate([det.update(X[i : i + 500]) for i in range(0, 3000, 500)])
    >>> events.dtype.names
    ('position', 'detection_time', 'score')
    """

    _tags = {
        "capability:univariate": True,
        "capability:multivariate": True,
        "online:memory": "constant",
    }

    _parameter_schema = {
        "window_size": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Window size B compared with the older points.",
        ),
        "forgetting_factor": ParamDef(
            constraint=Interval(float, 0, 1, Closed.NEITHER),
            description="Fast forgetting factor Lambda (None: Section 3.3).",
            nullable=True,
        ),
        "n_features": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Number of random Fourier features.",
            nullable=True,
        ),
        "bandwidth": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Gaussian kernel bandwidth (None: median trick).",
            nullable=True,
        ),
        "n_warmup": ParamDef(
            constraint=Interval(int, 2, None, Closed.LEFT),
            description="Warm-up points, without change points.",
            nullable=True,
        ),
        "threshold": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Fixed threshold on the statistic (None: adaptive).",
            nullable=True,
        ),
        "adaptive_rate": ParamDef(
            constraint=Interval(float, 0, 1, Closed.NEITHER),
            description="Rate of the adaptive threshold estimates.",
            nullable=True,
        ),
        "threshold_coef": ParamDef(
            constraint=Interval(float, 0, None, Closed.LEFT),
            description="Coefficient a of the adaptive threshold.",
        ),
        "min_distance": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Smallest distance between two alarms "
            "(None: window_size // 2).",
            nullable=True,
        ),
        "random_state": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Seed of the random frequencies.",
            nullable=True,
        ),
    }

    _stream_attributes = (
        "_state",
        "_big",
        "_small",
        "_m",
        "_alpha",
        "_warmup",
        "_min_distance",
    )

    def __init__(
        self,
        *,
        window_size: int = 250,
        forgetting_factor: float | None = None,
        n_features: int | None = None,
        bandwidth: float | None = None,
        n_warmup: int | None = None,
        threshold: float | None = None,
        adaptive_rate: float | None = None,
        threshold_coef: float = 1.64,
        min_distance: int | None = None,
        random_state: int | None = None,
        axis: int = 0,
    ) -> None:
        self.window_size = window_size
        self.forgetting_factor = forgetting_factor
        self.n_features = n_features
        self.bandwidth = bandwidth
        self.n_warmup = n_warmup
        self.threshold = threshold
        self.adaptive_rate = adaptive_rate
        self.threshold_coef = threshold_coef
        self.min_distance = min_distance
        self.random_state = random_state
        super().__init__(axis=axis)
        if random_state is None:
            self.set_tags(non_deterministic=True)

    # Stream -----------------------------------------------------------

    def _init_stream(self) -> None:
        B = int(self.window_size)
        if self.forgetting_factor is None:
            big, small = _default_factors(B)
        else:
            big = float(self.forgetting_factor)
            if not 1.0 / (B + 1.0) < big < 1.0:
                raise ValueError(
                    "forgetting_factor must be in (1 / (window_size + 1), 1), "
                    f"got {big} for window_size={B}"
                )
            small = _slow_factor(big, B)
        self._big, self._small = big, small
        if self.n_features is None:
            self._m = max(1, math.ceil(0.25 / (big + small) ** 2))
        else:
            self._m = int(self.n_features)
        self._alpha = small if self.adaptive_rate is None else float(self.adaptive_rate)
        self._warmup = 2 * B if self.n_warmup is None else int(self.n_warmup)
        gap = self.min_distance
        self._min_distance = B // 2 if gap is None else int(gap)
        self._state = _NEWMAState()

    def _update(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        state = self._state
        i = 0
        if state.buffer is not None:
            i = min(X.shape[0], self._warmup - state.n_buffered)
            state.buffer.append(X[:i].copy())
            state.n_buffered += i
            if state.n_buffered == self._warmup:
                self._end_warmup()
        positions, scores = [], []
        while i < X.shape[0]:
            stop = min(i + _CHUNK, X.shape[0])
            rises, stats = self._process(X[i:stop])
            for rise in rises.tolist():
                t = self.n_seen_ + i + rise
                last = state.last_event
                if last is None or t - last >= self._min_distance:
                    state.last_event = t
                    positions.append(t)
                    scores.append(float(stats[rise]))
            i = stop
        return make_events(positions, positions, scores)

    def _end_warmup(self) -> None:
        state = self._state
        Xw = np.concatenate(state.buffer)
        state.buffer = None
        if self.bandwidth is None:
            state.bandwidth = _median_bandwidth(Xw)
        else:
            state.bandwidth = float(self.bandwidth)
        rng = np.random.default_rng(self.random_state)
        state.frequencies = (
            rng.standard_normal((Xw.shape[1], self._m)) / state.bandwidth
        )
        total = np.zeros(2 * self._m)
        for start in range(0, Xw.shape[0], _CHUNK):
            total += self._features(Xw[start : start + _CHUNK]).sum(axis=0)
        z0 = total / Xw.shape[0]
        state.zi_fast = ((1 - self._big) * z0)[None, :]
        state.zi_slow = ((1 - self._small) * z0)[None, :]
        for start in range(0, Xw.shape[0], _CHUNK):
            self._process(Xw[start : start + _CHUNK])

    def _features(self, X: np.ndarray) -> np.ndarray:
        """Random Fourier features ``(cos, sin) / sqrt(m)`` of each row.

        ``einsum`` without BLAS computes each row on its own, so the features
        of a point do not depend on the block it comes in (any split of the
        stream gives the same events).
        """
        proj = np.einsum("kd,dm->km", X, self._state.frequencies, optimize=False)
        scale = 1.0 / math.sqrt(self._m)
        return np.concatenate([np.cos(proj), np.sin(proj)], axis=1) * scale

    def _process(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Advance the averages and the threshold; return the rises and ``S_t``."""
        from scipy.signal import lfilter

        state = self._state
        psi = self._features(X)
        big, small = self._big, self._small
        z, state.zi_fast = lfilter(
            [big], [1.0, big - 1.0], psi, axis=0, zi=state.zi_fast
        )
        zp, state.zi_slow = lfilter(
            [small], [1.0, small - 1.0], psi, axis=0, zi=state.zi_slow
        )
        diff = z - zp
        stat = np.sqrt(np.einsum("km,km->k", diff, diff, optimize=False))
        if self.threshold is None:
            alpha = self._alpha
            sq = stat * stat
            mean, state.zi_mean = lfilter(
                [alpha], [1.0, alpha - 1.0], sq, zi=state.zi_mean
            )
            moment2, state.zi_moment2 = lfilter(
                [alpha], [1.0, alpha - 1.0], sq * sq, zi=state.zi_moment2
            )
            sigma = np.sqrt(np.maximum(moment2 - mean * mean, 0.0))
            level = mean + float(self.threshold_coef) * sigma
            # Strictly, where the paper writes >=: on a stream that starts
            # constant, both are 0, and the flag would hide the first rise.
            flags = sq > level
            state.threshold = math.sqrt(max(float(level[-1]), 0.0))
        else:
            flags = stat >= float(self.threshold)
            state.threshold = float(self.threshold)
        previous = np.concatenate([[state.flag], flags[:-1]])
        rises = np.flatnonzero(flags & ~previous)
        state.flag = bool(flags[-1])
        state.statistic = float(stat[-1])
        return rises, stat

    # Fitted attributes ------------------------------------------------

    def _started_state(self) -> _NEWMAState:
        state = self.__dict__.get("_state")
        if state is None or state.buffer is not None:
            raise AttributeError("set once the warm-up is over")
        return state

    @property
    def statistic_(self) -> float:
        """``S_t`` at the last point ingested (NaN during the warm-up)."""
        state = self.__dict__.get("_state")
        if state is None:
            raise AttributeError("set once the stream has started")
        return state.statistic

    @property
    def threshold_(self) -> float:
        """Threshold on ``S_t`` at the last point ingested."""
        return self._started_state().threshold

    @property
    def bandwidth_(self) -> float:
        """Kernel bandwidth used by the stream."""
        return self._started_state().bandwidth

    @property
    def forgetting_factors_(self) -> tuple[float, float]:
        """``(Lambda, lambda)`` used by the stream."""
        self._started_state()
        return self._big, self._small

    @classmethod
    def _get_test_params(cls, parameter_set: str = "default"):
        """Parameters for the generic tests (short window, seeded)."""
        return {"window_size": 50, "random_state": 0}
