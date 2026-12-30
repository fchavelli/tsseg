# SPDX-License-Identifier: AGPL-3.0-only
"""mSSA-CPD: online change point detection by multivariate singular spectrum analysis.

Reimplemented from the paper (Alanqary, Alomar and Shah, NeurIPS 2021) and its
supplementary material: Section 3 (base matrix, subspace, detection score,
CUSUM, restart), Algorithms 1 and 2 (Appendix C) and the parameter rules of
Appendix D.1. The authors' code (github.com/ArwaAlanqary/mSSA_cpd) has no
licence: it was neither read nor reused.
"""

from __future__ import annotations

import math

import numpy as np

from ..base_online import BaseOnlineSegmenter, make_events
from ..param_schema import Closed, HasType, Interval, ParamDef

__all__ = ["MSSADetector"]

#: Number of folds of the cross-validation of Appendix D.1 (90 % / 10 %).
_N_FOLDS = 10

#: Floor of the cross-validated distance, relative to the mean energy of a
#: lagged matrix of the base: keeps the threshold positive on a series that
#: the subspace fits exactly (a constant, a noiseless sinusoid).
_RELATIVE_FLOOR = 1e-12

#: A channel whose standard deviation on the base is below this fraction of its
#: largest absolute value is constant up to rounding: it is centred, not scaled.
_CONSTANT_CHANNEL = 1e-12


def stacked_page_matrix(X: np.ndarray, lag: int) -> np.ndarray:
    """Stacked Page matrix of the paper, equation (4).

    Parameters
    ----------
    X : np.ndarray of shape (T, N)
        Base segment, ``T`` a multiple of ``lag``.
    lag : int
        Number of rows ``L``.

    Returns
    -------
    np.ndarray of shape (lag, N * T // lag)
        The Page matrices of the channels (Definition 2.1,
        ``Z[i, j] = x(i + j * L)``), concatenated column-wise in channel order.
    """
    T, N = X.shape
    M = T // lag
    return X[: M * lag].reshape(M, lag, N).transpose(1, 2, 0).reshape(lag, N * M)


def _left_singular(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All ``L`` left singular vectors of ``Z`` and its singular values.

    The basis is complete (``L x L``) even when ``Z`` has fewer columns than
    rows, so that the orthogonal complement is spanned in every case.
    """
    U, s, _ = np.linalg.svd(Z, full_matrices=Z.shape[1] < Z.shape[0])
    return U, s


def energy_rank(singular_values: np.ndarray, energy: float, lag: int) -> int:
    """Estimated order ``k`` by the thresholding rule (57) of Appendix D.1.

    The smallest ``i`` whose ``i`` largest squared singular values hold at
    least ``energy`` of their total, capped at ``lag - 1`` so that the
    orthogonal complement is not empty.
    """
    s2 = np.asarray(singular_values, dtype=np.float64) ** 2
    total = float(s2.sum())
    if total <= 0.0:
        return 1
    k = int(np.searchsorted(np.cumsum(s2), energy * total, side="left")) + 1
    return max(1, min(k, lag - 1))


def location_scale(base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of each channel of a base segment.

    The scale of a constant channel is 1 (see ``_CONSTANT_CHANNEL``).
    """
    scale = base.std(axis=0)
    constant = scale <= _CONSTANT_CHANNEL * np.abs(base).max(axis=0)
    return base.mean(axis=0), np.where(constant, 1.0, scale)


def _distance(U_perp: np.ndarray, W: np.ndarray) -> float:
    """Squared Frobenius norm of ``U_perp.T @ W`` (equation (10) before ``c``)."""
    P = U_perp.T @ W
    return float(np.sum(P * P))


def calibrate(
    base: np.ndarray,
    lag: int,
    rank: int | None,
    energy: float,
    shift: float | None,
    threshold: float | None,
    threshold_factor: float,
) -> tuple[int, float, float, np.ndarray]:
    """Order, shift ``c``, threshold ``h`` and complement basis of a base.

    Parameters
    ----------
    base : np.ndarray of shape (T0, N)
        Base segment, ``T0`` a multiple of ``lag``.
    lag, rank, energy, shift, threshold, threshold_factor
        As in :class:`MSSADetector`; ``None`` asks for the data-driven value.

    Returns
    -------
    rank : int
        Estimated order ``k`` (rule (57)) or the given one.
    shift : float
        ``c``: the given one, or, following Appendix D.1, the next float
        above ``N (L - k) sigma2 + a_max``, where ``sigma2`` is the mean
        square of the entries of the noise component of the base matrix (its
        part beyond the ``k`` leading singular vectors) and ``a_max`` the
        largest distance of a held-out lagged matrix to the subspace fitted
        on the other lagged vectors (10-fold cross-validation, 90 % / 10 %).
    threshold : float
        ``h``: the given one, or ``threshold_factor * a_max``.
    U_perp : np.ndarray of shape (L, L - k)
        Basis of the orthogonal complement of the estimated subspace.
    """
    T0, N = base.shape
    M = T0 // lag
    Z = stacked_page_matrix(base, lag)
    U, s = _left_singular(Z)
    k = energy_rank(s, energy, lag) if rank is None else int(rank)
    U_perp = U[:, k:]
    if shift is not None and threshold is not None:
        return k, float(shift), float(threshold), U_perp

    # Noise variance: mean square of the entries of Z minus its rank-k part.
    sigma2 = float(np.sum(s[k:] ** 2)) / (lag * N * M)

    # Cross-validation, 10 folds: the column positions of the Page matrices
    # (every channel) are split in time into 10 contiguous folds; each fold
    # is held out in turn, the subspace of dimension k is fitted on the
    # lagged vectors of the others (90 %), and the distance of the lagged
    # matrix (N columns) of each held-out position is measured.
    blocks = base[: M * lag].reshape(M, lag, N)  # blocks[j] = lagged matrix j
    a_max = 0.0
    for fold in np.array_split(np.arange(M), min(_N_FOLDS, M)):
        train = np.setdiff1d(np.arange(M), fold)
        Z_train = blocks[train].transpose(1, 2, 0).reshape(lag, N * train.size)
        U_train, _ = _left_singular(Z_train)
        U_train_perp = U_train[:, k:]
        for j in fold:
            a_max = max(a_max, _distance(U_train_perp, blocks[j]))
    floor = _RELATIVE_FLOOR * float(np.sum(s**2)) / M
    a_max = max(a_max, floor, np.finfo(np.float64).tiny)

    if shift is None:
        shift = float(np.nextafter(N * (lag - k) * sigma2 + a_max, math.inf))
    if threshold is None:
        threshold = threshold_factor * a_max
    return k, float(shift), float(threshold), U_perp


class _History:
    """The last ``capacity`` points, readable as a contiguous block."""

    __slots__ = ("data", "capacity", "end")

    def __init__(self, capacity: int, n_channels: int) -> None:
        self.capacity = capacity
        self.data = np.empty((2 * capacity, n_channels), dtype=np.float64)
        self.end = 0

    def append(self, x: np.ndarray) -> None:
        if self.end == self.data.shape[0]:
            self.data[: self.capacity - 1] = self.data[self.end - self.capacity + 1 :]
            self.end = self.capacity - 1
        self.data[self.end] = x
        self.end += 1

    def last(self, k: int) -> np.ndarray:
        return self.data[self.end - k : self.end]


class _MSSAStream:
    """Runs of Algorithm 1 or 2, restarted at each detection (Section 3.2)."""

    def __init__(self, det: MSSADetector, n_channels: int, base_size: int, lag: int):
        self.T0 = base_size
        self.L = lag
        self.moving = bool(det.moving_window)
        self.normalize = bool(det.normalize)
        self.params = (
            det.rank,
            float(det.energy),
            det.shift,
            det.threshold,
            float(det.threshold_factor),
        )
        self.history = _History(base_size + lag, n_channels)
        self.restart()

    def restart(self) -> None:
        self.n_run = 0  # points of the current run, the current one included
        self.statistic = 0.0
        self.rank = None
        self.shift = None
        self.threshold = None
        self.U_perp = None
        self.location = None
        self.scale = None

    def _last(self, k: int) -> np.ndarray:
        """The last ``k`` points, standardised on the base if ``normalize``."""
        block = self.history.last(k)
        return (block - self.location) / self.scale if self.normalize else block

    def _recalibrate(self) -> None:
        """Estimate the parameters again on the current moving base.

        They would otherwise keep the values of the first base of the run,
        which an outlier or an energetic stretch makes too high for the rest
        of it. The CUSUM statistic restarts, since its scale changes. Without
        anything to estimate, the run goes on (Algorithm 2 as published).
        """
        if not self.normalize and None not in self.params[:1] + self.params[2:4]:
            return
        if self.normalize:
            base = self.history.last(self.T0 + self.L)[: self.T0]
            self.location, self.scale = location_scale(base)
        self.rank, self.shift, self.threshold, _ = calibrate(
            self._last(self.T0 + self.L)[: self.T0], self.L, *self.params
        )
        self.statistic = 0.0

    def step(self, x: np.ndarray) -> float | None:
        """Ingest one point; return the CUSUM statistic if a change is detected."""
        self.history.append(x)
        self.n_run += 1
        T0, L = self.T0, self.L
        if self.n_run == T0:
            # Base matrix complete: steps I and II (and Appendix D.1).
            if self.normalize:
                self.location, self.scale = location_scale(self.history.last(T0))
            self.rank, self.shift, self.threshold, self.U_perp = calibrate(
                self._last(T0), L, *self.params
            )
            return None
        if self.n_run < T0 or (self.moving and self.n_run < T0 + L):
            return None
        if self.moving:
            if self.n_run > T0 + L and (self.n_run - L) % T0 == 0:
                self._recalibrate()
            # Algorithm 2: base matrix of the T0 points that end L points ago.
            Z = stacked_page_matrix(self._last(T0 + L)[:T0], L)
            U, _ = _left_singular(Z)
            self.U_perp = U[:, self.rank :]
        # Step III, equation (10), and step IV, equation (8).
        score = _distance(self.U_perp, self._last(L)) - self.shift
        self.statistic = max(self.statistic + score, 0.0)
        if self.statistic >= self.threshold:
            statistic = self.statistic
            # Restart with the base matrix X(tau : tau + T0 - 1) (Section 3.2).
            self.restart()
            self.n_run = 1
            return statistic
        return None


class MSSADetector(BaseOnlineSegmenter):
    """mSSA-CPD online change point detector (Alanqary, Alomar and Shah, 2021).

    Multivariate singular spectrum analysis models every channel as a mix of
    a few shared time series whose lagged vectors span a low-dimensional
    subspace (harmonics, low-degree polynomials and exponentials, and their
    products). The detector estimates the subspace of the lagged vectors of
    the first ``base_size`` points from their stacked Page matrix (one
    ``lag x (base_size / lag)`` Page matrix per channel, concatenated), then,
    at each new point, measures the squared distance of the last ``lag``
    points of every channel to that subspace, shifted down by ``c``, and
    accumulates it in a CUSUM statistic. A change is detected when the
    statistic reaches the threshold ``h``; the detector then restarts with a
    new base matrix from the detection time (Section 3.2 of the paper).

    Parameters
    ----------
    base_size : int, default=200
        ``T0``, number of points of the base matrix, rounded down to a
        multiple of the lag (footnote 2 of the paper). The paper sets it to
        0.6 times the mean distance between the change points of each dataset
        (Appendix D.1), a statistic that a non-guided detector does not
        know: the default suits segments of a few hundred points. A larger
        base estimates the subspace better (Proposition 4.1) but may cover a
        change; changes less than about ``base_size`` points after a
        detection are not detected.
    lag : int, optional
        ``L``, number of rows of the Page matrices and length of the lagged
        vectors, between 2 and ``base_size``. ``None`` (default) uses
        ``floor(sqrt(base_size))``, the default of the paper's experiments
        (Appendix D.1, ``kappa_L = 1``); Section 3.3 recommends
        ``floor(sqrt(min(N, T0) * T0))`` for ``N`` channels, the same value
        for a univariate series.
    rank : int, optional
        ``k``, dimension of the estimated subspace, below ``lag``. ``None``
        (default) estimates it on each base matrix with the energy rule (57)
        of Appendix D.1.
    energy : float, default=0.95
        ``kappa_k`` of the energy rule: the order is the smallest number of
        leading singular values whose squares hold this fraction of the
        squared Frobenius norm of the base matrix (default of the paper,
        Appendix D.1). Ignored when ``rank`` is given.
    shift : float, optional
        ``c >= 0``, subtracted from the distance so that the detection score
        has a negative mean before a change (Property 3.1). ``None``
        (default) estimates it on each base matrix by the data-driven
        procedure of Appendix D.1 (see Notes).
    threshold : float, optional
        ``h > 0``, CUSUM threshold. ``None`` (default) uses
        ``threshold_factor`` times the cross-validated distance of
        Appendix D.1, estimated on each base matrix.
    threshold_factor : float, default=10.0
        ``kappa_h`` of Appendix D.1, one of the three values of the paper,
        whose default is 5. With the parameters estimated again during a run
        (see Notes), 5 gives more false alarms. Ignored when ``threshold`` is
        given.
    moving_window : bool, default=True
        If True, mSSA-MW (Algorithm 2): the base matrix is re-estimated at
        each point from the ``base_size`` points that end ``lag`` points
        before it, the variant the paper uses for several change points and
        the better one on its real datasets (Section 5, Table 3). If False,
        mSSA (Algorithm 1): the base matrix of the first ``base_size`` points
        after the start or the last detection is kept.
    normalize : bool, default=True
        If True, standardise each channel with its mean and standard deviation
        on the base matrix that gives the parameters of the run (the
        ``base_size`` points after the start or the last detection, then a
        later one with ``moving_window``), before every step of the
        algorithm. The
        channels then weigh the same whatever their units, and ``shift`` and
        ``threshold``, when given, are on the standardised scale. The paper
        does not describe this step (see Notes, Scale): ``False`` follows it.
    axis : int, default=0
        Time axis of the input.

    Attributes
    ----------
    statistic_ : float
        CUSUM statistic ``y(t)`` at the last point ingested (0 while the base
        matrix of the current run is being collected).
    rank_ : int or None
        Order ``k`` of the current run.
    shift_ : float or None
        Shift ``c`` of the current run.
    threshold_ : float or None
        Threshold ``h`` of the current run.

    The last three are ``None`` while the base matrix of the current run is
    being collected; all four are set once the stream has started.

    Notes
    -----
    **Detection score and CUSUM.** With ``U_perp`` an orthonormal basis of the
    complement of the ``k`` leading left singular vectors of the base matrix
    and ``X(t-L+1:t)`` the ``L x N`` matrix of the last ``L`` points, the score
    is ``D(t) = ||U_perp^T X(t-L+1:t)||_F^2 - c`` (equation (10)) and the
    statistic ``y(t) = max(y(t-1) + D(t), 0)``, ``y = 0`` when the base matrix
    is complete (equation (8)). A change is detected at the first ``t`` with
    ``y(t) >= h`` (equation (11), Algorithms 1 and 2); the event's position
    and detection time are both ``t``, the paper's estimate ``tau_hat`` (its
    F1 scores compare ``tau_hat`` with the labelled change points), and its
    score is ``y(t)``.

    **Several changes.** The paper restarts after a detection "with a new
    base matrix being constructed using the segment ``X(tau_hat : tau_hat +
    T0 - 1)``" (Section 3.2); Algorithms 1 and 2 stop at the first detection.
    This detector restarts both variants that way: the first score of a run
    is at ``tau_hat + T0`` (Algorithm 1) or ``tau_hat + T0 + L - 1``
    (Algorithm 2), counting ``tau_hat`` as the first point of the run.

    **Data-driven parameters (Appendix D.1).** For each run, once its base
    matrix is complete: the order ``k`` by the energy rule (57); ``sigma2``
    as the mean square of the entries of the noise component of the base
    matrix (its part beyond the ``k`` leading singular vectors); and
    ``a_max``, the largest distance of a held-out lagged matrix to the
    subspace of dimension ``k`` fitted on the others, by 10-fold
    cross-validation: the column positions of the Page matrices are split in
    time into 10 contiguous folds (as many as positions if fewer), each fold
    is held out in turn while the others (90 %) fit the subspace, and each
    held-out position gives the distance of its ``N`` columns (the quantity
    of the detection score). Then ``c`` is the next float above
    ``N (L - k) sigma2 + a_max`` (the paper sets ``c`` "slightly larger"
    without a margin) and ``h = threshold_factor * a_max``. Appendix D.1
    describes a single split (fit on 90 % of the lagged vectors, score the
    other 10 %); the 10 folds take the maximum over every position of the
    base (on the paper's synthetic datasets, a single split of the last
    10 % gave lower F1 scores). The paper does not state how ``sigma2`` is
    computed from the noise component, nor whether the parameters are
    re-estimated after a restart; these are this detector's choices (the
    parameters are those of the pre-change function, which a restart
    replaces, Theorems 4.1 and 4.2). The estimated order is capped at
    ``lag - 1`` (rule (57) has no cap), so that the complement is not
    empty.
    ``a_max`` has a floor of ``1e-12`` times the mean energy of a
    lagged matrix of the base, so that ``h > 0`` on a series the subspace
    fits exactly. The data-driven values need at least two column positions
    (``base_size >= 2 * lag``).

    **Estimation during a run.** The parameters of a run come from its first
    base matrix. With ``moving_window=True``, they are estimated again on the
    moving base every ``base_size`` points, and the statistic restarts from 0.
    Kept for the whole run, as in the paper (Appendix C), the values of a base
    that holds an outlier or an energetic stretch are too high: the run
    misses every later change. Algorithm 2 as published is obtained with
    ``normalize=False`` and given ``rank``, ``shift`` and ``threshold``. With
    ``moving_window=False``, the base and its parameters are kept.

    **Scale.** The paper does not normalise the series: channels on larger
    scales weigh more in the distance, and the data-driven ``c`` and ``h``
    follow the scale of the base matrix. ``normalize=True`` standardises each
    channel on the first base matrix of a run, and again whenever the
    parameters are estimated, always on past points, so that the detection
    stays causal and a change of level or scale is not normalised away. A
    channel that is constant on the base is centred only.

    **Not implemented.** The heuristic of Section 3.3 that grows ``T0``
    until the effective rank of the base matrix stops changing (``base_size``
    is fixed), the grid search of the paper's "best" results, and the
    ``kappa_L`` factors 0.7 and 0.3 of Appendix D.1 (pass ``lag``).

    **Cost.** Algorithm 1: one singular value decomposition of the
    ``L x (N T0 / L)`` base matrix per run, then ``O(L (L - k) N)`` per
    point. Algorithm 2: one decomposition per point. Memory: the last
    ``base_size + lag`` points.

    References
    ----------
    .. [1] A. Alanqary, A. Alomar and D. Shah, "Change point detection via
       multivariate singular spectrum analysis," Advances in Neural
       Information Processing Systems 34 (NeurIPS 2021), pp. 23218-23230.
    .. [2] A. Agarwal, A. Alomar and D. Shah, "On multivariate singular
       spectrum analysis and its variants," arXiv:2006.13448, 2020.

    Examples
    --------
    >>> import numpy as np
    >>> from tsseg.algorithms import MSSADetector
    >>> rng = np.random.default_rng(0)
    >>> t = np.arange(2000)
    >>> X = np.where(t < 1000, np.sin(t / 10), np.sin(t / 3))
    >>> X = X + 0.05 * rng.standard_normal(2000)
    >>> det = MSSADetector()
    >>> events = np.concatenate([det.update(X[i : i + 100]) for i in range(0, 2000, 100)])
    >>> events.dtype.names
    ('position', 'detection_time', 'score')
    """

    _tags = {
        "capability:univariate": True,
        "capability:multivariate": True,
        "online:memory": "window",
    }

    _parameter_schema = {
        "base_size": ParamDef(
            constraint=Interval(int, 4, None, Closed.LEFT),
            description="Number of points of the base matrix (T0).",
        ),
        "lag": ParamDef(
            constraint=Interval(int, 2, None, Closed.LEFT),
            description="Length of the lagged vectors (L); None: sqrt(base_size).",
            nullable=True,
        ),
        "rank": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Dimension of the subspace (k); None: energy rule.",
            nullable=True,
        ),
        "energy": ParamDef(
            constraint=Interval(float, 0, 1, Closed.NEITHER),
            description="Energy fraction of the rule that estimates the rank.",
        ),
        "shift": ParamDef(
            constraint=Interval(float, 0, None, Closed.LEFT),
            description="Shift c of the detection score; None: data-driven.",
            nullable=True,
        ),
        "threshold": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="CUSUM threshold h; None: data-driven.",
            nullable=True,
        ),
        "threshold_factor": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Factor of the data-driven threshold (kappa_h).",
        ),
        "moving_window": ParamDef(
            constraint=HasType((bool,)),
            description="Re-estimate the subspace at each point (mSSA-MW).",
        ),
        "normalize": ParamDef(
            constraint=HasType((bool,)),
            description="Standardise each channel on the base of each run.",
        ),
    }

    _stream_attributes = ("_stream",)

    def __init__(
        self,
        *,
        base_size: int = 200,
        lag: int | None = None,
        rank: int | None = None,
        energy: float = 0.95,
        shift: float | None = None,
        threshold: float | None = None,
        threshold_factor: float = 10.0,
        moving_window: bool = True,
        normalize: bool = True,
        axis: int = 0,
    ) -> None:
        self.base_size = base_size
        self.lag = lag
        self.rank = rank
        self.energy = energy
        self.shift = shift
        self.threshold = threshold
        self.threshold_factor = threshold_factor
        self.moving_window = moving_window
        self.normalize = normalize
        super().__init__(axis=axis)

    def _init_stream(self) -> None:
        name = self.__class__.__name__
        lag = math.isqrt(self.base_size) if self.lag is None else int(self.lag)
        if lag > self.base_size:
            raise ValueError(
                f"{name}: lag={lag} must not exceed base_size={self.base_size}"
            )
        if self.rank is not None and self.rank >= lag:
            raise ValueError(f"{name}: rank={self.rank} must be below lag={lag}")
        base_size = lag * (self.base_size // lag)
        if (self.shift is None or self.threshold is None) and base_size < 2 * lag:
            raise ValueError(
                f"{name}: the data-driven shift and threshold need "
                f"base_size >= 2 * lag, got base_size={self.base_size}, lag={lag}"
            )
        self._stream = _MSSAStream(self, self.n_channels_, base_size, lag)

    def _update(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        stream = self._stream
        positions, scores = [], []
        for i in range(X.shape[0]):
            statistic = stream.step(X[i])
            if statistic is not None:
                positions.append(self.n_seen_ + i)
                scores.append(statistic)
        return make_events(positions, positions, scores)

    def _stream_state(self) -> _MSSAStream:
        stream = self.__dict__.get("_stream")
        if stream is None:
            raise AttributeError("set once the stream has started")
        return stream

    @property
    def statistic_(self) -> float:
        """CUSUM statistic at the last point ingested."""
        return self._stream_state().statistic

    @property
    def rank_(self) -> int | None:
        """Order ``k`` of the current run (``None`` before its base is complete)."""
        return self._stream_state().rank

    @property
    def shift_(self) -> float | None:
        """Shift ``c`` of the current run (``None`` before its base is complete)."""
        return self._stream_state().shift

    @property
    def threshold_(self) -> float | None:
        """Threshold ``h`` of the current run (``None`` before its base is complete)."""
        return self._stream_state().threshold

    @classmethod
    def _get_test_params(cls, parameter_set: str = "default"):
        """Parameters for the generic tests (the defaults)."""
        return {}
