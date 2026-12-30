# SPDX-License-Identifier: AGPL-3.0-only AND MIT
"""Bayesian online change point detection with model selection (BOCPDMS)."""

from __future__ import annotations

import numpy as np

from ..base_online import BaseOnlineSegmenter, _StartScaler, make_events
from ..param_schema import Closed, Interval, ParamDef, StrOptions
from ._core import BOCPDMSFilter, BVARModel

__all__ = ["BOCPDMSDetector"]


class BOCPDMSDetector(BaseOnlineSegmenter):
    """Bayesian online change point detection with model selection.

    BOCPDMS (Knoblauch & Damoulas, 2018) extends Bayesian online change point
    detection (Adams & MacKay, 2007) to a *model universe*: each segment is
    described by one of several Bayesian models, here Bayesian
    autoregressions of different lag lengths, and the detector tracks the
    joint posterior of the run length (the number of points since the last
    change point) and of the model of the current segment. After each point,
    the joint probabilities are updated by the recursion of eqs. (3)-(5b) of
    the paper, the most probable run lengths of each model are kept, and the
    maximum a posteriori (MAP) segmentation of Fearnhead & Liu (2007),
    eq. (9), is extended by one point. A change point is emitted when the
    last segment of the MAP segmentation starts after the previous change
    point.

    Parameters
    ----------
    min_lag : int, default=1
        Smallest lag length ``L`` of the model universe (at least 1). A model
        of lag ``L`` starts modelling the stream at its point of index ``L``.
    max_lag : int, default=3
        Largest lag length: the universe holds one model per lag length from
        ``min_lag`` to ``max_lag``.
    models : {"ar", "var", "ar+var"}, default="ar"
        Model family. ``"ar"``: Bayesian autoregressions (BAR), each channel
        regressed on its own past values, with its own coefficients.
        ``"var"``: unrestricted Bayesian vector autoregressions (BVAR), each
        channel regressed on the past values of every channel. ``"ar+var"``:
        both (the universe of the bee waggle dance experiment, without its
        mixed models). On a univariate series the three coincide.
    hazard_lambda : float, default=100
        Expected segment length of the geometric prior on the intervals
        between change points; the constant hazard is ``1 / hazard_lambda``
        (strictly above 1).
    prior_a, prior_b : float, default=1.0
        Shape and scale of the inverse-Gamma prior on the error variance
        (eq. 10a).
    prior_mean_scale : float, default=0.0
        Prior mean of every regression coefficient, intercepts included.
    prior_var_scale : float, default=0.075
        Prior variance of the coefficients, in units of the error variance
        (``V_c = prior_var_scale * I`` in eq. 10c).
    max_run_lengths : int, default=50
        Number of most probable run lengths kept per model after each point
        (Section 5.1).
    min_distance : int, default=25
        Minimum number of points between two change points, and before the
        first one.
    n_scaling : int, default=0
        Number of points at the start of the stream used to standardise each
        channel (mean 0, standard deviation 1), so that the priors fit data in
        any unit. These points are held back, then processed together: no change
        is reported before the last of them. ``0`` uses the data as they are.
    axis : int, default=0
        Time axis of the input.

    Attributes
    ----------
    run_length_posterior_ : tuple of np.ndarray
        Run lengths ``r`` (points since the last change point, the current
        one excluded, as in the paper) and their posterior probabilities
        ``p(r_t = r | y_1:t)`` (eq. 6e) after the last point ingested.
    model_posterior_ : np.ndarray
        Posterior probabilities ``p(m_t | y_1:t)`` (eq. 6c) of the models of
        the universe, in the order of ``model_names_``.
    model_names_ : list of str
        Names of the models of the universe (``"AR(1)"``, ``"VAR(2)"``...).

    Notes
    -----
    **Models.** Every model is a conjugate Bayesian regression with a
    Normal-inverse-Gamma prior (eqs. 10a-10d): the channels share one error
    variance ``sigma^2`` (``Omega = I``), the coefficients have the prior
    ``N(prior_mean_scale, sigma^2 * prior_var_scale * I)`` and every
    regression has an intercept. The predictive density of a point given a
    run is a multivariate Student-t density, so that the recursion of
    the paper is computed exactly, up to the pruning of run lengths.

    **Recursion.** As in eqs. (4)-(5b) of the paper and the official code, a
    run grows with probability ``1 - 1/hazard_lambda``, keeps its model, and
    its joint probability is also multiplied by the conditional model
    posterior ``q(m_t-1 | y_1:t-1, r_t-1)`` of eq. (6f); a new run starts
    with probability ``1/hazard_lambda`` from the total probability, with a
    model drawn from the uniform model prior, and its first point is weighed
    by the prior predictive. A model of lag ``L`` enters the universe at the
    point of index ``L``, with a single run weighed by its prior predictive
    and its model prior; the model prior is renormalised over the models
    that model the current point (the paper's experiments use a uniform
    prior; the official code renormalises the same way), and its first point
    is weighed by the exact prior predictive. As in the official code, the
    MAP recursion (9) uses the joint probabilities normalised by the evidence
    ``p(y_1:t)``: with the unnormalised joint printed in eq. (9), the data
    before each segment would count twice (on the Nile data, no change point
    at all). The extra factor ``q(m_t-1 | ...)`` of eqs. (4)-(5a) makes this
    recursion differ from the exact posterior under (1a)-(1b).

    **Emission rule.** The paper outputs the MAP segmentation at each time
    and states no rule to declare a change point on a stream. This detector
    emits an event when the last segment of the current MAP segmentation
    starts at least ``min_distance`` points after the previous change point
    (or the start of the stream) and is not the first segment of its model:
    the position is the first point of that segment and the detection time
    the current point. The score is the posterior probability of the runs
    that start at least ``min_distance`` points after the previous change
    point. Events are final, even if a later MAP segmentation drops or moves
    the change point.

    **Data scale.** The defaults of the priors are those of the official
    example on the Nile data, which standardises the whole series before the
    run; an online detector cannot do so. ``n_scaling`` standardises the
    stream with the statistics of its first points. Without it, set
    ``prior_b`` to the variance of the noise, and raise ``prior_var_scale``
    (for example to 100) when the level is far from 0: the default makes a new
    segment costly there, and the detector can stay silent.
    ``prior_mean_scale`` does not replace it, since it also moves the
    coefficients of the past values.

    **Deviations from the official code** (bocpdms, commit ``f2dbdb5``).
    The posterior shape of the inverse-Gamma grows by ``d / 2`` per point of
    ``d`` channels (the official code adds ``1 / 2`` whatever ``d``); the
    prior predictive of a new run is the exact Student-t density, with scale
    ``(b / a) (I + z' V_c z)`` (the official code uses the first order
    approximation ``I - z' V_c z`` of its inverse and bounds the log density
    by 0); the stream starts with a change point (the official code also
    keeps a run started before the stream, with probability ``1e-12``).

    **Not implemented (yet).** The online optimisation of the prior
    hyperparameters (Section 4, eq. 12), the robust variant with
    beta-divergences (Knoblauch, Jewson & Damoulas, 2018), spatially
    structured BVARs (Section 3.4), exogenous regressors and the predictions
    and Bayes factors of Section 2.3.

    **Cost.** ``O(|M| R k^2)`` time per point, where ``|M|`` is the number of
    models, ``R <= max_run_lengths + 1`` the number of runs kept per model
    and ``k`` the number of regressors of a model (``L + 1`` for an AR model,
    once per channel, so ``O(|M| R d (L + 1)^2)``; ``L d + 1`` for a VAR
    model): each point updates a square root of the covariance of the
    coefficients. The MAP recursion stores one value per
    point: the memory grows with the stream.

    References
    ----------
    .. [1] J. Knoblauch and T. Damoulas, "Spatio-temporal Bayesian on-line
       changepoint detection with model selection," Proceedings of the 35th
       International Conference on Machine Learning (ICML), PMLR 80,
       pp. 2718-2727, 2018. https://arxiv.org/abs/1805.05383
    .. [2] R. P. Adams and D. J. C. MacKay, "Bayesian online changepoint
       detection," arXiv:0710.3742, 2007.
    .. [3] P. Fearnhead and Z. Liu, "On-line inference for multiple
       changepoint problems," Journal of the Royal Statistical Society:
       Series B, 69(4):589-605, 2007.

    Examples
    --------
    >>> import numpy as np
    >>> from tsseg.algorithms import BOCPDMSDetector
    >>> rng = np.random.default_rng(0)
    >>> X = np.concatenate([rng.normal(0, 1, 300), rng.normal(4, 1, 300)])
    >>> det = BOCPDMSDetector()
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
        "min_lag": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Smallest lag length of the model universe.",
        ),
        "max_lag": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Largest lag length of the model universe.",
        ),
        "models": ParamDef(
            constraint=StrOptions({"ar", "var", "ar+var"}),
            description="Model family: own-lag AR, unrestricted VAR, or both.",
        ),
        "hazard_lambda": ParamDef(
            constraint=Interval(float, 1, None, Closed.NEITHER),
            description="Expected segment length (constant hazard 1/lambda).",
        ),
        "prior_a": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Shape of the inverse-Gamma prior on the error variance.",
        ),
        "prior_b": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Scale of the inverse-Gamma prior on the error variance.",
        ),
        "prior_mean_scale": ParamDef(
            constraint=Interval(float, None, None, Closed.NEITHER),
            description="Prior mean of the regression coefficients.",
        ),
        "prior_var_scale": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Prior variance of the coefficients (per unit variance).",
        ),
        "max_run_lengths": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Run lengths kept per model after each point.",
        ),
        "min_distance": ParamDef(
            constraint=Interval(int, 1, None, Closed.LEFT),
            description="Minimum number of points between two change points.",
        ),
        "n_scaling": ParamDef(
            constraint=Interval(int, 0, None, Closed.LEFT),
            description="Points at the start of the stream used to standardise "
            "the channels (0: data as they are).",
        ),
    }

    _stream_attributes = ("_filter", "_last_position", "_scaler")

    def __init__(
        self,
        *,
        min_lag: int = 1,
        max_lag: int = 3,
        models: str = "ar",
        hazard_lambda: float = 100.0,
        prior_a: float = 1.0,
        prior_b: float = 1.0,
        prior_mean_scale: float = 0.0,
        prior_var_scale: float = 0.075,
        max_run_lengths: int = 50,
        min_distance: int = 25,
        n_scaling: int = 0,
        axis: int = 0,
    ) -> None:
        self.min_lag = min_lag
        self.max_lag = max_lag
        self.models = models
        self.hazard_lambda = hazard_lambda
        self.prior_a = prior_a
        self.prior_b = prior_b
        self.prior_mean_scale = prior_mean_scale
        self.prior_var_scale = prior_var_scale
        self.max_run_lengths = max_run_lengths
        self.min_distance = min_distance
        self.n_scaling = n_scaling
        super().__init__(axis=axis)

    def _universe(self, n_channels: int) -> list[BVARModel]:
        if self.max_lag < self.min_lag:
            raise ValueError(
                f"max_lag={self.max_lag} must be at least min_lag={self.min_lag}"
            )
        kinds = ["ar"] if n_channels == 1 else self.models.split("+")
        return [
            BVARModel(
                lag,
                kind,
                n_channels,
                self.prior_a,
                self.prior_b,
                self.prior_mean_scale,
                self.prior_var_scale,
            )
            for kind in kinds
            for lag in range(int(self.min_lag), int(self.max_lag) + 1)
        ]

    def _init_stream(self) -> None:
        self._filter = BOCPDMSFilter(
            self._universe(self.n_channels_),
            1.0 / float(self.hazard_lambda),
            int(self.max_run_lengths),
        )
        self._last_position = 0
        self._scaler = _StartScaler(self.n_scaling)

    def _update(self, X: np.ndarray) -> np.ndarray:
        data, start = np.asarray(X, dtype=np.float64), self.n_seen_
        if self.n_scaling > 0:
            data, start = self._scaler.scale(data, start)
        return self._detect(data, start, self.n_scaling - 1)

    def _finish_stream(self) -> np.ndarray:
        return self._detect(self._scaler.flush(), 0, self.n_seen_ - 1)

    def _detect(self, data: np.ndarray, first: int, earliest: int) -> np.ndarray:
        """Events of the points from ``first`` on, reported from ``earliest`` on."""
        filt = self._filter
        min_distance = int(self.min_distance)
        positions, times, scores = [], [], []
        for i in range(data.shape[0]):
            t = first + i
            filt.step(data[i])
            if filt.best is None:
                continue
            start, state = filt.best
            if start == state.start_index:
                continue  # first segment of its model, not a change point
            if start - self._last_position < min_distance:
                continue
            gap = t - self._last_position - min_distance
            positions.append(start)
            times.append(max(t, earliest))
            scores.append(min(filt.posterior_mass(gap), 1.0))
            self._last_position = start
        return make_events(positions, times, scores)

    def _require_stream(self, name: str) -> BOCPDMSFilter:
        filt = self.__dict__.get("_filter")
        if filt is None or filt.t < filt.min_lag:
            raise AttributeError(f"{name} is set once the stream has started")
        return filt

    @property
    def run_length_posterior_(self) -> tuple[np.ndarray, np.ndarray]:
        """Run lengths and their posterior after the last point ingested."""
        return self._require_stream("run_length_posterior_").run_length_posterior()

    @property
    def model_posterior_(self) -> np.ndarray:
        """Posterior of the model of the current segment."""
        return self._require_stream("model_posterior_").model_posterior()

    @property
    def model_names_(self) -> list[str]:
        """Names of the models of the universe."""
        filt = self._require_stream("model_names_")
        return [f"{st.model.kind.upper()}({st.model.lag})" for st in filt.states]
