# SPDX-License-Identifier: AGPL-3.0-only AND GPL-3.0-or-later
"""MOSUM detector for multiple changes in the mean (R package mosum 1.3.0)."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence

import numpy as np

from ..base import BaseSegmenter
from ..param_schema import Closed, HasType, Interval, ParamDef, StrOptions
from .core import (
    default_bandwidths,
    mosum_single,
    multiscale_bottom_up,
    multiscale_grid,
    multiscale_local_prune,
)

__all__ = ["MOSUMDetector"]

_PROCEDURES = ("local_prune", "bottom_up", "single")


class MOSUMDetector(BaseSegmenter):
    """MOSUM procedures for multiple changes in the mean.

    The moving sum (MOSUM) statistic compares the means of the ``G`` points
    before and after each time point, scaled by a local variance estimate
    (Eichinger and Kirch, 2018). A change point is a local maximum of the
    statistic above an asymptotic critical value at level ``alpha``, kept by
    the eta-criterion (maximum within ``eta * G_left`` points on the left and
    ``eta * G_right`` on the right) or the epsilon-criterion (maximum of an
    interval of at least ``epsilon * (G_left + G_right) / 2`` consecutive
    exceedances, the package's rule; the JSS paper's eq. 8 asks for one point
    more). Three procedures of the R package mosum are
    available:

    - ``"local_prune"`` (default): candidates of every bandwidth pair of a
      multiscale grid, pruned by localised searches that select the subset of
      conflicting candidates with the smallest Schwarz criterion among those
      the papers' rule examines (Cho and Kirch, 2022; JSS Algorithm 2);
    - ``"bottom_up"``: candidates of symmetric bandwidths, from the smallest
      (given bandwidths are sorted),
      kept if they are at least ``eta * G`` from those already accepted
      (Messer et al., 2014; JSS Algorithm 1);
    - ``"single"``: one bandwidth (or one asymmetric pair).

    The detector is unsupervised and univariate.

    Parameters
    ----------
    procedure : {"local_prune", "bottom_up", "single"}, default="local_prune"
        MOSUM procedure (``multiscale.localPrune``, ``multiscale.bottomUp``,
        ``mosum``).
    bandwidths : int, sequence of int or None, default=None
        Bandwidths in points. ``None``: the package's default grid,
        ``bandwidths.default(n)`` (Fibonacci-like, from 10 to
        ``min(n / 2, n^(2/3))``) for ``"local_prune"`` and
        ``bandwidths.default(n, G.min = max(20, ceiling(0.05 n)))`` for
        ``"bottom_up"``; bandwidths of the default grid not smaller than
        ``n / 2`` are dropped. ``"single"`` requires an int (symmetric) or a
        pair ``(G_left, G_right)``. Every given bandwidth must be smaller
        than ``n / 2``.
    alpha : float, default=0.1
        Significance level of the asymptotic critical value.
    criterion : {"eta", "epsilon"}, default="eta"
        Rule that turns exceedances into change points. ``"bottom_up"``
        accepts only ``"eta"``.
    eta : float, default=0.4
        Relative radius of the eta-criterion (and of the bottom-up merging).
    epsilon : float, default=0.2
        Relative minimal length of an exceedance interval (epsilon-criterion).
    var_est_method : {"mosum", "mosum_min", "mosum_max"}, default="mosum"
        Local variance estimate: mean, minimum or maximum of the variances of
        the windows on both sides (JSS eqs. 10-12).
    boundary_extension : bool, default=True
        Extend the statistic to the first ``G_left`` and last ``G_right``
        points with CUSUM statistics (JSS eq. 3).
    max_unbalance : float, default=4.0
        ``"local_prune"`` only: largest ratio ``max(G_left, G_right) /
        min(G_left, G_right)`` of the asymmetric pairs of the grid.
    rule : {"pval", "jump"}, default="pval"
        ``"local_prune"`` only: order in which candidates are pruned
        (increasing p-value or decreasing jump size).
    penalty : {"log", "polynomial"}, default="log"
        ``"local_prune"`` only: penalty of the Schwarz criterion,
        ``log(n)^pen_exp`` or ``n^pen_exp`` per change point. With
        ``"polynomial"``, the papers require ``pen_exp < 1`` (JSS Section
        2.6); the default 1.01 is meant for ``"log"``.
    pen_exp : float, default=1.01
        ``"local_prune"`` only: exponent of the penalty.
    axis : int, default=0
        Time axis of the input.

    Attributes
    ----------
    candidates_ : np.ndarray
        Sorted candidate change points of all bandwidths before merging or
        pruning (``pooled.cpts`` of the package), set by ``predict``.
    bandwidths_ : list of tuple of int
        Bandwidth pairs ``(G_left, G_right)`` used by the last ``predict``.

    Notes
    -----
    Port of the R package mosum 1.3.0 (CRAN, 2026-12-09, GPL (>= 3)) by
    Meier, Cho, Kirch and Stoffregen: statistic, critical value and p-value,
    eta and epsilon criteria, default bandwidths, bottom-up merging, localised
    pruning and its exhaustive search (vectorised over the combinations of a
    level, same flags, visit order and strict comparisons as the C++ code).
    On the examples of the JSS paper (Nile with ``G = 20``; three
    ``testData`` series regenerated with R's random number generator), the
    change points and candidate sets are those printed in the paper.

    Defaults are those of ``multiscale.localPrune``: ``alpha = 0.1``, the
    eta-criterion with ``eta = 0.4``, ``rule = "pval"``, penalty
    ``log(n)^1.01``.

    Differences from the package (tsseg rules):

    - change points are returned as indices of the first point of each new
      segment counted from zero, which equals the package's ``cpts``;
    - the series is centred before the moving sums (the statistic and the
      residual sums of squares are shift invariant), so that a constant
      series has no change point instead of rounding noise divided by a zero
      variance;
    - mean differences and variances below the rounding error of the moving
      sums are set to zero, so that a flat stretch of the series has a zero
      variance (a step there is detected, the rest gives no exceedance)
      instead of rounding noise divided by zero or a negative variance;
    - bandwidths of the default grid not smaller than ``n / 2`` are dropped
      (the package stops with an error); with none left, no change point is
      returned; given bottom-up bandwidths are sorted (JSS Algorithm 1);
    - when the package would update its residual sum of squares with the
      local cost of a combination its exhaustive search did not evaluate
      (stored as infinite), the cost is computed;
    - custom thresholds, bootstrap confidence intervals and the multivariate
      procedures (``mosum.mv``, ``multiscale.localPrune.mv``) are not ported.

    Rules of the package kept although the papers state them differently:
    the epsilon-criterion length above; two candidates of the localised
    pruning do not conflict when their distance is at least the larger of
    the two facing bandwidths (``local.env``; the papers use their sum); ties
    of the exhaustive search go to the first set visited, the larger one
    (the papers take the smaller); with more than 24 conflicting candidates,
    the closest are merged and the search then uses the residual sum of
    squares before the merge.

    The asymptotic critical value assumes independent errors with a constant
    variance over each window; serial dependence or heavy tails give
    spurious change points, which ``alpha`` or the penalty can reduce.

    References
    ----------
    .. [1] Eichinger, B. and Kirch, C. (2018). A MOSUM procedure for the
       estimation of multiple random change points. *Bernoulli*, 24(1),
       526-564. https://doi.org/10.3150/16-BEJ887
    .. [2] Cho, H. and Kirch, C. (2022). Two-stage data segmentation
       permitting multiscale change points, heavy tails and dependence.
       *Annals of the Institute of Statistical Mathematics*, 74(4), 653-684.
       https://doi.org/10.1007/s10463-021-00811-5
    .. [3] Meier, A., Kirch, C. and Cho, H. (2021). mosum: A package for
       moving sums in change-point analysis. *Journal of Statistical
       Software*, 97(8), 1-42. https://doi.org/10.18637/jss.v097.i08
    .. [4] Messer, M., Kirchner, M., Schiemann, J., Roeper, J., Neininger, R.
       and Schneider, G. (2014). A multiple filter test for the detection of
       rate changes in renewal processes with varying variance. *Annals of
       Applied Statistics*, 8(4), 2027-2067.

    Examples
    --------
    >>> import numpy as np
    >>> from tsseg.algorithms import MOSUMDetector
    >>> rng = np.random.default_rng(0)
    >>> x = np.concatenate([rng.normal(0, 1, 300), rng.normal(2, 1, 300)])
    >>> MOSUMDetector().fit_predict(x)
    array([300])
    """

    _tags = {
        "capability:univariate": True,
        "capability:multivariate": False,
        "fit_is_empty": True,
        "returns_dense": True,
        "detector_type": "change_point_detection",
        "capability:unsupervised": True,
        "capability:semi_supervised": False,
    }

    _parameter_schema = {
        "procedure": ParamDef(
            constraint=StrOptions(set(_PROCEDURES)),
            description="MOSUM procedure: localised pruning, bottom-up or single.",
        ),
        "bandwidths": ParamDef(
            constraint=[Interval(int, 1, None, Closed.LEFT), HasType((list, tuple))],
            description="Bandwidth(s) in points (None: the package's default grid).",
            nullable=True,
        ),
        "alpha": ParamDef(
            constraint=Interval(float, 0, 1, Closed.NEITHER),
            description="Significance level of the asymptotic critical value.",
        ),
        "criterion": ParamDef(
            constraint=StrOptions({"eta", "epsilon"}),
            description="Rule that turns exceedances into change points.",
        ),
        "eta": ParamDef(
            constraint=Interval(float, 0, 1, Closed.RIGHT),
            description="Relative radius of the eta-criterion.",
        ),
        "epsilon": ParamDef(
            constraint=Interval(float, 0, 1, Closed.RIGHT),
            description="Relative minimal exceedance length (epsilon-criterion).",
        ),
        "var_est_method": ParamDef(
            constraint=StrOptions({"mosum", "mosum_min", "mosum_max"}),
            description="Local variance estimate (mean, min or max of both sides).",
        ),
        "boundary_extension": ParamDef(
            constraint=HasType((bool, np.bool_)),
            description="CUSUM extension of the statistic at both ends.",
        ),
        "max_unbalance": ParamDef(
            constraint=Interval(float, 1, None, Closed.LEFT),
            description="Largest ratio of an asymmetric bandwidth pair.",
        ),
        "rule": ParamDef(
            constraint=StrOptions({"pval", "jump"}),
            description="Pruning order: p-value or jump size.",
        ),
        "penalty": ParamDef(
            constraint=StrOptions({"log", "polynomial"}),
            description="Schwarz criterion penalty: log(n)^pen_exp or n^pen_exp.",
        ),
        "pen_exp": ParamDef(
            constraint=Interval(float, 0, None, Closed.NEITHER),
            description="Exponent of the penalty.",
        ),
    }

    def __init__(
        self,
        *,
        procedure: str = "local_prune",
        bandwidths: int | Sequence[int] | None = None,
        alpha: float = 0.1,
        criterion: str = "eta",
        eta: float = 0.4,
        epsilon: float = 0.2,
        var_est_method: str = "mosum",
        boundary_extension: bool = True,
        max_unbalance: float = 4.0,
        rule: str = "pval",
        penalty: str = "log",
        pen_exp: float = 1.01,
        axis: int = 0,
    ) -> None:
        self.procedure = procedure
        self.bandwidths = bandwidths
        self.alpha = alpha
        self.criterion = criterion
        self.eta = eta
        self.epsilon = epsilon
        self.var_est_method = var_est_method
        self.boundary_extension = boundary_extension
        self.max_unbalance = max_unbalance
        self.rule = rule
        self.penalty = penalty
        self.pen_exp = pen_exp
        super().__init__(axis=axis)

    def _fit(self, X, y=None):
        return self

    def _given_bandwidths(self, n: int) -> list[int]:
        values = self.bandwidths
        if isinstance(values, (int, np.integer)) and not isinstance(values, bool):
            values = [values]
        out = []
        for g in values:
            if isinstance(g, bool) or not float(g).is_integer() or g < 1:
                raise ValueError(f"bandwidths must be integers >= 1, got {g!r}")
            if g >= n / 2:
                raise ValueError(
                    f"bandwidth {int(g)} must be smaller than n / 2 = {n / 2:g}"
                )
            out.append(int(g))
        if not out:
            raise ValueError("bandwidths must not be empty")
        return out

    def _predict(self, X) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        x = x[:, 0] if x.ndim == 2 else x.ravel()
        n = x.shape[0]
        options = {
            "alpha": float(self.alpha),
            "var_est_method": self.var_est_method,
            "boundary_extension": bool(self.boundary_extension),
        }
        empty = np.array([], dtype=int)
        if self.procedure == "single":
            if self.bandwidths is None:
                raise ValueError('procedure="single" requires bandwidths')
            given = self._given_bandwidths(n)
            if len(given) == 1:
                given = given * 2
            if len(given) != 2:
                raise ValueError(
                    'procedure="single" takes one bandwidth or a pair '
                    f"(G_left, G_right), got {self.bandwidths!r}"
                )
            res = mosum_single(
                x,
                given[0],
                given[1],
                criterion=self.criterion,
                eta=float(self.eta),
                epsilon=float(self.epsilon),
                **options,
            )
        elif self.procedure == "bottom_up":
            if self.criterion != "eta":
                raise ValueError('procedure="bottom_up" uses criterion="eta" only')
            if self.bandwidths is None:
                grid = default_bandwidths(n, g_min=max(20, math.ceil(0.05 * n)))
                grid = [g for g in grid if g < n / 2]
            else:
                # Increasing order (JSS Algorithm 1; the package keeps the
                # given order).
                grid = sorted(set(self._given_bandwidths(n)))
                if min(grid) < max(20, 0.05 * n):
                    warnings.warn(
                        "Smallest bandwidth is small compared with n: increase "
                        'it or use procedure="local_prune".',
                        UserWarning,
                        stacklevel=2,
                    )
            if not grid:
                self.candidates_, self.bandwidths_ = empty, []
                return empty
            res = multiscale_bottom_up(x, grid, eta=float(self.eta), **options)
        else:
            if self.bandwidths is None:
                grid = [g for g in default_bandwidths(n) if g < n / 2]
            else:
                grid = self._given_bandwidths(n)
            if not grid:
                self.candidates_, self.bandwidths_ = empty, []
                return empty
            res = multiscale_local_prune(
                x,
                multiscale_grid(grid, float(self.max_unbalance)),
                criterion=self.criterion,
                eta=float(self.eta),
                epsilon=float(self.epsilon),
                rule=self.rule,
                penalty=self.penalty,
                pen_exp=float(self.pen_exp),
                **options,
            )
        self.candidates_ = res.candidates
        self.bandwidths_ = res.bandwidths
        cps = np.asarray(res.cpts, dtype=int)
        return cps[(cps > 0) & (cps < n)]
