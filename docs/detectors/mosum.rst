MOSUM
=====

MOSUM – changes in the mean of a univariate series where the moving sum
statistic, the difference of the means of the windows before and after each
point scaled by a local variance estimate, exceeds an asymptotic critical
value; candidates from several bandwidths are pruned by localised exhaustive
searches or merged bottom-up.

Description
-----------

For a bandwidth pair :math:`(G_l, G_r)` and a time point :math:`k`, the
MOSUM statistic (Eichinger and Kirch, 2018; JSS eqs. 2 and 13) is

.. math::

   T_G(k) = \sqrt{\frac{G_l G_r}{G_l + G_r}}
   \left| \frac{1}{G_r} \sum_{t=k+1}^{k+G_r} x_t
   - \frac{1}{G_l} \sum_{t=k-G_l+1}^{k} x_t \right|
   \Big/ \hat\sigma_k ,

where :math:`\hat\sigma_k^2` is the mean (``var_est_method="mosum"``), the
minimum or the maximum of the variances of the two windows. Near the ends of
the series, where a window is incomplete, the statistic is replaced by a
CUSUM statistic on the first (last) :math:`G_l + G_r` points
(``boundary_extension=True``). Under the null hypothesis of no change and
independent errors, :math:`\max_k T_G(k)` has a Gumbel limit, which gives
the critical value :math:`C_{n,G}(\alpha)` and the p-value of each change
point (JSS eq. 6). A change point is a local maximum of :math:`T_G` above
:math:`C_{n,G}(\alpha)` that is the largest within :math:`\lfloor \eta
G_l \rfloor` points on the left and :math:`\lfloor \eta G_r \rfloor` on the
right (eta-criterion), or the location of the maximum of an interval of at
least :math:`\epsilon (G_l + G_r) / 2` consecutive exceedances
(epsilon-criterion; the package's rule, one point less than the JSS paper's
eq. 8).

One bandwidth is a trade-off: a small one locates close changes, a large one
detects small changes. The multiscale procedures run the single-bandwidth
procedure on a grid and combine the candidates:

- ``procedure="local_prune"`` (default; Cho and Kirch, 2022; JSS Algorithm
  2): candidates of every pair of the default grid (``bandwidths.default``
  of the R package: 10, 20, 30, 50, 80, ... up to
  :math:`\min(n/2, n^{2/3})`, pairs with a ratio at most ``max_unbalance``)
  are taken in order of increasing p-value; for each one, the candidates of
  its local environment that conflict with it are resolved by a search for
  the subset with the smallest Schwarz criterion
  :math:`\frac{n}{2} \log(\mathrm{RSS}/n) + m \log(n)^{1.01}` among those
  the papers' rule examines (all subsets whose additions only increase the
  criterion, and their neighbours), with *m* the number of change points
  kept in the environment plus the candidates outside it (JSS eq. 18);
- ``procedure="bottom_up"`` (Messer et al., 2014; JSS Algorithm 1): from the
  smallest bandwidth (given bandwidths are sorted), a candidate is kept if
  it is at least :math:`\eta G` from those already kept;
- ``procedure="single"``: one bandwidth, or one asymmetric pair
  ``(G_left, G_right)``.

The detector ports the R package mosum 1.3.0 (GPL (>= 3)). On the four
examples of the package's JSS paper (Meier, Kirch and Cho, 2021) it gives
the printed change points and candidate sets.

| **Type:** change point detection
| **Supervision:** unsupervised
| **Scope:** univariate; changes in the mean, independent errors with a
  locally constant variance
| **Complexity:** :math:`O(n)` per bandwidth pair, :math:`O(\log^2 n)` pairs
  on the default grid; each exhaustive search is exponential in the number
  of conflicting candidates, which the package caps at 24 by thinning the
  closest ones

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 20 12 18 50

   * - Name
     - Type
     - Default
     - Description
   * - ``procedure``
     - str
     - ``"local_prune"``
     - ``"local_prune"``, ``"bottom_up"`` or ``"single"``.
   * - ``bandwidths``
     - int, sequence or None
     - ``None``
     - Bandwidths in points, each smaller than :math:`n/2`. ``None``: the
       package's default grid (for ``"bottom_up"``, from
       :math:`\max(20, \lceil 0.05 n \rceil)`), without its bandwidths not
       smaller than :math:`n/2`. ``"single"`` needs an int or a pair.
   * - ``alpha``
     - float
     - ``0.1``
     - Significance level of the critical value.
   * - ``criterion``
     - str
     - ``"eta"``
     - ``"eta"`` or ``"epsilon"`` (not with ``"bottom_up"``).
   * - ``eta``
     - float
     - ``0.4``
     - Relative radius of the eta-criterion and of the bottom-up merging.
   * - ``epsilon``
     - float
     - ``0.2``
     - Relative minimal length of an exceedance interval.
   * - ``var_est_method``
     - str
     - ``"mosum"``
     - ``"mosum"``, ``"mosum_min"`` or ``"mosum_max"``: mean, minimum or
       maximum of the variances of the two windows. The minimum gains power
       when the variance changes with the mean; the maximum guards against
       changes in variance alone.
   * - ``boundary_extension``
     - bool
     - ``True``
     - CUSUM extension of the statistic near both ends.
   * - ``max_unbalance``
     - float
     - ``4.0``
     - ``"local_prune"``: largest ratio of an asymmetric pair of the grid.
   * - ``rule``
     - str
     - ``"pval"``
     - ``"local_prune"``: candidates in order of increasing p-value
       (``"pval"``) or decreasing jump size (``"jump"``).
   * - ``penalty``
     - str
     - ``"log"``
     - ``"local_prune"``: penalty :math:`\log(n)^{\mathrm{pen\_exp}}`
       (``"log"``) or :math:`n^{\mathrm{pen\_exp}}` (``"polynomial"``,
       for which the papers require ``pen_exp < 1``).
   * - ``pen_exp``
     - float
     - ``1.01``
     - ``"local_prune"``: exponent of the penalty.
   * - ``axis``
     - int
     - ``0``
     - Time axis of the input.

After ``predict``, ``candidates_`` holds the candidates of all bandwidths
before merging or pruning, and ``bandwidths_`` the bandwidth pairs used.

Usage
-----

.. code-block:: python

   import numpy as np
   from tsseg.algorithms import MOSUMDetector

   rng = np.random.default_rng(0)
   x = np.concatenate([rng.normal(0, 1, 300), rng.normal(2, 1, 300)])

   MOSUMDetector().fit_predict(x)                     # localised pruning
   MOSUMDetector(procedure="bottom_up").fit_predict(x)
   MOSUMDetector(procedure="single", bandwidths=50, alpha=0.05).fit_predict(x)

The critical value assumes independent errors: on autocorrelated or
heavy-tailed series the procedure finds spurious changes, which a smaller
``alpha`` (or, with ``"local_prune"``, a stronger penalty, such as
``pen_exp=1.1`` as in Cho and Kirch, 2022, Section 5.2) reduces. The
smallest bandwidth bounds the shortest segment that can be detected: the
default grid starts at 10 points.

Differences from the R package: change points are returned as the index of
the first point of each new segment counted from zero, which equals the
package's ``cpts``; the series is centred before the moving sums (the
statistic and the residual sums of squares are shift invariant), so a
constant series has no change point; mean differences and variances below
the rounding error of the moving sums are zero, so a flat stretch of the
series has a zero variance (a step there is detected, the rest gives no
exceedance); given bottom-up bandwidths are sorted; bandwidths of the default grid not
smaller than :math:`n/2` are dropped instead of stopping with an error;
when the package would update its residual sum of squares with the local
cost of a combination that its exhaustive search left unevaluated (stored
as infinite), the cost is computed. Custom thresholds, bootstrap confidence
intervals, relative bandwidths and the multivariate procedures are not
ported. Package rules kept although the papers state them differently: the
epsilon-criterion length; two candidates of the localised pruning do not
conflict when their distance is at least the larger of the two facing
bandwidths (the papers use their sum); exact ties of the exhaustive search
go to the larger set (the papers take the smaller); after thinning more
than 24 conflicting candidates, the search uses the residual sum of squares
before the merge.

References
----------

- B. Eichinger and C. Kirch, "A MOSUM procedure for the estimation of
  multiple random change points", *Bernoulli*, 24(1), 526-564, 2018.
  `doi:10.3150/16-BEJ887 <https://doi.org/10.3150/16-BEJ887>`_
- H. Cho and C. Kirch, "Two-stage data segmentation permitting multiscale
  change points, heavy tails and dependence", *Annals of the Institute of
  Statistical Mathematics*, 74(4), 653-684, 2022.
  `doi:10.1007/s10463-021-00811-5
  <https://doi.org/10.1007/s10463-021-00811-5>`_
- A. Meier, C. Kirch and H. Cho, "mosum: A package for moving sums in
  change-point analysis", *Journal of Statistical Software*, 97(8), 1-42,
  2021. `doi:10.18637/jss.v097.i08 <https://doi.org/10.18637/jss.v097.i08>`_
- R package `mosum <https://CRAN.R-project.org/package=mosum>`_ 1.3.0
  (GPL (>= 3)).

API reference
-------------

.. autoclass:: tsseg.algorithms.MOSUMDetector
   :members:
   :show-inheritance:
