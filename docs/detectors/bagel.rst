Bagel
=====

Bagel – Bayesian online change point detection for linear models, at a
bounded posterior-particle count by merging change candidates.

Description
-----------

Bagel monitors a univariate stream with a linear Gaussian model and computes,
after each point, the Bayesian posterior of whether a single change has
occurred and of where (exact until the merging starts). Before a change at :math:`\tau`, and after it,

.. math::

   y_t = a_t^\top \beta + b_{t,\tau}^\top \gamma + \sigma \epsilon_t,

with :math:`b_{t,\tau} = 0` for :math:`t \le \tau`. ``model="mean"`` takes
:math:`a_t = 1` and :math:`b_{t,\tau} = 1` (a change in mean);
``model="slope"`` takes :math:`a_t = (1, (t - 1)/s)` and
:math:`b_{t,\tau} = (1, (t - \tau)/s)` (a change in level and slope, with
:math:`s` = ``time_scale``). The parameters have conjugate priors: Gaussian
given :math:`\sigma^2`, with the change :math:`\gamma` independent of
:math:`\beta` and of variance ``change_scale`` times :math:`\sigma^2`, and an
inverse-gamma prior on an unknown :math:`\sigma^2`. The prior probability of
no change is ``p0``, and the change location is uniform given a change.

Each candidate change time is a particle: its weight and the posterior of the
parameters given a change there, updated by a predictive density and a
Kalman-type step at each point (Theorems 2.1 to 2.4 of the paper). To bound the posterior-particle count, when the particles exceed ``max_particles`` Bagel merges the
neighbouring pair that minimises the weight of the older candidate times the
total variation distance between their posteriors of the post-change
parameters; the relative weights inside each merged group are kept, so the
posterior of the change location is recovered.

A change is detected when :math:`-\log w_0`, with :math:`w_0` the posterior
probability of no change, exceeds ``threshold``. Its position is the
posterior mode of the change location. As in the paper's application, the
analysis then restarts at the next point, with the exact posterior of the
post-change parameters given that location as the prior of the new segment.

See :ref:`online-detectors` for the ``update`` API and the events it returns.

| **Type:** change point detection, online
| **Mode:** non-guided
| **Scope:** univariate (change in mean, or in level and slope; Gaussian
  noise of unknown or known variance)
| **Complexity:** posterior updates :math:`O(M)` for fixed model dimension,
  with :math:`M` = ``max_particles``; historical-weight copying can add
  :math:`O(n)` per merge and quadratic cumulative work over a segment.
  Restart-prior recomputation scans the segment at a detection. Memory
  :math:`O(M+n)`, excluding the base event log, where *n* is segment length.

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 20 12 12 56

   * - Name
     - Type
     - Default
     - Description
   * - ``model``
     - str
     - ``"mean"``
     - ``"mean"`` (change in mean) or ``"slope"`` (change in level and
       slope).
   * - ``threshold``
     - float
     - ``4.0``
     - Detection threshold on :math:`-\log w_0`: an alarm when the
       posterior probability of a change exceeds
       :math:`1 - e^{-\mathrm{threshold}}`. Calibrated as in the paper (see
       below).
   * - ``change_scale``
     - float
     - ``1.0``
     - Prior variance of each change parameter (level, and slope per
       ``time_scale`` points), in units of the noise variance; the paper's
       choice in its application (whose time unit is a day of 288 points).
   * - ``p0``
     - float
     - ``0.9``
     - Prior probability of no change, constant over time (the paper's
       value).
   * - ``max_particles``
     - int
     - ``100``
     - Particle budget, the no-change particle included (the package's
       convention; the paper's Algorithm 1 counts change candidates only).
   * - ``variance``
     - str
     - ``"unknown"``
     - ``"unknown"`` (inverse-gamma prior, learnt from the stream) or
       ``"known"`` (standard deviation ``sigma``).
   * - ``sigma``
     - float or None
     - ``None``
     - Known noise standard deviation, in the units of the stream (required
       with ``variance="known"``).
   * - ``n_warmup``
     - int
     - ``100``
     - First points treated as change-free training data: they centre and
       scale the stream and set the prior of the base parameters. No change
       is detected among them. With an unknown variance, the warm-up of a
       constant start lasts until the stream moves.
   * - ``time_scale``
     - float
     - ``100.0``
     - Points per unit of time in the slope features (``model="slope"``).
   * - ``n_calibration``
     - int
     - ``300``
     - Points at the start of the stream, the warm-up included, used as a
       training period: no change is detected on them, then the threshold
       is set to ``threshold_factor`` times the largest statistic reached
       after the warm-up, or ``threshold`` if larger. A value not above
       ``n_warmup`` uses ``threshold``. See :ref:`online-calibration`.
   * - ``threshold_factor``
     - float
     - ``1.5``
     - Multiple of the largest statistic (after the warm-up) of the calibration period (the
       paper's 1.5 for FOCuS).
   * - ``axis``
     - int
     - ``0``
     - Time axis of the input.

The attribute ``statistic_`` (:math:`-\log w_0` at the last point, NaN during
the warm-up) is set once the stream has started.

Usage
-----

.. code-block:: python

   import numpy as np
   from tsseg.algorithms import BagelDetector

   rng = np.random.default_rng(0)
   X = np.concatenate([rng.normal(0, 1, 500), rng.normal(2, 1, 500)])

   det = BagelDetector()
   for start in range(0, X.size, 100):          # a stream, 100 points at a time
       for event in det.update(X[start : start + 100]):
           print(event["position"], event["detection_time"], event["score"])

   BagelDetector(model="slope").fit_predict(X)  # batch use: replay of the stream

The detection is invariant to the location and scale of the stream: the
warm-up centres and scales it. The paper calibrates the threshold on
change-free data, for a 5 % false alarm rate on 2,000 points (Section 3.2).
On Gaussian white noise, with the other defaults, the largest statistic over
2,000 points after the warm-up has a 95th percentile of 1.78 and a 99th
percentile of 4.03 (500 streams). The default threshold, 4.0, targets 1 % in this finite Gaussian calibration
(not universal false-alarm control):
each detection restarts the analysis with a prior learnt from the few points
since the change, which adds alarms (on 40 streams with three changes in mean
of 1 to 3 standard deviations, 15 spurious detections at 1.8 and 2 at 4.0,
median delay 7 points). With ``model="slope"`` the percentiles are 1.79 and 3.28 (300
streams). The calibration holds for ``p0=0.9``: another ``p0`` shifts the
statistic, so recalibrate the threshold with it.

Implementation notes
--------------------

- The sequential analysis is a NumPy port of the C++ core of the authors'
  package ``bagel-changepoint`` 1.8.2 (GPL-2.0-or-later; see the ``LICENSE``
  file of ``tsseg/algorithms/bagel/``), vectorised over the particles. Tests
  compare it with the authors' core on changes in mean and slope, with known
  and unknown variance and merges (equal to rounding), and, without merging,
  with the exact posterior from the marginal likelihoods.
- The merging distance is the exact total variation (Proposition 1) for a
  change in mean with known variance, and Pinsker's bound on the Gaussian or
  normal-inverse-gamma divergence otherwise, as the package recommends. The
  particle budget counts the no-change particle, as in the package. At the
  first point of an analysis the core returns :math:`\log p_0` without
  normalising (there is no candidate yet); no alarm is raised there.
- The warm-up adapts the paper's application (Section 4), which trains the
  prior on a change-free day of raw data; the standardisation is a tsseg
  addition: the stream is centred on the mean of the
  warm-up and divided by its standard deviation (by ``sigma`` with a known
  variance), then the base model is fitted to it from the vague prior
  :math:`\beta \mid \sigma^2 \sim N(0, 100 \sigma^2 I)`,
  :math:`\sigma^2 \sim IG(2, 1)` of that section. Detection is thus
  invariant to the location and scale of the stream.
- Several changes: one analysis detects at most one change. The restart
  follows the paper's application: the change is fixed at the posterior
  mode of its location, the exact posterior of the post-change parameters
  given it (recomputed from the points of the analysis) is the prior of the
  next analysis, which starts at the next point; the threshold is kept. The
  points between the change and its detection inform that prior and are not
  monitored again.
- Memory of the variance (a departure from Section 4): the prior of
  :math:`\sigma^2` after a detection weighs at most as much as 100 points, or
  as the warm-up if it is longer. With the whole past, a segment with a larger
  spread than the previous ones raised one alarm after another.
- Not implemented: the LP-P and LP-M strategies the paper compares Bagel
  with, a geometric prior on the change location (:math:`p < 1`, ignored by
  the authors' core), the continuous change in slope and the seasonal
  models (the application adds a daily harmonic), user-defined features and
  priors, and multivariate series.
- Reproduction (``tests/reproduction/test_bagel_paper.py``), on the
  paper's online simulation (Section 3.2, Appendix E.1), re-created: change
  in mean of 0.25 at point 1,000 of 2,000, unknown variance, the paper's
  main prior, ``max_particles=100``, threshold calibrated for 5 % false
  alarms on change-free streams; 200 replicates each (the paper uses 500).
  Invalid proportion 0.070 and average delay 274.6 (Table 3: 0.04 and 283);
  the test accepts at most 0.10 and a delay within 15 % of the paper's.

References
----------

Yang, Z., Fearnhead, P. and Grose, D. (2026). Bagel: A fast Bayesian online
changepoint detection algorithm for linear models via posterior merging.
arXiv:2611.03230. https://arxiv.org/abs/2611.03230

Integration decisions
---------------------

The retained adapter uses upstream candidate-relative slope coordinates for
merge distances (Q1), an independent prior with restart conditioning (Q2),
and a budget counting the no-change particle (Q3). A budget of M thus allows
M-1 change representatives. Common-origin distances and dependent-prior paper
simulations need separate validation. Defaults (Q4) apply only within the
documented simulation scope: p0, model, horizon, warm-up and restart policy
qualify calibration. Historical-weight storage remains growing; its lazy
replacement is a deferred optimization requiring posterior/reference parity.

API reference
-------------

.. autoclass:: tsseg.algorithms.BagelDetector
   :members:
   :show-inheritance:
