NP-FOCuS
========

NP-FOCuS – non-parametric online detection of a change in distribution, by
functional pruning of Bernoulli likelihood ratios at a grid of quantiles.

Description
-----------

NP-FOCuS monitors a stream of independent points for a change in
its distribution, without distributional assumption. It tracks the empirical
distribution function at :math:`M` quantiles :math:`q_1, \dots, q_M`: for
each quantile, the indicators :math:`x_t = \mathbb{1}(y_t \le q_m)` are a
Bernoulli stream, and Bernoulli FOCuS computes, exactly, the log likelihood
ratio of a change in their rate at any past time against no change, with
both rates unknown. For the :math:`n` points since the last restart, with
:math:`S_\tau` the number of indicators equal to one among the first
:math:`\tau` and :math:`\ell(k, t)` the Bernoulli log-likelihood of :math:`k`
successes in :math:`t` trials at its maximum,

.. math::

   Q^m_n = \max_{0 \le \tau < n} \;
   \ell(S_\tau, \tau) + \ell(S_n - S_\tau, n - \tau) - \ell(S_n, n).

As for :doc:`FOCuS <focus>`, only the change times on the convex hull of the
points :math:`(t, S_t)` can maximise it, so few candidates are kept. A
change is detected when the sum of the :math:`M` statistics exceeds
``threshold_sum`` or their maximum exceeds ``threshold_max`` (Algorithm 3 of
the paper; strictly, as in the package, where the paper writes
:math:`\ge`): the sum is more powerful for changes that move many quantiles
(location, scale), the maximum for changes in a tail.

The quantiles are estimated on a probation period, the first ``probation``
points of each segment, at probabilities denser in the tails (Haynes et al.,
2017), or given as ``quantiles``; the probation points also enter the
statistics. The paper returns a stopping time only; to give a change point,
this detector takes the change time that maximises the statistic of the
quantile with the largest statistic, restarts there, estimates the quantiles
again on the first points after the change and replays them (a tsseg rule:
the paper, Section 5, only notes that the quantiles must be estimated again
after a detection, for instance on a rolling window of the last points).

On a multivariate stream, each channel has the :math:`M` quantiles of its
own probation points and each pair (channel, quantile) its own Bernoulli
FOCuS run; the sum and the maximum run over all :math:`p M` statistics, the
paper's aggregation over quantiles extended to the channels (the paper and
the package are univariate). The default thresholds are calibrated for one
channel: raise them with :math:`p`, or let the calibration of
``n_calibration`` raise them.

See :ref:`online-detectors` for the ``update`` API and the events it returns.

| **Type:** change point detection, online
| **Mode:** non-guided
| **Scope:** univariate and multivariate (any change in distribution of
  independent points, per channel)
| **Complexity:** about :math:`O(p M \log n)` time per point on *p*
  channels, where *n* is the number of points since the last restart, plus
  the replay of the points
  after each detected change; memory :math:`O(n)` (the points since the last
  restart, kept for the replay)

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 20 12 12 56

   * - Name
     - Type
     - Default
     - Description
   * - ``threshold_sum``
     - float
     - ``79.6``
     - Threshold :math:`\xi^{\mathrm{sum}}` on the sum of the quantile
       statistics (log likelihood ratios); ``numpy.inf`` disables it.
   * - ``threshold_max``
     - float
     - ``12.0``
     - Threshold :math:`\xi^{\max}` on the largest quantile statistic;
       ``numpy.inf`` disables it.
   * - ``n_quantiles``
     - int
     - ``15``
     - Number of quantiles :math:`M` estimated on the probation period (the
       paper finds little gain beyond 15, Figure 5).
   * - ``probation``
     - int
     - ``100``
     - Points of each segment used to estimate the quantiles (the paper's
       simulations); no change is detected before its end.
   * - ``quantiles``
     - array-like or None
     - ``None``
     - Known quantile values, used for every segment without probation: a
       1D array for every channel, or one row per channel.
   * - ``n_calibration``
     - int
     - ``300``
     - Points at the start of the stream used as a training period: no
       change is detected on them, then each threshold is set to
       ``threshold_factor`` times the largest value that its statistic reached
       on them, or kept if larger. It must exceed ``probation``: otherwise the
       thresholds are used as given, with a warning. ``0`` uses the thresholds
       from the first point. See :ref:`online-calibration`.
   * - ``threshold_factor``
     - float
     - ``1.5``
     - Multiple of the largest statistics of the calibration period (the
       paper's 1.5 for FOCuS).
   * - ``axis``
     - int
     - ``0``
     - Time axis of the input.

The attributes ``statistic_`` and ``max_statistic_`` (sum and maximum at the
last point, since the last restart), ``threshold_sum_`` and
``threshold_max_`` (thresholds in use, ``inf`` during the calibration),
``quantiles_`` (quantiles of the current segment) and ``n_candidates_`` (candidate change times kept, over every
quantile) are set once the stream has started.

Usage
-----

.. code-block:: python

   import numpy as np
   from tsseg.algorithms import NPFOCuSDetector

   rng = np.random.default_rng(0)
   X = np.concatenate([rng.normal(0, 1, 1500), rng.normal(0, 3, 1500)])

   det = NPFOCuSDetector()
   for start in range(0, X.size, 100):          # a stream, 100 points at a time
       for event in det.update(X[start : start + 100]):
           print(event["position"], event["detection_time"], event["score"])

   NPFOCuSDetector().fit_predict(X)  # batch use: replay of the stream

The default thresholds were calibrated by tsseg with the procedure of
Section 2.6 of the paper (Monte Carlo: each threshold for an average run
length of 10,000 points, then both scaled with their ratio kept) on
independent Gaussian points, with the default ``n_quantiles`` and
``probation``, the setting of the paper's simulations: over 500 series of
10,000 points, 76.3 (sum) and 11.5 (maximum) alone, both scaled by 1.044
together. The paper reports no threshold values. The statistics depend only on the ranks of the points, so
the false alarm rate is the same for any continuous distribution of
independent points, but not for dependent points, whose thresholds must be
inflated (paper, Section 5).

Implementation notes
--------------------

- The Bernoulli statistic, the pruning and the two aggregations follow the
  authors' package ``focus-cpt`` 0.1.11 (GPL-3.0-or-later; see the
  ``LICENSE`` file of ``tsseg/algorithms/focus/``). Tests compare the
  statistics with the maximum over every change time.
- Indicators often tie: the change time of a quantile is the earliest of the
  candidates within :math:`10^{-9}` (relative) of its maximum. The event
  score is the sum statistic, also when the maximum triggers. Points equal
  to a quantile count below it (:math:`\le`, Section 2.1 and the package;
  Algorithm 3 writes :math:`<`); on discrete data, coinciding quantiles each
  count in the sum, as in the package.
- Quantiles are empirical quantiles of the probation points with linear
  interpolation (``numpy.quantile``, R's default), at probabilities
  :math:`(1 + (2n - 1) \exp(-(2m - 1) \log(2n - 1) / M))^{-1}`,
  :math:`m = 1, \dots, M`, with :math:`n` the probation length (Section 2.6).
- Not reproduced: the paper's simulations (detection delays at an average
  run length of 10,000) and its application to optical line attenuation
  (private data).

References
----------

Romano, G., Eckley, I. A. and Fearnhead, P. (2024). A log-linear
nonparametric online changepoint detection algorithm based on functional
pruning. *IEEE Transactions on Signal Processing*, 72, 594–606.
https://doi.org/10.1109/TSP.2023.3343550

Romano, G., Ward, K., Fan, Y., Rigaill, G., Runge, V., Eckley, I. A. and
Fearnhead, P. (2026). focus and focus-cpt: fast online changepoint detection
in R and Python. arXiv:2607.19961.

Haynes, K., Fearnhead, P. and Eckley, I. A. (2017). A computationally
efficient nonparametric approach for changepoint detection. *Statistics and
Computing*, 27, 1293–1305.

API reference
-------------

.. autoclass:: tsseg.algorithms.NPFOCuSDetector
   :members:
   :show-inheritance:
