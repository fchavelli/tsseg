ocd
===

ocd – online detection of a change in the mean of a high-dimensional
Gaussian stream, by likelihood ratio tests against simple alternatives of
several scales in each coordinate, aggregated across scales and coordinates,
at a cost per point that does not grow with the stream.

Description
-----------

Let :math:`z_t \in \mathbb{R}^p` be the stream, standardised so that before
the change :math:`z_t \sim N(0, I_p)`. For a coordinate :math:`j` and an
alternative mean :math:`b`, Page's CUSUM

.. math::

   R^j_{n,b} = \max_{0 \le h \le n} \sum_{i=n-h+1}^{n} b \left(z^j_i -
   \frac{b}{2}\right)

is the likelihood ratio statistic of :math:`N(b, 1)` against
:math:`N(0, 1)` over the best tail of the stream, of length
:math:`t^j_{n,b}`. ocd runs these tests for every coordinate and for
:math:`b` in the signed dyadic grid
:math:`\pm \beta / \sqrt{2^\ell \log_2(2p)}`,
:math:`\ell = 0, \dots, \lfloor \log_2 p \rfloor + 1`, so that it adapts to
the size of the change in each coordinate, and aggregates them in three
statistics:

- the *diagonal* statistic :math:`S^{\mathrm{diag}} = \max_{j,b} R^j_{n,b}`,
  for a change concentrated in a few coordinates;
- the *off-diagonal* statistics: for each anchor :math:`(j, b)`, the tail
  sums :math:`A^{k,j}_b` of the other coordinates over the same tail are
  aggregated as :math:`Q^j_b = \sum_{k \ne j} (A^{k,j}_b)^2 / (t^j_b \vee 1)`,
  keeping only the terms above :math:`a^2` (hard threshold), and
  :math:`S^{\mathrm{off}} = \max_{j,b} Q^j_b`; :math:`a = 0` gives the
  *dense* statistic, :math:`a = \sqrt{2 \log p}` the *sparse* one.

A change is declared as soon as one statistic exceeds its threshold. The
tail sums are stored once per distinct tail length (Section 2.1 of the
paper), so memory and cost per point are :math:`O(p^2 \log p)` in the worst
case and :math:`O(p |T|)` in practice, with :math:`|T|` distinct tail
lengths, whatever the length of the stream.

The thresholds are set by Monte Carlo simulation (Section 4.1): on ``n_mc``
streams of ``patience`` points drawn from :math:`N(0, I_p)`, each threshold
is first the :math:`1/e` quantile of the peak of its statistic, then all
three are multiplied by the :math:`1/e` quantile of the peak of the largest
normalised statistic. If the first exceedance time is exponential, the
detector then raises a false alarm after ``patience`` points on average.

Before monitoring, the detector estimates the mean and standard deviation of
each channel on ``n_baseline`` points and standardises the stream with them.
At a declaration, the event position is the first point of the tail of the
(channel, scale) pair that attains the statistic with the largest
normalised value, the detection time is the declaration, and the score is
that normalised statistic (at least 1); the detector then restarts with a
new baseline on the next ``n_baseline`` points. With ``n_baseline=0`` (the
stream is standardised beforehand, the paper's known baseline) it stops at
its first declaration, as Algorithm 1 and the R package do: the known
baseline no longer holds after the change.

See :ref:`online-detectors` for the ``update`` API and the events it returns.

| **Type:** change point detection, online
| **Mode:** non-guided
| **Scope:** univariate and multivariate (designed for many channels); change
  in mean, Gaussian observations with a diagonal covariance
| **Complexity:** :math:`O(d^2 \log d)` time per point and memory in the
  worst case, where *d* is the number of channels; the Monte Carlo
  calibration ingests ``n_mc * patience`` simulated points

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 20 12 18 50

   * - Name
     - Type
     - Default
     - Description
   * - ``beta``
     - float
     - ``1.0``
     - Lower bound :math:`\beta` on the Euclidean norm of the mean change,
       in baseline standard deviations (default of the R package). The
       paper finds ocd robust to a :math:`\beta` four times too large or
       too small (Table 3).
   * - ``sparsity``
     - str
     - ``"auto"``
     - ``"auto"`` (all three statistics), ``"dense"`` (diagonal and dense)
       or ``"sparse"`` (diagonal and sparse).
   * - ``patience``
     - int
     - ``5000``
     - Target average run length without change of the Monte Carlo
       thresholds (R package default, paper's simulations).
   * - ``n_mc``
     - int
     - ``100``
     - Number of simulated streams of the calibration (R package default).
   * - ``thresholds``
     - tuple or None
     - ``None``
     - ``(T_diag, T_off_d, T_off_s)`` instead of the Monte Carlo
       calibration; ``float("inf")`` disables a statistic.
   * - ``n_baseline``
     - int or None
     - ``None``
     - Points of baseline estimation at the start and after each detection;
       ``None`` uses :math:`\max(200, 100 d)`; 0 if the stream is already
       standardised (one event at most).
   * - ``random_state``
     - int or None
     - ``None``
     - Seed of the calibration; with an integer, the thresholds are
       computed once per process and setting; with ``None``, every
       ``predict``, ``fit`` and ``reset_stream`` calibrates again.
   * - ``axis``
     - int
     - ``0``
     - Time axis of the input.

The attributes ``thresholds_`` (the three thresholds, ``inf`` for a
statistic left out) and ``statistic_`` (largest normalised statistic at the
last point; a change is declared when it reaches 1) are set once the stream
has started.

Usage
-----

.. code-block:: python

   import numpy as np
   from tsseg.algorithms import OCDDetector

   rng = np.random.default_rng(0)
   X = rng.normal(size=(2000, 20))
   X[1200:, :3] += 0.8                        # change in 3 of 20 channels

   det = OCDDetector(random_state=0)
   for start in range(0, len(X), 100):        # a stream, 100 points at a time
       for event in det.update(X[start : start + 100]):
           print(event["position"], event["detection_time"], event["score"])

   OCDDetector(random_state=0).fit_predict(X)  # batch use: replay of the stream

The baseline estimate must be precise compared with ``beta``: its mean
error has a norm of about :math:`\sqrt{d / n_{\mathrm{baseline}}}` standard
deviations, which the detector takes for a change, hence the default of 100
points per channel (the paper used 3840 points for 39 channels). On 50,000
points of white noise, the default thresholds (patience 5000, so about 10
false alarms expected) gave 6, 8 and 8 alarms with 3, 10 and 30 channels
and a known baseline (restarted after each alarm), and 14, 13 and 9 with the
default baseline estimate; with 200 baseline points instead, an independent
review counted 70 alarms with 10 channels and 113 with 30. Temporal
dependence or heavy tails shorten the run length further: the paper whitens
the stream first (residuals of an autoregressive fit). On autocorrelated
points, the defaults raise an alarm about every 400 points without any change:
whiten the stream or raise ``thresholds``. A longer ``patience`` is not enough,
since it is calibrated on independent points.
For a univariate stream the off-diagonal statistics are empty sums, and
only the diagonal statistic is used.

Implementation notes
--------------------

- The online update (``ocd_update``), the Monte Carlo thresholds
  (``MC_ocd``), the declaration rule and the baseline estimate follow the
  authors' R package ocd 1.1 (GPL-3; see the ``LICENSE`` file of
  ``tsseg/algorithms/ocd/``), in NumPy; the simulated streams of the
  calibration are run in batches. Tests compare the statistics, at every
  point, with a direct implementation of Algorithm 1 (full
  :math:`p \times p` matrices per scale) that makes the package's choices
  below.
- As in the package, the off-diagonal statistics take their maximum over
  all the scales, where Algorithm 1 leaves out the smallest one
  (:math:`\ell = \lfloor \log_2 p \rfloor + 1`); the sparse threshold is
  the practical :math:`a = \sqrt{2 \log p}` (Section 4), not the
  theoretical :math:`\sqrt{8 \log(p - 1)}`; and the multiplier of the
  thresholds is taken on the same simulated streams (the paper draws new
  ones).
- tsseg rules: the package stops at its first declaration and reports no
  change point location. The baseline is estimated in the stream, at its
  start and after each detection (a constant channel keeps a unit scale),
  and the event position is the start of the tail that fired.
- Not implemented: the variant ocd' (Algorithm 2), the theoretical
  thresholds (Theorems 1, 3 and 5) and the other methods of the package
  (Mei, Xie and Siegmund, Chan).
- Reproduction (``tests/reproduction/test_ocd_simulations.py``): the
  simulations of Table 2 of the paper (:math:`p = 100`,
  :math:`\gamma = 5000`, :math:`\beta = \vartheta = 1`, change at the start,
  200 repetitions): mean delays 39.2, 55.2 and 79.9 for 1, 10 and 100
  channels changed, against 39.1, 50.4 and 73.1 in the paper (tolerance
  15%).

References
----------

Chen, Y., Wang, T. and Samworth, R. J. (2022). High-dimensional, multiscale
online changepoint detection. *Journal of the Royal Statistical Society:
Series B*, 84(1), 234–266. doi:10.1111/rssb.12447.

Chen, Y., Wang, T. and Samworth, R. J. (2020). ocd: High-Dimensional
Multiscale Online Changepoint Detection. R package version 1.1.
https://CRAN.R-project.org/package=ocd.

API reference
-------------

.. autoclass:: tsseg.algorithms.OCDDetector
   :members:
   :show-inheritance:
