FOCuS
=====

FOCuS (Functional Online CuSUM) – online detection of a change in mean with
the exact likelihood ratio statistic, at a cost of about :math:`\log n` per
point.

Description
-----------

FOCuS monitors a univariate Gaussian stream of known standard deviation for
a change in mean, with both means unknown. After each point it computes the
likelihood ratio statistic of a single change at any past time against no
change. For the :math:`n` points since the last restart, with cumulative
sums :math:`S_t` of the standardised points,

.. math::

   \mathrm{LR}_n = \max_{1 \le \tau < n}
   \frac{S_\tau^2}{\tau} + \frac{(S_n - S_\tau)^2}{n - \tau}
   - \frac{S_n^2}{n}.

Only the change times on the convex hull of the points :math:`(t, S_t)` can
maximise it, now or later: FOCuS keeps them, for increases and for
decreases, and prunes the others as each point arrives (functional pruning
of the Page-CUSUM recursion over all post-change means). The statistic is
exact, and about :math:`2 \log n` candidates are kept on average.

A change is detected when the statistic exceeds ``threshold``. Its position
is the change time that maximises the statistic. The detector then restarts
there and replays the points after it, the procedure of the paper's
application to several changes, so that it detects the next one.

On a multivariate stream of :math:`p` channels the detector is MD-FOCuS
(Pishchagina et al., 2026): the statistic is the sum over the channels of
the statistic above, for a change at the same time in every channel (twice
the log likelihood ratio of a change in the mean vector), and the candidates
kept are the vertices of the convex hull of the points
:math:`(t, S_{t,1}, \dots, S_{t,p})`, about :math:`(2/p!) (\log n)^p` of them
on average. The
hull is computed with QuickHull (``scipy.spatial.ConvexHull``) only when the
candidate set has doubled since the last pruning (Algorithm 1 of the paper,
:math:`\alpha = 2`, :math:`\beta = 1`; the package counts steps instead), and the statistic stays exact.
Above 3 channels the hull costs more than it saves: by default the statistic is
then evaluated at every change time since the last restart, with the same
outputs. ``projection_dim=k`` keeps
instead the union of the hull vertices of the projections on the :math:`p`
circular subsets of :math:`k` consecutive channels (the approximation of the
authors' package; the paper's, with :math:`k = 2` for 50 and 100 channels,
uses disjoint blocks of channels, each with its own candidate list), a lower
bound of the exact statistic.

For a non-parametric version (change in distribution, univariate), see
:doc:`NP-FOCuS <npfocus>`.

See :ref:`online-detectors` for the ``update`` API and the events it returns.

| **Type:** change point detection, online
| **Mode:** non-guided
| **Scope:** univariate and multivariate (change in mean, Gaussian noise of
  known scale, independent channels)
| **Complexity:** about :math:`O(\log n)` time per point (univariate) and
  :math:`O(p (\log n)^p)` plus the amortised hull computations (:math:`p`
  channels), where *n* is the
  number of points since the last restart, plus the replay of the points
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
   * - ``threshold``
     - float
     - ``20.0``
     - Detection threshold on the likelihood ratio statistic
       :math:`\mathrm{LR}_n` of the stream divided by ``sigma``, the scale
       of the authors' package: twice the paper's :math:`\lambda`, which
       thresholds half of it (Algorithm 1). The value of the first example
       of the package. The package's three-channel example uses 30. See
       :ref:`online-threshold` to set it for a stream.
   * - ``sigma``
     - float or None
     - ``None``
     - Standard deviation of the noise, the same for every channel; the stream
       is divided by it. ``None`` divides each channel by its standard deviation
       on the ``n_calibration`` first points, held back until then (without
       calibration, the stream is used as it is).
   * - ``projection_dim``
     - int or None
     - ``None``
     - Multivariate streams: ``None`` keeps the exact candidate set; ``k``
       prunes on the circular projections on ``k`` consecutive channels
       (approximation; ``k >= p`` is exact).
   * - ``n_calibration``
     - int
     - ``300``
     - Points at the start of the stream used as a training period: no
       change is detected on them, then the threshold is set to
       ``threshold_factor`` times the largest statistic they reach, or
       ``threshold`` if larger. ``0`` uses ``threshold`` from the first
       point. See :ref:`online-calibration`.
   * - ``threshold_factor``
     - float
     - ``1.5``
     - Multiple of the largest statistic of the calibration period (the
       paper's 1.5 for FOCuS).
   * - ``raise_after_change``
     - bool
     - ``True``
     - Multiply the threshold by :math:`\log t / \log(t - s)` after a change at
       :math:`s`. The factor comes from the paper (Section 5), which computes it
       once per change; here it fades as the segment grows.
   * - ``axis``
     - int
     - ``0``
     - Time axis of the input.

The attributes ``statistic_`` (statistic at the last point, since the last
restart) and ``n_candidates_`` (candidate change times kept) are set once the
stream has started.

Usage
-----

.. code-block:: python

   import numpy as np
   from tsseg.algorithms import FOCuSDetector

   rng = np.random.default_rng(0)
   X = np.concatenate([rng.normal(0, 1, 500), rng.normal(2, 1, 500)])

   det = FOCuSDetector()
   for start in range(0, X.size, 100):          # a stream, 100 points at a time
       for event in det.update(X[start : start + 100]):
           print(event["position"], event["detection_time"], event["score"])

   FOCuSDetector().fit_predict(X)  # batch use: replay of the stream

   # MD-FOCuS: a change in the mean of three channels
   Y = np.vstack([rng.normal(0, 1, (1000, 3)), rng.normal(1.2, 1, (500, 3))])
   FOCuSDetector(threshold=30.0).fit_predict(Y)

The statistic assumes unit variance after division by ``sigma``. By default,
``sigma`` is estimated on the calibration period, so the unit of each channel
does not matter; a change of level in that period makes the estimate too large.
Set ``sigma`` when the noise level is known. The level of the
stream does not matter: each run subtracts its first point before summing,
which leaves the statistic unchanged and keeps it accurate far from zero.

The statistic looks for a change in the mean only. When the noise level
changes instead, it raises alarm after alarm, less so with
``raise_after_change``. With a fixed threshold, on three channels whose
standard deviation doubles for a third of a 1,024-point stream, a threshold
of 28 gave about 47 alarms per stream besides the true changes, against
fewer than 0.1 for a mean shift. :doc:`gridcp` with
``score="gaussian_mean_or_variance"`` detected 499 of 500 of these changes,
and 429 of 500 returns to the first level, with 0.2 extra alarms per
stream.

On white noise of unit variance, the default threshold raises about one
false alarm per 10,000 points (10.5 on average over ten series of 100,000
points, 6 to 20). The paper's simulations use thresholds for an average run
length of :math:`10^6` (:math:`\lambda \approx 14.5`, ``threshold``
:math:`\approx 29`); its application (Section 5, Appendix D) sets
:math:`\lambda` to 1.5 times the largest statistic of a training period.

Implementation notes
--------------------

- The candidate pruning and the statistic follow the univariate Gaussian
  core of the authors' package ``focus-cpt`` 0.1.11 (GPL-3.0-or-later; see
  the ``LICENSE`` file of ``tsseg/algorithms/focus/``), and its multivariate
  core (``MultivariateInfo``) for MD-FOCuS. Tests compare the statistic with
  the maximum over every change time, at every point, for one to four
  channels, including a constant and a duplicated channel. A univariate
  stream keeps the univariate pruning, so its outputs are unchanged.
- A change is detected when the statistic is strictly greater than the
  threshold, as in the package (the paper's Algorithm 1 uses
  :math:`\ge`). The event score is the statistic at detection.
- The paper and the package stop at the first detection. To detect several
  changes, the paper's application (Section 5) restarts at the estimated
  change; this detector replays the points after it, one reading of that
  sentence. The paper also inflates the threshold after each detection by a
  factor :math:`\log \tau_s / \log(\tau_s - \tau_{s-1})`, of the estimated
  changes in Section 5 and of the stopping times in Appendix D;
  ``raise_after_change=True`` (the default) follows it, and
  ``raise_after_change=False`` keeps the threshold fixed.
- MD-FOCuS prunes on the hull of the candidates only (the point of the
  current time is added at the next step, Algorithm 1). The hull is
  computed in the affine span of the points, so a constant or duplicated
  channel neither breaks Qhull nor joggles the points; if Qhull fails, no
  candidate is pruned.
- Not implemented: FOCuS0 (known pre-change mean) and its bounded-cost
  variant on a grid of means (end of Section 2.2.2), the robust biweight
  loss of R-FOCuS (used by the paper on its real data), the sparse and
  thresholded statistics and the known pre-change mean variant of MD-FOCuS,
  and the package's other models (Poisson, Bernoulli, Gamma,
  autoregressive). The non-parametric model is :doc:`NP-FOCuS <npfocus>`.
- MD-FOCuS reproduction (``tests/reproduction/test_focus_multivariate.py``):
  the multivariate example of the package (three channels, a change of 1.2
  in every mean after 1,000 points, ``threshold=30``) gives the package's
  output, a detection at the 1,013th point with the change after the
  1,001st.
- Reproduction (``tests/reproduction/test_focus_nab.py``), on the ten AWS
  Cloudwatch CPU series of the Numenta Anomaly Benchmark used by the paper
  (Section 5), each divided by the standard deviation of its first 15%: the
  statistic equals the brute-force likelihood ratio at every point (largest
  relative error 4.4e-11), with at most 39 candidates per point. With the
  defaults, and without counting the detections of the first 15% (the
  paper's probation period), 16 of the 17 labelled anomalies have a
  detection within :math:`0.05 n`, but only 157 of the 483 detections are
  within such a window: the Gaussian statistic reacts to the outliers and bursts of these
  series, which is why the paper uses R-FOCuS there (precision 0.58, recall
  0.82, Table 1; not reproduced).

References
----------

Romano, G., Eckley, I. A., Fearnhead, P. and Rigaill, G. (2023). Fast online
changepoint detection via functional pruning CUSUM statistics. *Journal of
Machine Learning Research*, 24(81), 1–36.
https://jmlr.org/papers/v24/21-1230.html

Pishchagina, L., Romano, G., Fearnhead, P., Runge, V. and Rigaill, G.
(2026). Online multivariate changepoint detection: leveraging links with
computational geometry. *Journal of the Royal Statistical Society Series B:
Statistical Methodology*, 88(1), 171–194.
https://doi.org/10.1093/jrsssb/qkaf046

Romano, G., Ward, K., Fan, Y., Rigaill, G., Runge, V., Eckley, I. A. and
Fearnhead, P. (2026). focus and focus-cpt: fast online changepoint detection
in R and Python. arXiv:2607.19961.

API reference
-------------

.. autoclass:: tsseg.algorithms.FOCuSDetector
   :members:
   :show-inheritance:
